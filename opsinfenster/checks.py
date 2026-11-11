"""Per-structure checks and the docking gate (PLAN.md section 5).

What is here now: the measurements the superposition into the XR frame already pays for
-- per-TM completeness, the residue at the fenestration position, the retinal lysine --
plus the fenestration itself (``opsinfenster.fenestration``) and the gate of step 6.

What is **not** here yet, and is milestone 3: the clade call (DIAMOND against the
bundled representative set), the TM3 motif, the critical positions and the pocket.
``check`` says so rather than implying a structure passed tests that never ran.

**The gate** is the one thing in this pipeline that stops work rather than annotating it,
so it is deliberately narrow. Three conditions skip docking (PLAN.md section 5 step 6,
2026-11-08, user): no fenestration, TM5 incomplete, TM6 incomplete. Everything else --
a low TM-score to the frame, a missing retinal lysine, an odd residue at 156, an input
without retinal -- is a **flag**: it goes in the report and the structure is still docked.
A flag that stopped a run would hide the very cases worth looking at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

from opsinfenster import align, fenestration

FENESTRATION_POSITION = 156      # XR numbering, = BR 138
RETINAL_LYSINE = 240             # XR numbering, = BR 216


def load_spans(path: Path) -> dict[str, tuple[int, int]]:
    """The XR transmembrane spans (``opsinfenster/data/xr_tm_spans.tsv``)."""
    spans = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "helix")):
            continue
        name, start, end, _ = line.split("\t")
        spans[name] = (int(start), int(end))
    return spans


def tm_completeness(aln: align.Alignment,
                    spans: dict[str, tuple[int, int]]) -> dict[str, float]:
    """Per helix: the fraction of the XR span that has an aligned query residue.

    A direct measure of "is this helix present", not an independent TM assignment on the
    query -- the query may be a model, a fragment or a chimera, and all three are
    answered the same way here.
    """
    have = set(aln.mapping())
    return {name: sum(1 for n in range(lo, hi + 1) if n in have) / (hi - lo + 1)
            for name, (lo, hi) in spans.items()}


GATE_HELICES = ("TM5", "TM6")     # the two that form the fenestration


def helix_deviations(query: gemmi.Structure, chain: str, frame: gemmi.Structure,
                     aln: align.Alignment, spans: dict[str, tuple[int, int]],
                     frame_chain: str = "A") -> dict[str, np.ndarray]:
    """Per helix: the CA-to-CA distance of every aligned pair, in the frame.

    Completeness asks whether a query has residues aligned over an XR span; this asks
    whether they are **where the frame puts them**. The distinction matters because the
    fenestration routes are fixed in the XR frame: a TM5 that is aligned but displaced
    moves the groove out from under the routes, and the bottleneck then measures the
    superposition rather than the protein.

    No superposition is done here. The query is already in the frame (``dock.prep``),
    and these are the residuals of that global fit restricted to one helix -- which is
    the quantity that matters, not what the helix would give if fitted on its own.
    """
    qres = {(r.seqid.num, r.seqid.icode.strip()): r for r in query[0][chain]}
    fres = {r.seqid.num: r for r in frame[0][frame_chain]}
    mapping = aln.mapping()
    out = {}
    for helix, (lo, hi) in spans.items():
        d = []
        for n in range(lo, hi + 1):
            q, f = mapping.get(n), fres.get(n)
            if q is None or f is None:
                continue
            qa = qres.get((q.num, q.icode.strip()))
            fa, qa = f.find_atom("CA", "*"), qa.find_atom("CA", "*") if qa else None
            if qa is None or fa is None:
                continue
            d.append(qa.pos.dist(fa.pos))
        out[helix] = np.array(d)
    return out


def rmsd(deviations: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean(deviations ** 2))) if len(deviations) else None


def helix_rmsd(deviations: dict[str, np.ndarray],
               helices: tuple[str, ...] = GATE_HELICES) -> float | None:
    """One number over several helices: pooled, not an average of averages."""
    pooled = np.concatenate([deviations[h] for h in helices if h in deviations]) \
        if any(h in deviations for h in helices) else np.array([])
    return rmsd(pooled)


@dataclass(frozen=True)
class Gate:
    passed: bool
    reasons: tuple[str, ...] = ()      # why docking was skipped; empty when it passed

    def why(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "passed"


@dataclass
class Checks:
    name: str
    chain: str
    tm_to_frame: float
    rmsd_to_frame: float
    retinal_in: str | None                  # RET, LYR or None
    completeness: dict[str, float]
    helix_rmsd: dict[str, float | None]     # CA RMSD to the frame, per helix
    tm56_rmsd: float | None                 # the same over TM5 and TM6 pooled
    fenestration: fenestration.Fenestration
    xr156: str | None                       # the query residue aligned to XR 156
    xr156_query_number: int | None
    retinal_lysine: str | None              # the query residue aligned to XR 240
    gate: Gate
    flags: tuple[str, ...] = field(default_factory=tuple)

    def row(self) -> dict:
        """One flat row for ``checks.tsv``."""
        return {"query": self.name, "chain": self.chain,
                "tm_to_frame": self.tm_to_frame, "rmsd_to_frame": self.rmsd_to_frame,
                "retinal_in": self.retinal_in,
                **{f"completeness[{k}]": round(v, 3) for k, v in self.completeness.items()},
                **{f"rmsd[{k}]": None if v is None else round(v, 2)
                   for k, v in self.helix_rmsd.items()},
                "tm56_rmsd": None if self.tm56_rmsd is None else round(self.tm56_rmsd, 2),
                "bottleneck": round(self.fenestration.bottleneck, 2),
                "fenestration_route": self.fenestration.route,
                "xr156": self.xr156, "xr156_query_number": self.xr156_query_number,
                "retinal_lysine": self.retinal_lysine,
                "gate_passed": self.gate.passed, "gate": self.gate.why(),
                "flags": "; ".join(self.flags) or None}


def gate(completeness: dict[str, float], fen: fenestration.Fenestration,
         tm56_rmsd: float | None, cfg: dict) -> Gate:
    """The conditions that skip docking, and nothing else.

    Three are about the protein -- no fenestration, TM5 incomplete, TM6 incomplete --
    and the fourth is about whether the first can be read at all: TM5 and TM6 have to
    sit where the frame puts them, because the fenestration routes and the orientation
    references are both fixed in that frame. A structure that fails the fourth is
    skipped as *unreadable*, not as closed; the two are different findings and the
    report says which.
    """
    reasons = []
    limit = float(cfg["max_tm56_rmsd"])
    unreadable = tm56_rmsd is not None and tm56_rmsd > limit
    if unreadable:
        reasons.append(f"TM5-TM6 off the frame by {tm56_rmsd:.2f} A RMSD (limit "
                       f"{limit:.2f}): the fenestration and the orientation call are "
                       f"both read in that frame, so neither can be trusted here")
    elif cfg["require_fenestration"] and not fen.is_open(float(cfg["min_bottleneck"])):
        reasons.append(f"no fenestration (bottleneck {fen.bottleneck:.2f} A, "
                       f"needs {float(cfg['min_bottleneck']):.2f})")
    for helix, key in (("TM5", "min_tm5_completeness"), ("TM6", "min_tm6_completeness")):
        got, need = completeness.get(helix, 0.0), float(cfg[key])
        if got < need:
            reasons.append(f"{helix} incomplete ({got:.2f} of the XR span, needs {need:.2f})")
    return Gate(not reasons, tuple(reasons))


def assess(name: str, receptor: gemmi.Structure, chain: str, aln: align.Alignment,
           retinal_in: str | None, frame: gemmi.Structure,
           routes: list[fenestration.Route], spans: dict[str, tuple[int, int]],
           cfg: dict) -> Checks:
    """Everything `check` knows about one structure, already superposed into the frame."""
    completeness = tm_completeness(aln, spans)
    dev = helix_deviations(receptor, chain, frame, aln, spans)
    per_helix = {h: rmsd(d) for h, d in dev.items()}
    tm56 = helix_rmsd(dev)
    fen = fenestration.measure(receptor, routes, chain)
    mapping = aln.mapping()
    at156 = mapping.get(FENESTRATION_POSITION)
    at_lys = mapping.get(RETINAL_LYSINE)

    flags = []
    if aln.tm_ref < float(cfg["fenestration"]["flag_frame_tm"]):
        flags.append(f"TM-score to the XR frame {aln.tm_ref:.2f}: a distant structure, and "
                     "the groove is read in that frame. Refitting on TM5-TM6 does not "
                     "rescue such calls (PLAN.md section 5 step 5), so read it as distance, "
                     "not as a known artefact")
    if at156 is None:
        flags.append("no residue aligned to XR 156, the fenestration position")
    if at_lys is None:
        flags.append("no residue aligned to XR 240, the retinal lysine")
    elif at_lys.aa != "K":
        flags.append(f"the residue at the retinal lysine (XR 240) is {at_lys.label()}, not a lysine")
    if retinal_in is None:
        flags.append("the input carries no retinal: docked without it, unlike the "
                     "reference complexes (PLAN.md section 5 step 4)")
    low = {k: v for k, v in completeness.items() if v < 0.9 and k not in ("TM5", "TM6")}
    if low:
        flags.append("incomplete outside the gate: "
                     + ", ".join(f"{k} {v:.2f}" for k, v in sorted(low.items())))

    return Checks(name, chain, aln.tm_ref, aln.rmsd, retinal_in, completeness,
                  per_helix, tm56, fen,
                  at156.aa if at156 else None, at156.num if at156 else None,
                  at_lys.label() if at_lys else None,
                  gate(completeness, fen, tm56, cfg["gate"]), tuple(flags))
