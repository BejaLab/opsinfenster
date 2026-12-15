"""Per-structure checks and the docking gate.

What is here now: the measurements the superposition into the XR frame already pays for
-- per-TM completeness, the residue at the fenestration position, the retinal lysine --
plus the fenestration itself -- its clearance through the wall in the query's own frame
(``opsinfenster.fenestration``, which the gate uses by default) and the bottleneck of the
probe along the reference routes (``opsinfenster.route``) -- and the gate of step 6.

The **clade call** arrived 2026-11-26 (``opsinfenster.clade``: DIAMOND against the
bundled atlas representatives) and with it the **PR-XR candidacy call** below. What is
still **not** here: the TM3 motif, the critical positions
and the pocket. ``check`` says so rather than implying a structure passed tests that
never ran.

**Candidacy is not the gate.** Whether a structure is a PR-XR protein with a small
residue at XR 156 decides what is placed on the bundled shape map;
it does not decide what is docked. The gate is unchanged (2026-11-26, user), so a
fenestrated protein from outside the clade is still docked, and still reported as what
it is.

**The gate** is the one thing in this pipeline that stops work rather than annotating it,
so it is deliberately narrow. Three conditions skip docking (2026-11-08, user): no
fenestration, TM5 incomplete, TM6 incomplete. Everything else --
a low TM-score to the frame, TM5-TM6 far from the frame, a missing retinal lysine, an odd
residue at 156, an input without retinal -- is a **flag**: it goes in the report and the
structure is still docked. A flag that stopped a run would hide the very cases worth
looking at.

**Where XR 156 is.** The fenestration is read on the residues the alignment calls XR
156, 160 and 204, so it is only as right as the alignment. A fragment of two or three
helices can be aligned a whole helix away (its TM4-TM5 on XR TM5-TM6) and still look
like a good fit by TM-score and per-helix RMSD. Two checks catch it, and either one
withholds the fenestration -- which the gate then reads as no fenestration -- and leaves
the candidacy call undetermined (2026-12-14; the numbers are in the config):

* **the sequence** (``sequence_placement``): the clade call's alignment to the nearest
  atlas representative, whose own BR 138 is known, places XR 156 independently of the
  structure, and the two must agree within ``fenestration.max_register_offset``. It is
  a sanity check against a helix-scale slide, not a second placement: a pairwise
  alignment is not to be read at one residue, so it is read over two helical turns
  around BR 138 (``clade.Hit.br138_span``);
* **the residue pairs** (``placement_score``): over TM4-TM6 they must score above
  ``fenestration.min_placement_score`` (mean BLOSUM62), which they do not when the
  register is wrong -- the check that still works without DIAMOND or a close hit.

Everything else read through a refused alignment is withheld with it, as empty columns
(2026-12-15, the Antarctica project): the residues at XR 156, 160 and 240, the TM
completeness, the per-helix RMSDs and the route bottleneck. ``placement`` in
``checks.tsv`` says which check refused it, and ``placement_why`` why.

TM5-TM6 distance from the frame was a fourth gate condition until 2026-11-12. It is a
flag now (``route.flag_tm56_rmsd``, provenance in the config): the quantity
measures distance from SrXR, which *is* the frame, so it tracked family rather than
opening and excluded proteorhodopsins as a family -- and every structure it ever
rejected was read correctly as closed anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import gemmi
import numpy as np
from Bio.Align import substitution_matrices

from opsinfenster import align, fenestration, route
from opsinfenster import clade as clade_mod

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


BLOSUM62 = substitution_matrices.load("BLOSUM62")
STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")


def placement_score(aln: align.Alignment, spans: dict[str, tuple[int, int]],
                    helices) -> tuple[int, float | None]:
    """Aligned pairs over the XR span of ``helices``, and their mean BLOSUM62 score.

    Whether the alignment can be trusted to say which query residues are XR 156, 160
    and 204. A fragment of two or three helices can be aligned a whole helix away, its
    TM4-TM5 on XR TM5-TM6: TM-score and per-helix RMSD stay those of a good fit, since
    helices superpose on helices, but the residue pairs score what unrelated sequences
    do (about -1). ``fenestration.min_placement_score`` in the config has the numbers.
    Pairs with a residue other than the twenty standard ones (X for UNK) are left out;
    the score is None when none is left.
    """
    lo = min(spans[h][0] for h in helices)
    hi = max(spans[h][1] for h in helices)
    pairs = [(q.aa, r.aa) for q, r in aln.pairs
             if q is not None and r is not None and lo <= r.num <= hi
             and q.aa in STANDARD and r.aa in STANDARD]
    if not pairs:
        return 0, None
    return len(pairs), float(sum(BLOSUM62[q, r] for q, r in pairs)) / len(pairs)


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


@dataclass(frozen=True)
class Candidate:
    """Is this a PR-XR protein with a small residue at XR 156?

    ``passed`` is **tri-state**: True, False, or None when a condition could not be
    measured at all -- no DIAMOND, no residue aligned to 156, or a clade call too far
    from anything the atlas knows. None is not a failure and must not be reported as
    one: the honest statement is that the question was not answered.
    """

    passed: bool | None
    reasons: tuple[str, ...] = ()

    def why(self) -> str:
        if self.passed:
            return "PR-XR, small residue at 156"
        head = "not determined" if self.passed is None else "no"
        return f"{head}: {'; '.join(self.reasons)}" if self.reasons else head


def candidacy(xr156: str | None, call: clade_mod.Call | None, cfg: dict,
              unplaced: str | None = None) -> Candidate:
    """The two conditions of ``candidate`` in the config, kept apart from the gate.

    ``unplaced`` says why the residue aligned to XR 156 cannot be trusted; the residue
    condition is then not determined, whatever residue the alignment put there.
    """
    pos, residues = int(cfg["position"]), [str(r) for r in cfg["residues"]]
    failed, unknown = [], []
    if cfg["require_clade"]:
        if call is None:
            unknown.append("the clade was not called (DIAMOND was not found)")
        elif call.is_pr_xr is None:
            unknown.append(f"the clade is uncertain -- {call.why()}")
        elif not call.is_pr_xr:
            failed.append(f"outside the PR-XR clade -- {call.why()}")
    if unplaced is not None:
        unknown.append(f"XR {pos} is not reliably placed ({unplaced})")
    elif xr156 is None:
        unknown.append(f"no residue aligned to XR {pos}")
    elif xr156 not in residues:
        failed.append(f"XR {pos} is {xr156}, not one of {'/'.join(residues)}")
    if failed:
        return Candidate(False, tuple(failed + unknown))
    return Candidate(None, tuple(unknown)) if unknown else Candidate(True)


@dataclass
class Checks:
    name: str
    chain: str
    tm_to_frame: float
    rmsd_to_frame: float
    placement_score: float | None           # mean BLOSUM62, fenestration.placement_helices
    retinal_in: str | None                  # RET, LYR or None
    completeness: dict[str, float]
    helix_rmsd: dict[str, float | None]     # CA RMSD to the frame, per helix
    tm56_rmsd: float | None                 # the same over TM5 and TM6 pooled
    route: route.Bottleneck
    fenestration: fenestration.Fenestration | None   # None: not measured, see fenestration_why
    xr156: str | None                       # the query residue aligned to XR 156
    xr156_query_number: int | None
    turn_position: int                      # XR 160, one helical turn along TM5
    turn_residue: str | None                # the query residue aligned to it
    turn_query_number: int | None
    retinal_lysine: str | None              # the query residue aligned to XR 240
    gate: Gate
    flags: tuple[str, ...] = field(default_factory=tuple)
    clade: clade_mod.Call | None = None      # None: DIAMOND was not available
    candidate: Candidate = Candidate(None, ("the candidacy call was not run",))
    fenestration_why: str | None = None     # why the fenestration was not measured
    xr156_by_sequence: str | None = None    # XR 156 as the clade hit's alignment places it,
                                            # a residue or a span (A44-M48)
    xr156_offset: int | None = None         # the structural XR 156, in residues from it
    # ok (both checks ran), ok (score only), not checked, not aligned (no XR 156), or
    # refused: score / sequence / score, sequence -- and why it was refused
    placement: str | None = None
    placement_why: str | None = None

    @property
    def refused(self) -> bool:
        """The alignment to the XR frame does not say which residues are which."""
        return (self.placement or "").startswith("refused")

    def fenestration_columns(self) -> dict:
        """The ``fenestration*`` columns of ``checks.tsv``, verdict first."""
        f = self.fenestration
        if f is None:
            return {"fenestration": "not measured", "fenestration_clearance": None,
                    "fenestration_narrowest_offset": None, "fenestration_narrowest_atom": None,
                    "fenestration_rimmed": None, "fenestration_blockers": None,
                    "fenestration_plane": None}
        return {"fenestration": "open" if f.open else "shut",
                "fenestration_clearance": None if f.clearance is None else round(f.clearance, 2),
                "fenestration_narrowest_offset": None if f.offset is None else round(f.offset, 2),
                "fenestration_narrowest_atom": f.lining,
                "fenestration_rimmed": f.rimmed,
                "fenestration_blockers": "; ".join(f.blockers) if f.blockers else None,
                "fenestration_plane": ",".join(f.frame.residues)}

    def row(self) -> dict:
        """One flat row for ``checks.tsv``.

        A refused placement leaves empty what was read through it: the TM completeness,
        the per-helix RMSDs and the route bottleneck here (the residues are None already).
        """
        best = self.clade.best if self.clade is not None else None
        off = self.refused
        return {"query": self.name, "chain": self.chain,
                "tm_to_frame": self.tm_to_frame, "rmsd_to_frame": self.rmsd_to_frame,
                "placement_score": (None if self.placement_score is None
                                    else round(self.placement_score, 2)),
                "placement": self.placement, "placement_why": self.placement_why,
                "retinal_in": self.retinal_in,
                **{f"completeness[{k}]": None if off else round(v, 3)
                   for k, v in self.completeness.items()},
                **{f"rmsd[{k}]": None if off or v is None else round(v, 2)
                   for k, v in self.helix_rmsd.items()},
                "tm56_rmsd": None if off or self.tm56_rmsd is None else round(self.tm56_rmsd, 2),
                **self.fenestration_columns(),
                "route_bottleneck": None if off else round(self.route.bottleneck, 2),
                "route": None if off else self.route.route,
                "route_residue": None if off else self.route.blocked_by,
                "xr156": self.xr156, "xr156_query_number": self.xr156_query_number,
                "xr156_by_sequence": self.xr156_by_sequence,
                "xr156_offset": self.xr156_offset,
                f"xr{self.turn_position}": self.turn_residue,
                f"xr{self.turn_position}_query_number": self.turn_query_number,
                "retinal_lysine": self.retinal_lysine,
                "clade": (None if self.clade is None else
                          "uncertain" if self.clade.is_pr_xr is None else
                          "PR-XR" if self.clade.is_pr_xr else "not PR-XR"),
                "clade_family": None if best is None else best.family,
                "clade_record": None if best is None else best.record,
                "clade_pident": None if best is None else best.pident,
                "clade_margin": None if self.clade is None else self.clade.margin,
                "candidate": self.candidate.passed,
                "candidate_why": self.candidate.why(),
                "gate_passed": self.gate.passed, "gate": self.gate.why(),
                "flags": "; ".join(self.flags) or None}


def sequence_placement(receptor: gemmi.Structure, chain: str, at156: align.Residue | None,
                       call: clade_mod.Call | None, cfg: dict
                       ) -> tuple[str | None, int | None, str | None]:
    """XR 156 by sequence, against the structural placement: a sanity check.

    The clade call aligns the query's sequence to its nearest atlas representative, whose
    own BR 138 (= XR 156) is known; that places XR 156 independently of the structure,
    though only roughly: the alignment is read over two helical turns around BR 138, and
    an indel there widens the place to a span of residues (``clade.Hit.br138_span``).
    Returns the query residue or span the sequence places there (or None), the structural
    XR 156's offset from it in residues (0 inside the span; or None), and why the
    structural placement is refused (None when it stands or cannot be checked).

    It is checked only against a hit at ``min_sequence_identity`` or more, and it is
    refused when the offset exceeds ``max_register_offset`` plus the residues BR 138 had
    to be carried past the aligned segment.
    """
    hit = call.placing() if call is not None else None
    if hit is None or at156 is None or hit.pident < float(cfg["min_sequence_identity"]):
        return None, None, None
    residues = align.chain_residues(receptor, chain)
    index = next((i for i, r in enumerate(residues, 1)
                  if (r.num, r.icode.strip()) == (at156.num, at156.icode.strip())), None)
    span = hit.br138_span()
    by_seq = None
    if span is not None:
        lo, hi = max(span[0], 1), min(span[1], len(residues))
        if lo <= hi:
            by_seq = residues[lo - 1].label() + ("" if lo == hi else
                                                 f"-{residues[hi - 1].label()}")
    got = hit.offset(index) if index is not None else None
    if got is None:
        return by_seq, None, None
    off, slack = got
    if abs(off) <= int(cfg["max_register_offset"]) + slack:
        return by_seq, off, None
    where = (f"the sequence places it at {by_seq}" if by_seq else
             f"by sequence {at156.label()} is {abs(off)} residues "
             f"{'after' if off > 0 else 'before'} it")
    return by_seq, off, (f"the structure places XR 156 at {at156.label()}, but {where} "
                         f"(aligned to the atlas representative {hit.record}, "
                         f"{hit.pident:.0f}% identical, whose own BR 138 is known)")


def gate(completeness: dict[str, float], rt: route.Bottleneck,
         cfg: dict, fen: fenestration.Fenestration | None = None,
         fen_why: str | None = None, refused: bool = False) -> Gate:
    """The conditions that skip docking, and nothing else.

    All three are about the protein: no fenestration, TM5 incomplete, TM6 incomplete.
    Which measure says "no fenestration" is ``gate.fenestration_measure``: the
    clearance through the wall in the query's own frame (``opsinfenster.fenestration``)
    or the bottleneck along the reference routes (``opsinfenster.route``). How far
    TM5-TM6 sits from the frame is a flag, not a condition -- see the module docstring
    and ``route.flag_tm56_rmsd``. ``fen_why`` is why ``fen`` is None, for the reason.
    ``refused``: the alignment to the frame is refused (``fen_why`` says why), so nothing
    read through it -- the route bottleneck, the TM completeness -- is a reason.
    """
    if refused:
        return Gate(False, (f"no fenestration measured ({fen_why})",))
    reasons = []
    if cfg["require_fenestration"]:
        if cfg.get("fenestration_measure", "clearance") == "route":
            if not rt.is_open(float(cfg["min_bottleneck"])):
                reasons.append(f"no fenestration (route bottleneck {rt.bottleneck:.2f} A, "
                               f"needs {float(cfg['min_bottleneck']):.2f})")
        else:
            need = float(cfg["min_clearance"])
            if fen is None:
                reasons.append("no fenestration measured ("
                               + (fen_why or "XR 156, 160 and 204 are not all aligned, so "
                                  "the fenestration has no frame") + ")")
            elif fen.clearance is None:
                reasons.append(f"no fenestration (no probe passes the wall, "
                               f"needs {need:.2f} A)")
            elif not fen.is_open(need):
                reasons.append(f"no fenestration (clearance {fen.clearance:.2f} A, "
                               f"needs {need:.2f})")
    for helix, key in (("TM5", "min_tm5_completeness"), ("TM6", "min_tm6_completeness")):
        got, need = completeness.get(helix, 0.0), float(cfg[key])
        if got < need:
            reasons.append(f"{helix} incomplete ({got:.2f} of the XR span, needs {need:.2f})")
    return Gate(not reasons, tuple(reasons))


def assess(name: str, receptor: gemmi.Structure, chain: str, aln: align.Alignment,
           retinal_in: str | None, frame: gemmi.Structure,
           routes: list[route.Route], spans: dict[str, tuple[int, int]],
           cfg: dict, clade: clade_mod.Call | None = None) -> Checks:
    """Everything `check` knows about one structure, already superposed into the frame.

    ``clade`` is the call made for this structure's sequence (``opsinfenster.clade``),
    searched for every query in one batch by ``dock.pipeline.assess``; None means
    DIAMOND was not available, and the candidacy call then says "not determined" rather
    than failing the structure.
    """
    completeness = tm_completeness(aln, spans)
    dev = helix_deviations(receptor, chain, frame, aln, spans)
    per_helix = {h: rmsd(d) for h, d in dev.items()}
    tm56 = helix_rmsd(dev)
    rt = route.measure(receptor, routes, chain)
    mapping = aln.mapping()
    fcfg = cfg["fenestration"]
    helices = [str(h) for h in fcfg["placement_helices"]]
    n_pl, score = placement_score(aln, spans, helices)
    floor = float(fcfg["min_placement_score"])
    refusals = {}
    if score is not None and score < floor:
        refusals["score"] = (
            f"the {n_pl} residue pairs the alignment to the XR frame makes over "
            f"{'-'.join(dict.fromkeys((helices[0], helices[-1])))} score "
            f"{score:.2f} on average (BLOSUM62, needs {floor:.2f}), as unrelated "
            "sequences do: XR 156, 160 and 204 may be placed a helix away")
    at156 = mapping.get(FENESTRATION_POSITION)
    by_seq, offset, misplaced = sequence_placement(receptor, chain, at156, clade, fcfg)
    if misplaced is not None:
        refusals["sequence"] = misplaced
    unplaced = "; and ".join(refusals.values()) if refusals else None
    if refusals:
        placement = "refused: " + ", ".join(refusals)
    elif at156 is None:
        placement = "not aligned"
    elif offset is not None:
        placement = "ok"
    else:
        placement = "ok (score only)" if score is not None else "not checked"
    fen, fen_missing = None, None
    if unplaced is not None:
        fen_missing = unplaced
    else:
        try:
            fen = fenestration.measure(receptor, chain, mapping, fcfg)
        except KeyError as e:
            fen_missing = str(e).strip("'\"")
    at_lys = mapping.get(RETINAL_LYSINE)
    if unplaced is not None:
        # which residues these are is exactly what the refused alignment cannot say
        at156 = at_lys = None
    # Read the candidacy residue at the position the config names, which is 156 by
    # default but need not be: the message and the residue must come from the same place.
    cand_at = mapping.get(int(cfg["candidate"]["position"]))
    at_candidate = cand_at.aa if cand_at else None
    turn_pos = int(cfg["fenestration"]["turn_position"])
    at_turn = mapping.get(turn_pos) if unplaced is None else None
    binder_res = [str(r) for r in cfg["fenestration"]["turn_binder_residues"]]

    flags = []
    if aln.tm_ref < float(cfg["route"]["flag_frame_tm"]):
        flags.append(f"TM-score to the XR frame {aln.tm_ref:.2f}: a distant structure. The "
                     "route bottleneck and the orientation call are read in that frame "
                     "(the fenestration is not, it uses the query's own frame); refitting on "
                     "TM5-TM6 does not rescue such calls, so "
                     "read them as distance, not as a known artefact")
    tm56_limit = float(cfg["route"]["flag_tm56_rmsd"])
    if unplaced is None and tm56 is not None and tm56 > tm56_limit:
        flags.append(f"TM5-TM6 sits {tm56:.2f} A CA RMSD from the frame (flagged above "
                     f"{tm56_limit:.2f}): the route bottleneck and the orientation call are "
                     "both read in that frame, so both are further from their "
                     "calibration here. Every structure measured this far out has been "
                     "closed, so an open call up here is the one to check by hand")
    if fen is None:
        flags.append(f"the fenestration was not measured: {fen_missing}"
                     + ("; the residues at XR 156, 160 and 240, the TM completeness, the "
                        "per-helix RMSDs and the route bottleneck would come from the same "
                        "alignment and are left empty" if unplaced is not None else ""))
    else:
        lo, hi = (float(v) for v in cfg["fenestration"]["frame_spacing"])
        sp = fen.frame.spacing
        if sp and not all(lo <= d <= hi for d in sp):
            pos = [int(p) for p in cfg["fenestration"]["positions"]]
            flags.append(f"the fenestration's frame is distorted: CA XR {pos[0]}-{pos[2]} "
                         f"{sp[0]:.1f} A, XR {pos[1]}-{pos[2]} {sp[1]:.1f} A (calibrated "
                         f"{lo:.1f}-{hi:.1f}); the fenestration is read in a frame unlike "
                         "any calibrated one")
        need = float(cfg["gate"]["min_clearance"])
        # Whether a passage narrower than the gate meets the lipid says nothing about
        # an opening, so it is reported for an open fenestration only.
        fen = replace(fen, open=fen.is_open(need),
                      rimmed=fen.rimmed if fen.is_open(need) else None)
        if fen.rimmed is False:
            flags.append(f"the open fenestration has no protein rim on its lipid side: past "
                         f"{float(cfg['fenestration']['enclosed_to']):.1f} A out from the "
                         "CA plane it opens into the groove along TM5 rather than leaving "
                         "the wall through a single hole")
        if (cfg["gate"].get("fenestration_measure", "clearance") == "clearance"
                and not fen.open):
            fen = replace(fen, blockers=fenestration.blockers(
                receptor, chain, mapping, cfg["fenestration"], need,
                small=tuple(str(r) for r in cfg["candidate"]["residues"])))
    # a refused placement has said all of this in its own flag above
    if unplaced is None:
        if at156 is None:
            flags.append("no residue aligned to XR 156, the fenestration position")
        if at_turn is None:
            flags.append(f"no residue aligned to XR {turn_pos}, the second residue of the "
                         "opening")
        elif at_turn.aa not in binder_res:
            flags.append(f"XR {turn_pos} is {at_turn.label()}, not one of "
                         f"{'/'.join(binder_res)}: every known antenna binder carries T, G "
                         f"or A one helical turn along TM5 from 156, and no non-binder does")
        if at_lys is None:
            flags.append("no residue aligned to XR 240, the retinal lysine")
        elif at_lys.aa != "K":
            flags.append(f"the residue at the retinal lysine (XR 240) is {at_lys.label()}, "
                         "not a lysine")
    if retinal_in is None:
        flags.append("the input carries no retinal: docked without it, unlike the "
                     "reference complexes")
    # the same bar as the gate's for TM5 and TM6 (default_config.yaml), as a flag only
    low = {k: v for k, v in completeness.items() if v < 0.85 and k not in ("TM5", "TM6")}
    if low and unplaced is None:
        flags.append("incomplete outside the gate: "
                     + ", ".join(f"{k} {v:.2f}" for k, v in sorted(low.items())))

    return Checks(name, chain, aln.tm_ref, aln.rmsd, score, retinal_in, completeness,
                  per_helix, tm56, rt, fen,
                  at156.aa if at156 else None, at156.num if at156 else None,
                  turn_pos, at_turn.aa if at_turn else None,
                  at_turn.num if at_turn else None,
                  at_lys.label() if at_lys else None,
                  gate(completeness, rt, cfg["gate"], fen, fen_missing,
                       refused=unplaced is not None), tuple(flags),
                  clade=clade,
                  candidate=candidacy(at_candidate, clade, cfg["candidate"], unplaced),
                  fenestration_why=fen_missing, xr156_by_sequence=by_seq,
                  xr156_offset=offset, placement=placement, placement_why=unplaced)
