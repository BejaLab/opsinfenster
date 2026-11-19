"""Which receptor side chains smina may move, and why those.

Docking into an AlphaFold model has a problem the crystals do not: the model was folded
**apo**, so nothing held the antenna groove open and side chains relaxed into it.
Measured on the four native model/crystal pairs whose carotenoid is resolved
(2026-11-16), the closest side-chain atom to the crystal carotenoid is 3.1-3.5 A in
every crystal -- an ordinary van der Waals contact -- and 0.68-1.35 A in three of the
four models, an outright overlap. psXR is the clearest: its PHE214 sits at chi1 -71
(gauche-) with the ring 1.8 A from lutein, where 9WFA has the same residue at chi1 -177
(trans) and 4.9 A clear. A rigid receptor then forces the ligand to contort around a
side chain that is not really there.

So a small set of side chains is handed to smina as flexible (``--flexres``). Two
conditions must hold, and then at least one of three routes must select the residue.

Both of these, always (user, 2026-11-16):

1. **In TM5 or TM6** -- the two helices that line the groove, by the XR spans of
   ``opsinfenster/data/xr_tm_spans.tsv`` mapped onto the query through the same
   alignment everything else uses. Not the whole protein: a flexible side chain costs
   search space, and these are the ones that can touch the antenna.
2. **Reaching into the docking box** -- at least one side-chain atom inside it.
   Something the ligand can never touch is not worth a torsion.

And one of (any one is enough; the reason is recorded in ``Flexible.why``):

* ``positions`` -- the residue aligns to one of a named list of XR positions. **This is
  the default route**, and the rest of this docstring is why.
* ``max_plddt`` -- mean pLDDT over the side-chain atoms is below it. Off by default.
* ``max_clearance`` -- the side chain comes within that distance of any reference
  antenna. Off by default.

**Condition 2 does not work and is off by default** (measured 2026-11-17). Over the 20
double-opener models, of the 125 in-box side chains that overlap a reference antenna
exactly **one** scores under 80 pLDDT, and the rank correlation between pLDDT and
intrusion depth is **-0.18 -- the wrong sign**: the side chains in the groove are the
*confident* ones, because groove liners are buried and well packed, while the residues
pLDDT flags are solvent-facing helix ends 9-14 A from any antenna (XR 186/187 in 12 of
20 models). psXR PHE214 at 76.2 was the exception, not the rule.

``max_clearance`` -- release anything within a distance of *any* reference antenna --
does not work either, because the eight references are superposed and their union is a
volume no single protein binds. Against it the crystals read 0.94-1.61 A and the models
0.25-1.26 A: no separation at all.

What does work is a **paired** comparison, each protein against *its own* antenna, for
the six proteins with both a crystal complex and an AF3 model
(``scripts/measure_apo_intrusions.py``). There the crystal baseline is tight -- the
closest TM5/TM6 side chain is 3.11-3.65 A in all six -- so a model side chain inside
2.5 A is the model's error. That gives four intrusions at **XR 153, 157, 164 and 198**,
and decomposing each into chi1/chi2 against CA displacement says what kind of error it
is:

    psXR       XR 198  PHE214  chi1 -177 -> -71 (107 deg), CA moved 0.13 A  rotamer
    NM-R1      XR 157  LEU143  chi2 +169 -> +65 (104 deg), CA moved 2.52 A  both
    Kin4B8     XR 153  LEU150  chi1/chi2 within 4 deg,     CA moved 2.66 A  backbone
    HeimdallR1 XR 164  PHE149  chi1/chi2 within 9 deg,     CA moved 0.43 A  packing

``--flexres`` moves side chains and not backbone, so only the first is a case it can
repair outright. The positions are nonetheless worth releasing, because the openers
themselves show the rotamer version of the same thing: at XR 153 every crystal sits
3.42-5.34 A clear, while ten of the 20 models carry TRP at chi1 g- (-67 to -93 deg) and
1.06-2.15 A -- and the one crystal that has TRP there (NM-R1) puts it at g+ (+72 deg)
and 4.9 A clear. Same residue, different rotamer well, 3 A of clearance between them.

So the default route is **condition 2' -- a named list of XR positions**
(``flex.positions``), located structurally like everything else. Not XR 163 or 201: the
clash-breadth scan pointed there, but the paired test shows model and crystal agree to
0.3 A at both, and what differs is residue identity (TRP x11 at 163 where all eight
crystals carry PHE or TYR), which is a property of these sequences and not something to
relax. It also does not predict the rigid docking outcome (p = 0.65 over the 20).

pLDDT comes from the B-factor column of the prepared receptor, where AlphaFold 3 writes
it and ``prep.prepare`` preserves it exactly. **A crystal's B-factor column is not
pLDDT** and runs the other way, so ``pick`` refuses to use it unless the input carries
an AlphaFold confidences file beside it; for anything else it returns an empty list and
says why. Nothing is made flexible on a guess.

Residues with nothing useful to rotate are excluded by name (``exclude``): GLY and ALA
have no rotatable side chain, and PRO's is part of the ring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np

from opsinfenster.align import Alignment
from opsinfenster.dock.box import Box

BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})


@dataclass(frozen=True)
class Flexible:
    """One side chain handed to smina, with the measurements that chose it."""

    num: int            # residue number in the query's own numbering
    name: str           # three-letter residue name
    chain: str
    helix: str          # TM5 or TM6
    xr: int             # the XR-frame position it aligns to
    plddt: float        # mean over the side-chain heavy atoms
    atoms_in_box: int
    clearance: float    # A, closest side-chain atom to any reference antenna
    why: str            # "plddt", "clearance", or both

    def flexres(self) -> str:
        """smina's ``--flexres`` spelling."""
        return f"{self.chain}:{self.num}"


def has_plddt(src: Path | None) -> bool:
    """Does this input carry AlphaFold confidences, making its B-factors pLDDT?

    AlphaFold 3 writes ``query_confidences.json`` beside ``query_model.cif``. Without
    such a file the B-factor column means something else -- a crystallographic B, which
    is large where the model is *uncertain*, the opposite direction -- and must not be
    read as a confidence.
    """
    if src is None:
        return False
    src = Path(src)
    if not src.parent.is_dir():
        return False
    return any(src.parent.glob("*confidences*.json"))


def _side_chain(res: gemmi.Residue) -> tuple[np.ndarray, np.ndarray]:
    """(coordinates, B-factors) of the side-chain heavy atoms."""
    xyz, b = [], []
    for a in res:
        if a.name in BACKBONE or a.element == gemmi.Element("H"):
            continue
        xyz.append([a.pos.x, a.pos.y, a.pos.z])
        b.append(a.b_iso)
    return np.array(xyz, dtype=float).reshape(-1, 3), np.array(b, dtype=float)


def pick(receptor: Path, chain: str, alignment: Alignment, box: Box,
         spans: dict[str, tuple[int, int]], cfg: dict,
         source: Path | None = None,
         antennae: np.ndarray | None = None) -> tuple[list[Flexible], str | None]:
    """The side chains to make flexible, and the reason the list is empty if it is.

    ``alignment`` supplies the XR-to-query mapping, so the helices are located
    structurally rather than by sequence position -- the same precaution the XR 156 and
    XR 160 lookups take, for the same reason.
    """
    f = cfg.get("flex") or {}
    if not f.get("enabled", False):
        return [], "flex.enabled is false"
    clearance_cut = f.get("max_clearance")
    clearance_cut = None if clearance_cut is None else float(clearance_cut)
    plddt_cut = f.get("max_plddt")
    plddt_cut = None if plddt_cut is None else float(plddt_cut)
    positions = {int(x) for x in (f.get("positions") or ())}
    # The B-factor column is pLDDT only for an AlphaFold input; for anything else it is
    # a crystallographic B, which runs the other way, so the pLDDT route is unavailable.
    by_plddt = plddt_cut is not None and has_plddt(source)
    if plddt_cut is not None and not by_plddt and not positions and clearance_cut is None:
        return [], ("no AlphaFold confidences beside the input, so the B-factor column "
                    "is not pLDDT and no side chain is chosen")
    if not positions and clearance_cut is None and not by_plddt:
        return [], "no flex route is enabled (positions, max_plddt, max_clearance all off)"
    if clearance_cut is not None and (antennae is None or not len(antennae)):
        return [], "flex.max_clearance is set but no reference antenna was supplied"

    helices = [h for h in f.get("helices", ("TM5", "TM6")) if h in spans]
    if not helices:
        return [], "none of flex.helices is a known TM span"
    exclude = {s.upper() for s in f.get("exclude", ())}
    cap = int(f.get("max_residues", 6))

    # XR position -> query residue number, for the helices asked for
    want: dict[int, str] = {}
    mapping = alignment.mapping()
    for helix in helices:
        lo, hi = spans[helix]
        for xr in range(lo, hi + 1):
            at = mapping.get(xr)
            if at is not None:
                want[at.num] = helix
    xr_of = {at.num: xr for xr, at in mapping.items() if at is not None}

    st = gemmi.read_structure(str(receptor))
    st.setup_entities()
    model_chain = next((c for c in st[0] if c.name == chain), st[0][0])

    out: list[Flexible] = []
    for res in model_chain:
        helix = want.get(res.seqid.num)
        if helix is None or res.name.upper() in exclude:
            continue
        xyz, b = _side_chain(res)
        if not len(xyz):
            continue
        n_in = int(np.count_nonzero(box.contains(xyz)))
        if f.get("require_in_box", True) and n_in == 0:
            continue
        plddt = float(b.mean())
        clearance = (float(np.min(np.linalg.norm(antennae[:, None] - xyz[None], axis=2)))
                     if antennae is not None and len(antennae) else float("nan"))
        xr_here = xr_of.get(res.seqid.num, -1)
        reasons = []
        if xr_here in positions:
            reasons.append("position")
        if by_plddt and plddt < plddt_cut:
            reasons.append("plddt")
        if clearance_cut is not None and clearance <= clearance_cut:
            reasons.append("clearance")
        if not reasons:
            continue
        out.append(Flexible(res.seqid.num, res.name, model_chain.name, helix,
                            int(xr_here), plddt, n_in, clearance, "+".join(reasons)))

    # A named position is the best-evidenced route, so it is kept first when the cap
    # bites; within each route the deepest intrusion wins, then the least confident.
    out.sort(key=lambda r: (0 if "position" in r.why else 1,
                            r.clearance if np.isfinite(r.clearance) else 1e9, r.plddt))
    if len(out) > cap:
        out = out[:cap]
    if not out:
        how = []
        if positions:
            how.append(f"sits at XR {sorted(positions)}")
        if by_plddt:
            how.append(f"scores below {plddt_cut:g} pLDDT")
        if clearance_cut is not None:
            how.append(f"comes within {clearance_cut:g} A of a reference antenna")
        return [], f"no {'/'.join(helices)} side chain in the box {' or '.join(how)}"
    return out, None


def smina_args(flexible: list[Flexible]) -> list[str]:
    """``--flexres`` for smina, or nothing at all when the list is empty."""
    if not flexible:
        return []
    return ["--flexres", ",".join(r.flexres() for r in flexible)]
