"""Is the carotenoid groove open? The bottleneck along the reference antenna routes.

The fenestration is the lipid-facing opening through which a carotenoid antenna reaches
the retinal pocket, between TM5 and TM6 at **XR 156** (= BR 138). PLAN.md section 5 step
5 left the detection method open; this is it, and it is the first candidate that section
listed -- a probe traced along the reference carotenoid axis.

**The measurement.** Every reference antenna of the frame traces a route through the
groove. Those routes are fixed in the XR frame, so they are the same for every query:
the query supplies only its atoms. Along each route, sampled every ``step`` angstrom,
the clearance at a point is ``min over protein atoms of (distance - that atom's van der
Waals radius)`` -- the radius of the largest sphere that fits there. The **bottleneck**
of a route is the smallest clearance within ``window`` angstrom of XR 156, i.e. over the
fenestration itself rather than over the whole groove, and a query's bottleneck is the
**largest** over the routes: the question is whether *some* reference route is open, not
whether all of them are.

Only amino-acid atoms count. Retinal is excluded even when the input carries it, so that
structures with and without it are measured identically (PLAN.md section 5 step 4), and
so is every other heteroatom -- including, in a reference complex, the antenna itself,
which otherwise fills the channel it defines.

**What it measures, on the structures where the answer is known**
(`scripts/measure_fenestration.py`, 2026-11-11, 66 structures through this same code
path: the nine frame complexes and all 57 bundled models):

* the nine crystal complexes that hold an antenna: **1.59-2.41 A**;
* AlphaFold 3 models of the twelve known binders: **1.16-1.95 A**;
* everything known to be closed -- five non-PR-XR rhodopsins, nineteen non-fenestrated
  wild-type PRs and XRs, and the Kin4B8 G153F closing control: **-0.88 to 0.03 A**.

The labelled classes are separated by a gap of 1.13 A and the threshold belongs inside
it; ``gate.min_bottleneck`` starts at **1.0**, nearer the binders, because a model packs
its side chains without a ligand present and reads tighter than its own crystal (Kin4B8
1.71 as a model against 2.12 as 8I2Z). Section 7 calibrates it.

**The measure responds to the substitution that causes the opening**: over the nineteen
non-fenestrated wild types and their W/F156->G openers -- one substitution apart -- the
bottleneck rises in **19 of 19** pairs (median +0.85 A, up to +2.34), and the one closing
variant reverses it (Kin4B8 1.71 -> -0.18). That is the evidence that it reads the
fenestration and not something else.

**It needs a well-superposed query.** The routes live in the XR frame, so a query that
aligns poorly puts its groove somewhere the routes do not run. Of the nineteen opener
constructs the seven that cross 1.0 all have TM-score >= 0.908 to the frame and the
twelve that do not all have TM-score <= 0.852. ``checks`` flags both the global
TM-score (``fenestration.flag_frame_tm``) and the targeted version -- the CA RMSD over
TM5 and TM6 (``fenestration.flag_tm56_rmsd``). Neither stops a run: the TM5-TM6 distance
was a gate condition until 2026-11-12 and turned out to track family rather than
readability, since the frame is SrXR (PLAN.md section 5 step 6).

**Superposing on TM5-TM6 instead would not fix it** (`scripts/exp_local_fit.py`,
2026-11-11): it leaves the binders at 21/21 open with smaller margins, takes the opener
arm from 7/19 to 5/19, and moves the retinal lysine 0.72 -> 1.25 A from the frame
(2.7-2.8 A for the most distant binders), which is the end of the groove the docking box
and the orientation references are anchored at. The bottleneck is set by a side chain in
the groove, and no rigid fit removes a tryptophan.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np

from opsinfenster.dock.confs import ChainSpec
from opsinfenster.dock.poses import read_sdf
from opsinfenster.dock.prep import LYS_ATOMS
from opsinfenster.io import RETINYL_LYSINE_NAMES


@dataclass(frozen=True)
class Route:
    """One reference antenna's path through the groove, sampled, in the XR frame."""

    name: str
    points: np.ndarray        # (n, 3), only the part inside the fenestration window


@dataclass(frozen=True)
class Fenestration:
    bottleneck: float         # A, the widest probe that passes; negative means blocked
    route: str | None         # the reference route it passed along
    at: tuple[float, float, float] | None     # where the bottleneck sits, XR frame
    per_route: dict[str, float]
    blocked_by: str | None = None             # the residue that forms the bottleneck

    def is_open(self, min_bottleneck: float) -> bool:
        return self.bottleneck >= min_bottleneck


def frame_position(frame: gemmi.Structure, number: int, chain: str = "A",
                   atom: str = "CA") -> np.ndarray:
    """A numbered residue's atom in the frame -- the centre of the fenestration window."""
    for res in frame[0][chain]:
        if res.seqid.num == number:
            at = res.find_atom(atom, "*")
            if at is None:
                break
            return np.array([at.pos.x, at.pos.y, at.pos.z])
    raise ValueError(f"the frame has no {atom} of residue {number} in chain {chain}")


def routes(manifest: Path, spec: ChainSpec, centre: np.ndarray, window: float,
           step: float) -> list[Route]:
    """The reference antennas' main chains, resampled, cut to the fenestration window."""
    manifest = Path(manifest)
    out = []
    for name, entry in json.loads(manifest.read_text())["references"].items():
        if "duplicate_of" in entry:
            continue
        mol = read_sdf(manifest.parent / entry["ligand_sdf"])[0]
        idx = spec.indices(mol)
        if idx is None:
            raise ValueError(f"{name}: the backbone SMARTS does not match the reference")
        xyz = mol.GetConformer().GetPositions()[idx]
        pts = []
        for a, b in itertools.pairwise(xyz):
            n = max(int(np.linalg.norm(b - a) / step), 1)
            pts += [a + (b - a) * t / n for t in range(n)]
        pts.append(xyz[-1])
        pts = np.array(pts)
        inside = pts[np.linalg.norm(pts - centre, axis=1) <= window]
        if len(inside):
            out.append(Route(name, inside))
    if not out:
        raise ValueError("no reference route passes through the fenestration window")
    return out


def protein_atoms(st: gemmi.Structure, chain: str | None = None
                  ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Heavy amino-acid atoms of the first model, with their van der Waals radii.

    Retinal and every other heteroatom are left out on purpose -- see the module
    docstring. A retinal lysine (``LYR``) is **not** an amino acid to the chemical
    component table but is one here, contributing its lysine atoms only: otherwise a
    structure that carries retinal merged into the lysine would lose that residue
    altogether while one carrying free ``RET`` keeps its ``LYS``, and the two would not
    be measured alike.
    """
    if len(st) == 0:
        raise ValueError("no amino-acid atoms to measure against: the structure is empty")
    xyz, rad, label = [], [], []
    for ch in st[0]:
        if chain is not None and ch.name != chain:
            continue
        for res in ch:
            lyr = res.name in RETINYL_LYSINE_NAMES
            info = gemmi.find_tabulated_residue(res.name)
            if not lyr and (info is None or not info.is_amino_acid()):
                continue
            one = (info.one_letter_code.upper() if info and info.one_letter_code.strip()
                   else res.name)
            for at in res:
                if at.element == gemmi.Element("H"):
                    continue
                if lyr and at.name not in LYS_ATOMS:        # the retinal half of LYR
                    continue
                xyz.append([at.pos.x, at.pos.y, at.pos.z])
                rad.append(at.element.vdw_r)
                label.append(f"{one}{res.seqid.num}.{at.name}")
    if not xyz:
        raise ValueError("no amino-acid atoms to measure against")
    return np.array(xyz), np.array(rad), label


def measure(st: gemmi.Structure, routes: list[Route], chain: str | None = None
            ) -> Fenestration:
    """The query's bottleneck, and the residue that forms it.

    ``st`` must already be in the XR frame. ``blocked_by`` names the atom closest to the
    narrowest point of the best route -- what a carotenoid would have to get past. On an
    open groove it is simply the tightest contact, which is the same thing a bound
    antenna makes; on a closed one it is what shut it, and that is often not the residue
    at XR 156: a query can carry the glycine and still be blocked by a neighbour.
    """
    xyz, rad, label = protein_atoms(st, chain)
    best, per = (-np.inf, None, None, None), {}
    for route in routes:
        d = np.linalg.norm(route.points[:, None, :] - xyz[None, :, :], axis=2) - rad[None, :]
        clear = d.min(axis=1)
        k = int(np.argmin(clear))
        per[route.name] = float(clear[k])
        if clear[k] > best[0]:
            best = (float(clear[k]), route.name, tuple(float(x) for x in route.points[k]),
                    label[int(np.argmin(d[k]))])
    return Fenestration(best[0], best[1], best[2], per, best[3])
