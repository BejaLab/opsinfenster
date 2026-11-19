"""Geometry of docked poses against the reference orientations (port of atom_distances.py).

What carried over from the prior work: the carotenoid backbone is found by a
SMARTS match, the end of the molecule nearest a retinal anchor atom is taken as
ring A (which resolves the end-to-end symmetry), and every backbone atom of a
pose is compared with the same-named atom of a reference carotenoid.

What changed:

* **Several references at once.** Each pose is scored against every reference
  ligand of every orientation class (PLAN.md section 6), not against one.
* **No per-reference transform matrices.** The query is superposed into the XR
  frame once (``opsinfenster.align``) and the reference ligands already live in
  that frame (``opsinfenster/data/reference_frame``), so poses and references are compared
  directly. The prior pipeline re-aligned the query onto every reference with
  PyMOL and carried a 4x4 matrix file per pair.
* **One anchor, in the frame**, read from the reference (``anchor.xyz`` in the
  config), never from the query -- a query without retinal scores the same way.
* **Names that say what they are.** The prior column ``Avg_Backbone_RMSD_to_Ref``
  was a *mean distance*, not an RMSD; it is ``mean_dist`` here, and the RMSD over
  the core atoms is computed here rather than downstream.
* **A whole-backbone RMSD** (``backbone_rmsd``) next to the core one. The core
  atoms (C7-C15) barely tell the orientation classes apart -- 2.9-3.3 A between
  8I2Z and 9JOW against 0.6-1.0 A within PR/XR -- because the classes diverge at
  the far end of the molecule; over all 32 backbone atoms the gap is 7.9-9.9 A
  between classes against 1.4-3.5 A within.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

# Properties smina writes into each pose; gnina's CNN columns are gone (section 6).
POSE_PROPS = ("minimizedAffinity",)

#: Main-chain atoms in order, carotenoid numbering, methyls left out. The bonds along
#: it alternate strictly -- C5=C6 double, C6-C7 single, and so on to C7'-C6' single --
#: so bond ``j`` (between ``MAIN_CHAIN[j]`` and ``MAIN_CHAIN[j+1]``) is double when ``j``
#: is even, and the torsion starting at index ``i`` turns about bond ``i+1``.
MAIN_CHAIN: tuple[str, ...] = (
    "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14", "C15",
    "C15'", "C14'", "C13'", "C12'", "C11'", "C10'", "C9'", "C8'", "C7'", "C6'",
)

#: The two extreme chain methyls are C19 (on C9) and C19' (on C9'), so the chain
#: *between* them is C9 to C9' (user, 2026-11-16). Inside that stretch the conjugated
#: system is uninterrupted and no cis configuration is expected: a carotenoid that is
#: 9-cis or 13-cis is a different compound, and an s-cis interior single bond is a kink
#: that breaks the conjugation a light-harvesting chromophore exists for. Outside it the
#: ring-chain joints legitimately vary -- 6-s-cis is the normal ring conformation, and
#: the references sit anywhere from 37 to 83 deg there.
SPAN = ("C9", "C9'")


def span_torsions(xyz: np.ndarray, backbone: Backbone) -> np.ndarray:
    """Main-chain torsions between the two extreme chain methyls, in degrees.

    ``xyz`` is the backbone in ``backbone.atom_names`` order, as ``backbone_match``
    gives it. A torsion is included when all four of its atoms lie between the ends of
    ``SPAN`` inclusive, so the stretch covered is exactly the uninterrupted polyene.
    Returns an empty array if the chain atoms are not all named in the backbone.
    """
    names = [n for n in MAIN_CHAIN if n in backbone.atom_names]
    if len(names) < 4:
        return np.empty(0)
    pos = {n: xyz[backbone.atom_names.index(n)] for n in names}
    try:
        lo, hi = names.index(SPAN[0]), names.index(SPAN[1])
    except ValueError:
        return np.empty(0)
    out = []
    for i in range(len(names) - 3):
        if i < lo or i + 3 > hi:
            continue
        out.append(_dihedral(*(pos[n] for n in names[i:i + 4])))
    return np.array(out)


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed dihedral in degrees; 180 is trans, 0 is cis."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n = np.linalg.norm(b1)
    if n == 0:
        return float("nan")
    b1 = b1 / n
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


@dataclass(frozen=True)
class Backbone:
    smarts: str
    atom_names: tuple[str, ...]
    core_atoms: tuple[str, ...]

    @classmethod
    def from_config(cls, bb: dict) -> Backbone:
        return cls(bb["smarts"], tuple(bb["atom_names"]), tuple(bb["core_atoms"]))

    def pattern(self) -> Chem.Mol:
        patt = Chem.MolFromSmarts(self.smarts)
        if patt is None:
            raise ValueError("backbone SMARTS does not parse")
        if patt.GetNumAtoms() != len(self.atom_names):
            raise ValueError("backbone SMARTS and atom names differ in length")
        return patt


@dataclass(frozen=True)
class Reference:
    name: str                 # e.g. "8I2Z.A"
    orientation_class: str    # "PR/XR" or "NQ"
    carotenoid: str
    xyz: np.ndarray           # backbone atoms in Backbone.atom_names order, XR frame


def _prepare(mol: Chem.Mol) -> Chem.Mol:
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    return mol


def read_sdf(path: Path) -> list[Chem.Mol]:
    """All molecules of an SDF, unsanitised (PyMOL- and smina-written files both parse)."""
    RDLogger.DisableLog("rdApp.warning")
    try:
        mols = [m for m in Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
                if m is not None]
    finally:
        RDLogger.EnableLog("rdApp.warning")
    return [_prepare(m) for m in mols]


def backbone_match(mol: Chem.Mol, pattern: Chem.Mol, anchor: np.ndarray,
                   conf_id: int = -1) -> tuple[tuple[int, ...], float] | tuple[None, None]:
    """The match whose first atom (ring-A C1) is nearest ``anchor``, and that distance."""
    matches = mol.GetSubstructMatches(pattern, uniquify=False, useChirality=False,
                                      maxMatches=100000)
    if not matches:
        return None, None
    pos = mol.GetConformer(conf_id).GetPositions()
    d = [float(np.linalg.norm(pos[m[0]] - anchor)) for m in matches]
    k = int(np.argmin(d))
    return matches[k], d[k]


def load_references(manifest: Path, backbone: Backbone, anchor: np.ndarray) -> list[Reference]:
    """Reference carotenoids from the frame manifest, backbone atoms in canonical order."""
    manifest = Path(manifest)
    m = json.loads(manifest.read_text())
    patt = backbone.pattern()
    refs = []
    for name, entry in m["references"].items():
        if "duplicate_of" in entry:  # same coordinates as another entry: score once
            continue
        mols = read_sdf(manifest.parent / entry["ligand_sdf"])
        if len(mols) != 1:
            raise ValueError(f"{name}: expected one ligand in {entry['ligand_sdf']}, "
                             f"got {len(mols)}")
        match, _ = backbone_match(mols[0], patt, anchor)
        if match is None:
            raise ValueError(f"{name}: backbone SMARTS does not match {entry['carotenoid']}")
        xyz = mols[0].GetConformer().GetPositions()[list(match)]
        refs.append(Reference(name, entry["orientation_class"], entry["carotenoid"], xyz))
    return refs


def score_pose(xyz: np.ndarray, ref: Reference, backbone: Backbone) -> dict:
    d = np.linalg.norm(xyz - ref.xyz, axis=1)
    core = [backbone.atom_names.index(a) for a in backbone.core_atoms]
    return {"backbone_rmsd": float(np.sqrt(np.mean(d ** 2))),
            "core_rmsd": float(np.sqrt(np.mean(d[core] ** 2))),
            "mean_dist": float(d.mean()), "max_dist": float(d.max()),
            **{f"dist_{a}": float(v) for a, v in zip(backbone.atom_names, d)}}


def score_poses(poses: list[Chem.Mol], refs: list[Reference], backbone: Backbone,
                anchor: np.ndarray, ligand: str | None = None) -> pd.DataFrame:
    """One row per (pose, reference). Poses must already be in the XR frame."""
    patt = backbone.pattern()
    rows = []
    for i, mol in enumerate(poses, 1):
        match, anchor_dist = backbone_match(mol, patt, anchor)
        name = ligand or (mol.GetProp("_Name") if mol.HasProp("_Name") else "?")
        if match is None:
            raise ValueError(f"{name} pose {i}: backbone SMARTS does not match")
        xyz = mol.GetConformer().GetPositions()[list(match)]
        props = {p: float(mol.GetProp(p)) if mol.HasProp(p) else np.nan for p in POSE_PROPS}
        # chain geometry: how far the worst interior torsion is from cis. The chain is
        # rigid during docking, so this is a property of the input conformer that every
        # pose from it inherits unchanged -- it is recorded per pose so that a run can be
        # re-filtered from `poses.tsv.gz` alone, without docking anything again.
        sp = span_torsions(xyz, backbone)
        geom = {"span_min_trans": float(np.abs(sp).min()) if sp.size else np.nan,
                "span_n_cis": int((np.abs(sp) < 90).sum()) if sp.size else 0}
        for ref in refs:
            rows.append({"ligand": name, "pose": i, "reference": ref.name,
                         "orientation_class": ref.orientation_class,
                         "anchor_dist": anchor_dist, **props, **geom,
                         **score_pose(xyz, ref, backbone)})
    return pd.DataFrame(rows)
