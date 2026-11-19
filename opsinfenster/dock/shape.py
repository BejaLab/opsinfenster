"""Shape of a carotenoid's conjugated chain: how it bows, in and out of its own plane.

**This is our own descriptor, not a literature standard.** Work on retinal and other
polyene chromophores describes chain geometry by *individual torsion angles* -- the
6-s-cis/6-s-trans ring-chain torsion, the cis/trans state and twist of named double
bonds (11-cis, 13-cis, C13=C14, C15=N) -- together with the RMS deviation from a
least-squares plane through the polyene, and, experimentally, the HOOP modes of
resonance Raman. Those remain the quantities to report: the per-torsion profile of
PLAN.md section 6 is in that language, and the ring-joint torsions measured there
(40.7 deg mean, 0.7-82.7 deg) are the 6-s-cis conformation carotenoid rings normally
adopt. What follows is a two-number summary *on top of* that profile, introduced only
because a conformer grid needs few coordinates and sixteen torsions are too many.
Report it as a construct, and report the torsions alongside it.

Docking a carotenoid with its conjugated chain rigid (PLAN.md section 6) means the
chain's curvature comes from the input conformer, so the conformer ensemble has to
span the curvatures real antennas actually adopt. That needs a measure of the
curvature, and the obvious ones are poor:

* the **angle between the chain's end vectors** rests on four atoms and amplifies
  small terminal differences -- it reads 1.2-15.7 deg over a conformer set whose real
  spread is much narrower than that ratio suggests;
* the **maximum distance from the line joining the two chain ends** rests on the two
  end atoms, which the ring joints move, and about 0.6 A of its floor is not curvature
  at all but the zig-zag of the sp2 backbone (measured 2026-11-09: smoothing the
  zig-zag away drops the floor over the eight real antennas from 1.53 A to 0.92 A).

So the chain is first **smoothed** with a three-atom running mean, which removes the
zig-zag while leaving the curvature, and then described in **its own frame** from an
SVD of the smoothed points: the first axis is the long axis, and the extents along the
second and third give the in-plane and out-of-plane bow. Both use every chain atom,
and they separate the two deformation modes instead of collapsing them into one
number -- which matters, because over the eight real antennas they behave differently:

    in-plane      0.64-1.89 A   (ETKDG/MMFF conformers cover this: 0.97-1.64)
    out-of-plane  0.22-0.95 A   (conformers do NOT: 0.09-0.56, far too flat)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from opsinfenster.dock.poses import MAIN_CHAIN as poses_MAIN_CHAIN
from opsinfenster.dock.poses import Backbone, backbone_match

#: main-chain atoms in order, in carotenoid numbering; the methyls (C16-C20 and
#: primed) are left out so that the smoothing follows the chain itself. Defined in
#: ``poses`` so that the torsion check and the bow descriptor cannot drift apart.
MAIN_CHAIN = poses_MAIN_CHAIN


@dataclass(frozen=True)
class Shape:
    in_plane: float        # A, extent across the long axis within the chain's plane
    out_of_plane: float    # A, extent normal to that plane
    length: float          # A, extent along the long axis
    n_atoms: int


def chain_xyz(mol: Chem.Mol, backbone: Backbone, anchor: np.ndarray,
              conf_id: int = -1) -> np.ndarray | None:
    """Main-chain coordinates in order, or None if the backbone does not match."""
    match, _ = backbone_match(mol, backbone.pattern(), anchor, conf_id=conf_id)
    if match is None:
        return None
    idx = dict(zip(backbone.atom_names, match))
    names = [n for n in MAIN_CHAIN if n in idx]
    if len(names) < 5:
        return None
    return mol.GetConformer(conf_id).GetPositions()[[idx[n] for n in names]]


def smooth(xyz: np.ndarray, window: int = 3) -> np.ndarray:
    """Running mean along the chain, to remove the sp2 zig-zag."""
    half = window // 2
    return np.array([xyz[max(0, i - half):i + half + 1].mean(axis=0)
                     for i in range(len(xyz))])


def describe(xyz: np.ndarray) -> Shape:
    """In-plane and out-of-plane bow of a chain, in the chain's own SVD frame."""
    sm = smooth(xyz)
    c = sm - sm.mean(axis=0)
    _, _, vt = np.linalg.svd(c)
    return Shape(in_plane=float(np.abs(c @ vt[1]).max()),
                 out_of_plane=float(np.abs(c @ vt[2]).max()),
                 length=float(np.abs(c @ vt[0]).max()), n_atoms=len(xyz))


def shape(mol: Chem.Mol, backbone: Backbone, anchor: np.ndarray,
          conf_id: int = -1) -> Shape | None:
    """Shape of one conformer's conjugated chain, or None without a backbone match."""
    xyz = chain_xyz(mol, backbone, anchor, conf_id=conf_id)
    return None if xyz is None else describe(xyz)
