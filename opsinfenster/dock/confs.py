"""Conformer ensembles inside the observed envelope, and the PDBQT that freezes the chain.

smina samples every polyene single bond as a free torsion and has no torsional
potential -- ``smina --print_terms`` shows every torsion term to be a *count*
(``num_tors_add/sqr/sqrt/div``), never a geometry -- so a bond is either frozen or
completely free and a twisted polyene costs nothing. With all torsions free the
main-chain torsions come out at p90 78.1 deg with 37 % beyond 30 deg, against p90
16.1 and 6 % in the eight real antenna complexes, and conjugation is the entire
function of a light-harvesting chromophore (PLAN.md section 6).

So the torsions move out of the search and into the input: the conjugated chain goes
into a rigid PDBQT ``ROOT`` and the conformational freedom it loses is given back by
docking an **ensemble**. The partition is measured, not chosen: along the chain the
two ring-chain joints sit 40.7 deg from planar on average (0.7-82.7), while all 16
interior torsions sit at 4.4 deg (max 23.0). Interior single bonds are therefore
frozen and every other acyclic single bond between two non-terminal atoms stays
rotatable -- the ring joints, fucoxanthin's acetate, myxol's substituted psi-end.

**The envelope.** An ensemble is only as good as the shapes it covers: a straight
planar rod would be as wrong as a twisted one. The filter here is the range measured
on the eight real complexes with this very estimator (end-to-end bend 2.3-34.7 deg,
torsion p90 1.9-26.8, 1-2 torsions beyond 30 deg, in-plane spread 0.50-0.94 A,
out-of-plane 0.22-0.60), widened by a small margin; it rejects none of the nine
native geometries.

**Two relaxations, pooled.** Free MMFF94s alone stops at 0.43 A out of plane against
the 0.60 A observed, because minimising a conjugated chain flattens it towards the
gas-phase shape. A second copy of the same embedding, minimised with every main-chain
torsion held within ``torsion_window`` of its embedded value, keeps the bow but can
never planarise (its torsion p90 does not fall below ~4 deg, while 3DDL reaches 1.9).
Neither protocol covers the envelope on its own; the pool plus the filter does.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms as T

from opsinfenster.dock.poses import MAIN_CHAIN, SPAN, Backbone, backbone_match

SPAN_LO, SPAN_HI = SPAN

FREE, RESTRAINED = "mmff", "restrained"
BROKEN = 30.0            # deg from planar; a torsion past this is "broken"


@dataclass(frozen=True)
class Shape:
    """What the envelope is defined on, for one conformer or one real complex."""

    bend: float          # deg, end to end
    p90: float           # deg, 90th percentile of the main-chain torsions from planar
    in_plane: float      # A, spread along the second principal axis of the chain
    out_plane: float     # A, spread along the third
    n_broken: int        # main-chain torsions beyond BROKEN
    # Smallest |torsion| between the two extreme chain methyls: 180 is trans, 0 is cis.
    # The four axes above fold a torsion onto its distance from *planarity*, which makes
    # 0 and 180 the same number, so a cis bond is perfectly planar to every one of them.
    # NaN (the default, for a Shape deserialised from a run predating this) never fails.
    span_min_trans: float = float("nan")

    def axes(self) -> np.ndarray:
        return np.array([self.bend, self.p90, self.in_plane, self.out_plane])


@dataclass(frozen=True)
class Envelope:
    """The shapes a conformer is allowed to have, from ``ensemble.envelope`` in the config."""

    max_broken: int
    max_p90: float
    bend: tuple[float, float]
    in_plane: tuple[float, float]
    out_plane: tuple[float, float]
    torsion_window: float
    min_span_trans: float = 0.0

    @classmethod
    def from_config(cls, env: dict) -> Envelope:
        return cls(int(env["max_broken"]), float(env["max_p90"]),
                   tuple(env["bend"]), tuple(env["in_plane"]), tuple(env["out_plane"]),
                   float(env["torsion_window"]),
                   float(env.get("min_span_trans", 0.0)))

    def admits(self, s: Shape) -> bool:
        """Does this shape belong in the ensemble?

        ``max_broken`` counts interior torsions beyond ``BROKEN`` *from planar* and says
        nothing about where they are or which side of planar they fall, so it allows a
        conformer to spend its whole allowance on a cis bond in the middle of the chain
        while the real antennas spend theirs at the ring joints. ``min_span_trans`` is
        the condition that distinguishes them.
        """
        return (s.n_broken <= self.max_broken and s.p90 <= self.max_p90
                and self.bend[0] <= s.bend <= self.bend[1]
                and self.in_plane[0] <= s.in_plane <= self.in_plane[1]
                and self.out_plane[0] <= s.out_plane <= self.out_plane[1]
                and not s.span_min_trans < self.min_span_trans)

    def widths(self) -> np.ndarray:
        """Window width per axis, so the four count equally in the selection metric."""
        return np.array([self.bend[1] - self.bend[0], self.max_p90,
                         self.in_plane[1] - self.in_plane[0],
                         self.out_plane[1] - self.out_plane[0]])


@dataclass(frozen=True)
class Conformer:
    cid: int
    protocol: str        # FREE or RESTRAINED -- which relaxation produced it
    shape: Shape


@dataclass
class ChainSpec:
    """The conjugated main chain: which backbone atoms it is, and how to find them.

    The backbone match is the one of ``poses.backbone_match`` -- the ring-A end nearest
    the anchor -- so conformers, poses and references are all indexed the same way.
    """

    backbone: Backbone
    chain_atoms: tuple[str, ...]
    anchor: np.ndarray
    pattern: Chem.Mol = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.pattern = self.backbone.pattern()

    @classmethod
    def from_config(cls, cfg: dict) -> ChainSpec:
        return cls(Backbone.from_config(cfg["backbone"]),
                   tuple(cfg["ensemble"]["chain_atoms"]),
                   np.asarray(cfg["anchor"]["xyz"], dtype=float))

    def match(self, mol: Chem.Mol, conf_id: int = -1) -> tuple[int, ...] | None:
        m, _ = backbone_match(mol, self.pattern, self.anchor, conf_id=conf_id)
        return m

    def indices(self, mol: Chem.Mol, conf_id: int = -1) -> list[int] | None:
        """Atom indices of the main chain in ``chain_atoms`` order, or None if no match."""
        m = self.match(mol, conf_id)
        if m is None:
            return None
        idx = dict(zip(self.backbone.atom_names, m))
        out = [idx[n] for n in self.chain_atoms if n in idx]
        return out if len(out) == len(self.chain_atoms) else None


def chain_shape(mol: Chem.Mol, idx: list[int], conf_id: int = -1,
                names: tuple[str, ...] = MAIN_CHAIN) -> Shape:
    """The shape of one conformer's main chain.

    The two spreads are the standard deviations along the second and third principal
    axes of the chain atoms, unsmoothed. One estimator measures conformers and real
    complexes alike, which is the only way the envelope means anything: mixing two
    estimators overstated the in-plane spread about 2.5-fold (2026-11-09).
    """
    c = mol.GetConformer(conf_id)
    t = np.array([T.GetDihedralDeg(c, *idx[i:i + 4]) for i in range(len(idx) - 3)])
    tw = np.minimum(np.abs(np.abs(t) - 180), np.abs(t))
    xyz = c.GetPositions()[idx]
    k = len(xyz) // 3
    v1, v2 = xyz[k] - xyz[0], xyz[-1] - xyz[-1 - k]
    bend = np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
    cc = xyz - xyz.mean(0)
    proj = cc @ np.linalg.svd(cc, full_matrices=False)[2].T
    span = [abs(t[i]) for i in range(len(t))
            if names[i:i + 4] and SPAN_LO in names and SPAN_HI in names
            and names.index(SPAN_LO) <= i and i + 3 <= names.index(SPAN_HI)]
    return Shape(float(bend), float(np.percentile(tw, 90)),
                 float(proj[:, 1].std()), float(proj[:, 2].std()), int((tw > BROKEN).sum()),
                 float(min(span)) if span else float("nan"))


def relax(mol: Chem.Mol, cids: list[int], spec: ChainSpec, window: float,
          restrain: bool) -> Chem.Mol:
    """A copy of the embedding relaxed with MMFF94s, free or torsion-restrained.

    With ``restrain``, every main-chain torsion is held within ``window`` degrees of its
    embedded value, so the minimisation fixes bond lengths, angles and contacts without
    flattening the chain. Returns a new molecule; the input is untouched.
    """
    m = Chem.Mol(mol)
    if not restrain:
        AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=500, mmffVariant="MMFF94s")
        return m
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    for cid in cids:
        idx = spec.indices(m, conf_id=cid)
        if idx is None:
            continue
        ff = AllChem.MMFFGetMoleculeForceField(m, props, confId=cid)
        for i in range(len(idx) - 3):
            ff.MMFFAddTorsionConstraint(*idx[i:i + 4], True, -window, window, 100.0)
        ff.Minimize(maxIts=500)
    return m


def spread_pick(cands: list[Conformer], keep: int, envelope: Envelope) -> list[Conformer]:
    """``keep`` conformers spread over the envelope, not just over one axis.

    Greedy farthest-point sampling in (bend, torsion p90, in-plane, out-of-plane), each
    axis scaled by the width of its filter window so the four count equally, seeded with
    both ends of every axis.

    All four axes must be in the metric, not just the three spatial ones: the two
    protocols own opposite corners -- only the restrained copy reaches the far
    out-of-plane edge, only the free one reaches the planar edge (p90 below ~4 deg).
    Sampling on the spatial axes alone handed 14-16 of 20 slots to restrained conformers
    and lost the planar end entirely, putting 3DDL (p90 1.9) outside the ensemble.

    The extreme seeding is not decoration either: farthest-point sampling spreads points
    but does not guarantee extremes, and a near-planar conformer that is ordinary on the
    other three axes is never the farthest candidate, so ZEA, MYXOL and FUCO kept nothing
    below p90 4 deg while free MMFF had offered 0.4-0.8.
    """
    x = np.array([c.shape.axes() for c in cands]) / envelope.widths()
    sel = list(dict.fromkeys([int(f(x[:, j])) for j in range(x.shape[1])
                              for f in (np.argmin, np.argmax)]))[:keep]
    d = np.min([np.linalg.norm(x - x[k], axis=1) for k in sel], axis=0)
    while len(sel) < min(keep, len(cands)):
        k = int(np.argmax(d))
        sel.append(k)
        d = np.minimum(d, np.linalg.norm(x - x[k], axis=1))
    return sorted((cands[k] for k in sel), key=lambda c: c.shape.bend)


def generate(sdf: Path, spec: ChainSpec, envelope: Envelope, n_confs: int, keep: int,
             seed: int) -> tuple[Chem.Mol | None, list[Conformer]]:
    """Conformers of one carotenoid inside the envelope, pooled over both relaxations.

    Returns the molecule holding every pooled conformer and the ``keep`` picked ones;
    the picked ``cid`` values index into that molecule's conformers.
    """
    mol = Chem.MolFromMolFile(str(sdf), removeHs=True)
    if mol is None:
        return None, []
    Chem.AssignStereochemistryFrom3D(mol)          # keep the all-trans polyene
    mol = Chem.AddHs(mol, addCoords=True)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=ps))

    pool = Chem.RemoveHs(relax(mol, cids, spec, envelope.torsion_window, restrain=False))
    rest = Chem.RemoveHs(relax(mol, cids, spec, envelope.torsion_window, restrain=True))
    src = {cid: FREE for cid in cids}
    for cid in cids:                        # same atom order, so the conformers pool directly
        new = pool.AddConformer(rest.GetConformer(cid), assignId=True)
        src[new] = RESTRAINED

    ok = []
    for cid, protocol in src.items():
        idx = spec.indices(pool, conf_id=cid)
        if idx is None:
            continue
        s = chain_shape(pool, idx, conf_id=cid, names=tuple(spec.chain_atoms))
        if envelope.admits(s):
            ok.append(Conformer(cid, protocol, s))
    if not ok:
        return pool, []
    return pool, spread_pick(ok, keep, envelope)


def torsion_tree(mol: Chem.Mol, chain: set[int]) -> tuple[int, tuple[dict, dict]]:
    """Rigid fragments and the rotatable bonds between them.

    A single bond **inside the conjugated chain is frozen**; every other acyclic single
    bond between two non-terminal atoms stays rotatable. Returns the root fragment (the
    one holding the chain) and ``(fragments, tree)``, the tree being
    ``{frag_id: [(parent_atom, child_atom, child_frag_id), ...]}``.
    """
    n = mol.GetNumAtoms()
    rot = set()
    for bd in mol.GetBonds():
        if bd.IsInRing() or bd.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if mol.GetAtomWithIdx(i).GetDegree() < 2 or mol.GetAtomWithIdx(j).GetDegree() < 2:
            continue                                   # terminal: nothing to rotate
        if i in chain and j in chain:
            continue                                   # conjugated backbone: frozen
        rot.add(frozenset((i, j)))

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for bd in mol.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if frozenset((i, j)) in rot:
            continue
        parent[find(i)] = find(j)
    frags = {}
    for k in range(n):
        frags.setdefault(find(k), set()).add(k)
    root = max(frags, key=lambda f: len(frags[f] & chain))

    tree, seen = {}, {root}
    queue = [root]
    while queue:
        f = queue.pop(0)
        for bond in rot:
            i, j = tuple(bond)
            for pa, ca in ((i, j), (j, i)):
                if find(pa) == f and find(ca) not in seen:
                    tree.setdefault(f, []).append((pa, ca, find(ca)))
                    seen.add(find(ca))
                    queue.append(find(ca))
    return root, (frags, tree)


def _map_records(atoms: list[str], pos: np.ndarray) -> tuple[dict, dict]:
    """obabel's PDBQT records back onto RDKit atom indices, by nearest coordinate.

    obabel reorders the atoms and adds polar hydrogens, so the match is geometric: each
    record goes to the nearest heavy atom, and a hydrogen is attached to the heavy atom
    it is bonded to (within 1.3 A) so that it travels with its branch.
    """
    heavy, hyd = {}, {}
    for a in atoms:
        xyz = np.array([float(a[30:38]), float(a[38:46]), float(a[46:54])])
        d = np.linalg.norm(pos - xyz, axis=1)
        k = int(np.argmin(d))
        if a[77:79].strip() in ("HD", "H"):
            if d[k] <= 1.3:
                hyd.setdefault(k, []).append(a)
        elif d[k] <= 0.05:
            heavy[k] = a
    return heavy, hyd


def write_rigid_pdbqt(mol: Chem.Mol, cid: int, out: Path, obabel: Path | str,
                      spec: ChainSpec) -> Path:
    """PDBQT with the conjugated chain rigid and every other torsion free.

    ``obabel -xr`` writes a rigid molecule but omits the ``ROOT`` block smina needs, so
    the torsion tree is written here: obabel supplies the atom records (types and partial
    charges), this function supplies the order and the branches.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    sdf = out.with_suffix(".sdf")
    Chem.MolToMolFile(mol, str(sdf), confId=cid)
    subprocess.run([str(obabel), str(sdf), "-O", str(out), "-xr"],
                   check=True, capture_output=True)
    lines = [x for x in out.read_text().split("\n") if x.strip()]
    atoms = [x for x in lines if x.startswith(("ATOM", "HETATM"))]
    head = [x for x in lines if x.startswith("REMARK")]

    pos = mol.GetConformer(cid).GetPositions()
    heavy, hyd = _map_records(atoms, pos)
    if len(heavy) != mol.GetNumAtoms():
        raise RuntimeError(f"{out.name}: matched {len(heavy)} of {mol.GetNumAtoms()} heavy atoms")

    idx = spec.indices(mol, conf_id=cid)
    if idx is None:
        raise RuntimeError(f"{out.name}: the backbone SMARTS does not match this conformer")
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    chain = set(idx) - ring                                 # the conjugated backbone

    root, (frags, tree) = torsion_tree(mol, chain)
    serial, body, count = {}, [], [0]

    def emit(k: int) -> None:
        for n, a in enumerate([heavy[k], *hyd.get(k, [])]):
            count[0] += 1
            body.append(f"{a[:6]}{count[0]:5d}{a[11:]}")
            if n == 0:
                serial[k] = count[0]

    def walk(frag: int, first: int | None) -> None:
        order = sorted(frags[frag])
        if first is not None:                               # the attachment atom leads
            order = [first] + [x for x in order if x != first]
        for k in order:
            emit(k)
        for parent_at, child_at, child_frag in tree.get(frag, []):
            head_serial = count[0] + 1
            body.append(f"BRANCH {serial[parent_at]:3d} {head_serial:3d}")
            walk(child_frag, child_at)
            body.append(f"ENDBRANCH {serial[parent_at]:3d} {head_serial:3d}")

    body.append("ROOT")
    walk(root, None)
    # the root block ends after its own atoms, before any branch
    k = next((i for i, x in enumerate(body) if x.startswith("BRANCH")), len(body))
    body.insert(k, "ENDROOT")
    body.append(f"TORSDOF {sum(len(v) for v in tree.values())}")
    out.write_text("\n".join(head + body) + "\n")
    return out
