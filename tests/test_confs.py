"""The conformer ensemble: the envelope, the selection and the rigid PDBQT."""

import json

import numpy as np
import pytest
from conftest import obabel_exe
from rdkit import Chem

from opsinfenster import resources
from opsinfenster.dock import confs, poses


@pytest.fixture(scope="session")
def spec(cfg):
    return confs.ChainSpec.from_config(cfg)


@pytest.fixture(scope="session")
def envelope(cfg):
    return confs.Envelope.from_config(cfg["ensemble"]["envelope"])


def _native_shapes(frame, spec):
    m = json.loads((frame / "manifest.json").read_text())["references"]
    out = {}
    for name, entry in m.items():
        mol = poses.read_sdf(frame / entry["ligand_sdf"])[0]
        idx = spec.indices(mol)
        assert idx is not None, f"{name}: the backbone SMARTS does not match"
        out[name] = confs.chain_shape(mol, idx, names=tuple(spec.chain_atoms))
    return out


#: The one reference the interior-cis rule excludes. 9JOU's deposited zeaxanthin is
#: modelled with two cis double bonds in the primed half of the chain -- the torsion
#: C13'-C12'-C11'-C10' is 0.34 deg where the other eight references sit at 157.0-178.3
#: -- while its bond lengths (1.34-1.48 A) and angles (114-131 deg) are unremarkable,
#: so the configuration is deliberate in that model rather than a broken file. Natural
#: zeaxanthin is all-trans, and 9JOU.A is only rarely the nearest reference to a pose
#: (0.2-0.7 % of assignments in the double-opener run), so excluding its shape from the
#: conformer envelope costs nothing. It stays a scoring reference; this is a statement
#: about what a *conformer* may look like, not about which references exist.
CIS_REFERENCE = "9JOU.A"


def test_the_envelope_rejects_no_native_geometry(frame, spec, envelope):
    """The filter is calibrated on the real complexes, so it must admit all of them.

    All but one: see ``CIS_REFERENCE``. The exception is named rather than tolerated,
    so that a second one cannot appear unnoticed.
    """
    shapes = _native_shapes(frame, spec)
    assert len(shapes) == 9
    rejected = {n: s for n, s in shapes.items() if not envelope.admits(s)}
    assert set(rejected) == {CIS_REFERENCE}, \
        f"the envelope excludes native geometries: {rejected}"


def test_the_interior_of_a_native_chain_is_trans(frame, spec):
    """No cis configuration between the two extreme chain methyls -- the one condition
    the four envelope axes cannot see, because they fold a torsion onto its distance
    from planarity and a cis bond is perfectly planar by that measure."""
    shapes = _native_shapes(frame, spec)
    trans = {n: s.span_min_trans for n, s in shapes.items() if n != CIS_REFERENCE}
    assert min(trans.values()) > 150.0, f"a reference chain kinks in its interior: {trans}"
    assert shapes[CIS_REFERENCE].span_min_trans < 1.0


def test_native_geometries_span_the_measured_range(frame, spec):
    """The numbers the envelope was set from (PLAN.md section 6), as a guard on the estimator."""
    s = list(_native_shapes(frame, spec).values())
    assert min(x.bend for x in s) == pytest.approx(2.3, abs=0.1)
    assert max(x.bend for x in s) == pytest.approx(34.7, abs=0.1)
    assert min(x.p90 for x in s) == pytest.approx(1.9, abs=0.1)
    assert max(x.p90 for x in s) == pytest.approx(26.8, abs=0.1)
    assert max(x.out_plane for x in s) == pytest.approx(0.60, abs=0.01)


def test_every_panel_ligand_has_the_whole_chain(cfg, spec):
    """Ring A plus the chain to C6': the descriptor the orientation call is defined on."""
    for name in cfg["ligands"]:
        mol = poses.read_sdf(resources.data_path("ligands", f"{name}.sdf"))[0]
        idx = spec.indices(mol)
        assert idx is not None and len(idx) == len(spec.chain_atoms), name


def _fake(bend, p90, ip, op, protocol=confs.FREE, cid=0):
    return confs.Conformer(cid, protocol, confs.Shape(bend, p90, ip, op, 0))


def test_spread_pick_keeps_both_ends_of_every_axis(envelope):
    """The planar end comes from free MMFF only, so sampling must not drop it."""
    middle = [_fake(18, 14, 0.7, 0.4, cid=i) for i in range(20)]
    extremes = [_fake(1, 14, 0.7, 0.4, cid=100), _fake(35, 14, 0.7, 0.4, cid=101),
                _fake(18, 0.5, 0.7, 0.4, cid=102), _fake(18, 27, 0.7, 0.4, cid=103),
                _fake(18, 14, 0.46, 0.4, cid=104), _fake(18, 14, 0.99, 0.4, cid=105),
                _fake(18, 14, 0.7, 0.19, cid=106), _fake(18, 14, 0.7, 0.64, cid=107)]
    picked = confs.spread_pick(middle + extremes, 8, envelope)
    assert {c.cid for c in picked} == {c.cid for c in extremes}
    assert [c.shape.bend for c in picked] == sorted(c.shape.bend for c in picked)


def test_spread_pick_cannot_ask_for_more_than_it_has(envelope):
    assert len(confs.spread_pick([_fake(10, 5, 0.6, 0.3, cid=i) for i in range(3)],
                                 20, envelope)) == 3


def test_torsion_tree_freezes_the_chain_and_frees_the_ring_joints(frame, spec):
    """A beta,beta-carotenoid has exactly two rotatable bonds: its two ring joints."""
    mol = poses.read_sdf(frame / "8I2Z_A_K3I.sdf")[0]          # zeaxanthin
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    chain = set(spec.indices(mol)) - ring
    root, (frags, tree) = confs.torsion_tree(mol, chain)
    assert sum(len(v) for v in tree.values()) == 2
    assert chain <= frags[root]                                 # the chain is the rigid root
    assert len(frags) == 3                                      # root plus the two rings


@pytest.mark.slow
def test_generated_conformers_are_inside_the_envelope(spec, envelope, cfg):
    mol, picked = confs.generate(resources.data_path("ligands", "BCR.sdf"), spec, envelope,
                                 n_confs=12, keep=4, seed=int(cfg["ensemble"]["seed"]))
    assert picked, "no conformer of beta-carotene fell inside the envelope"
    for c in picked:
        assert envelope.admits(c.shape)
        assert envelope.admits(confs.chain_shape(mol, spec.indices(mol, c.cid), c.cid))
    assert len({c.cid for c in picked}) == len(picked)


@pytest.mark.slow
@pytest.mark.skipif(obabel_exe() is None, reason="obabel not found")
def test_rigid_pdbqt_has_one_root_and_two_torsions(frame, spec, tmp_path):
    """What smina reads: every chain atom in the ROOT block, TORSDOF 2."""
    mol = Chem.AddHs(poses.read_sdf(frame / "8I2Z_A_K3I.sdf")[0], addCoords=True)
    mol = Chem.RemoveHs(mol)
    out = confs.write_rigid_pdbqt(mol, -1, tmp_path / "zea.pdbqt", obabel_exe(), spec)
    text = out.read_text().splitlines()
    assert text.count("ROOT") == 1 and text.count("ENDROOT") == 1
    assert text[-1] == "TORSDOF 2"
    assert sum(1 for ln in text if ln.startswith(("ATOM", "HETATM"))) >= mol.GetNumAtoms()
    root = text[text.index("ROOT") + 1:text.index("ENDROOT")]
    xyz = mol.GetConformer().GetPositions()
    in_root = np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                        for ln in root if ln.startswith(("ATOM", "HETATM"))])
    ring = {a for r in mol.GetRingInfo().AtomRings() for a in r}
    for k in set(spec.indices(mol)) - ring:          # every chain atom is in the rigid part
        assert np.min(np.linalg.norm(in_root - xyz[k], axis=1)) < 0.05
    assert len(in_root) < mol.GetNumAtoms()          # the two rings branch off it
