"""The channel through the TM5-TM6 wall, in the query's own frame (opsinfenster/channel.py)."""

import numpy as np
import pandas as pd
import pytest
from conftest import needs_usalign, usalign_exe

from opsinfenster import align, channel, checks, io, resources
from opsinfenster.dock import prep

AF3 = "af3_opsinfenster_refs"


@pytest.fixture(scope="module")
def frame_st(frame):
    return io.read_structure(frame / "XR_3DDL_numbering.pdb")


@pytest.fixture(scope="module")
def kin4b8(frame, frame_st, tmp_path_factory):
    if not usalign_exe():
        pytest.skip("US-align not installed")
    out = tmp_path_factory.mktemp("kin4b8") / "k.pdb"
    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", out, frame_st, usalign_exe(),
                            keep_retinal=True)
    return io.read_structure(rec.path), rec.chain, aln


def test_the_frame_is_orthonormal_and_faces_the_lipid(kin4b8, cfg):
    st, chain, aln = kin4b8
    f = channel.frame_of(st, chain, aln.mapping(), cfg["channel"]["positions"])
    m = np.vstack([f.x, f.y, f.t])
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(m) == pytest.approx(1.0)
    # Kin4B8: XR 156/160/204 are G153, T157 and P201 (PLAN.md section 4)
    assert f.residues[:2] == ("G153", "T157")
    # t points away from the TM core, y along TM5 from 156 to 160
    ca = np.array([r.find_atom("CA", "*").pos.tolist() for r in st[0][chain]
                   if r.find_atom("CA", "*") is not None])
    assert (f.centre - ca.mean(axis=0)) @ f.t > 0
    assert np.allclose(f.to_model(f.to_local(ca[:5])), ca[:5])


def test_an_antenna_binder_has_a_channel(kin4b8, cfg):
    st, chain, aln = kin4b8
    c = channel.measure(st, chain, aln.mapping(), cfg["channel"])
    assert c.is_open(cfg["gate"]["min_channel_radius"])
    assert c.radius == pytest.approx(2.00, abs=0.05)       # calibration table, 8I2Z_A
    assert c.lining is not None and c.at is not None
    assert cfg["channel"]["inner"] <= c.offset <= cfg["channel"]["wall"]


@needs_usalign
def test_bacteriorhodopsin_has_none(frame_st, cfg, tmp_path):
    rec, aln = prep.prepare(resources.af3_models(AF3)["HsBR"], tmp_path / "br.pdb",
                            frame_st, usalign_exe(), keep_retinal=True)
    c = channel.measure(io.read_structure(rec.path), rec.chain, aln.mapping(), cfg["channel"])
    assert c.radius is None
    assert not c.is_open(cfg["gate"]["min_channel_radius"])


def test_the_channel_does_not_depend_on_the_superposition(kin4b8, frame, cfg):
    """The point of the measure: the frame comes from the query's own atoms.

    The same structure moved by an arbitrary rigid motion -- here simply left where it
    was deposited, and also rotated -- reads the same channel once its residues are
    known.
    """
    st, chain, aln = kin4b8
    ref = channel.measure(st, chain, aln.mapping(), cfg["channel"])
    moved = st.clone()
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved[0].transform_pos_and_adp(align.Alignment(
        1, 1, 0, 0, 0, rot, np.array([12.0, -7.0, 30.0]), []).gemmi_transform())
    got = channel.measure(moved, chain, aln.mapping(), cfg["channel"])
    assert got.radius == pytest.approx(ref.radius, abs=0.03)
    assert got.frame.residues == ref.frame.residues


def test_a_missing_plane_residue_is_named(kin4b8, cfg):
    st, chain, aln = kin4b8
    m = {k: v for k, v in aln.mapping().items() if k != 204}
    with pytest.raises(KeyError, match="XR 204"):
        channel.frame_of(st, chain, m, cfg["channel"]["positions"])


def test_the_calibration_set_is_split_by_the_channel(cfg):
    """Every binder has a channel at the gate threshold; no closed structure does."""
    d = pd.read_csv(resources.data_path("fenestration_calibration.tsv"), sep="\t")
    need = cfg["gate"]["min_channel_radius"]
    binders = d[d.label == "binder"]
    assert len(binders) == 21
    assert (binders.channel_radius >= need).all()
    closed = d[d.label == "closed"]
    assert not (closed.channel_radius.fillna(-np.inf) >= need).any()
    # The W/F->G openers are constructs whose true state is unknown, not positives
    # (the positives are the wild-type binders above), so this only records what the
    # measure does with them: 17 of 19 have a channel, and ESR Y147G (1.52 A) sits just
    # under the threshold (2026-11-18).
    openers = d[d.label == "opener"]
    assert openers.channel_radius.notna().sum() == 17
    assert (openers.channel_radius.fillna(-np.inf) >= need).sum() >= 16


def test_the_gate_reads_the_channel_by_default(cfg):
    g = cfg["gate"]
    assert g["fenestration_measure"] == "channel"
    full = {f"TM{i}": 1.0 for i in range(1, 8)}
    fen_open = checks.fenestration.Fenestration(2.0, "r", (0, 0, 0), {"r": 2.0})
    shut = channel.Channel(None, None, None, None, None)
    narrow = channel.Channel(1.2, (0, 0, 0), 0.0, "X1.CA", None)
    wide = channel.Channel(1.9, (0, 0, 0), 0.0, "X1.CA", None)
    assert checks.gate(full, fen_open, g, wide).passed
    assert "no channel" in checks.gate(full, fen_open, g, shut).why()
    assert "channel 1.20 A" in checks.gate(full, fen_open, g, narrow).why()
    assert "not all aligned" in checks.gate(full, fen_open, g, None).why()
    # the route measure is still there to be chosen
    route = {**g, "fenestration_measure": "route"}
    assert checks.gate(full, fen_open, route, shut).passed
