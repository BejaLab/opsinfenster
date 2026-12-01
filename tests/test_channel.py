"""The channel through the TM5-TM6 wall, in the query's own frame (opsinfenster/channel.py)."""

from pathlib import Path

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
    # Kin4B8: XR 156/160/204 are G153, T157 and P201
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
    assert closed.channel_radius.max() <= 1.30
    assert binders.channel_radius.min() >= 1.80
    # The W/F->G openers are constructs whose true state is unknown, not positives
    # (the positives are the wild-type binders above), so this only records what the
    # measure does with them: 17 of 19 have a channel, and PsPR F140G (1.52 A) sits just
    # under the threshold (2026-12-01).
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


DATA = Path(__file__).parent / "data"


def test_the_scan_finds_a_channel_between_coarse_steps(monkeypatch):
    """Whether a channel exists is not monotonic in the probe: a channel that exists only
    at 2.02 A (neither 2.00 nor 2.05) must still be found (Logan SRR5720290, 2026-12-01)."""
    g = channel._Grid.__new__(channel._Grid)
    g.w = 2
    g.C = np.full((3, 3, 2), 3.0)
    g.axial = np.ones((3, 3, 2), dtype=bool)
    monkeypatch.setattr(channel._Grid, "passage",
                        lambda self, r: np.ones((1,)) if abs(r - 2.02) < 1e-9 else None)
    assert g.widest(-1.0) == pytest.approx(2.02)
    assert g.widest(2.03) is None


@pytest.fixture(scope="module")
def prepared(frame, frame_st, tmp_path_factory):
    if not usalign_exe():
        pytest.skip("US-align not installed")
    out = tmp_path_factory.mktemp("prepared")

    def run(path, name):
        rec, aln = prep.prepare(path, out / f"{name}.pdb", frame_st, usalign_exe(),
                                keep_retinal=True)
        return io.read_structure(rec.path), rec.chain, aln
    return run


def test_a_wide_opening_that_meets_the_lipid_is_a_channel(prepared, cfg):
    """The bug of 2026-12-01: with G at XR 156, 160 and 164 the opening meets the lipid
    groove in the outer part of the wall. Enclosed through the whole wall it read as no
    channel at all; its F164 homolog, narrower, had 1.91 A."""
    st, chain, aln = prepared(DATA / "SRR16531664_model.cif", "srr16531664")
    c = channel.measure(st, chain, aln.mapping(), cfg["channel"])
    assert c.is_open(cfg["gate"]["min_channel_radius"])
    assert c.radius == pytest.approx(1.96, abs=0.05)
    assert c.enclosed is False
    # and with enclosure required through the whole wall it is gone, as it was
    whole = {**cfg["channel"], "enclosed_to": cfg["channel"]["wall"] + 0.25}
    assert channel.measure(st, chain, aln.mapping(), whole).radius is None


def test_what_shuts_the_channel_is_named(prepared, cfg):
    need = cfg["gate"]["min_channel_radius"]
    st, chain, aln = prepared(resources.af3_models(AF3)["HsBR"], "hsbr")
    # W at XR 156, not a small residue: truncated to G alone, it opens
    assert channel.blockers(st, chain, aln.mapping(), cfg["channel"], need) == ("W151 (XR 156)",)
    # the GPR F152G opener stays shut in its model, held by F at XR 208
    st, chain, aln = prepared(resources.af3_models("af3_opsinfenster")["GPR_F152G"], "gpr")
    got = channel.blockers(st, chain, aln.mapping(), cfg["channel"], need)
    assert got[0].endswith("(XR 208)") and got[0].startswith("F"), got
    # truncation deletes side-chain atoms only, and a proline's only at XR 156
    assert not any(b.startswith("P") for b in got), got


def test_the_frame_spacing_is_measured(kin4b8, cfg):
    st, chain, aln = kin4b8
    f = channel.frame_of(st, chain, aln.mapping(), cfg["channel"]["positions"])
    lo, hi = cfg["channel"]["frame_spacing"]
    assert len(f.spacing) == 2 and all(lo <= d <= hi for d in f.spacing)
