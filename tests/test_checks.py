"""The structural checks and the gate: TM completeness, fenestration, what stops docking."""

import gemmi
import numpy as np
import pytest
from conftest import needs_usalign, usalign_exe

from opsinfenster import checks, fenestration, io, resources
from opsinfenster.dock import confs, prep

AF3 = "af3_opsinfenster_refs"


@pytest.fixture(scope="session")
def spans():
    return checks.load_spans(resources.data_path("xr_tm_spans.tsv"))


@pytest.fixture(scope="session")
def frame_st(frame):
    return io.read_structure(frame / "XR_3DDL_numbering.pdb")


@pytest.fixture(scope="session")
def routes(frame, frame_st, cfg):
    fen = cfg["fenestration"]
    centre = fenestration.frame_position(frame_st, int(fen["position"]))
    return fenestration.routes(frame / "manifest.json",
                               confs.ChainSpec.from_config(cfg), centre,
                               float(fen["window"]), float(fen["step"]))


def test_the_spans_are_seven_and_hold_the_landmarks(spans):
    assert list(spans) == [f"TM{i}" for i in range(1, 8)]
    assert spans["TM5"][0] <= checks.FENESTRATION_POSITION <= spans["TM5"][1]
    assert spans["TM7"][0] <= checks.RETINAL_LYSINE <= spans["TM7"][1]


def test_every_route_stays_inside_the_fenestration_window(routes, frame_st, cfg):
    centre = fenestration.frame_position(frame_st, int(cfg["fenestration"]["position"]))
    assert len(routes) == 8
    for r in routes:
        assert len(r.points) > 5
        assert np.linalg.norm(r.points - centre, axis=1).max() <= cfg["fenestration"]["window"]


def test_a_retinal_lysine_contributes_its_lysine_and_not_its_retinal():
    """LYR is not an amino acid to gemmi; it has to be one here, minus the retinal."""
    st = io.read_structure(resources.af3_models(AF3)["HsBR"])
    lyr = [res for ch in st[0] for res in ch if res.name == "LYR"]
    assert len(lyr) == 1, "the model should carry retinal merged into the lysine"
    kept = {at.name for at in lyr[0] if at.name in prep.LYS_ATOMS}
    assert "NZ" in kept and len(kept) < len(lyr[0])

    xyz, _ = fenestration.protein_atoms(st)
    heavy = sum(1 for ch in st[0] for res in ch for at in res
                if at.element != gemmi.Element("H")
                and (res.name == "LYR" or (gemmi.find_tabulated_residue(res.name)
                                           and gemmi.find_tabulated_residue(res.name).is_amino_acid())))
    assert len(xyz) == heavy - (len(lyr[0]) - len(kept))
    pos = {tuple(round(c, 3) for c in p) for p in xyz}
    for at in lyr[0]:
        there = (round(at.pos.x, 3), round(at.pos.y, 3), round(at.pos.z, 3)) in pos
        assert there == (at.name in prep.LYS_ATOMS), at.name


def test_a_complex_is_not_closed_by_its_own_groove(frame, routes):
    """The reference proteins are the open end of the scale, every one of them."""
    for pdb in sorted(frame.glob("*_protein.pdb")):
        st = io.read_structure(pdb)
        assert fenestration.measure(st, routes).bottleneck > 1.0, pdb.name


@needs_usalign
def test_a_binder_is_open_and_bacteriorhodopsin_is_closed(frame, frame_st, routes, cfg,
                                                          tmp_path):
    """The two ends of the measured range, through the pipeline's own path."""
    out = {}
    for name, path in (("Kin4B8", frame / "8I2Z_A_protein.pdb"),
                       ("HsBR", resources.af3_models(AF3)["HsBR"])):
        rec, aln = prep.prepare(path, tmp_path / f"{name}.pdb", frame_st, usalign_exe(),
                                keep_retinal=True)
        st = io.read_structure(rec.path)
        out[name] = (fenestration.measure(st, routes, rec.chain), aln, rec)
    assert out["Kin4B8"][0].bottleneck >= cfg["gate"]["min_bottleneck"]
    assert out["HsBR"][0].bottleneck < 0
    assert out["Kin4B8"][0].route in {r.name for r in routes}


@needs_usalign
def test_checks_read_the_fenestration_residue_and_the_lysine(frame, frame_st, routes,
                                                             spans, cfg, tmp_path):
    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", tmp_path / "k.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    c = checks.assess("Kin4B8", io.read_structure(rec.path), rec.chain, aln,
                      rec.retinal_in, frame_st, routes, spans, cfg)
    # Kin4B8 153 is the fenestration position and 233 the retinal lysine (PLAN.md 4)
    assert (c.xr156, c.xr156_query_number) == ("G", 153)
    assert c.retinal_lysine == "K233"
    assert c.completeness["TM5"] == 1.0 and c.completeness["TM6"] == 1.0
    assert c.gate.passed and c.gate.why() == "passed"
    assert c.tm56_rmsd < cfg["gate"]["max_tm56_rmsd"]
    assert set(c.helix_rmsd) == set(spans)
    assert "query" in c.row() and c.row()["gate_passed"] is True
    assert c.row()["rmsd[TM5]"] == pytest.approx(c.helix_rmsd["TM5"], abs=0.005)


def _fen(b):
    return fenestration.Fenestration(b, "8I2Z.A", (0.0, 0.0, 0.0), {"8I2Z.A": b})


FULL = {f"TM{i}": 1.0 for i in range(1, 8)}


def test_the_gate_stops_four_things_and_names_them(cfg):
    g = cfg["gate"]
    assert checks.gate(FULL, _fen(2.0), 1.0, g).passed
    assert not checks.gate(FULL, _fen(0.5), 1.0, g).passed
    assert "no fenestration" in checks.gate(FULL, _fen(0.5), 1.0, g).why()
    assert "TM5 incomplete" in checks.gate({**FULL, "TM5": 0.5}, _fen(2.0), 1.0, g).why()
    assert "TM6 incomplete" in checks.gate({**FULL, "TM6": 0.5}, _fen(2.0), 1.0, g).why()
    assert "off the frame" in checks.gate(FULL, _fen(2.0), 9.0, g).why()
    # a gap outside TM5/TM6 is not the gate's business
    assert checks.gate({**FULL, "TM1": 0.1, "TM4": 0.2}, _fen(2.0), 1.0, g).passed
    both = checks.gate({**FULL, "TM5": 0.5}, _fen(0.5), 1.0, g)
    assert len(both.reasons) == 2


def test_an_unreadable_structure_is_not_reported_as_closed(cfg):
    """A groove measured in the wrong place is not evidence that the groove is shut."""
    bad = checks.gate(FULL, _fen(-0.5), 9.0, cfg["gate"])
    assert not bad.passed
    assert "off the frame" in bad.why()
    assert "no fenestration" not in bad.why()


def test_the_gate_keeps_the_binders_it_was_measured_on(cfg):
    """2.6 A is the limit because real binders reach 2.52 (PLAN.md section 5 step 5)."""
    import pandas as pd

    d = pd.read_csv(resources.data_path("fenestration_calibration.tsv"), sep="\t")
    binders = d[d.label == "binder"]
    assert len(binders) == 21
    assert binders.tm56_rmsd.max() <= cfg["gate"]["max_tm56_rmsd"]
    assert (binders.bottleneck >= cfg["gate"]["min_bottleneck"]).all()
    closed = d[d.label == "closed"]
    assert (closed.bottleneck < cfg["gate"]["min_bottleneck"]).all()


def test_the_gate_can_be_turned_off(cfg):
    off = {**cfg["gate"], "require_fenestration": False}
    assert checks.gate(FULL, _fen(-1.0), 1.0, off).passed


def test_pooled_rmsd_is_pooled_and_not_an_average_of_averages():
    dev = {"TM5": np.array([0.0, 0.0, 0.0]), "TM6": np.array([2.0])}
    assert checks.rmsd(dev["TM5"]) == 0.0
    assert checks.helix_rmsd(dev) == pytest.approx((4 / 4) ** 0.5)   # 1.0, not 1.41
    assert checks.helix_rmsd({}) is None
    assert checks.rmsd(np.array([])) is None


@needs_usalign
def test_the_frame_against_itself_has_no_deviation(frame, frame_st, spans, tmp_path):
    """XR onto XR: the measure has to read zero before anything else it says counts."""
    rec, aln = prep.prepare(frame / "3DDL_A_protein.pdb", tmp_path / "xr.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    dev = checks.helix_deviations(io.read_structure(rec.path), rec.chain, frame_st,
                                  aln, spans)
    assert checks.helix_rmsd(dev) == pytest.approx(0.0, abs=0.05)
    assert all(len(v) > 10 for v in dev.values())


def test_tm_completeness_counts_the_xr_span(spans):
    class FakeAlignment:
        def mapping(self):
            lo, hi = spans["TM5"]
            return {n: None for n in range(lo, lo + (hi - lo + 1) // 2)}

    got = checks.tm_completeness(FakeAlignment(), spans)
    assert got["TM5"] == pytest.approx(0.5, abs=0.03)
    assert got["TM6"] == 0.0


def test_protein_atoms_needs_something_to_measure():
    with pytest.raises(ValueError, match="no amino-acid atoms"):
        fenestration.protein_atoms(gemmi.Structure())
