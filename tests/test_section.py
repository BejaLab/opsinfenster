"""The cross-section of the fenestration and its outline (opsinfenster/section.py)."""

import numpy as np
import pytest
from conftest import needs_usalign, usalign_exe

from opsinfenster import align, io, resources, section
from opsinfenster.dock import prep

AF3 = "af3_opsinfenster_refs"


@pytest.fixture(scope="module")
def plane(cfg):
    return section._Plane(cfg["section"])


def _disc(plane, centre, r):
    return np.hypot(plane.X - centre[0], plane.Y - centre[1]) <= r


def _dumbbell(plane, cfg, upper_half=1.5, bulb=False):
    """Two lobes on the axis and the TM5 direction, a waist, optionally an exit bulb."""
    s = cfg["section"]
    lo, up = np.array(s["lower_centre"]), np.array(s["upper_centre"])
    m = _disc(plane, lo, 2.0) | _disc(plane, up, upper_half)
    m |= (np.abs(plane.X - lo[0]) <= 0.9) & (plane.Y >= lo[1]) & (plane.Y <= up[1])
    if bulb:   # the start of the exit: a 1.0 A bulb off the upper left, on a 0.8 A neck
        c = up + np.array([-2.6, 1.5])
        m |= _disc(plane, c, 1.0)
        t = np.clip(((plane.X - up[0]) * (c - up)[0] + (plane.Y - up[1]) * (c - up)[1])
                    / ((c - up) ** 2).sum(), 0, 1)
        m |= np.hypot(plane.X - up[0] - t * (c - up)[0], plane.Y - up[1] - t * (c - up)[1]) <= 0.8
    return m


def test_the_exit_bulb_is_cut_and_nothing_else(plane, cfg):
    s = cfg["section"]
    args = (plane, s["lower_centre"], s["upper_centre"], s["exit_cut"])
    plain = _dumbbell(plane, cfg)
    assert (section.cut_exit(plain, *args) == plain).all()
    with_bulb = _dumbbell(plane, cfg, bulb=True)
    cut = section.cut_exit(with_bulb, *args)
    removed = (with_bulb & ~cut).sum() * plane.h ** 2
    assert removed > 3.0
    assert not (plain & ~cut).any()                  # the dumbbell itself is kept whole
    assert (cut & ~plain).sum() * plane.h ** 2 < 0.6  # at most a shoulder of the neck stays


def test_a_slim_upper_lobe_survives_the_cut(plane, cfg):
    """The cut is by position: an upper lobe narrower than the bulbs' necks stays whole."""
    s = cfg["section"]
    slim = _dumbbell(plane, cfg, upper_half=1.05)
    cut = section.cut_exit(slim, plane, s["lower_centre"], s["upper_centre"], s["exit_cut"])
    assert (slim & ~cut).sum() * plane.h ** 2 < 0.1


def test_landmarks_start_on_top_and_run_anticlockwise():
    a = np.linspace(0, 2 * np.pi, 400)
    circle = np.column_stack([2 * np.cos(a), 2 * np.sin(a)])[::-1]     # clockwise input
    p = section.landmarks(circle, 64)
    assert p.shape == (64, 2)
    assert p[0] == pytest.approx([0.0, 2.0], abs=0.05)
    u, v = p[1] - p[0], p[2] - p[1]
    assert u[0] * v[1] - u[1] * v[0] > 0                                 # anticlockwise
    step = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    assert step.std() / step.mean() < 0.01                               # even by arc length


def test_a_fitted_outline_projects_onto_its_own_scores():
    a = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    rng = np.random.default_rng(0)
    outlines = [np.column_stack([(2 + rng.normal(0, .2)) * np.cos(a),
                                 (3 + rng.normal(0, .3)) * np.sin(a)]) for _ in range(8)]
    X, consensus = section.configurations(outlines, 64)
    o, scores = section.Ordination.fit(X, consensus)
    assert o.explained.sum() <= 1.0 + 1e-9
    assert o.project(outlines[3]) == pytest.approx(scores[3], abs=1e-6)


@pytest.fixture(scope="module")
def kin4b8_model(frame, tmp_path_factory):
    if not usalign_exe():
        pytest.skip("US-align not installed")
    st = io.read_structure(frame / "XR_3DDL_numbering.pdb")
    out = tmp_path_factory.mktemp("sec") / "k.pdb"
    rec, aln = prep.prepare(resources.af3_models(AF3)["Kin4B8_WT"], out, st, usalign_exe(),
                            keep_retinal=True)
    return io.read_structure(rec.path), rec.chain, aln


def test_a_binder_has_a_closed_dumbbell(kin4b8_model, cfg):
    st, chain, aln = kin4b8_model
    s = section.measure(st, chain, aln.mapping(), cfg["section"])
    assert s.closed and s.outline is not None
    assert s.area == pytest.approx(25.45, abs=0.1)        # 2026-11-19, AF3 best model
    assert s.removed == pytest.approx(0.0, abs=0.1)        # no exit appendix in a binder
    assert s.mask[section._Plane(cfg["section"]).index(cfg["section"]["upper_centre"])]


def test_the_section_does_not_depend_on_the_superposition(kin4b8_model, cfg):
    st, chain, aln = kin4b8_model
    ref = section.measure(st, chain, aln.mapping(), cfg["section"])
    moved = st.clone()
    rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    moved[0].transform_pos_and_adp(align.Alignment(
        1, 1, 0, 0, 0, rot, np.array([5.0, 20.0, -11.0]), []).gemmi_transform())
    got = section.measure(moved, chain, aln.mapping(), cfg["section"])
    assert got.area == pytest.approx(ref.area, abs=0.3)


@needs_usalign
def test_the_map_writes_its_tables(cfg, frame, tmp_path):
    from typer.testing import CliRunner

    from opsinfenster.cli import app

    models = resources.af3_models(AF3)
    inputs = [str(models[n]) for n in ("Kin4B8_WT", "SrXR", "NM-R1", "HsBR")]
    r = CliRunner().invoke(app, ["fengeom", *inputs, "-o", str(tmp_path)])
    assert r.exit_code == 0, r.output
    import pandas as pd
    sec = pd.read_csv(tmp_path / "sections.tsv", sep="\t").set_index("query")
    assert sec.loc["HsBR", "section"] != sec.loc["HsBR", "section"]   # NaN: gate stops it
    assert (sec.drop("HsBR").section == "closed").all()
    assert len(pd.read_csv(tmp_path / "scores.tsv", sep="\t")) == 3
    near = pd.read_csv(tmp_path / "nearest.tsv", sep="\t")
    assert set(near["query"]) == {"Kin4B8_WT", "SrXR", "NM-R1"}
