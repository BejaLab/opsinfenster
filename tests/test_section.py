"""The cross-section of the fenestration and its outline (opsinfenster/section.py)."""

import gemmi
import numpy as np
import pandas as pd
import pytest
from conftest import needs_usalign, usalign_exe

from opsinfenster import align, io, resources, section, shapemap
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



def test_projected_outlines_sit_on_the_map_without_moving_it():
    a = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    rng = np.random.default_rng(1)
    outlines = {f"m{i}": np.column_stack([(2 + rng.normal(0, .2)) * np.cos(a),
                                          (3 + rng.normal(0, .3)) * np.sin(a)])
                for i in range(8)}
    alone, _ = section.shape_map(outlines, 64)
    o, t = section.shape_map(outlines, 64, projected={"copy_of_m3": outlines["m3"]})
    assert o.components == pytest.approx(alone.components)              # the fit is unchanged
    sc = t["scores"].set_index("query")
    assert not sc.loc["copy_of_m3", "fitted"] and sc.loc["m3", "fitted"]
    assert sc.loc["copy_of_m3", ["PC1", "PC2"]].tolist() == pytest.approx(
        sc.loc["m3", ["PC1", "PC2"]].tolist(), abs=1e-3)
    near = t["nearest"].set_index(["query", "rank"])
    assert near.loc[("copy_of_m3", 1), "neighbour"] == "m3"             # neighbours are fitted
    assert near.loc[("copy_of_m3", 1), "rms_distance"] == pytest.approx(0.0, abs=1e-3)
    assert "copy_of_m3" not in set(t["nearest"].neighbour)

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
def test_the_exploratory_map_writes_its_tables(cfg, frame, tmp_path):
    """`--base inputs`: the fit moves with its inputs, and `-p` projects onto it."""
    from typer.testing import CliRunner

    from opsinfenster.cli import app

    models = resources.af3_models(AF3)
    inputs = [str(models[n]) for n in ("Kin4B8_WT", "SrXR", "NM-R1", "HsBR")]
    r = CliRunner().invoke(app, ["fengeom", *inputs, "--base", "inputs",
                                 "-p", str(models["HeimdallR1"]), "-o", str(tmp_path)])
    assert r.exit_code == 0, r.output
    sec = pd.read_csv(tmp_path / "sections.tsv", sep="\t").set_index("query")
    # the section is measured whatever the gate decides (2026-11-26): HsBR is shut, and
    # a shut groove still has a cross-section, a much smaller one
    assert (sec.section == "closed").all()
    assert sec.loc["HsBR", "area"] < sec.loc[["SrXR", "NM-R1", "Kin4B8_WT"], "area"].min()
    assert sec.at_160.str.fullmatch("[A-Z]").all()
    assert not sec.loc["HeimdallR1", "fitted"]
    scores = pd.read_csv(tmp_path / "scores.tsv", sep="\t").set_index("query")
    assert len(scores) == 5 and scores.fitted.sum() == 4
    if "binder" in sec.columns:                                       # DIAMOND was found
        assert sec.loc[["Kin4B8_WT", "SrXR", "NM-R1", "HeimdallR1"], "binder"].all()
        assert not sec.loc["HsBR", "binder"]
    near = pd.read_csv(tmp_path / "nearest.tsv", sep="\t")
    assert set(near["neighbour"]) <= {"Kin4B8_WT", "SrXR", "NM-R1", "HsBR"}
    assert (tmp_path / "outlines.tsv").is_file()


@needs_usalign
@pytest.mark.slow
@pytest.mark.skipif(not shapemap.bases(), reason="no bundled shape map")
def test_a_bundled_base_places_only_the_candidates(cfg, frame, tmp_path):
    """`--base af3`: the map does not move, and a protein of another kind is not placed."""
    from typer.testing import CliRunner

    from opsinfenster.cli import app

    models = resources.af3_models(AF3)
    inputs = [str(models[n]) for n in ("SrXR", "HsBR")]
    r = CliRunner().invoke(app, ["fengeom", *inputs, "--base", "af3", "-o", str(tmp_path)])
    assert r.exit_code == 0, r.output
    base = shapemap.load_base("af3", cfg["section"])
    scores = pd.read_csv(tmp_path / "scores.tsv", sep="\t")
    # The references come back as the map holds them, the query is placed beside them --
    # SrXR appears twice, once on each side, because the map was fitted on its own model.
    fitted = scores.loc[scores.fitted, "query"]
    placed = set(scores.loc[~scores.fitted, "query"])
    assert set(fitted) == set(base.references["query"])
    assert len(fitted) == len(base.references)
    # HsBR is out-group and carries W at 156: not a candidate, so not placed
    assert placed == {"SrXR"}
    assert "not a PR-XR candidate" in r.output
    # the bundled fit is unchanged by having projected onto it
    again = shapemap.load_base("af3", cfg["section"])
    assert again.ordination.components == pytest.approx(base.ordination.components)
    near = pd.read_csv(tmp_path / "nearest.tsv", sep="\t")
    assert set(near["query"]) == {"SrXR"}
    assert set(near["reference"]) <= set(base.references["query"])


@needs_usalign
@pytest.mark.slow
@pytest.mark.skipif(not shapemap.bases(), reason="no bundled shape map")
def test_an_unknown_base_and_a_misplaced_project_option_are_refused(tmp_path):
    from typer.testing import CliRunner

    from opsinfenster.cli import app

    models = resources.af3_models(AF3)
    r = CliRunner().invoke(app, ["fengeom", str(models["SrXR"]), "--base", "nope",
                                 "-o", str(tmp_path)])
    assert r.exit_code == 2 and "unknown base" in r.output
    r = CliRunner().invoke(app, ["fengeom", str(models["SrXR"]), "--base", "af3",
                                 "-p", str(models["HsBR"]), "-o", str(tmp_path)])
    assert r.exit_code == 2 and "--project applies to" in r.output


def test_reference_table_names_and_what_a_structure_carries():
    from opsinfenster import shapemap

    table, bundled = shapemap.reference_structures(), shapemap.bundled_references()
    # one name per protein across the reference table and the AF3 set (2026-11-22)
    for name in ("SrXR", "Kin4B8_WT", "psXR", "GR", "HeimdallR1", "HsBR", "HsHR", "aR2", "NpHR"):
        assert name in set(table.name) and name in bundled
    codes = shapemap.carotenoid_codes()
    assert codes["SXN"] == "salinixanthin"
    # the table's carotenoid is the one in the entry, as the PDB survey found it: no GR
    # (6NWD) complex exists, though GR binds echinenone (fixed 2026-11-22)
    survey = (pd.read_csv(resources.data_path("pdb_candidates.tsv"), sep="\t", dtype=str)
              .groupby("pdb_id").carotenoid.first())
    def known(v):
        return v if isinstance(v, str) else None

    for pdb, car in table.carotenoid.items():
        assert known(car) == known(survey.get(pdb)), pdb
    st = io.read_structure(resources.af3_models(AF3)["GR"])
    chain = io.pick_chain(st)
    assert shapemap.is_model(st, chain) and shapemap.bound_carotenoid(st, codes) is None
    exp = gemmi.ExperimentInfo()
    exp.method = "X-RAY DIFFRACTION"
    st.meta.experiments = [exp]
    assert not shapemap.is_model(st, chain)
