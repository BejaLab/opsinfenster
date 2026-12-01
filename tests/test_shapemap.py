"""The bundled shape maps: load, project, and what they refuse (opsinfenster/shapemap.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from opsinfenster import config, resources, shapemap


def has_maps():
    try:
        resources.data_path(shapemap.MAP_DIR)
    except resources.DataNotFound:
        return False
    return bool(shapemap.bases())


needs_maps = pytest.mark.skipif(not has_maps(), reason="no bundled shape map")
pytestmark = needs_maps


@pytest.fixture(scope="module")
def base():
    return shapemap.load_base("af3", config.load()["section"])


def test_both_bases_ship_and_the_bigger_one_holds_the_smaller(base):
    assert set(shapemap.bases()) >= {"af3", "all"}
    every = shapemap.load_base("all", config.load()["section"])
    assert set(base.references["query"]) < set(every.references["query"])
    # `all` adds the experimental entries, and only those
    added = every.references[~every.references["query"].isin(base.references["query"])]
    assert (added["kind"] == "experimental").all()


# These two feed a stored k-point configuration back through a step that expects an
# outline, and `landmarks` resamples by arc length: it traces the chords between the k
# points rather than the curve they were taken from. So the round trip is approximate by
# construction (section.configurations, 2026-11-26) -- measured at 0.15 PC units and
# 0.23 A over both bases. What is being tested is that the *stored* fit is used: a fit
# recomputed on one shape would not land anywhere near.
RESAMPLING_PC = 0.25
RESAMPLING_A = 0.3


def test_a_reference_projects_back_onto_its_own_score(base):
    """The fit is stored, not recomputed: a reference's own outline lands where it sat."""
    refs = base.references.set_index("query")
    for name in list(base.configurations)[:5]:
        got = base.ordination.project(base.configurations[name])
        want = refs.loc[name, ["PC1", "PC2", "PC3"]].to_numpy(dtype=float)
        assert got == pytest.approx(want, abs=RESAMPLING_PC), name


def test_its_nearest_shape_is_itself(base):
    name = list(base.configurations)[3]
    near = base.nearest({name: base.configurations[name]}, n=3)
    first = near[near["rank"] == 1].iloc[0]
    assert first["reference"] == name
    # the ranking is the point: its own shape wins, and by a clear margin
    assert first["rms_distance"] == pytest.approx(0.0, abs=RESAMPLING_A)
    assert near[near["rank"] == 2].iloc[0]["rms_distance"] > first["rms_distance"]
    assert len(near) == 3 and set(near["reference"]) <= set(base.references["query"])


def test_projecting_does_not_move_the_map(base):
    before = base.ordination.components.copy()
    base.project({n: base.configurations[n] for n in list(base.configurations)[:3]})
    assert base.ordination.components == pytest.approx(before)


def test_a_map_built_with_other_section_parameters_is_refused():
    """A query measured with another probe is not the same measurement."""
    cfg = dict(config.load()["section"])
    cfg["probe"] = cfg["probe"] + 0.2
    with pytest.raises(ValueError, match="other section parameters"):
        shapemap.load_base("af3", cfg)
    with pytest.raises(ValueError, match="probe"):
        shapemap.load_base("af3", cfg)


def test_the_map_records_what_it_was_built_with(base):
    d = json.loads(resources.data_path(shapemap.MAP_DIR, "af3.json").read_text())
    for key in ("probe", "grid", "exit_cut", "landmarks", "positions"):
        assert key in d["section"]
    assert d["n_references"] == len(base.references)
    assert np.isclose(sum(d["explained"]), base.ordination.explained.sum())
    assert base.built.startswith("20")


def test_the_references_carry_the_labels_the_map_is_read_by(base):
    r = base.references
    assert {"family", "binder", "carotenoid", "method", "kind", "at_156", "area"} <= set(r)
    assert r["binder"].any() and not r["binder"].all()
    # every binder of the bundled set carries G at 156
    assert set(r.loc[r["binder"], "at_156"]) == {"G"}


def test_outside_up_turns_the_outlines_half_a_turn():
    turn, xlim, ylim, note = shapemap._turned("up")
    assert np.allclose(turn([[1.0, 2.0]]), [[-1.0, -2.0]])
    assert xlim == (-3.0, 5.0) and ylim == (-6.0, 4.5) and "outside up" in note
    turn, xlim, ylim, _ = shapemap._turned("down")
    assert np.allclose(turn([[1.0, 2.0]]), [[1.0, 2.0]]) and xlim == (-5.0, 3.0)
    with pytest.raises(ValueError):
        shapemap._turned("sideways")
