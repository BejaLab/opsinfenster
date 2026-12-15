"""The PR-XR clade call and the candidacy call (opsinfenster/clade.py, checks.candidacy)."""

from __future__ import annotations

import pytest
from conftest import diamond_exe, needs_diamond

from opsinfenster import checks, clade, config, shapemap

# What the bundled references are, by construction: the out-groups of
# reference_structures.tsv are the only ones outside the clade.
OUTSIDE = {"HsBR", "HsHR", "aR2", "NpHR", "ASR"}


def hit(cls=clade.PR_XR_CLASS, family="XR", pident=80.0, qcov=90.0):
    return clade.Hit(cls, family, "src|rec/1-200", pident, qcov, 1e-90)


def test_the_call_takes_the_better_hit_and_reports_the_margin():
    c = clade.Call(best_pr_xr=hit(pident=75.0), best_other=hit(cls="BR-like_rhodopsins",
                                                              family="BR", pident=40.0))
    assert c.is_pr_xr is True and c.best.pident == 75.0
    assert c.margin == pytest.approx(35.0)
    assert "PR-XR" in c.why() and "35.0 points" in c.why()

    c = clade.Call(best_pr_xr=hit(pident=31.0), best_other=hit(cls="BR-like_rhodopsins",
                                                              family="BR", pident=66.0))
    assert c.is_pr_xr is False and "not PR-XR" in c.why()


def test_a_query_far_from_everything_is_uncertain_not_negative():
    """Below FAR the atlas does not know the query, which is not the same as 'not PR-XR'."""
    c = clade.Call(best_pr_xr=hit(pident=clade.FAR - 0.1), best_other=None)
    assert c.is_pr_xr is None
    assert "uncertain" in c.why() and "outside what the atlas knows" in c.why()
    assert clade.Call(None, None).is_pr_xr is None
    assert "no hit" in clade.Call(None, None).why()


@pytest.fixture(scope="module")
def candidate_cfg():
    return config.load()["candidate"]


@pytest.mark.parametrize(("xr156", "call", "expected"), [
    ("G", clade.Call(hit(pident=80.0), None), True),
    ("A", clade.Call(hit(pident=80.0), None), True),
    ("W", clade.Call(hit(pident=80.0), None), False),       # PR-XR but shut at 156
    ("G", clade.Call(None, hit(cls="BR-like_rhodopsins", family="BR")), False),
    ("W", clade.Call(None, hit(cls="BR-like_rhodopsins", family="BR")), False),
    ("G", None, None),                                      # no DIAMOND: not determined
    (None, clade.Call(hit(pident=80.0), None), None),       # 156 not aligned
    ("W", None, False),                                     # one condition fails outright
])
def test_candidacy_is_tri_state(xr156, call, expected, candidate_cfg):
    c = checks.candidacy(xr156, call, candidate_cfg)
    assert c.passed is expected
    if expected is None:
        assert c.why().startswith("not determined")
    elif expected is False:
        assert c.why().startswith("no:")


def test_candidacy_names_every_reason_it_failed(candidate_cfg):
    c = checks.candidacy("F", clade.Call(None, hit(cls="BR-like_rhodopsins", family="BR")),
                         candidate_cfg)
    assert c.passed is False
    assert "outside the PR-XR clade" in c.why() and "XR 156 is F" in c.why()


def test_the_clade_can_be_switched_off(candidate_cfg):
    cfg = {**candidate_cfg, "require_clade": False}
    assert checks.candidacy("G", None, cfg).passed is True


@needs_diamond
def test_every_bundled_reference_is_called_as_it_is_known_to_be():
    """The 37 bundled wild types: five out-groups, the rest PR-XR."""
    seqs = {n: r.sequence for n, r in shapemap.bundled_references().items()}
    calls = clade.call(seqs, diamond_exe())
    assert set(calls) == set(seqs)
    wrong = {n: c.why() for n, c in calls.items() if c.is_pr_xr is (n in OUTSIDE)}
    assert not wrong, wrong
    # Both sides are always searched, so a near-tie would be visible rather than hidden.
    assert all(c.margin is not None and c.margin > 20 for c in calls.values())


@needs_diamond
def test_the_databases_are_cached_and_keyed_by_the_set_and_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("OPSINFENSTER_CACHE", str(tmp_path))
    clade.databases.cache_clear()
    dbs = clade.databases(diamond_exe())
    assert set(dbs) == set(clade.SIDES)
    assert all(p.is_file() for p in dbs.values())
    built = {p: p.stat().st_mtime_ns for p in dbs.values()}
    clade.databases.cache_clear()
    assert clade.databases(diamond_exe()) == dbs
    assert {p: p.stat().st_mtime_ns for p in dbs.values()} == built   # reused, not rebuilt
    clade.databases.cache_clear()


@needs_diamond
def test_the_databases_are_built_beside_the_cache_not_in_tmp(tmp_path, monkeypatch):
    """os.replace cannot cross filesystems, and the cache and /tmp are on different ones
    on the lab server: the build must not go through the system temporary directory."""
    import tempfile

    monkeypatch.setenv("OPSINFENSTER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no-such-tmp"))
    clade.databases.cache_clear()
    try:
        dbs = clade.databases(diamond_exe())
    finally:
        clade.databases.cache_clear()
    assert all(p.is_file() for p in dbs.values())
    assert not list(next(iter(dbs.values())).parent.glob(".build-*"))   # cleaned up


def test_a_hit_places_br138_over_a_window_not_at_one_column():
    # query 11-17 on representative 101-107, with a gap each way; BR 138 is rep 104
    h = clade.Hit(clade.PR_XR_CLASS, "XR", "src|rec/1-200", 80.0, 90.0, 1e-90, br138=104,
                  qstart=11, sstart=101, qaln="ACD-EFGH", saln="ACDKE-GH")
    #   q: 11 12 13  - 14 15 16 17
    #   s: 101 102 103 104 105 - 106 107
    # BR 138 faces a gap: the pairs on either side put it at 14 and at 13, and the
    # gap in the representative after it does not move it again
    assert h.br138_span() == (13, 14, 0)
    assert h.offset(13) == (0, 0) and h.offset(14) == (0, 0)
    assert h.offset(15) == (1, 0)
    assert h.offset(17) == (3, 0)
    assert h.offset(20) == (6, 0)                # past the end: along the diagonal
    assert h.offset(5) == (-8, 0)
    # with no pair inside the window BR 138 is carried from the nearest one, with slack
    assert h.br138_span(window=0) == (14, 14, 1)
    h2 = clade.Hit(clade.PR_XR_CLASS, "XR", "r", 80.0, 90.0, 1e-90, br138=103,
                   qstart=11, sstart=101, qaln="ACD", saln="ACD")
    assert h2.br138_span() == (13, 13, 0)
    far = clade.Hit(clade.PR_XR_CLASS, "XR", "r", 80.0, 90.0, 1e-90, br138=150,
                    qstart=11, sstart=101, qaln="ACD", saln="ACD")
    assert far.br138_span() == (60, 60, 47)
    assert clade.Hit(clade.PR_XR_CLASS, "XR", "r", 80.0, 90.0, 1e-90).offset(5) is None


def test_an_indel_next_to_br138_widens_the_span_instead_of_moving_it():
    """k141_207461: the representative has four residues more just before BR 138, and
    DIAMOND put them after the query residue opsinmaphmm and the structure both place at
    BR 138, which read at the one column made the structure four residues off."""
    h = clade.Hit(clade.PR_XR_CLASS, "XR", "r", 63.0, 79.0, 1e-90, br138=145,
                  qstart=30, sstart=127,
                  qaln="RLGREVLQAGHLAAA----LLAMVPFWYISYELLVG",
                  saln="GYPGELIVEGDLGKRWNYWLMAMVPFMYIIYELLVG")
    assert h.br138_span() == (44, 48, 0)
    assert h.offset(44) == (0, 0)


def test_the_placing_hit_is_the_nearer_one_with_a_br138():
    near = clade.Hit(clade.PR_XR_CLASS, "XR", "a", 70.0, 90.0, 1e-90, br138=5,
                     qstart=1, sstart=1, qaln="A", saln="A")
    far = clade.Hit("BR-like_rhodopsins", "BR", "b", 40.0, 90.0, 1e-50, br138=5,
                    qstart=1, sstart=1, qaln="A", saln="A")
    assert clade.Call(near, far).placing() is near
    assert clade.Call(hit(pident=90.0), far).placing() is far     # no BR 138 on the first
    assert clade.Call(hit(), None).placing() is None


@needs_diamond
def test_the_bundled_set_carries_br138_and_the_search_returns_the_alignment():
    seqs = {n: r.sequence for n, r in shapemap.bundled_references().items()}
    calls = clade.call(seqs, diamond_exe())
    placed = {n: c.placing() for n, c in calls.items()}
    assert all(h is not None for h in placed.values()), [n for n, h in placed.items() if h is None]
    for n, h in placed.items():
        assert h.qaln.replace("-", "") in seqs[n]
        assert h.br138_span() is not None, n
