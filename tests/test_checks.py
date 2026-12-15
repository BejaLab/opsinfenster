"""The structural checks and the gate: TM completeness, fenestration, what stops docking."""

from pathlib import Path

import gemmi
import numpy as np
import pytest
from conftest import (
    AF3_REFS,
    diamond_exe,
    make_unk_model,
    needs_diamond,
    needs_file,
    needs_usalign,
    usalign_exe,
)

from opsinfenster import checks, io, resources, route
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
    rt = cfg["route"]
    centre = route.frame_position(frame_st, int(rt["position"]))
    return route.routes(frame / "manifest.json",
                        confs.ChainSpec.from_config(cfg), centre,
                        float(rt["window"]), float(rt["step"]))


def test_the_spans_are_seven_and_hold_the_landmarks(spans):
    assert list(spans) == [f"TM{i}" for i in range(1, 8)]
    assert spans["TM5"][0] <= checks.FENESTRATION_POSITION <= spans["TM5"][1]
    assert spans["TM7"][0] <= checks.RETINAL_LYSINE <= spans["TM7"][1]


def test_every_route_stays_inside_the_fenestration_window(routes, frame_st, cfg):
    centre = route.frame_position(frame_st, int(cfg["route"]["position"]))
    assert len(routes) == 8
    for r in routes:
        assert len(r.points) > 5
        assert np.linalg.norm(r.points - centre, axis=1).max() <= cfg["route"]["window"]


def test_a_retinal_lysine_contributes_its_lysine_and_not_its_retinal():
    """LYR is not an amino acid to gemmi; it has to be one here, minus the retinal."""
    st = io.read_structure(resources.af3_models(AF3)["HsBR"])
    lyr = [res for ch in st[0] for res in ch if res.name == "LYR"]
    assert len(lyr) == 1, "the model should carry retinal merged into the lysine"
    kept = {at.name for at in lyr[0] if at.name in prep.LYS_ATOMS}
    assert "NZ" in kept and len(kept) < len(lyr[0])

    xyz, _, label = route.protein_atoms(st)
    heavy = sum(1 for ch in st[0] for res in ch for at in res
                if at.element != gemmi.Element("H")
                and (res.name == "LYR" or (gemmi.find_tabulated_residue(res.name)
                                           and gemmi.find_tabulated_residue(res.name).is_amino_acid())))
    assert len(xyz) == heavy - (len(lyr[0]) - len(kept))
    pos = {tuple(round(c, 3) for c in p) for p in xyz}
    for at in lyr[0]:
        there = (round(at.pos.x, 3), round(at.pos.y, 3), round(at.pos.z, 3)) in pos
        assert there == (at.name in prep.LYS_ATOMS), at.name
    assert len(label) == len(xyz)
    assert any(ln.startswith("K") and ln.endswith(".NZ") for ln in label)


def test_a_complex_is_not_closed_by_its_own_groove(frame, routes):
    """The reference proteins are the open end of the scale, every one of them."""
    for pdb in sorted(frame.glob("*_protein.pdb")):
        st = io.read_structure(pdb)
        assert route.measure(st, routes).bottleneck > 1.0, pdb.name


@needs_usalign
def test_the_blocking_residue_is_named(frame_st, routes, tmp_path):
    """Bacteriorhodopsin is shut by the tryptophan at the fenestration position."""
    rec, aln = prep.prepare(resources.af3_models(AF3)["HsBR"], tmp_path / "br.pdb",
                            frame_st, usalign_exe(), keep_retinal=True)
    f = route.measure(io.read_structure(rec.path), routes, rec.chain)
    assert f.bottleneck < 0
    # XR 156 maps to W151 in HsBR (the checks read it off the same alignment)
    assert f.blocked_by is not None
    assert f.blocked_by.startswith("W151."), f.blocked_by
    assert aln.mapping()[checks.FENESTRATION_POSITION].label() == "W151"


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
        out[name] = (route.measure(st, routes, rec.chain), aln, rec)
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
    # Kin4B8 153 is the fenestration position and 233 the retinal lysine
    assert (c.xr156, c.xr156_query_number) == ("G", 153)
    assert c.retinal_lysine == "K233"
    assert c.completeness["TM5"] == 1.0 and c.completeness["TM6"] == 1.0
    assert c.gate.passed and c.gate.why() == "passed"
    assert c.tm56_rmsd < cfg["route"]["flag_tm56_rmsd"]
    assert set(c.helix_rmsd) == set(spans)
    assert "query" in c.row() and c.row()["gate_passed"] is True
    assert c.fenestration is not None and c.fenestration.frame.residues[:2] == ("G153", "T157")
    assert c.row()["fenestration"] == "open"
    assert c.row()["fenestration_clearance"] == pytest.approx(2.00, abs=0.05)
    assert c.row()["fenestration_plane"].startswith("G153,T157,")
    assert c.row()["rmsd[TM5]"] == pytest.approx(c.helix_rmsd["TM5"], abs=0.005)
    # open: nothing to name as blocking, and the frame is an ordinary one
    assert c.row()["fenestration_blockers"] is None and c.row()["fenestration_rimmed"] is True
    assert not any("distorted" in f for f in c.flags)


class _Remapped:
    """An alignment with one XR position pointed at another query residue."""

    def __init__(self, aln, xr, near):
        m = aln.mapping()
        to = next(p for p in near if p in m)
        self._aln, self._map = aln, {**m, xr: m[to]}

    def __getattr__(self, k):
        return getattr(self._aln, k)

    def mapping(self):
        return self._map


@needs_usalign
def test_a_distorted_frame_is_flagged(frame, frame_st, routes, spans, cfg, tmp_path):
    """XR 204 aligned ten residues off (as in a broken model): the CA spacing of the
    fenestration's frame leaves the calibrated range and says so."""
    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", tmp_path / "k.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    c = checks.assess("Kin4B8", io.read_structure(rec.path), rec.chain,
                      _Remapped(aln, 204, (214, 213, 215, 212, 194)), rec.retinal_in, frame_st, routes, spans, cfg)
    assert max(c.fenestration.frame.spacing) > cfg["fenestration"]["frame_spacing"][1]
    assert any(f.startswith("the fenestration's frame is distorted") for f in c.flags), c.flags


class _Shifted:
    """An alignment slid ``by`` query residues along the query, as a fragment aligned a
    helix away is: the same reference positions, other query residues on them."""

    def __init__(self, aln, by):
        q = [a for a, _ in aln.pairs if a is not None]
        at = {id(a): i for i, a in enumerate(q)}
        self._aln = aln
        self.pairs = [(None if a is None or not 0 <= at[id(a)] + by < len(q)
                       else q[at[id(a)] + by], r) for a, r in aln.pairs]

    def __getattr__(self, k):
        return getattr(self._aln, k)

    def mapping(self):
        return {r.num: q for q, r in self.pairs if q is not None and r is not None}


def test_placement_score_averages_over_the_span_of_the_helices(spans):
    from opsinfenster.align import Residue

    def pair(q, r, n):
        return Residue(n + 7, " ", q), Residue(n, " ", r)

    class A:
        pairs = (pair("G", "G", 156), pair("A", "T", 160), pair("W", "W", 204),
                 pair("X", "L", 180),                    # unknown: left out
                 pair("K", "K", 240),                    # TM7: outside TM4-TM6
                 (None, Residue(170, " ", "L")), (Residue(1, " ", "M"), None))
    # BLOSUM62: G-G 6, A-T 0, W-W 11
    assert checks.placement_score(A, spans, ["TM4", "TM5", "TM6"]) == (3, pytest.approx(17 / 3))
    assert checks.placement_score(A, spans, ["TM7"]) == (1, 5.0)
    assert checks.placement_score(A, spans, ["TM1"]) == (0, None)


@needs_usalign
def test_an_alignment_a_helix_away_is_not_read_as_a_fenestration(frame, frame_st, routes,
                                                                  spans, cfg, tmp_path):
    """Kin4B8 slid by 30 residues, as a fragment aligned a helix away: the fit looks the
    same, the residue pairs score at chance, so the fenestration is withheld, the gate says why
    and the candidacy call is left open, and what the slid alignment says about which
    residues are which is withheld with it."""
    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", tmp_path / "k.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    st = io.read_structure(rec.path)
    good = checks.assess("Kin4B8", st, rec.chain, aln, rec.retinal_in, frame_st, routes,
                         spans, cfg)
    assert good.placement_score > cfg["fenestration"]["min_placement_score"]
    assert good.fenestration is not None and good.fenestration_why is None
    assert good.placement == "ok (score only)" and not good.refused     # no clade call
    assert good.row()["route_bottleneck"] is not None and good.xr156 == "G"
    slid = checks.assess("Kin4B8", st, rec.chain, _Shifted(aln, -30), rec.retinal_in,
                         frame_st, routes, spans, cfg)
    assert slid.placement_score < cfg["fenestration"]["min_placement_score"]
    assert slid.placement == "refused: score" and slid.refused
    assert slid.placement_why == slid.fenestration_why
    row = slid.row()
    assert row["placement"] == "refused: score"
    withheld = ["xr156", "xr156_query_number", "xr160", "xr160_query_number",
                "retinal_lysine", "route_bottleneck", "route", "route_residue", "tm56_rmsd"]
    withheld += [k for k in row if k.startswith(("completeness[", "rmsd["))]
    assert all(row[k] is None for k in withheld), [k for k in withheld if row[k] is not None]
    assert slid.gate.reasons == (f"no fenestration measured ({slid.placement_why})",)
    assert not any("XR 160 is" in f or "retinal lysine" in f for f in slid.flags)
    assert slid.fenestration is None and slid.row()["fenestration"] == "not measured"
    assert "over TM4-TM6 score" in slid.fenestration_why
    assert not slid.gate.passed and "no fenestration measured (the " in slid.gate.why()
    assert slid.candidate.passed is None and "not reliably placed" in slid.candidate.why()
    assert any(f.startswith("the fenestration was not measured: the ")
               for f in slid.flags)
    assert slid.row()["placement_score"] == pytest.approx(slid.placement_score, abs=0.005)


@needs_usalign
@needs_diamond
def test_the_sequence_places_xr156_where_the_structure_does(frame, frame_st, routes, spans,
                                                            cfg, tmp_path):
    """Kin4B8: its nearest atlas representative puts XR 156 at G153, as the structure
    does. Slid by 30 residues the structure no longer agrees, and the sequence says so
    before the residue pairs are even scored."""
    from opsinfenster import align, clade

    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", tmp_path / "k.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    st = io.read_structure(rec.path)
    seq = "".join(r.aa for r in align.chain_residues(st, rec.chain))
    call = clade.call({"Kin4B8": seq}, diamond_exe())["Kin4B8"]
    good = checks.assess("Kin4B8", st, rec.chain, aln, rec.retinal_in, frame_st, routes,
                         spans, cfg, clade=call)
    assert (good.xr156_by_sequence, good.xr156_offset) == ("G153", 0)
    assert good.placement == "ok"
    assert good.fenestration is not None
    assert good.row()["xr156_by_sequence"] == "G153"
    slid = checks.assess("Kin4B8", st, rec.chain, _Shifted(aln, -30), rec.retinal_in,
                         frame_st, routes, spans, cfg, clade=call)
    assert slid.xr156_by_sequence == "G153" and slid.xr156_offset == -30
    assert slid.placement == "refused: score, sequence"     # both reasons, both written
    assert "residue pairs" in slid.placement_why and "the sequence places" in slid.placement_why
    assert slid.fenestration is None
    assert "the structure places XR 156 at " in slid.fenestration_why
    assert "the sequence places it at G153" in slid.fenestration_why


@needs_usalign
def test_a_shut_fenestration_names_its_blocker(frame_st, routes, spans, cfg, tmp_path):
    rec, aln = prep.prepare(resources.af3_models(AF3)["HsBR"], tmp_path / "br.pdb",
                            frame_st, usalign_exe(), keep_retinal=True)
    c = checks.assess("HsBR", io.read_structure(rec.path), rec.chain, aln,
                      rec.retinal_in, frame_st, routes, spans, cfg)
    assert not c.gate.passed
    row = c.row()
    assert row["fenestration"] == "shut"
    assert row["fenestration_blockers"] == "W151 (XR 156)"
    # whether a shut fenestration is rimmed is not reported
    assert row["fenestration_rimmed"] is None


def _fen(b):
    return route.Bottleneck(b, "8I2Z.A", (0.0, 0.0, 0.0), {"8I2Z.A": b})


FULL = {f"TM{i}": 1.0 for i in range(1, 8)}


def _route_gate(cfg):
    """The gate reading the route bottleneck; the fenestration's clearance has tests of its own."""
    return {**cfg["gate"], "fenestration_measure": "route"}


def test_the_gate_stops_three_things_and_names_them(cfg):
    g = _route_gate(cfg)
    assert checks.gate(FULL, _fen(2.0), g).passed
    assert not checks.gate(FULL, _fen(0.5), g).passed
    assert "no fenestration" in checks.gate(FULL, _fen(0.5), g).why()
    assert "TM5 incomplete" in checks.gate({**FULL, "TM5": 0.5}, _fen(2.0), g).why()
    assert "TM6 incomplete" in checks.gate({**FULL, "TM6": 0.5}, _fen(2.0), g).why()
    # a gap outside TM5/TM6 is not the gate's business
    assert checks.gate({**FULL, "TM1": 0.1, "TM4": 0.2}, _fen(2.0), g).passed
    both = checks.gate({**FULL, "TM5": 0.5}, _fen(0.5), g)
    assert len(both.reasons) == 2


def test_tm56_distance_from_the_frame_does_not_stop_a_run(cfg):
    """It tracks family, not readability: the frame is SrXR.

    Until 2026-11-12 a TM5-TM6 RMSD over the limit skipped docking as *unreadable*. It
    rejected proteorhodopsins as a family and every structure it rejected read correctly
    as closed, so it is a flag now and a shut groove is reported as shut.
    """
    assert checks.gate(FULL, _fen(2.0), _route_gate(cfg)).passed
    shut = checks.gate(FULL, _fen(-0.5), _route_gate(cfg))
    assert not shut.passed
    assert "no fenestration" in shut.why()
    assert "off the frame" not in shut.why()


def test_xr160_separates_binders_from_everything_else(cfg):
    """The second residue of the opening, one helical turn along TM5 (2026-11-12).

    Over the structures measured so far the split is total: binders carry T, G or A
    there and nothing else does. The check is non-blocking, so this guards the
    threshold set, not a decision.
    """
    binder_res = set(cfg["fenestration"]["turn_binder_residues"])
    assert binder_res == {"T", "G", "A"}
    assert cfg["fenestration"]["turn_position"] == 160
    assert not binder_res & {"M", "C"}      # what every non-binder measured carries


@needs_usalign
def test_the_xr160_check_flags_but_never_gates(cfg, frame, frame_st, routes, spans,
                                               tmp_path):
    """A groove that is open with the wrong residue at XR 160 is still docked.

    Kin4B8 (8I2Z) is open and carries T160, so it passes unflagged. Telling the check
    that T is *not* a binder residue makes the same structure flag while the gate still
    lets it through -- which is the whole point of the check being non-blocking.
    """
    rec, aln = prep.prepare(frame / "8I2Z_A_protein.pdb", tmp_path / "k.pdb", frame_st,
                            usalign_exe(), keep_retinal=True)
    st = io.read_structure(rec.path)

    ok = checks.assess("Kin4B8", st, rec.chain, aln, rec.retinal_in, frame_st,
                       routes, spans, cfg)
    assert (ok.turn_position, ok.turn_residue, ok.turn_query_number) == (160, "T", 157)
    assert ok.gate.passed
    assert not any("XR 160" in f for f in ok.flags)
    assert ok.row()["xr160"] == "T" and ok.row()["xr160_query_number"] == 157

    strict = {**cfg, "fenestration": {**cfg["fenestration"], "turn_binder_residues": ["G"]}}
    flagged = checks.assess("Kin4B8", st, rec.chain, aln, rec.retinal_in, frame_st,
                            routes, spans, strict)
    assert any("XR 160 is T157" in f for f in flagged.flags)
    assert flagged.gate.passed          # flagged, and docked anyway
    assert flagged.gate.why() == "passed"


def test_the_binders_clear_the_bottleneck_cutoff(cfg):
    """Every known binder clears the one threshold that gates."""
    import pandas as pd

    d = pd.read_csv(resources.data_path("fenestration_calibration.tsv"), sep="\t")
    binders = d[d.label == "binder"]
    assert len(binders) == 21
    assert (binders.route_bottleneck >= cfg["gate"]["min_bottleneck"]).all()
    closed = d[d.label == "closed"]
    assert (closed.route_bottleneck < cfg["gate"]["min_bottleneck"]).all()


def test_the_gate_can_be_turned_off(cfg):
    off = {**cfg["gate"], "require_fenestration": False}
    assert checks.gate(FULL, _fen(-1.0), off).passed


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
        route.protein_atoms(gemmi.Structure())


def test_query_names_use_the_directory_for_alphafold_models():
    """AF3 names every model query_model.cif and puts the identity in the directory."""
    from opsinfenster.dock.pipeline import query_names

    got = query_names([Path("run/q1_best/query_model.cif"),
                       Path("run/q2_best/query_model.cif"),
                       Path("other/8I2Z_A_protein.pdb")])
    assert got == ["q1", "q2", "8I2Z_A_protein"]


def test_query_names_never_merge_two_structures():
    from opsinfenster.dock.pipeline import query_names

    got = query_names([Path("a/m.cif"), Path("b/m.cif")])
    assert got == ["m", "m__2"]


@needs_usalign
@needs_file(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif")
def test_prep_writes_unk_residues_as_protein(frame_st, tmp_path):
    """The receptor keeps AF3's UNK as ATOM, so the snapshots draw it instead of removing it as a ligand."""
    path = make_unk_model(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif", tmp_path / "unk.cif")
    rec, _ = prep.prepare(path, tmp_path / "unk.pdb", frame_st, usalign_exe(), keep_retinal=True)
    st = io.read_structure(rec.path)
    het = {r.name for r in st[0][rec.chain] if r.het_flag == "H"}
    assert "UNK" in {r.name for r in st[0][rec.chain]}
    assert het <= set(io.RETINYL_LYSINE_NAMES)


def test_checks_tsv_writes_integer_columns_as_integers(tmp_path):
    """Every column of ints, not only the query numbers: ``xr156_offset`` came out as
    -35.0 next to a structure without one (the Antarctica project, 2026-12-15)."""
    from types import SimpleNamespace

    import pandas as pd

    from opsinfenster.dock.pipeline import write_outputs

    def q(name, n):
        row = {"query": name, "xr156_query_number": n,
               "xr160_query_number": None if n is None else n + 4,
               "xr156_offset": None if n is None else -35, "score": 0.5, "passed": True}
        return SimpleNamespace(checks=SimpleNamespace(row=lambda: row), poses=pd.DataFrame(),
                               report=pd.DataFrame(), summary=None, clade_calls=None)

    try:
        write_outputs([q("a", 133), q("b", None)], tmp_path)
    except AttributeError:
        pass  # later outputs need a fuller Query; checks.tsv is written first
    text = (tmp_path / "checks.tsv").read_text()
    assert "133\t137\t-35\t0.5\tTrue" in text and ".0\t" not in text
