import json

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from opsinfenster.dock import poses, select


def test_references_load(references):
    classes = {r.name: r.orientation_class for r in references}
    assert classes["8I2Z.A"] == "PR/XR"
    assert classes["9JOW.A"] == "NQ"
    assert all(r.xyz.shape == (32, 3) for r in references)
    assert len(references) == 8                      # the duplicate HeimdallR1_Fuco is skipped
    assert sum(c == "NQ" for c in classes.values()) == 1


def _ref_mol(frame, name):
    entry = json.loads((frame / "manifest.json").read_text())["references"][name]
    return poses.read_sdf(frame / entry["ligand_sdf"])[0]


def test_self_score_is_zero(frame, references, backbone, anchor):
    df = poses.score_poses([_ref_mol(frame, "8I2Z.A")], references, backbone, anchor)
    row = df[df.reference == "8I2Z.A"].iloc[0]
    assert row.core_rmsd == pytest.approx(0, abs=1e-6)
    assert row.backbone_rmsd == pytest.approx(0, abs=1e-6)


def test_atom_order_does_not_matter(frame, references, backbone, anchor):
    """Ring A is chosen by the anchor, so renumbering the atoms changes nothing."""
    mol = _ref_mol(frame, "HeimdallR1_Luteo")
    order = list(range(mol.GetNumAtoms()))[::-1]
    shuffled = poses._prepare(Chem.RenumberAtoms(mol, order))
    a = poses.score_poses([mol], references, backbone, anchor)
    b = poses.score_poses([shuffled], references, backbone, anchor)
    np.testing.assert_allclose(a.backbone_rmsd, b.backbone_rmsd, atol=1e-9)


def test_reference_ligands_assign_to_their_own_class(frame, references, backbone, anchor, cfg):
    cut = cfg["selection"]["max_orientation_rmsd"]
    m = json.loads((frame / "manifest.json").read_text())["references"]
    for name, entry in m.items():
        df = poses.score_poses([_ref_mol(frame, name)], references, backbone, anchor, ligand=name)
        a = select.assign_orientations(df, cut).iloc[0]
        assert a.orientation == entry["orientation_class"], name


def test_classes_separate_on_backbone_not_core(frame, references, backbone, anchor, cfg):
    """The measurement behind using the whole backbone for the orientation call."""
    df = poses.score_poses([_ref_mol(frame, "9JOW.A")], references, backbone, anchor)
    other = df[df.orientation_class == "PR/XR"]
    assert other.core_rmsd.min() < cfg["selection"]["max_core_rmsd"]        # core: ambiguous
    assert other.backbone_rmsd.min() > 2 * cfg["selection"]["max_orientation_rmsd"]


def _scores():
    rows = []
    for lig, pose, ref, cls, rmsd, core, aff, anc in [
        ("ZEA", 1, "r1", "PR/XR", 1.0, 1.0, -9.0, 7.0),
        ("ZEA", 1, "r2", "NQ", 8.0, 3.0, -9.0, 7.0),
        ("ZEA", 2, "r1", "PR/XR", 9.0, 5.0, -11.0, 3.0),
        ("ZEA", 2, "r2", "NQ", 2.0, 4.0, -11.0, 3.0),
        ("BCR", 1, "r1", "PR/XR", 6.0, 6.0, -12.0, 9.0),
        ("BCR", 1, "r2", "NQ", 7.0, 7.0, -12.0, 9.0),
    ]:
        rows.append({"ligand": lig, "pose": pose, "reference": ref, "orientation_class": cls,
                         "backbone_rmsd": rmsd, "core_rmsd": core, "minimizedAffinity": aff,
                         "anchor_dist": anc})
    return pd.DataFrame(rows)


def test_assign_and_winner():
    a = select.assign_orientations(_scores(), max_rmsd=3.9)
    got = {(r.ligand, r.pose): r.orientation for r in a.itertuples()}
    assert got == {("ZEA", 1): "PR/XR", ("ZEA", 2): "NQ", ("BCR", 1): None}

    # best affinity among the poses that fit an orientation; unassigned poses excluded
    w = select.winner(a)
    assert (w.ligand, w.pose, w.orientation) == ("ZEA", 2, "NQ")
    assert select.winner(a[a.ligand == "BCR"]) is None


def test_class_report_lists_every_reachable_class():
    a = select.assign_orientations(_scores(), max_rmsd=3.9)
    rep = select.class_report(a)
    # both classes are reachable here: ZEA pose 1 is PR/XR, pose 2 is NQ
    assert list(rep.orientation) == ["NQ", "PR/XR"]          # best affinity first
    assert rep.delta.iloc[0] == 0.0
    assert rep.delta.iloc[1] == pytest.approx(2.0)           # -9.0 vs -11.0
    assert list(rep.n_poses) == [1, 1]


def test_call_summary_will_not_claim_a_small_gap():
    a = select.assign_orientations(_scores(), max_rmsd=3.9)
    rep = select.class_report(a)
    assert select.call_summary(rep, min_margin=1.5)["separated"] is True
    # the same 2.0 gap is not evidence if the noise floor is higher than it
    loose = select.call_summary(rep, min_margin=3.0)
    assert loose["separated"] is False
    assert loose["plausible"] == ["NQ", "PR/XR"]             # both still reported


def test_call_summary_single_class_is_not_a_comparison():
    """One class reached means the other was never sampled, not that it lost."""
    a = select.assign_orientations(_scores(), max_rmsd=3.9)
    rep = select.class_report(a[a.pose == 1])                # PR/XR only
    assert list(rep.orientation) == ["PR/XR"]
    s = select.call_summary(rep)
    assert s["top"] == "PR/XR" and s["margin"] is None and s["separated"] is False


def test_class_report_empty_when_nothing_is_assigned():
    a = select.assign_orientations(_scores(), max_rmsd=3.9)
    rep = select.class_report(a[a.ligand == "BCR"])          # BCR matches nothing
    assert rep.empty
    assert select.call_summary(rep)["plausible"] == []


def test_prior_tiers_keep_the_ligand_column():
    """The prior script lost 'Ligand' under pandas >= 3 (groupby.apply)."""
    out = select.prior_tiers(_scores(), max_core_rmsd=3.2, max_anchor_dist=4.79)
    assert "ligand" in out.columns
    assert set(out.ligand) == {"ZEA"}                  # BCR passes neither tier
    assert out.tier.unique().tolist() == [1]
    assert out.iloc[0].core_rmsd == 1.0


# --- interior chain geometry: no cis between the two extreme chain methyls ------------

def test_span_torsions_cover_the_interior_only(references, backbone, anchor, frame):
    """The stretch measured runs C9 to C9' and leaves the ring joints out of it.

    The joints are where a real carotenoid legitimately turns -- 6-s-cis is the normal
    ring conformation and the references sit at 37-83 deg there -- so including them
    would reject the very geometries the envelope was calibrated on.
    """
    mol = poses.read_sdf(frame / "3DDL_A_SXN.sdf")[0]
    match, _ = poses.backbone_match(mol, backbone.pattern(), anchor)
    xyz = mol.GetConformer().GetPositions()[list(match)]
    t = poses.span_torsions(xyz, backbone)
    assert len(t) == 11                       # C9..C9' inclusive, all four atoms inside
    assert np.abs(t).min() > 150.0            # salinixanthin is trans throughout it
    # the ring joint C5-C6-C7-C8 is at 83 deg and is deliberately not in the span
    names = [n for n in poses.MAIN_CHAIN if n in backbone.atom_names]
    assert names[: names.index("C9")] == ["C5", "C6", "C7", "C8"]


def test_a_cis_pose_is_left_unassigned():
    """A pose with an interior cis bond is dropped however well it scores or fits."""
    df = _scores()
    df["span_min_trans"] = 175.0
    cis = df["ligand"].eq("ZEA") & df["pose"].eq(1)
    df.loc[cis, "span_min_trans"] = 60.0      # one torsion on the cis side

    kept = select.assign_orientations(df, max_rmsd=3.9, min_span_trans=90.0)
    got = {(r.ligand, r.pose): r.orientation for r in kept.itertuples()}
    assert got == {("ZEA", 1): None, ("ZEA", 2): "NQ", ("BCR", 1): None}
    # the row survives and carries the measurement that rejected it
    row = kept[(kept.ligand == "ZEA") & (kept.pose == 1)].iloc[0]
    assert row["span_min_trans"] == 60.0

    # and without the cutoff nothing changes, so old runs re-score as before
    before = select.assign_orientations(df, max_rmsd=3.9)
    assert before[before.ligand.eq("ZEA") & before.pose.eq(1)].iloc[0]["orientation"] == "PR/XR"


def test_poses_without_the_measurement_are_not_rejected():
    """A table from a run predating the check has no column; it must still assign."""
    a = select.assign_orientations(_scores(), max_rmsd=3.9, min_span_trans=90.0)
    assert a[a.ligand.eq("ZEA") & a.pose.eq(1)].iloc[0]["orientation"] == "PR/XR"


# --- flexible side chains -------------------------------------------------------------

def test_flex_refuses_a_crystal_b_factor_column(tmp_path):
    """A crystal's B-factors are not pLDDT and run the other way.

    This gates the ``max_plddt`` route only -- without an AlphaFold confidences file
    beside the input a low B-factor means a *well*-ordered atom, and releasing side
    chains on that basis would be exactly backwards. The ``positions`` route reads no
    B-factors and so is unaffected.
    """
    from opsinfenster.dock import flex
    assert not flex.has_plddt(None)
    assert not flex.has_plddt(tmp_path / "some_crystal.cif")
    (tmp_path / "query_confidences.json").write_text("{}")
    assert flex.has_plddt(tmp_path / "query_model.cif")


def test_flex_smina_args_are_empty_when_nothing_is_released():
    """A rigid receptor must produce no flag at all, not an empty --flexres."""
    from opsinfenster.dock import flex
    assert flex.smina_args([]) == []
    r = flex.Flexible(214, "PHE", "A", "TM6", 198, 76.2, 7, 0.68, "plddt")
    assert flex.smina_args([r]) == ["--flexres", "A:214"]
    assert r.flexres() == "A:214"


def test_flex_picks_the_psxr_side_chain_the_crystal_points_away(cfg):
    """The case the feature exists for, end to end on real data.

    psXR's AF3 model puts PHE214 at chi1 -71 with its ring 0.68 A into the lutein of
    9WFA, where the crystal has the same residue at chi1 -177 and 3.55 A clear -- and
    its CA moves only 0.13 A between the two, so the error is the rotamer alone and
    ``--flexres`` is the right instrument. It aligns to XR 198, which is why that
    position is in ``flex.positions``; the route is the position, not the pLDDT.
    """
    from pathlib import Path

    from opsinfenster import resources, tools
    from opsinfenster.dock import flex, pipeline, prep
    rec = Path("analysis/exp_model_retinal/receptors/psXR__model__psXR__ret+.pdb")
    src = resources.af3_models("af3_opsinfenster_refs").get("psXR")
    if not rec.is_file() or src is None:
        import pytest
        pytest.skip("the psXR model/receptor pair is not in this checkout")
    data = pipeline.FrameData.load(cfg)
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    import tempfile
    td = Path(tempfile.mkdtemp())
    _, aln = prep.prepare(src, td / "psXR.pdb", data.frame, usalign,
                          keep_retinal=bool(cfg["docking"]["keep_retinal"]))
    picked, why = flex.pick(rec, "A", aln, data.box, data.spans, cfg, source=src)
    assert why is None, why
    got = {r.num: r for r in picked}
    assert 214 in got, f"PHE214 was not released: {sorted(got)}"
    f = got[214]
    assert (f.name, f.helix, f.xr) == ("PHE", "TM6", 198)
    assert f.atoms_in_box > 0
    assert "position" in f.why, f"released for the wrong reason: {f.why}"
    assert all(r.helix in ("TM5", "TM6") for r in picked)
    assert all(r.xr in cfg["flex"]["positions"] for r in picked), \
        f"something outside flex.positions was released: {[(r.num, r.xr) for r in picked]}"


def test_flex_plddt_route_is_off_by_default(cfg):
    """pLDDT must not select anything unless explicitly switched back on.

    Measured 2026-11-17 over the 20 double openers: of the 125 in-box side chains that
    overlap a reference antenna, exactly one scores under 80, and pLDDT ranks against
    intrusion depth at -0.18 -- the wrong sign. The knob stays, the default does not.
    """
    assert cfg["flex"]["max_plddt"] is None
    assert cfg["flex"]["max_clearance"] is None
    assert cfg["flex"]["positions"] == [153, 157, 198]


def test_flex_releases_nothing_when_every_route_is_off(cfg):
    """With no route enabled the answer is an empty list and a reason, never a guess."""
    import copy
    from pathlib import Path

    from opsinfenster.dock import flex
    c = copy.deepcopy(cfg)
    c["flex"]["positions"] = []
    picked, why = flex.pick(Path("nonexistent.pdb"), "A", None, None, {}, c)
    assert picked == [] and why and "no flex route" in why
    assert len(picked) <= int(cfg["flex"]["max_residues"])
