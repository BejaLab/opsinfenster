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
