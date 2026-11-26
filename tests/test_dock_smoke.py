"""End to end through the ported chain: smina -> poses -> orientation -> winner."""

import pytest
from conftest import smina_exe

from opsinfenster.dock import poses, run, select
from opsinfenster.dock.box import Box


@pytest.mark.slow
@pytest.mark.skipif(smina_exe() is None, reason="smina not found")
def test_zeaxanthin_redocks_into_kin4b8_as_pr_xr(tmp_path, frame, cfg, references, backbone,
                                                  anchor):
    box, _ = Box.from_manifest(frame / "manifest.json")
    out = run.dock(smina_exe(), frame / "8I2Z_A_protein.pdb", frame / "8I2Z_A_K3I.sdf",
                   tmp_path / "zea.sdf", box,
                   run.DockParams(exhaustiveness=8, num_modes=20, seed=123, cpu=2),
                   log=tmp_path / "zea.log")
    scores = poses.score_poses(poses.read_sdf(out), references, backbone, anchor, ligand="ZEA")
    assigned = select.assign_orientations(scores, cfg["selection"]["max_orientation_rmsd"])
    w = select.winner(assigned)
    assert w is not None
    assert w.orientation == "PR/XR"
    assert w.reference == "8I2Z.A"
