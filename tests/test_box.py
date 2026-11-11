
import numpy as np
import pytest

from opsinfenster.dock import poses
from opsinfenster.dock.box import Box


def _union_xyz(frame):
    mols = poses.read_sdf(frame / "reference_carotenoids.sdf")
    return np.vstack([m.GetConformer().GetPositions() for m in mols])


def test_manifest_box_follows_smina_convention(frame, cfg):
    """The shared box: all distinct reference antennas, padded on all six sides."""
    box, m = Box.from_manifest(frame / "manifest.json")
    xyz = _union_xyz(frame)
    assert len(xyz) == m["n_atoms"]
    assert m["autobox_add"] == cfg["docking"]["autobox_add"]
    rebuilt = Box.around(xyz, m["autobox_add"])
    np.testing.assert_allclose(rebuilt.center, box.center, atol=1e-3)
    np.testing.assert_allclose(rebuilt.size, box.size, atol=1e-3)
    assert len(m["built_from"]) == 8


def test_box_contains_and_args():
    b = Box.around(np.array([[0, 0, 0], [10, 2, 4]]), add=1.0)
    assert b.center == (5.0, 1.0, 2.0)
    assert b.size == (12.0, 4.0, 6.0)
    assert b.contains(np.array([[0, 0, 0], [11, 2, 4], [11.5, 0, 0]])).tolist() == [True, True, False]
    assert b.smina_args()[:2] == ["--center_x", "5.000"]
    assert b.smina_args()[-2:] == ["--size_z", "6.000"]


def test_reference_ligands_inside_manifest_box(frame):
    box, _ = Box.from_manifest(frame / "manifest.json")
    assert box.contains(_union_xyz(frame)).all()


def test_around_rejects_empty():
    with pytest.raises(ValueError):
        Box.around(np.empty((0, 3)), 1.0)
