from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from opsinfenster import config, resources
from opsinfenster.dock import poses

ROOT = Path(__file__).resolve().parents[1]
AF3_REFS = ROOT / "opsinfenster" / "data" / "af3" / "af3_opsinfenster_refs" / "best"
CACHE = ROOT / "cache" / "structures"


@pytest.fixture(scope="session")
def cfg():
    return config.load()


@pytest.fixture(scope="session")
def frame():
    return resources.frame_dir()


@pytest.fixture(scope="session")
def backbone(cfg):
    return poses.Backbone.from_config(cfg["backbone"])


@pytest.fixture(scope="session")
def anchor(cfg):
    return np.array(cfg["anchor"]["xyz"])


@pytest.fixture(scope="session")
def references(frame, backbone, anchor):
    return poses.load_references(frame / "manifest.json", backbone, anchor)


def usalign_exe():
    from opsinfenster import tools

    t = tools.probe()["usalign"]
    return t.path if t.ok else None


needs_usalign = pytest.mark.skipif(usalign_exe() is None, reason="USalign not found")


def needs_file(path: Path):
    return pytest.mark.skipif(not path.exists(), reason=f"{path} not available")


def smina_exe():
    from opsinfenster import tools

    p, _ = tools.find_smina()
    return p or shutil.which("smina")


def obabel_exe():
    from opsinfenster import tools

    p, _ = tools.find_obabel(None, smina_exe())
    return p
