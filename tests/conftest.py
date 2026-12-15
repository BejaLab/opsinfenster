from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from opsinfenster import config, resources
from opsinfenster.dock import poses

ROOT = Path(__file__).resolve().parents[1]
try:
    AF3_REFS = resources.data_path("af3", "af3_opsinfenster_refs", "best")
except resources.DataNotFound:  # the release data are not installed: needs_file skips
    AF3_REFS = resources.fetched_dir() / "af3" / "af3_opsinfenster_refs" / "best"
CACHE = ROOT / "cache" / "structures"


# The clade call builds its DIAMOND databases into a user cache. Point it at the
# repository's own (git-ignored) cache unless the environment says otherwise, so a test
# run never writes to the home directory and a rerun reuses the databases it built.
os.environ.setdefault("OPSINFENSTER_CACHE", str(ROOT / "cache" / "opsinfenster"))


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


def diamond_exe():
    from opsinfenster import tools

    t = tools.probe()["diamond"]
    return t.path if t.ok else None


def has_clade_set():
    try:
        resources.data_path("clade_representatives.faa.gz")
    except resources.DataNotFound:
        return False
    return True


needs_diamond = pytest.mark.skipif(diamond_exe() is None or not has_clade_set(),
                                   reason="DIAMOND or the bundled clade set not found")


def needs_file(path: Path):
    return pytest.mark.skipif(not path.exists(), reason=f"{path} not available")


def make_unk_model(src: Path, dst: Path, unk=frozenset(range(8, 26)) | {100}) -> Path:
    """Copy of an AlphaFold 3 model with ``unk`` residues as UNK HETATM (backbone and CB
    only), the way AlphaFold 3 writes the X of its input sequence."""
    import gemmi
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    ch = st[0]["A"]
    for res in ch:
        if res.seqid.num in unk:
            res.name = "UNK"
            res.het_flag = "H"
            for j in reversed(range(len(res))):
                if res[j].name not in ("N", "CA", "C", "O", "CB"):
                    del res[j]
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer:
            ent.full_sequence = [r.name for r in ch]
    st.make_mmcif_document().write_file(str(dst))
    return dst


def smina_exe():
    from opsinfenster import tools

    p, _ = tools.find_smina()
    return p or shutil.which("smina")


def obabel_exe():
    from opsinfenster import tools

    p, _ = tools.find_obabel(None, smina_exe())
    return p
