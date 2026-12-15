"""Where the reference data live.

They come in two parts. The small curated files -- the tables and YAML, the XR reference
frame, the carotenoid panel, the shape maps -- are in git and ship inside the package as
``opsinfenster/data``. The large ones -- the atlas clade representative set, the
AlphaFold 3 models and the PyMOL session the frame was built from -- are a release asset
of the repository, pinned by tag and sha256 in ``data/release.json``;
``opsinfenster fetch-data`` downloads it once and unpacks it into
``<env>/share/opsinfenster/<tag>/``. Nothing is fetched at run time.

A file is looked up in the package's data directory first, then in the fetched one, so a
source checkout that has rebuilt a file uses its own copy. ``$OPSINFENSTER_DATA`` takes
the package directory's place, for testing a rebuilt set.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from functools import cache
from pathlib import Path

_PKG = Path(__file__).resolve().parent
RELEASE = "release.json"


class DataNotFound(FileNotFoundError):
    pass


class DataMismatch(ValueError):
    """The release asset is not the one ``data/release.json`` pins."""


@cache
def data_dir() -> Path:
    """The curated part, shipped with the package (or ``$OPSINFENSTER_DATA``)."""
    env = os.environ.get("OPSINFENSTER_DATA")
    d = Path(env) if env else _PKG / "data"
    if not (d / "reference_frame" / "manifest.json").is_file():
        raise DataNotFound(
            f"bundled reference data not found in {d}"
            + ("" if env else " (set OPSINFENSTER_DATA to the directory holding reference_frame/)"))
    return d


@cache
def release() -> dict:
    """The pinned release asset: repo, tag, asset, sha256, bytes."""
    return json.loads((_PKG / "data" / RELEASE).read_text())


def release_url(rel: dict | None = None) -> str:
    rel = rel or release()
    return f"https://github.com/{rel['repo']}/releases/download/{rel['tag']}/{rel['asset']}"


def fetched_dir() -> Path:
    """Where ``fetch-data`` puts the pinned release asset; it may not exist yet."""
    return Path(sys.prefix) / "share" / "opsinfenster" / release()["tag"]


def data_path(*parts: str) -> Path:
    roots = (data_dir(), fetched_dir())
    for root in roots:
        p = root.joinpath(*parts)
        if p.exists():
            return p
    hint = ("" if fetched_dir().is_dir() else
            f"; the release data {release()['tag']} are not installed: "
            "run `opsinfenster fetch-data`")
    raise DataNotFound(f"missing data file {Path(*parts)} in {' or '.join(map(str, roots))}"
                       + hint)


def frame_dir() -> Path:
    """The XR (3DDL chain A) reference frame: ligands, box manifest, numbering reference."""
    return data_path("reference_frame")


def af3_models(run: str = "af3_opsinfenster") -> dict[str, Path]:
    """Best AlphaFold 3 model per query of a bundled run: {query name: model path}."""
    best = data_path("af3", run, "best")
    return {p.name.removesuffix("_best"): p / "query_model.cif"
            for p in sorted(best.iterdir()) if (p / "query_model.cif").is_file()}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, to: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as r, to.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def fetch_data(source: str | Path | None = None, force: bool = False) -> Path:
    """Install the pinned release asset into ``fetched_dir()`` and return that directory.

    ``source`` is the tarball's URL or a local copy of it (for a machine without
    internet); by default it is downloaded from the repository's release. Either way its
    sha256 must be the pinned one. The tarball is unpacked next to the destination and
    renamed into place, so a present directory is a complete one.
    """
    rel, dest = release(), fetched_dir()
    if dest.is_dir() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fetch-") as tmp:
        tmp = Path(tmp)
        src = str(source) if source is not None else release_url(rel)
        if src.startswith(("https://", "http://")):
            tarball = tmp / rel["asset"]
            _download(src, tarball)
        else:
            tarball = Path(src)
        digest = _sha256(tarball)
        if digest != rel["sha256"]:
            raise DataMismatch(f"{src}: sha256 {digest}, but {rel['tag']} pins {rel['sha256']}")
        out = tmp / "data"
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(out, filter="data")
        (out / ".sha256").write_text(digest + "\n")
        if dest.exists():
            shutil.rmtree(dest)
        out.rename(dest)
    return dest
