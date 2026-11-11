"""Where the bundled reference data lives.

The reference data (PLAN.md section 4) is built once and shipped inside the
package as ``opsinfenster/data`` -- in a source checkout and in the wheel alike
(``pyproject.toml`` lists exactly which files the wheel carries). It is never
fetched. ``$OPSINFENSTER_DATA`` overrides the location, for testing a rebuilt set.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

_PKG = Path(__file__).resolve().parent


class DataNotFound(FileNotFoundError):
    pass


@cache
def data_dir() -> Path:
    env = os.environ.get("OPSINFENSTER_DATA")
    d = Path(env) if env else _PKG / "data"
    if not (d / "reference_frame" / "manifest.json").is_file():
        raise DataNotFound(
            f"bundled reference data not found in {d}"
            + ("" if env else " (set OPSINFENSTER_DATA to the directory holding reference_frame/)"))
    return d


def data_path(*parts: str) -> Path:
    p = data_dir().joinpath(*parts)
    if not p.exists():
        raise DataNotFound(f"missing bundled file: {p}")
    return p


def frame_dir() -> Path:
    """The XR (3DDL chain A) reference frame: ligands, box manifest, numbering reference."""
    return data_path("reference_frame")


def af3_models(run: str = "af3_opsinfenster") -> dict[str, Path]:
    """Best AlphaFold 3 model per query of a bundled run: {query name: model path}."""
    best = data_path("af3", run, "best")
    return {p.name.removesuffix("_best"): p / "query_model.cif"
            for p in sorted(best.iterdir()) if (p / "query_model.cif").is_file()}
