"""Find the external programs and report what they enable (PLAN.md section 12).

Nothing here imports an external tool at module level: a missing program
disables the columns that need it rather than breaking the import.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Tool:
    name: str
    path: Path | None
    version: str | None = None
    found_via: str | None = None
    enables: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.path is not None


def _run_version(cmd: list[str], pattern: str | None = None) -> str | None:
    try:
        r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = (r.stdout or "") + (r.stderr or "")
    if pattern:
        m = re.search(pattern, out)
        return m.group(1) if m else None
    line = next((ln.strip() for ln in out.splitlines() if ln.strip()), None)
    return line


def _executable(p: Path | str | None) -> Path | None:
    if p is None:
        return None
    p = Path(p).expanduser()
    return p if p.is_file() and os.access(p, os.X_OK) else None


def find_smina(configured: str | None = None) -> tuple[Path | None, str | None]:
    """smina lives in its own conda prefix (PLAN.md section 12, tier 1b).

    Order: the config value, ``$OPSINFENSTER_SMINA``, ``smina`` on PATH, then a
    sibling ``env-smina`` prefix next to the current one or in the working directory.
    """
    if configured:
        return _executable(configured), "config"
    env = os.environ.get("OPSINFENSTER_SMINA")
    if env:
        return _executable(env), "$OPSINFENSTER_SMINA"
    on_path = shutil.which("smina")
    if on_path:
        return Path(on_path), "PATH"
    for cand in (Path(sys.prefix).parent / "env-smina" / "bin" / "smina",
                 Path.cwd() / "env-smina" / "bin" / "smina"):
        if _executable(cand):
            return cand, "sibling env-smina prefix"
    return None, None


def find_obabel(configured: str | None, smina: Path | None) -> tuple[Path | None, str | None]:
    """Open Babel, which writes the ligand PDBQT the rigid-chain docking needs.

    It ships inside smina's own conda prefix, so look there first: an obabel from
    another install would be a different version against the same input.
    """
    if configured:
        return _executable(configured), "config"
    if smina is not None and _executable(Path(smina).parent / "obabel"):
        return Path(smina).parent / "obabel", "smina prefix"
    return _find_on_path(None, "obabel")


def _find_on_path(configured: str | None, *names: str) -> tuple[Path | None, str | None]:
    if configured:
        return _executable(configured), "config"
    # The interpreter's own prefix first: that is the pinned environment, and
    # without an activated environment PATH may lead to another install entirely.
    for n in names:
        cand = Path(sys.prefix) / "bin" / n
        if _executable(cand):
            return cand, "interpreter prefix"
    for n in names:
        w = shutil.which(n)
        if w:
            return Path(w), "PATH"
    return None, None


def probe(tools_cfg: dict | None = None) -> dict[str, Tool]:
    cfg = tools_cfg or {}
    found: dict[str, Tool] = {}

    p, via = _find_on_path(cfg.get("usalign"), "USalign", "usalign")
    found["usalign"] = Tool(
        "USalign", p, _run_version([str(p), "-h"], r"Version (\d+)") if p else None, via,
        ["numbering (XR/BR positions)", "superposition into the XR frame",
         "TM completeness", "closest reference structure"])

    p, via = find_smina(cfg.get("smina"))
    found["smina"] = Tool(
        "smina", p, _run_version([str(p), "--version"], r"smina (\S+)") if p else None, via,
        ["docking", "orientation classes", "winning carotenoid"])

    p, via = find_obabel(cfg.get("obabel"), found["smina"].path)
    found["obabel"] = Tool(
        "obabel", p, _run_version([str(p), "-V"], r"Open Babel (\S+)") if p else None, via,
        ["the rigid-chain ligand PDBQT (docking)"])

    p, via = _find_on_path(cfg.get("diamond"), "diamond")
    found["diamond"] = Tool(
        "diamond", p, _run_version([str(p), "version"], r"version (\S+)") if p else None, via,
        ["PR-XR clade call"])

    p, via = _find_on_path(cfg.get("fpocket"), "fpocket")
    found["fpocket"] = Tool("fpocket", p, None, via, ["pocket detection (candidate)"])

    try:
        import pymol
        from pymol import cmd

        found["pymol"] = Tool("PyMOL", Path(pymol.__file__), str(cmd.get_version()[0]),
                              "python import", ["fenestration snapshots"])
    except Exception:  # noqa: BLE001 -- any failure means "not available"
        found["pymol"] = Tool("PyMOL", None, None, None, ["fenestration snapshots"])
    return found


def python_versions() -> dict[str, str]:
    import gemmi
    import numpy
    import pandas
    import rdkit

    return {"python": sys.version.split()[0], "gemmi": gemmi.__version__,
            "rdkit": rdkit.__version__, "numpy": numpy.__version__,
            "pandas": pandas.__version__}


def require(tools: dict[str, Tool], key: str) -> Path:
    t = tools[key]
    if not t.ok:
        raise RuntimeError(
            f"{t.name} is required for this step but was not found "
            f"(run `opsinfenster doctor`; it enables: {', '.join(t.enables)})")
    return t.path  # type: ignore[return-value]
