"""smina as a subprocess (replaces the prior work's gnina rule).

smina is a fork of AutoDock Vina 1.1.2 and gnina a fork of smina, so the flags
carry over unchanged. smina writes ``minimizedAffinity`` into each pose -- the
key the ranking uses -- and none of gnina's CNN properties, which the prior work
recorded but never ranked on (PLAN.md section 6).
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from opsinfenster.dock.box import Box


@dataclass(frozen=True)
class DockParams:
    exhaustiveness: int = 16
    num_modes: int = 20
    seed: int = 123
    cpu: int | None = None

    @classmethod
    def from_config(cls, docking: dict) -> DockParams:
        return cls(int(docking["exhaustiveness"]), int(docking["num_modes"]),
                   int(docking["seed"]),
                   None if docking.get("cpu") is None else int(docking["cpu"]))


def smina_command(exe: Path | str, receptor: Path, ligand: Path, out: Path, box: Box,
                  params: DockParams, extra: Sequence[str] = ()) -> list[str]:
    """The command line. ``extra`` carries per-receptor flags, which in practice means
    ``--flexres`` from ``dock.flex``: it belongs to the receptor, not to the parameters,
    so it is passed in rather than read from the config here."""
    cmd = [str(exe), "-r", str(receptor), "-l", str(ligand), "-o", str(out),
           *box.smina_args(),
           "--exhaustiveness", str(params.exhaustiveness),
           "--num_modes", str(params.num_modes),
           "--seed", str(params.seed)]
    if params.cpu is not None:
        cmd += ["--cpu", str(params.cpu)]
    return cmd + [str(x) for x in extra]


def dock(exe: Path | str, receptor: Path, ligand: Path, out: Path, box: Box,
         params: DockParams, log: Path | None = None,
         extra: Sequence[str] = ()) -> Path:
    """Dock one ligand into one receptor; poses go to ``out`` (SDF), smina's output to ``log``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = smina_command(exe, receptor, ligand, out, box, params, extra)
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if log is not None:
        log.write_text(" ".join(cmd) + "\n\n" + r.stdout + r.stderr)
    if r.returncode != 0 or not out.is_file():
        raise RuntimeError(f"smina failed ({r.returncode}) on {receptor.name} + {ligand.name}: "
                           f"{r.stderr.strip()[-500:]}")
    return out
