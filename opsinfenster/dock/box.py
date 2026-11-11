"""The shared docking box (port of make_gnina_box.py, without PyMOL).

**Convention.** smina's ``--autobox_add`` pads *every one of the six sides*
("default +4 on all six sides", ``smina --help``), so a box built from a ligand
set has ``size = extent + 2 * add``. The prior work ran gnina with
``--autobox_ligand ... --autobox_add 5`` and therefore docked in exactly that box.
``make_gnina_box.py`` and ``scripts/build_reference_frame.py`` instead add the
buffer once in total (``size = extent + add``), so the box recorded in
``opsinfenster/data/reference_frame/manifest.json`` is 5 A smaller per axis than the one the
prior docking used. This module follows smina; ``Box.from_manifest`` reads the
manifest's numbers as they are and says which convention produced them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Box:
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    @classmethod
    def around(cls, xyz: np.ndarray, add: float) -> Box:
        """smina's autobox: the extent of ``xyz`` padded by ``add`` on all six sides."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
            raise ValueError("need an (n, 3) coordinate array")
        lo, hi = xyz.min(0), xyz.max(0)
        return cls(tuple((lo + hi) / 2), tuple(hi - lo + 2 * add))

    @classmethod
    def from_manifest(cls, path: Path) -> tuple[Box, dict]:
        m = json.loads(Path(path).read_text())["box"]
        return cls(tuple(m["center"]), tuple(m["size"])), m

    @property
    def lo(self) -> np.ndarray:
        return np.array(self.center) - np.array(self.size) / 2

    @property
    def hi(self) -> np.ndarray:
        return np.array(self.center) + np.array(self.size) / 2

    def contains(self, xyz: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Per-point: inside the box shrunk by ``margin`` on every side."""
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        return np.all((xyz >= self.lo + margin) & (xyz <= self.hi - margin), axis=1)

    def smina_args(self) -> list[str]:
        args = []
        for axis, c in zip("xyz", self.center):
            args += [f"--center_{axis}", f"{c:.3f}"]
        for axis, s in zip("xyz", self.size):
            args += [f"--size_{axis}", f"{s:.3f}"]
        return args
