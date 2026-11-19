"""Is the antenna fenestration open? A channel through the TM5-TM6 wall, in the query's own frame.

``opsinfenster.fenestration`` asks whether a probe can follow the reference antennas'
routes, which are fixed in the XR frame: it needs a good superposition, and of the
nineteen W/F->G opener constructs it read only the seven that sit close to XR as open.
This module asks the same question of the query's own atoms, in a frame built from them,
so the superposition only has to say *which* residues are XR 156, 160 and 204.

**The frame.** The CA atoms of the query residues aligned to **XR 156, 160 and 204**
(TM5, one turn along TM5, TM6 -- the three residues the prior work's
``fenestration.pse`` cut through) define a plane. Its centre ``c`` is their centroid,
``t`` its normal pointing away from the TM core (towards the lipid), ``y`` the direction
CA156 -> CA160 within the plane (along TM5, towards the cytoplasm), and ``x = y x t``,
to the right as seen from the lipid side: a right-handed frame.
Offsets are along ``t``, in A from the plane, positive towards the lipid.

**The channel.** Empty space is where a probe of radius ``r`` fits: clearance >=
``r``, clearance being the distance to the nearest amino-acid atom minus its van der
Waals radius (``fenestration.protein_atoms``: retinal and every other heteroatom out,
as in the route measure). A channel exists at ``r`` when

1. the slab from ``inner`` to ``wall`` holds an empty region that touches both faces,
   passes within ``near_axis`` A of the axis through ``c``, and does not reach the sides
   of the box -- a passage *through* the wall, enclosed by protein; and
2. from that passage's outer face, empty space at the same ``r`` reaches the plane at
   ``outer``, out in the lipid, by any route.

The **radius** is the widest probe for which a channel exists; ``None`` means none at any
probe size scanned. Without the near-axis condition other crevices of the wall count;
without enclosure in the wall a path around the residue that shuts the opening counts
too; and requiring enclosure all the way out instead of only through the wall makes the
answer depend on exactly where the protein's lipid face lies (an ``outer`` face at 3.0
A loses AAP5-XR, at 3.5 A twelve binders).

The radius is found by scanning down from the widest probe, not by bisection: whether a
channel exists is not monotonic in ``r``, since below some size the passage connects
sideways through cracks and stops counting as enclosed.

**What it measures** (``scripts/measure_fenestration.py``, 2026-11-18, the 66 structures
of ``fenestration_calibration.tsv``; see the ``channel`` section of the config for the
numbers and the gate threshold). The wall depth is not critical: with ``wall`` anywhere
from 2.0 to 2.75 A every binder has a channel of at least 1.80 A and no closed structure
one wider than 1.30 A. The three closed structures with a channel (ASR, Kin4B8 G153F,
VsPR) have none that stays enclosed out to 3 A, so theirs most likely leaves the wall
sideways, around the residue that shuts the opening (not traced) -- an opening of a kind,
but not the one an antenna binds through.

``at`` is the tightest point of the passage through the wall, found along the path that
keeps the most clearance (a maximin path, approximated by a shortest path with edges
weighted against narrow voxels), and ``lining`` the atom nearest it.
"""

from __future__ import annotations

from dataclasses import dataclass

import gemmi
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from opsinfenster import fenestration

COARSE, FINE = 0.05, 0.01        # A, the radius scan


@dataclass(frozen=True)
class Frame:
    """The plane of three CA atoms, as an orthonormal frame (module docstring)."""

    centre: np.ndarray
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    residues: tuple[str, ...]     # the query residues the CAs belong to, e.g. ("G153", ...)

    def to_local(self, xyz: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz) - self.centre) @ np.column_stack([self.x, self.y, self.t])

    def to_model(self, local: np.ndarray) -> np.ndarray:
        return self.centre + np.asarray(local) @ np.vstack([self.x, self.y, self.t])


@dataclass(frozen=True)
class Channel:
    radius: float | None                       # A, widest probe through; None: no channel
    at: tuple[float, float, float] | None      # tightest point in the wall, model coords
    offset: float | None                       # its offset along t, A from the CA plane
    lining: str | None                         # the atom nearest that point
    frame: Frame

    def is_open(self, min_radius: float) -> bool:
        return self.radius is not None and self.radius >= min_radius


def frame_of(st: gemmi.Structure, chain: str, mapping: dict, positions) -> Frame:
    """The CA frame of the query residues aligned to ``positions`` (XR numbers).

    ``mapping`` is ``Alignment.mapping()``: XR number -> aligned query residue. Raises
    ``KeyError`` naming the XR positions that have no aligned residue or no CA.
    """
    res = {(r.seqid.num, r.seqid.icode): r for r in st[0][chain]}
    ca, labels, missing = [], [], []
    for p in positions:
        q = mapping.get(int(p))
        r = res.get((q.num, q.icode)) if q is not None else None
        at = r.find_atom("CA", "*") if r is not None else None
        if at is None:
            missing.append(int(p))
            continue
        ca.append(np.array(at.pos.tolist()))
        labels.append(q.label())
    if missing:
        raise KeyError(f"no CA aligned to XR {', '.join(map(str, missing))}")
    a, b, c3 = ca
    centre = (a + b + c3) / 3
    n = np.cross(b - a, c3 - a)
    n /= np.linalg.norm(n)
    core = np.array([r.find_atom("CA", "*").pos.tolist() for r in st[0][chain]
                     if r.find_atom("CA", "*") is not None]).mean(axis=0)
    if (centre - core) @ n < 0:          # t points away from the TM core, to the lipid
        n = -n
    y = (b - a) - ((b - a) @ n) * n
    y /= np.linalg.norm(y)
    return Frame(centre, np.cross(y, n), y, n, tuple(labels))


def _sides(lab: np.ndarray) -> set:
    return (set(np.unique(lab[0])) | set(np.unique(lab[-1]))
            | set(np.unique(lab[:, 0])) | set(np.unique(lab[:, -1])))


class _Grid:
    """Clearance on a box in the frame: x, y in [-half, half], t in [inner, outer]."""

    def __init__(self, local_xyz, rad, cfg):
        h = float(cfg["grid"])
        half = float(cfg["half_width"])
        self.inner, self.outer = float(cfg["inner"]), float(cfg["outer"])
        ax = np.arange(-half, half + 1e-9, h)
        tz = np.arange(self.inner, self.outer + 1e-9, h)
        self.X, self.Y, self.T = np.meshgrid(ax, ax, tz, indexing="ij")
        pts = np.stack([self.X, self.Y, self.T], axis=-1).reshape(-1, 3)
        self.tree = cKDTree(local_xyz)
        d, i = self.tree.query(pts, k=16)
        self.C = np.min(d - rad[i], axis=1).reshape(self.X.shape)
        self.w = int(round((float(cfg["wall"]) - self.inner) / h)) + 1   # layers to the wall
        self.axial = np.hypot(self.X[..., :self.w], self.Y[..., :self.w]) <= float(cfg["near_axis"])

    def passage(self, r: float) -> np.ndarray | None:
        """The through-wall passage at probe ``r`` that also reaches the lipid, or None."""
        lab, n = ndimage.label(self.C[..., :self.w] >= r)
        if n == 0:
            return None
        ids = ((set(np.unique(lab[..., 0])) & set(np.unique(lab[..., -1]))
                & set(np.unique(lab[self.axial]))) - _sides(lab) - {0})
        if not ids:
            return None
        through = np.isin(lab, list(ids))
        lab2, _ = ndimage.label(self.C[..., self.w - 1:] >= r)
        out = (set(np.unique(lab2[..., 0][through[..., -1]]))
               & set(np.unique(lab2[..., -1]))) - {0}
        if not out:
            return None
        # keep only the passages whose outer face leads out
        top = np.isin(lab2[..., 0], list(out)) & through[..., -1]
        keep = set(np.unique(lab[..., -1][top])) - {0}
        return np.isin(lab, list(keep))

    def widest(self, lo: float) -> float | None:
        hi = float(self.C[..., :self.w][self.axial].max())
        found = None
        for r in np.arange(np.floor(hi / COARSE) * COARSE, lo - 1e-9, -COARSE):
            if self.passage(r) is not None:
                found = r
                break
        if found is None:
            return None
        for r in np.arange(found + COARSE - FINE, found - 1e-9, -FINE):
            if self.passage(r) is not None:
                return float(round(r, 2))
        return float(round(found, 2))

    def tightest(self, region: np.ndarray, r: float) -> tuple[int, int, int]:
        """The narrowest voxel on the roomiest path from the pocket face to the wall face."""
        idx = -np.ones(region.shape, dtype=np.int64)
        flat = np.flatnonzero(region)
        idx.flat[flat] = np.arange(len(flat))
        c = self.C[..., :self.w].ravel()[flat]
        rows, cols, wts = [], [], []
        for axis in range(3):
            a = np.moveaxis(idx, axis, 0)
            u, v = a[:-1].ravel(), a[1:].ravel()
            k = (u >= 0) & (v >= 0)
            u, v = u[k], v[k]
            rows.append(u)
            cols.append(v)
            wts.append(1.0 / (np.minimum(c[u], c[v]) - r + 0.05))
        g = sparse.coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(len(flat), len(flat))).tocsr()
        src = idx[..., 0][region[..., 0]]
        dst = idx[..., -1][region[..., -1]]
        dist, pred, _ = dijkstra(g, directed=False, indices=src, min_only=True,
                              return_predecessors=True)
        end = dst[np.argmin(dist[dst])]
        path = [end]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        k = min(path, key=lambda j: c[j])
        return np.unravel_index(flat[k], region.shape)


def measure(st: gemmi.Structure, chain: str, mapping: dict, cfg: dict) -> Channel:
    """The channel of the module docstring. ``cfg`` is the config's ``channel`` section."""
    frame = frame_of(st, chain, mapping, cfg["positions"])
    xyz, rad, label = fenestration.protein_atoms(st, chain)
    grid = _Grid(frame.to_local(xyz), rad, cfg)
    r = grid.widest(float(cfg["min_probe"]))
    if r is None:
        return Channel(None, None, None, None, frame)
    region = grid.passage(r)
    v = grid.tightest(region, r)
    local = np.array([grid.X[v], grid.Y[v], grid.T[v]])
    _, j = grid.tree.query(local, k=16)
    near = j[np.argmin(np.linalg.norm(frame.to_local(xyz[j]) - local, axis=1) - rad[j])]
    at = tuple(float(u) for u in frame.to_model(local))
    return Channel(r, at, float(local[2]), label[int(near)], frame)
