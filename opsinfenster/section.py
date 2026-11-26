"""The shape of the fenestration: its cross-section in the CA plane, as an outline (PLAN.md section 9).

``opsinfenster.channel`` answers whether the fenestration is open. This module describes
**what shape** the opening has, for the exploratory map of section 9. It runs only on
structures that pass the gate; for a shut one there is nothing to draw.

**Where.** In the query's own CA frame (``channel.frame_of``: XR 156, 160 and 204), in
the plane of the three CAs (t = 0). Everything below is in that frame's x and y, in A:
y runs along TM5 from CA156 to CA160, x to the right as seen from the lipid.

**The region.** The space a probe of radius ``probe`` (1.2 A) can fill: the points within
``probe`` of a probe centre that clears every amino-acid atom (the same atoms and radii
as the channel), cut at t = 0. At that probe the opening reads as the dumbbell seen in
PyMOL: a lower lobe around the axis, an upper lobe along TM5 and a waist between them.
Of the pieces in the plane, the one holding ``lower_centre`` is taken (or the nearest
piece, if that point is in the protein and the piece is within ``seed_tolerance``).

**The exit appendix.** In some structures the plane also catches the start of the exit
towards the lipid, a bulb attached to the upper lobe at its upper left. It belongs to the
exit, not to the cross-section, and it would inflate the area and pull the outline. It is
removed by position, not by width: in the quadrant to the upper left of ``upper_centre``
(x below and y above it), only what a disc of radius ``exit_cut`` (1.0 A) coming from the
body of the dumbbell can sweep is kept; elsewhere nothing is cut.

A cut by width alone cannot do this: the waist of the slimmest dumbbell measured (half
width 0.90 A) is barely wider than the necks of the bulbs (0.81-0.87 A), so any width
that removes the bulbs also cuts that dumbbell in two. The quadrant puts the cut where
the exit is. 1.0 A removes every bulb seen and leaves
every binder within 0.1 A2; at 1.2 A the disc no longer fits the slimmest upper lobe, and
from 1.4 A it eats ordinary upper lobes (2026-11-19, the gated best models).

**Open.** A region that still reaches ``open_radius`` from the axis after the cut leaks
out of the box in the plane and has no outline.

**Landmarks.** ``landmarks`` points spaced evenly by arc length along the outline,
anticlockwise, starting where the ray +y from the outline's centroid meets it; the
start is then slid along the outline to match a consensus (``slide``). No Procrustes
superposition: the CA frame already fixes position and orientation, and size is part of
the shape.

The two centres are the deepest points of the two lobes, averaged over the AlphaFold 3
best models of the twelve antenna binders (2026-11-19). They are fixed for every
structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import contourpy
import gemmi
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from opsinfenster import channel, fenestration

SLIDE = np.linspace(-0.25, 0.25, 51)     # candidate start shifts, fractions of the perimeter


@dataclass(frozen=True)
class Section:
    status: str                      # "closed" (has an outline), "open" or "no region"
    area: float | None               # A2, of the region after the cut
    removed: float | None            # A2, cut away as the exit appendix
    outline: np.ndarray | None       # (n, 2) closed polyline in the frame's x, y
    mask: np.ndarray | None          # the region on the grid, indexed [x, y]
    frame: channel.Frame

    @property
    def closed(self) -> bool:
        return self.status == "closed"


class _Plane:
    """The square grid of the plane: x, y in [-half, half] at step ``grid``."""

    def __init__(self, cfg: dict):
        self.h = float(cfg["grid"])
        self.half = float(cfg["half_width"])
        self.ax = np.arange(-self.half, self.half + 1e-9, self.h)
        self.X, self.Y = np.meshgrid(self.ax, self.ax, indexing="ij")

    def index(self, xy) -> tuple[int, int]:
        return tuple(round((float(v) + self.half) / self.h) for v in xy)


def region(local_xyz: np.ndarray, rad: np.ndarray, plane: _Plane, probe: float
           ) -> np.ndarray:
    """Where a probe of radius ``probe`` reaches, at t = 0 (module docstring)."""
    h = plane.h
    tz = np.arange(-probe - 3 * h, probe + 3 * h + 1e-9, h)
    tz -= tz[np.argmin(np.abs(tz))]                       # put a layer exactly at t = 0
    X, Y, T = np.meshgrid(plane.ax, plane.ax, tz, indexing="ij")
    d, i = cKDTree(local_xyz).query(np.stack([X, Y, T], axis=-1).reshape(-1, 3), k=16)
    clear = np.min(d - rad[i], axis=1).reshape(X.shape) >= probe
    reach = ndimage.distance_transform_edt(~clear, sampling=h)
    return reach[..., int(np.argmin(np.abs(tz)))] <= probe


def piece(space: np.ndarray, plane: _Plane, at, tolerance: float) -> np.ndarray | None:
    """The connected piece of ``space`` holding ``at``, or the nearest within ``tolerance``."""
    lab, _ = ndimage.label(space)
    k = plane.index(at)
    if lab[k] == 0:
        dist, idx = ndimage.distance_transform_edt(~space, sampling=plane.h,
                                                   return_indices=True)
        if dist[k] > tolerance:
            return None
        k = (idx[0][k], idx[1][k])
    return lab == lab[k]


def cut_exit(mask: np.ndarray, plane: _Plane, lower, upper, radius: float) -> np.ndarray:
    """Remove the exit appendix: the 1.0 A sweep in the upper-left quadrant (docstring)."""
    zone = (plane.X < upper[0]) & (plane.Y > upper[1])
    depth = ndimage.distance_transform_edt(mask, sampling=plane.h)
    core = mask & (~zone | (depth >= radius))
    lab, _ = ndimage.label(core)
    k = plane.index(lower)
    if lab[k] == 0:
        return mask
    body = lab == lab[k]
    swept = ndimage.distance_transform_edt(~(body & (depth >= radius)),
                                           sampling=plane.h) <= radius + plane.h / 2
    kept = (body & ~zone) | (mask & zone & swept)
    lab, _ = ndimage.label(kept)
    return lab == lab[k] if lab[k] else kept


def outline_of(mask: np.ndarray, plane: _Plane) -> np.ndarray:
    """The boundary of ``mask`` as a closed polyline, smoothed by one grid step."""
    smooth = ndimage.gaussian_filter(mask.astype(float), 1.0)
    lines = [ln for ln in contourpy.contour_generator(plane.ax, plane.ax, smooth.T).lines(0.5)
             if len(ln) >= 8]
    return max(lines, key=len)


def measure(st: gemmi.Structure, chain: str, mapping: dict, cfg: dict,
            frame: channel.Frame | None = None) -> Section:
    """The cross-section of the module docstring. ``cfg`` is the config's ``section``.

    ``frame`` is the channel's frame when it is already known; otherwise it is built
    from ``cfg["positions"]`` (XR numbers).
    """
    frame = frame or channel.frame_of(st, chain, mapping, cfg["positions"])
    xyz, rad, _ = fenestration.protein_atoms(st, chain)
    plane = _Plane(cfg)
    lower, upper = np.asarray(cfg["lower_centre"]), np.asarray(cfg["upper_centre"])
    space = region(frame.to_local(xyz), rad, plane, float(cfg["probe"]))
    whole = piece(space, plane, lower, float(cfg["seed_tolerance"]))
    if whole is None:
        return Section("no region", None, None, None, None, frame)
    mask = cut_exit(whole, plane, lower, upper, float(cfg["exit_cut"]))
    area, removed = mask.sum() * plane.h ** 2, (whole.sum() - mask.sum()) * plane.h ** 2
    if np.hypot(plane.X[mask], plane.Y[mask]).max() >= float(cfg["open_radius"]):
        return Section("open", float(area), float(removed), None, mask, frame)
    return Section("closed", float(area), float(removed), outline_of(mask, plane), mask, frame)


def landmarks(outline: np.ndarray, k: int, shift: float = 0.0) -> np.ndarray:
    """``k`` points evenly spaced by arc length; ``shift`` slides the start (perimeters)."""
    p = outline[:-1] if np.allclose(outline[0], outline[-1]) else outline
    signed = 0.5 * (p[:, 0] @ np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) @ p[:, 1])
    if signed < 0:
        p = p[::-1]                                      # anticlockwise
    cen = p.mean(axis=0)
    ang = np.arctan2(p[:, 0] - cen[0], p[:, 1] - cen[1])
    p = np.roll(p, -int(np.argmin(np.abs(ang) + (p[:, 1] < cen[1]) * 10)), axis=0)
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = (np.arange(k) / k + shift) % 1.0 * cum[-1]
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = (s - cum[j]) / seg[j]
    return q[j] + f[:, None] * (q[j + 1] - q[j])


def slide(outline: np.ndarray, consensus: np.ndarray, k: int) -> np.ndarray:
    """Landmarks with the start slid to the shift that best matches ``consensus`` (k, 2)."""
    cands = [landmarks(outline, k, s) for s in SLIDE]
    return cands[int(np.argmin([((c - consensus) ** 2).sum() for c in cands]))]


def configurations(outlines: list[np.ndarray], k: int, iterations: int = 4
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Slid landmarks for every outline, (n, k, 2), and their consensus, (k, 2).

    Each start slides to the current mean, the mean is recomputed, ``iterations`` times.

    The configurations returned are slid against the consensus returned, not against the
    mean of the iteration before it (2026-11-26): what a bundled map stores is then the
    shapes and the target they were matched to, rather than two means one step apart.

    This does **not** make a configuration a fixed point of ``Ordination.project``.
    ``landmarks`` resamples by arc length from whatever polygon it is given, so passing a
    k-point configuration back in traces the chords between those k points rather than
    the outline they came from, and the start is chosen again from the centroid. The
    round trip is approximate by construction -- about 0.2 A, 0.15 PC units on the
    bundled bases -- and a query is projected from its outline, where the question does
    not arise.
    """
    X = np.array([landmarks(o, k) for o in outlines])
    consensus = X.mean(axis=0)
    for _ in range(iterations):
        X = np.array([slide(o, consensus, k) for o in outlines])
        consensus = X.mean(axis=0)
    X = np.array([slide(o, consensus, k) for o in outlines])
    return X, consensus


@dataclass(frozen=True)
class Ordination:
    """A PCA of landmark configurations, with the consensus new outlines are slid to."""

    consensus: np.ndarray        # (k, 2)
    mean: np.ndarray             # (2k,)
    components: np.ndarray       # (m, 2k), rows are the PCs
    explained: np.ndarray        # (m,), fraction of variance

    @classmethod
    def fit(cls, configs: np.ndarray, consensus: np.ndarray, n_components: int = 3
            ) -> tuple[Ordination, np.ndarray]:
        """Fit on slid configurations, (n, k, 2), from ``configurations``.

        Returns the ordination and the scores of the configurations, (n, m).
        """
        flat = configs.reshape(len(configs), -1)
        mean = flat.mean(axis=0)
        _, s, vt = np.linalg.svd(flat - mean, full_matrices=False)
        m = min(n_components, len(vt))
        o = cls(consensus, mean, vt[:m], (s ** 2 / (s ** 2).sum())[:m])
        return o, (flat - mean) @ o.components.T

    @property
    def k(self) -> int:
        return len(self.consensus)

    def project(self, outline: np.ndarray) -> np.ndarray:
        """Scores of a new outline: slid to the consensus, then projected."""
        return (slide(outline, self.consensus, self.k).ravel() - self.mean) @ self.components.T


def shape_map(outlines: dict[str, np.ndarray], k: int, n_components: int = 3,
              n_nearest: int = 5, projected: dict[str, np.ndarray] | None = None
              ) -> tuple[Ordination, dict]:
    """The exploratory map of a set of outlines: fit, scores, landmarks and nearest shapes.

    Fitted on ``outlines``. PLAN.md section 9 asks for a PCA fitted once on bundled
    references and only projected thereafter; until that reference set is chosen and
    bundled, this ordinates what it is given and says so. ``projected`` outlines are
    placed on the map without moving it (slid to the consensus, then projected), e.g.
    experimental structures beside the models the map was fitted on.

    Returns the ordination and four tables: ``axes`` (variance explained), ``scores``
    (one row per outline, ``fitted`` False for the projected ones), ``landmarks`` (one
    row per point) and ``nearest`` (each outline's ``n_nearest`` nearest fitted others
    by the RMS distance between their slid landmarks, in A).
    """
    names = list(outlines)
    X, consensus = configurations([outlines[n] for n in names], k)
    o, scores = Ordination.fit(X, consensus, n_components)
    extra = list(projected or {})
    Y = np.array([slide(projected[n], consensus, k) for n in extra]).reshape(len(extra), k, 2)
    scores = np.vstack([scores, (Y.reshape(len(extra), 2 * k) - o.mean) @ o.components.T])
    every, confs = names + extra, np.concatenate([X, Y])
    pcs = [f"PC{i + 1}" for i in range(scores.shape[1])]
    axes = pd.DataFrame({"axis": pcs, "explained": o.explained.round(4)})
    tab = pd.DataFrame(scores.round(4), columns=pcs)
    tab.insert(0, "query", every)
    tab.insert(1, "fitted", [True] * len(names) + [False] * len(extra))
    pts = pd.DataFrame([{"query": n, "point": i, "x": round(float(x), 3), "y": round(float(y), 3)}
                        for n, conf in zip(every, confs) for i, (x, y) in enumerate(conf)])
    d = np.sqrt(((confs[:, None] - X[None]) ** 2).sum(axis=-1).mean(axis=-1))
    d[np.arange(len(names)), np.arange(len(names))] = np.inf
    near = pd.DataFrame([{"query": n, "rank": r + 1, "neighbour": names[j],
                          "rms_distance": round(float(d[i, j]), 3)}
                         for i, n in enumerate(every)
                         for r, j in enumerate(np.argsort(d[i])[:min(n_nearest, len(names) - 1)])])
    return o, {"axes": axes, "scores": tab, "landmarks": pts, "nearest": near}
