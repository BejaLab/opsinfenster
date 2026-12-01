"""Is the antenna fenestration open? Its clearance through the TM5-TM6 wall, in the query's own frame.

``opsinfenster.route`` asks whether a probe can follow the reference antennas' routes,
which are fixed in the XR frame: it needs a good superposition, and of the nineteen
W/F->G opener constructs it read only the seven that sit close to XR as open. This
module asks the same question of the query's own atoms, in a frame built from them, so
the superposition only has to say *which* residues are XR 156, 160 and 204.

**The frame.** The CA atoms of the query residues aligned to **XR 156, 160 and 204**
(TM5, one turn along TM5, TM6 -- the three residues the prior work's
``fenestration.pse`` cut through) define a plane. Its centre ``c`` is their centroid,
``t`` its normal pointing away from the TM core (towards the lipid), ``y`` the direction
CA156 -> CA160 within the plane (along TM5, towards the cytoplasm), and ``x = y x t``,
to the right as seen from the lipid side: a right-handed frame.
Offsets are along ``t``, in A from the plane, positive towards the lipid.

**The passage.** Empty space is where a probe of radius ``r`` fits: clearance >= ``r``,
clearance being the distance to the nearest amino-acid atom minus its van der Waals
radius (``route.protein_atoms``: retinal and every other heteroatom out, as in the
route measure). A probe ``r`` passes through the wall when

1. the slab from ``inner`` to ``wall`` holds an empty region that touches both faces,
   passes within ``near_axis`` A of the axis through ``c``, and does not reach the sides
   of the box below ``enclosed_to`` -- a passage *through* the wall, enclosed by protein
   on its pocket side; and
2. from that passage's outer face, empty space at the same ``r`` reaches the plane at
   ``outer``, out in the lipid, by any route.

The fenestration's **clearance** is the widest probe that passes. It is a width, not a
verdict: the wall is never packed tight, so many shut structures still pass a probe
smaller than a water molecule (0.5-1.3 A on the calibration set). The fenestration is
**open** when the clearance reaches the gate's ``min_clearance``; ``None`` means that no
probe down to ``min_probe`` passes at all. Without the near-axis condition other
crevices of the wall count.

**Why enclosure stops at ``enclosed_to``.** Requiring the passage to stay off the box
sides through the whole wall (as up to 2026-12-01) threw out the widest openings: where
the TM5 face is flat (G at XR 156, 160 and 164), the opening meets the lipid groove
running along TM5 in the outer 0.5-1 A of the wall, reaches the box sides there, and was
scored as shut -- 38 AlphaFold 3 PR-XR models with route bottlenecks of up to 2.5 A,
among 13,207 checked. Above ``enclosed_to`` the passage may now run into that groove;
``Fenestration.rimmed`` says whether it stayed rimmed by protein. It is reported only
for an open fenestration: for a shut one it says nothing about an opening. Enclosure on
the pocket side is kept: a passage that reaches the box sides already at the pocket face
is not an opening of the wall but a frame or model gone wrong (XR 204 aligned 14 A from
XR 156, unknown residues at the lining), and those read 2.3-3.7 A without it. On the
calibration set enclosure never decided a call: the near-axis and both-faces conditions
already keep paths around the blocking residue out (see the config for the numbers).

The clearance is found by scanning down from the widest probe in steps of 0.01 A, not by
bisection and not on a coarser grid: whether a probe passes is not monotonic in ``r``
(below some size the passage connects sideways through cracks and stops counting as
enclosed), and a probe can pass at one size and at neither 0.05 A step around it.

**What it measures** (``scripts/measure_fenestration.py``, the 66 structures of
``fenestration_calibration.tsv``; see the ``fenestration`` section of the config for the
numbers and the gate threshold). The wall depth is not critical: with ``wall`` anywhere
from 2.0 to 3.5 A the split between binders and closed structures stays the same.

``at`` is the narrowest point of the passage through the wall, found along the path that
keeps the most clearance (a maximin path, approximated by a shortest path with edges
weighted against narrow voxels), ``offset`` its distance from the CA plane and
``lining`` the atom nearest it -- in a shut fenestration, the atom that pinches it.

**The frame's spacing.** ``Frame.spacing`` holds the CA distances XR 156-204 and
160-204. Every calibration structure has 6.5-8.5 A, and 99.9 % of 13,187 AlphaFold 3
PR-XR models stay under 8.8 A; a frame outside ``frame_spacing`` is flagged by
``checks.assess`` as distorted (the fenestration is then read in a frame unlike any
calibrated one).

**Blockers** (``blockers``). For a shut fenestration, the residues whose side chain
shuts it in *this structure*: each residue lining the opening is truncated in turn (its
side-chain atoms deleted; prolines only at XR 156) and the clearance measured again. If
the residue at XR 156 is not one of the small residues (G, A), it alone is truncated to
G first, and if that does not open the fenestration, it is truncated to G together with
each other residue truncated to A; otherwise every lining residue is truncated to A, one
at a time. Those that open it at the gate are listed, widest opening first; when none
does, ``complex``. It says what blocks the opening here, not that substituting that
residue would open the real protein: side chains do not repack (the GPR and RS29
openers, F to G at XR 156, whose AlphaFold 3 models stay shut, both list F at XR 208).
"""

from __future__ import annotations

from dataclasses import dataclass

import gemmi
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from opsinfenster import route

STEP = 0.01                     # A, the clearance scan
BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})


@dataclass(frozen=True)
class Frame:
    """The plane of three CA atoms, as an orthonormal frame (module docstring)."""

    centre: np.ndarray
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    residues: tuple[str, ...]     # the query residues the CAs belong to, e.g. ("G153", ...)
    spacing: tuple[float, ...] = ()   # A, CA distances first-third and second-third

    def to_local(self, xyz: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz) - self.centre) @ np.column_stack([self.x, self.y, self.t])

    def to_model(self, local: np.ndarray) -> np.ndarray:
        return self.centre + np.asarray(local) @ np.vstack([self.x, self.y, self.t])


@dataclass(frozen=True)
class Fenestration:
    clearance: float | None                    # A, widest probe through; None: none passes
    at: tuple[float, float, float] | None      # narrowest point in the wall, model coords
    offset: float | None                       # its offset along t, A from the CA plane
    lining: str | None                         # the atom nearest that point
    frame: Frame
    open: bool | None = None                   # set by checks.assess against the gate
    rimmed: bool | None = None                 # False: runs into the TM5 groove; assess
                                               # keeps it for an open fenestration only
    blockers: tuple[str, ...] | None = None    # set by checks.assess when shut

    def is_open(self, min_clearance: float) -> bool:
        return self.clearance is not None and self.clearance >= min_clearance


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
    spacing = (float(np.linalg.norm(a - c3)), float(np.linalg.norm(b - c3)))
    return Frame(centre, np.cross(y, n), y, n, tuple(labels), spacing)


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
        self.k = int(round((float(cfg["enclosed_to"]) - self.inner) / h))  # enclosed below
        self.axial = np.hypot(self.X[..., :self.w], self.Y[..., :self.w]) <= float(cfg["near_axis"])

    def passage(self, r: float) -> np.ndarray | None:
        """The through-wall passage at probe ``r`` that also reaches the lipid, or None."""
        lab, n = ndimage.label(self.C[..., :self.w] >= r)
        if n == 0:
            return None
        ids = ((set(np.unique(lab[..., 0])) & set(np.unique(lab[..., -1]))
                & set(np.unique(lab[self.axial]))) - _sides(lab[..., :self.k]) - {0})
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
        """The widest probe that passes, scanned down in STEP; None below ``lo``."""
        hi = float(self.C[..., :self.w][self.axial].max())
        for i in range(int(np.floor(hi / STEP + 1e-9)), int(np.ceil(lo / STEP - 1e-9)) - 1, -1):
            r = round(i * STEP, 2)
            if self.passage(r) is not None:
                return float(r)
        return None

    @staticmethod
    def touches_sides(region: np.ndarray) -> bool:
        return bool(region[0].any() or region[-1].any()
                    or region[:, 0].any() or region[:, -1].any())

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


def measure(st: gemmi.Structure, chain: str, mapping: dict, cfg: dict) -> Fenestration:
    """The fenestration of the module docstring. ``cfg`` is the config's ``fenestration`` section."""
    frame = frame_of(st, chain, mapping, cfg["positions"])
    xyz, rad, label = route.protein_atoms(st, chain)
    grid = _Grid(frame.to_local(xyz), rad, cfg)
    r = grid.widest(float(cfg["min_probe"]))
    if r is None:
        return Fenestration(None, None, None, None, frame)
    region = grid.passage(r)
    v = grid.tightest(region, r)
    local = np.array([grid.X[v], grid.Y[v], grid.T[v]])
    _, j = grid.tree.query(local, k=16)
    near = j[np.argmin(np.linalg.norm(frame.to_local(xyz[j]) - local, axis=1) - rad[j])]
    at = tuple(float(u) for u in frame.to_model(local))
    return Fenestration(r, at, float(local[2]), label[int(near)], frame,
                        rimmed=not grid.touches_sides(region))


def blockers(st: gemmi.Structure, chain: str, mapping: dict, cfg: dict,
             min_clearance: float, small=("G", "A")) -> tuple[str, ...]:
    """What shuts the fenestration in this structure (module docstring, **Blockers**).

    ``cfg`` is the config's ``fenestration`` section, ``min_clearance`` the gate's threshold and
    ``small`` the residues that leave XR 156 (the first of ``positions``) open. Returns
    the blocking residues as "F204 (XR 208)", widest opening first, a pair as
    "W151 (XR 156) + M155 (XR 160)", or ("complex",) when no truncation tried opens it.
    """
    frame = frame_of(st, chain, mapping, cfg["positions"])
    xyz, rad, label = route.protein_atoms(st, chain)
    local = frame.to_local(xyz)
    resid = np.array([s.split(".")[0] for s in label])
    atom = np.array([s.split(".", 1)[1] for s in label])
    side = ~np.isin(atom, list(BACKBONE))
    beyond_cb = side & (atom != "CB")
    xr = {f"{q.aa}{q.num}": p for p, q in mapping.items()}
    name = {}
    for rid in set(resid):
        name[rid] = f"{rid} (XR {xr[rid]})" if rid in xr else rid

    lateral = np.hypot(local[:, 0], local[:, 1])
    lining = (side & (lateral <= float(cfg["blocker_reach"]))
              & (local[:, 2] >= float(cfg["inner"]) - 1.0)
              & (local[:, 2] <= float(cfg["outer"])))
    cands = sorted(set(resid[lining]), key=lambda c: lateral[(resid == c) & side].min())

    def opened(drop: np.ndarray) -> float | None:
        keep = ~drop
        r = _Grid(local[keep], rad[keep], cfg).widest(min_clearance)
        return r if r is not None and r >= min_clearance else None

    # Truncation deletes side-chain atoms and nothing else. Prolines are left alone
    # (their side chain closes onto the backbone) except at XR 156, where any residue
    # other than G or A is the first suspect; a residue with nothing past CB (G, A) has
    # nothing to lose when truncated to A.
    to_a = [c for c in cands if c[0] not in "PGA"]
    pos156 = int(cfg["positions"][0])
    at156 = next((c for c in cands if xr.get(c) == pos156), None)
    found = []
    if at156 is not None and at156[0] not in small:
        g156 = (resid == at156) & side
        r = opened(g156)
        if r is not None:
            found.append((r, name[at156]))
        else:
            for c in to_a:
                if c == at156:
                    continue
                r = opened(g156 | ((resid == c) & beyond_cb))
                if r is not None:
                    found.append((r, f"{name[at156]} + {name[c]}"))
    else:
        for c in to_a:
            r = opened((resid == c) & beyond_cb)
            if r is not None:
                found.append((r, name[c]))
    if not found:
        return ("complex",)
    return tuple(n for _, n in sorted(found, key=lambda f: -f[0]))
