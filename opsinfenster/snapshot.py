"""Fenestration snapshots: two fixed cameras in the XR frame, the same for every structure.

Every query is superposed into the XR frame before anything else (``dock.prep``), so a
camera defined *in the frame* frames every query's fenestration identically, and two
snapshots can be laid side by side and compared. Nothing about the camera depends on the
query: it is derived from bundled frame data only, at render time, and written next to
the images (``views.json``) so a set of pictures records how it was taken.

**The geometry** (all in the XR frame, from ``pipeline.FrameData``):

* **centre** -- the mean of the reference antenna routes inside the fenestration window
  (``route.window`` around XR 156), i.e. the opening the bottleneck is measured
  over, not the CA of XR 156 itself (which sits ~6 A off it, on TM5);
* **antenna axis** ``a`` -- the first principal axis of those same route points: the
  direction a carotenoid passes the opening. It runs ~40 deg from the membrane normal
  and nearly tangential to the protein surface (~79 deg off the outward direction);
* **membrane normal** ``n`` -- the mean of the seven TM helix axes of the frame
  (``xr_tm_spans.tsv``), odd helices taken N->C and even ones C->N, so it points from
  the extracellular to the cytoplasmic side (TM1 starts extracellular);
* **outward** ``u`` -- from the centroid of the TM CA atoms to the centre, in the
  membrane plane: towards the lipids the fenestration faces.

**The two views.**

* ``face`` -- from the lipid side, looking along ``-u`` made perpendicular to ``a``, so
  the antenna path lies in the image plane; cytoplasm up (``snapshot.outside: down``,
  the default, as in the outlines) or the outside up (``outside: up``, a half turn about
  the line of sight). The reference antenna of the
  frame itself (salinixanthin of 3DDL) is drawn as thin sticks, a yardstick of where a
  bound carotenoid runs. This is close to the view of the prior work's
  ``fenestration.pse`` (lipid side, 89 deg from the antenna axis), which was stored in
  other coordinates and so could not be reused as is.
* ``section`` -- down the antenna axis (``look = -a``, from the cytoplasmic end), the
  protein cut by a plane perpendicular to it, cut faces solid: the cross-section of
  the groove, the picture of what the shape map measures as slices. The plane goes
  **through the query's own bottleneck** (``snapshot.section_plane: bottleneck``). The
  window is short along the axis -- the routes inside it span only about -2.8 to +2.9
  A from the centre -- and the bottleneck sits near one end or the other (-2.8 to +2.2
  A over the 14 structures tried on 2026-11-17), so a plane fixed at the centre cuts
  most grooves where they are not narrowest: Kin4B8 (1.71 A) and every W->G opener
  read shut there. Orientation and scale stay fixed; only the depth of the cut moves,
  and ``views.json`` records it per query. A number instead of ``bottleneck`` fixes
  the plane at that many A past the centre for every query.

Both are orthoscopic and share one scale (``snapshot.field`` A over the image height),
so sizes compare across images and across the two views.

**What is drawn.** Amino-acid atoms only, retinal and every other heteroatom left out,
and a retinal lysine (``LYR``) reduced to its lysine atoms -- exactly the atoms the
bottleneck is measured against (``route.protein_atoms``), so the picture shows
the surface the number came from. The surface is coloured by the Eisenberg consensus
hydrophobicity scale (Eisenberg et al. 1984, J Mol Biol 179:125), polar blue through
white to hydrophobic orange, clipped at +/-1. PyMOL marks HETATM residues "ignore" and
leaves them out of surfaces, so the flag is cleared: a retinal lysine would otherwise be
a hole in the surface.

PyMOL is imported inside the functions: it is needed for pictures only, and its absence
must not break anything else.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

# Eisenberg, Schwarz, Komaromy & Wall (1984), normalised consensus scale.
EISENBERG = {
    "ALA": 0.62, "ARG": -2.53, "ASN": -0.78, "ASP": -0.90, "CYS": 0.29, "GLN": -0.85,
    "GLU": -0.74, "GLY": 0.48, "HIS": -0.40, "ILE": 1.38, "LEU": 1.06, "LYS": -1.50,
    "MET": 0.64, "PHE": 1.19, "PRO": 0.12, "SER": -0.18, "THR": -0.05, "TRP": 0.81,
    "TYR": 0.26, "VAL": 1.08,
}
HYDRO_RANGE = (-1.0, 1.0)
HYDRO_PALETTE = "skyblue_white_orange"
YARDSTICK = "3DDL.A"              # manifest key of the antenna drawn in the face view
VIEWS = ("face", "section")
FOV = 20.0                        # PyMOL field_of_view; with orthoscopic it sets the scale

# A retinal lysine keeps its lysine half, as in route.protein_atoms.
_LYS = "N+CA+C+O+CB+CG+CD+CE+NZ"


@dataclass(frozen=True)
class Camera:
    """An orthoscopic camera in the XR frame."""

    name: str
    centre: tuple[float, float, float]
    look: tuple[float, float, float]      # unit vector, the viewing direction
    up: tuple[float, float, float]        # unit vector, perpendicular to look
    field: float                          # A spanned by the image height
    front: float                          # near clipping plane, A before the centre
    back: float                           # far clipping plane, A behind the centre

    def pymol_view(self) -> list[float]:
        """The 18-number ``set_view`` matrix that puts this camera in place."""
        z = -np.asarray(self.look)
        y = np.asarray(self.up)
        x = np.cross(y, z)
        dist = (self.field / 2) / np.tan(np.radians(FOV / 2))
        rot = np.column_stack([x, y, z]).flatten()      # model -> camera, column-major
        return ([float(v) for v in rot] + [0.0, 0.0, -dist] + list(self.centre)
                + [dist - self.front, dist + self.back, 1.0])   # last: orthoscopic


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def frame_axes(data) -> dict[str, np.ndarray]:
    """Centre, antenna axis, membrane normal and outward direction (module docstring)."""
    pts = np.vstack([r.points for r in data.routes])
    centre = pts.mean(axis=0)
    axis = np.linalg.svd(pts - centre)[2][0]

    ca = {}
    for res in data.frame[0][0]:
        at = res.find_atom("CA", "*")
        if at is not None:
            ca[res.seqid.num] = np.array(at.pos.tolist())
    helices = []
    for k, (start, end) in sorted(data.spans.items()):
        sign = 1.0 if int(k.removeprefix("TM")) % 2 else -1.0
        helices.append(sign * _unit(ca[end] - ca[start]))
    normal = _unit(np.mean(helices, axis=0))
    tm = np.array([ca[i] for s, e in data.spans.values() for i in range(s, e + 1) if i in ca])
    out = centre - tm.mean(axis=0)
    outward = _unit(out - (out @ normal) * normal)
    if axis @ normal < 0:                 # orient the antenna axis towards the cytoplasm
        axis = -axis
    return {"centre": centre, "axis": axis, "normal": normal, "outward": outward}


def cameras(data, cfg: dict) -> dict[str, Camera]:
    """The two fixed cameras of the module docstring, from bundled frame data alone."""
    s = cfg["snapshot"]
    g = frame_axes(data)
    c, a, n, u = g["centre"], g["axis"], g["normal"], g["outward"]

    def perp(v, to):
        return _unit(v - (v @ to) * to)

    face_look = -perp(u, a)
    sec_look = -a
    t = lambda v: tuple(float(x) for x in v)
    flip = 1.0 if s["outside"] == "down" else -1.0      # n points to the cytoplasm
    return {
        "face": Camera("face", t(c), t(face_look), t(flip * perp(n, face_look)),
                       float(s["field"]), float(s["face_front"]), float(s["face_back"])),
        "section": Camera("section", t(c), t(sec_look), t(flip * perp(n, sec_look)),
                          float(s["field"]), 0.0, float(s["section_depth"])),
    }


def cut_at(cam: Camera, depth: float) -> Camera:
    """The same camera with its near plane ``depth`` A past the centre, along ``look``."""
    return replace(cam, front=-depth)


def section_depth(cam: Camera, plane, bottleneck_at) -> float:
    """Where the section plane cuts, in A past the centre along the section's ``look``.

    ``plane`` is ``"bottleneck"`` or a number. At ``"bottleneck"`` the cut goes through
    the query's bottleneck point; without one (no checks were run) it falls back to the
    centre.
    """
    if plane != "bottleneck":
        return float(plane)
    if bottleneck_at is None:
        return 0.0
    return float((np.asarray(bottleneck_at) - np.asarray(cam.centre)) @ np.asarray(cam.look))


def _settings(cmd) -> None:
    cmd.bg_color("white")
    for k, v in {"orthoscopic": 1, "field_of_view": FOV, "depth_cue": 0,
                 "ray_opaque_background": 1, "ray_shadows": 0, "ray_trace_mode": 1,
                 "ray_trace_gain": 0.05, "specular": 0.15, "surface_quality": 1,
                 "ray_interior_color": "grey30", "stick_radius": 0.15}.items():
        cmd.set(k, v)


@dataclass(frozen=True)
class Marker:
    """The bottleneck drawn as the probe that measured it: a sphere at its point.

    The measure is the one the gate reads (``gate.fenestration_measure``): the
    fenestration's narrowest point in the wall, or the route bottleneck. A query where no
    probe passes the wall gets no marker -- there is no point to put it at.
    """

    at: tuple[float, float, float]
    radius: float          # the probe, floored at MARKER_MIN so a shut one shows
    open: bool             # at or above the gate's threshold for that measure

    @classmethod
    def of(cls, rt, min_bottleneck: float) -> Marker | None:
        """The route bottleneck (``opsinfenster.route``)."""
        if rt is None or rt.at is None:
            return None
        return cls(tuple(rt.at), max(float(rt.bottleneck), MARKER_MIN),
                   float(rt.bottleneck) >= min_bottleneck)

    @classmethod
    def of_fenestration(cls, fen, min_clearance: float) -> Marker | None:
        """The fenestration's narrowest point (``opsinfenster.fenestration``); none, no marker."""
        if fen is None or fen.clearance is None or fen.at is None:
            return None
        return cls(tuple(fen.at), max(float(fen.clearance), MARKER_MIN),
                   fen.is_open(min_clearance))

    @classmethod
    def for_checks(cls, checks, cfg: dict) -> Marker | None:
        """Whichever measure the gate reads (``gate.fenestration_measure``)."""
        if checks is None:
            return None
        g = cfg["gate"]
        if g.get("fenestration_measure", "clearance") == "route":
            return cls.of(checks.route, float(g["min_bottleneck"]))
        return cls.of_fenestration(getattr(checks, "fenestration", None),
                                   float(g["min_clearance"]))


MARKER_MIN = 0.4                  # A, the smallest sphere drawn for a closed groove
MARKER_COLOURS = {True: "green", False: "red"}


def render(receptor: Path, out_dir: Path, name: str, cams: dict[str, Camera],
           yardstick_sdf: Path | None, size: int = 900,
           marker: Marker | None = None) -> dict[str, Path]:
    """``<out_dir>/<name>_<view>.png`` for each camera. ``receptor`` must be in the frame.

    The surface is computed once and both cameras look at it; only the yardstick, drawn
    in the face view alone, changes between them.
    """
    from pymol import cmd

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd.reinitialize()
    _settings(cmd)
    cmd.load(str(receptor), "query")
    cmd.remove(f"query and (hydro or (het and not resn LYR) "
               f"or (resn LYR and not name {_LYS}))")
    # PyMOL flags HETATM ligands as "ignore", and ignored atoms are left out of every
    # surface: without this a retinal lysine (LYR) leaves a hole where K240 is.
    cmd.flag("ignore", "query", "clear")
    if cmd.count_atoms("query") == 0:
        raise ValueError(f"{receptor}: no amino-acid atoms to draw")
    cmd.alter("query", "b = scale.get('LYS' if resn == 'LYR' else resn, 0.0)",
              space={"scale": EISENBERG})
    cmd.hide("everything")
    cmd.show("surface", "query")
    cmd.spectrum("b", HYDRO_PALETTE, "query", minimum=HYDRO_RANGE[0],
                 maximum=HYDRO_RANGE[1])
    if yardstick_sdf is not None:
        cmd.load(str(yardstick_sdf), "yardstick")
        cmd.show_as("sticks", "yardstick")
        cmd.color("magenta", "yardstick and elem C")
    cmd.viewport(size, size)
    written = {}
    for view, cam in cams.items():
        if yardstick_sdf is not None:
            (cmd.enable if view == "face" else cmd.disable)("yardstick")
        if marker is not None:
            _place_marker(cmd, marker, cam)
        cmd.set_view(cam.pymol_view())
        png = out_dir / f"{name}_{view}.png"
        cmd.ray(size, size)
        cmd.png(str(png))
        written[view] = png
    return written


def _place_marker(cmd, marker: Marker, cam: Camera) -> None:
    """The bottleneck sphere, kept whole when the camera's near plane would cut it.

    A sphere the near plane cuts is drawn as a dark disc, the colour of every other cut
    face, which is the case in the section, where the plane goes through the bottleneck
    point itself. The projection is orthoscopic, so moving the sphere along the viewing
    direction until it lies just behind the plane leaves where it appears unchanged.
    """
    at = np.asarray(marker.at)
    look = np.asarray(cam.look)
    plane = (at - np.asarray(cam.centre)) @ look + cam.front     # A from the near plane
    if plane < marker.radius:
        at = at + look * (marker.radius - plane + 0.05)
    cmd.delete("bottleneck")
    cmd.pseudoatom("bottleneck", pos=[float(x) for x in at], vdw=marker.radius)
    cmd.show_as("spheres", "bottleneck")
    cmd.color(MARKER_COLOURS[marker.open], "bottleneck")


def yardstick(cfg_snapshot: dict) -> Path | None:
    """The frame's own antenna, drawn in the face view; ``None`` when switched off."""
    from opsinfenster import resources

    if not cfg_snapshot.get("yardstick", True):
        return None
    d = resources.frame_dir()
    entry = json.loads((d / "manifest.json").read_text())["references"][YARDSTICK]
    return d / entry["ligand_sdf"]


def write_views(cams: dict[str, Camera], depths: dict[str, float], out_dir: Path,
                size: int) -> Path:
    """Record the cameras next to the images: scale, colouring, and each section's cut."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"size_px": size, "px_per_A": {k: size / c.field for k, c in cams.items()},
           "colour": f"Eisenberg consensus hydrophobicity, {HYDRO_PALETTE}, "
                     f"{HYDRO_RANGE[0]}..{HYDRO_RANGE[1]}",
           "cameras": {k: {**asdict(c), "pymol_view": c.pymol_view()}
                       for k, c in cams.items()},
           "section_plane_A_past_centre": depths}
    path = out_dir / "views.json"
    path.write_text(json.dumps(rec, indent=1))
    return path


def snapshot_queries(queries, data, cfg: dict, out: Path, log=print,
                     failures=None) -> list[Path]:
    """Render every query's two views into ``<out>/snapshots``.

    With ``failures`` (``opsinfenster.failures.Failures``), a query that cannot be
    rendered is recorded there and the others are still drawn.
    """
    from opsinfenster.failures import guard

    s = cfg["snapshot"]
    cams = cameras(data, cfg)
    stick = yardstick(s)
    d = out / "snapshots"
    size = int(s["size"])
    written, depths = [], {}
    for q in queries:
        # the input path for errors.tsv; a query needs no more than its receptor here
        with guard(failures, q.name, getattr(q, "path", q.receptor.path), "snapshot", log):
            found = Marker.for_checks(q.checks, cfg)
            at = found.at if found is not None else None
            depth = round(section_depth(cams["section"], s["section_plane"], at), 2)
            mine = {**cams, "section": cut_at(cams["section"], depth)}
            mark = found if s["marker"] else None
            written += render(q.receptor.path, d, q.name, mine, stick, size, mark).values()
            depths[q.name] = depth
            log(f"{q.name}: snapshots in {d}")
    write_views(cams, depths, d, size)
    return written
