"""Fenestration snapshots: the cameras are fixed by the frame, and the pictures follow."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from opsinfenster import align, channel, config, fenestration, io, snapshot
from opsinfenster.dock.pipeline import FrameData

try:
    from pymol import cmd  # noqa: F401
    HAVE_PYMOL = True
except ImportError:
    HAVE_PYMOL = False
needs_pymol = pytest.mark.skipif(not HAVE_PYMOL, reason="PyMOL not installed")


@pytest.fixture(scope="module")
def data(cfg):
    return FrameData.load(cfg)


def _deg(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(u, v)), 0, 1))))


def test_frame_axes_are_pinned(data):
    """The geometry the cameras hang on, as measured 2026-11-17. A change here moves
    every snapshot: it should only happen on purpose (new reference routes, new frame)."""
    g = snapshot.frame_axes(data)
    assert np.allclose(g["centre"], [43.25, -1.82, 48.45], atol=0.05)
    assert _deg(g["axis"], g["normal"]) == pytest.approx(39.7, abs=0.5)
    assert _deg(g["axis"], g["outward"]) == pytest.approx(78.7, abs=0.5)
    assert g["axis"] @ g["normal"] > 0                  # towards the cytoplasm
    assert abs(g["outward"] @ g["normal"]) < 1e-9       # in the membrane plane
    # the frame is close to membrane-oriented: the normal is near +z
    assert g["normal"][2] > 0.95


def test_cameras_are_orthonormal_and_centred(cfg, data):
    cams = snapshot.cameras(data, cfg)
    g = snapshot.frame_axes(data)
    assert set(cams) == set(snapshot.VIEWS)
    for cam in cams.values():
        v = np.array(cam.pymol_view())
        rot = v[:9].reshape(3, 3).T                     # rows: model -> camera
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(rot) == pytest.approx(1.0)
        assert abs(np.dot(cam.look, cam.up)) < 1e-9
        assert np.allclose(v[12:15], cam.centre)
        assert v[17] == 1.0                             # orthoscopic
        # the camera looks along `look`: the centre is straight ahead of it
        assert np.allclose(rot @ -np.asarray(cam.look), [0, 0, 1])
    # face: across the antenna path; section: down it
    assert _deg(cams["face"].look, g["axis"]) == pytest.approx(90, abs=1e-6)
    assert _deg(cams["section"].look, g["axis"]) == pytest.approx(0, abs=1e-6)
    # face looks inwards, from the lipid side
    assert np.dot(cams["face"].look, g["outward"]) < 0
    assert cams["face"].field == cams["section"].field  # one scale for both views


def test_outside_up_is_a_half_turn_not_a_mirror(cfg, data):
    g = snapshot.frame_axes(data)
    down = snapshot.cameras(data, cfg)
    flipped = {**cfg, "snapshot": {**cfg["snapshot"], "outside": "up"}}
    up = snapshot.cameras(data, flipped)
    for k in snapshot.VIEWS:
        assert down[k].look == up[k].look
        assert np.allclose(up[k].up, -np.asarray(down[k].up))
        assert np.dot(down[k].up, g["normal"]) > 0       # default: cytoplasm up
        assert np.dot(up[k].up, g["normal"]) < 0         # outside up
        rot = np.array(up[k].pymol_view()[:9]).reshape(3, 3).T
        assert np.linalg.det(rot) == pytest.approx(1.0)


def test_config_rejects_a_bad_outside(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("snapshot: {outside: sideways}\n")
    with pytest.raises(config.ConfigError):
        config.load(c)


def test_section_depth(cfg, data):
    cam = snapshot.cameras(data, cfg)["section"]
    at = np.asarray(cam.centre) + 2.5 * np.asarray(cam.look)
    assert snapshot.section_depth(cam, "bottleneck", at) == pytest.approx(2.5)
    assert snapshot.section_depth(cam, "bottleneck", None) == 0.0
    assert snapshot.section_depth(cam, 1.5, at) == 1.5
    assert snapshot.cut_at(cam, 2.5).front == -2.5


def test_marker_floors_a_shut_groove():
    fen = NS(at=(0.0, 0.0, 0.0), bottleneck=-0.6)
    m = snapshot.Marker.of(fen, 1.0)
    assert m.radius == snapshot.MARKER_MIN and m.open is False
    m = snapshot.Marker.of(NS(at=(0.0, 0.0, 0.0), bottleneck=1.7), 1.0)
    assert m.radius == 1.7 and m.open is True
    assert snapshot.Marker.of(None, 1.0) is None


def test_the_marker_follows_the_gates_measure(cfg):
    fen = NS(at=(1.0, 1.0, 1.0), bottleneck=-0.6)
    wide = NS(radius=1.9, at=(0.0, 0.0, 0.0), is_open=lambda need: 1.9 >= need)
    m = snapshot.Marker.for_checks(NS(fenestration=fen, channel=wide), cfg)
    assert m.at == (0.0, 0.0, 0.0) and m.open is True
    none = NS(radius=None, at=None, is_open=lambda need: False)
    assert snapshot.Marker.for_checks(NS(fenestration=fen, channel=none), cfg) is None
    route = {**cfg, "gate": {**cfg["gate"], "fenestration_measure": "route"}}
    m = snapshot.Marker.for_checks(NS(fenestration=fen, channel=wide), route)
    assert m.at == (1.0, 1.0, 1.0) and m.open is False


def test_config_rejects_a_bad_section_plane(tmp_path):
    c = tmp_path / "c.yaml"
    c.write_text("snapshot: {section_plane: middle}\n")
    with pytest.raises(config.ConfigError):
        config.load(c)
    c.write_text("snapshot: {section_plane: -1.5}\n")
    assert config.load(c)["snapshot"]["section_plane"] == -1.5


@needs_pymol
def test_render_the_frame_itself(cfg, data, frame, tmp_path):
    """3DDL is the frame: no superposition, an open groove, a green marker in both views."""
    from PIL import Image

    pdb = frame / "3DDL_A_protein.pdb"
    st = io.read_structure(pdb)
    fen = fenestration.measure(st, data.routes)
    # 3DDL is numbered as XR, so the alignment to the frame is the identity
    ident = {r.seqid.num: align.Residue(r.seqid.num, r.seqid.icode, "X") for r in st[0][0]}
    chan = channel.measure(st, st[0][0].name, ident, cfg["channel"])
    assert chan.is_open(cfg["gate"]["min_channel_radius"])
    q = NS(name="3DDL", receptor=NS(path=pdb), checks=NS(fenestration=fen, channel=chan))
    small = {**cfg, "snapshot": {**cfg["snapshot"], "size": 120}}
    written = snapshot.snapshot_queries([q], data, small, tmp_path, lambda _: None)
    assert sorted(p.name for p in written) == ["3DDL_face.png", "3DDL_section.png"]
    for p in written:
        im = np.asarray(Image.open(p).convert("RGB")).astype(int)
        assert im.shape[:2] == (120, 120)
        green = (im[..., 1] > 150) & (im[..., 0] < 100) & (im[..., 2] < 100)
        assert green.sum() > 5, f"{p.name}: no bottleneck marker visible"
    rec = json.loads((tmp_path / "snapshots" / "views.json").read_text())
    assert rec["px_per_A"]["face"] == pytest.approx(120 / cfg["snapshot"]["field"])
    assert rec["section_plane_A_past_centre"]["3DDL"] == pytest.approx(
        snapshot.section_depth(snapshot.cameras(data, cfg)["section"], "bottleneck",
                               chan.at), abs=0.01)
