"""Configuration: packaged defaults plus an optional user YAML merged over them."""

from __future__ import annotations

import copy
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

# Sections whose keys the user may add or replace freely; everywhere else an
# unknown key is an error.
OPEN_SECTIONS = {"ligands"}

# Keys renamed on 2026-12-01, when the channel became the fenestration and the old
# route measure moved out of that name: a config written before is told where they went.
RENAMED = {
    "channel": "fenestration",
    "gate.min_channel_radius": "gate.min_clearance",
    **{f"fenestration.{k}": f"route.{k}"
       for k in ("position", "window", "step", "flag_frame_tm", "flag_tm56_rmsd")},
}

# Keys that no longer exist, with why.
REMOVED = {
    "snapshot.marker": "the snapshots no longer draw a sphere, since 2026-12-01",
    **{f"selection.{k}": "the prior work's two-tier pose filter was removed on "
                         "2026-12-15; the orientation call replaces it"
       for k in ("max_core_rmsd", "max_anchor_dist")},
}


class ConfigError(ValueError):
    pass


def load_defaults() -> dict[str, Any]:
    text = files("opsinfenster").joinpath("default_config.yaml").read_text()
    return yaml.safe_load(text)


def merge(base: dict[str, Any], override: dict[str, Any], path: str = "") -> dict[str, Any]:
    """Deep-merge ``override`` into a copy of ``base``, refusing unknown keys."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else key
        if key not in base:
            if path in OPEN_SECTIONS:
                out[key] = value
                continue
            raise ConfigError(f"unknown config key '{where}'" + (
                f" (renamed '{RENAMED[where]}' on 2026-12-01)" if where in RENAMED else
                f" ({REMOVED[where]})" if where in REMOVED else ""))
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"'{where}' must be a mapping")
            out[key] = merge(base[key], value, where)
        else:
            out[key] = value
    return out


def validate(cfg: dict[str, Any]) -> None:
    bb = cfg["backbone"]
    if len(bb["atom_names"]) != len(set(bb["atom_names"])):
        raise ConfigError("backbone.atom_names has duplicates")
    missing = set(bb["core_atoms"]) - set(bb["atom_names"])
    if missing:
        raise ConfigError(f"backbone.core_atoms not in backbone.atom_names: {sorted(missing)}")
    from rdkit import Chem  # local: keep `import opsinfenster.config` cheap

    patt = Chem.MolFromSmarts(bb["smarts"])
    if patt is None:
        raise ConfigError("backbone.smarts does not parse")
    if patt.GetNumAtoms() != len(bb["atom_names"]):
        raise ConfigError(
            f"backbone.smarts has {patt.GetNumAtoms()} atoms but "
            f"backbone.atom_names has {len(bb['atom_names'])}"
        )
    if len(cfg["anchor"]["xyz"]) != 3:
        raise ConfigError("anchor.xyz must have three coordinates")
    for k in ("exhaustiveness", "num_modes"):
        if int(cfg["docking"][k]) < 1:
            raise ConfigError(f"docking.{k} must be >= 1")
    if float(cfg["docking"]["autobox_add"]) < 0:
        raise ConfigError("docking.autobox_add must be >= 0")
    ens = cfg["ensemble"]
    for k in ("n_confs", "keep"):
        if int(ens[k]) < 1:
            raise ConfigError(f"ensemble.{k} must be >= 1")
    unknown = [a for a in ens["chain_atoms"] if a not in bb["atom_names"]]
    if unknown:
        raise ConfigError(f"ensemble.chain_atoms not in backbone.atom_names: {unknown}")
    if len(ens["chain_atoms"]) < 4:
        raise ConfigError("ensemble.chain_atoms needs at least four atoms to have a torsion")
    for k in ("bend", "in_plane", "out_plane"):
        lo, hi = ens["envelope"][k]
        if not lo < hi:
            raise ConfigError(f"ensemble.envelope.{k} must be [low, high] with low < high")
    rt = cfg["route"]
    if float(rt["window"]) <= 0 or float(rt["step"]) <= 0:
        raise ConfigError("route.window and .step must be > 0")
    fen = cfg["fenestration"]
    if len(fen["positions"]) != 3:
        raise ConfigError("fenestration.positions must name three XR positions (a plane)")
    if not float(fen["inner"]) < float(fen["wall"]) < float(fen["outer"]):
        raise ConfigError("fenestration needs inner < wall < outer")
    if not float(fen["inner"]) < float(fen["enclosed_to"]) <= float(fen["wall"]):
        raise ConfigError("fenestration needs inner < enclosed_to <= wall")
    sp = fen["frame_spacing"]
    if len(sp) != 2 or not 0 < float(sp[0]) < float(sp[1]):
        raise ConfigError("fenestration.frame_spacing must be [low, high] with 0 < low < high")
    if isinstance(fen["min_placement_score"], bool) or not isinstance(
            fen["min_placement_score"], (int, float)):
        raise ConfigError("fenestration.min_placement_score must be a number "
                          "(a mean BLOSUM62 score)")
    if not isinstance(fen["max_register_offset"], int) or fen["max_register_offset"] < 0:
        raise ConfigError("fenestration.max_register_offset must be a whole number >= 0")
    if not 0 <= float(fen["min_sequence_identity"]) <= 100:
        raise ConfigError("fenestration.min_sequence_identity must be a percentage, 0-100")
    if not fen["placement_helices"]:
        raise ConfigError("fenestration.placement_helices must name at least one helix")
    for k in ("near_axis", "half_width", "grid", "blocker_reach"):
        if float(fen[k]) <= 0:
            raise ConfigError(f"fenestration.{k} must be > 0")
    if float(fen["near_axis"]) >= float(fen["half_width"]):
        raise ConfigError("fenestration.near_axis must be smaller than fenestration.half_width")
    measure = cfg["gate"]["fenestration_measure"]
    if measure not in ("clearance", "route"):
        raise ConfigError("gate.fenestration_measure must be 'clearance' or 'route'"
                          + (" ('channel' was renamed 'clearance' on 2026-12-01)"
                             if measure == "channel" else ""))
    snap = cfg["snapshot"]
    if int(snap["size"]) < 64 or float(snap["field"]) <= 0:
        raise ConfigError("snapshot.size must be >= 64 and snapshot.field > 0")
    if float(snap["section_depth"]) <= 0:
        raise ConfigError("snapshot.section_depth must be > 0")
    plane = snap["section_plane"]
    if plane != "bottleneck" and (isinstance(plane, bool)
                                  or not isinstance(plane, int | float)):
        raise ConfigError("snapshot.section_plane must be 'bottleneck' or a number of A")
    if snap["outside"] not in ("up", "down"):
        raise ConfigError("snapshot.outside must be 'up' or 'down'")
    if snap["centre"] not in ("protein", "opening"):
        raise ConfigError("snapshot.centre must be 'protein' or 'opening'")
    if not 0 <= float(snap["surface_transparency"]) < 1:
        raise ConfigError("snapshot.surface_transparency must be in [0, 1)")
    if float(cfg["selection"]["min_margin"]) < 0:
        raise ConfigError("selection.min_margin must be >= 0")
    for name, cid in cfg["ligands"].items():
        if not isinstance(cid, int) or cid <= 0:
            raise ConfigError(f"ligands.{name}: PubChem CID must be a positive integer")


def load(user: Path | None = None) -> dict[str, Any]:
    cfg = load_defaults()
    if user is not None:
        override = yaml.safe_load(Path(user).read_text()) or {}
        if not isinstance(override, dict):
            raise ConfigError(f"{user}: top level must be a mapping")
        cfg = merge(cfg, override)
    validate(cfg)
    return cfg
