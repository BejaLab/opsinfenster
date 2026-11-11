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
            raise ConfigError(f"unknown config key '{where}'")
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
    fen = cfg["fenestration"]
    if float(fen["window"]) <= 0 or float(fen["step"]) <= 0:
        raise ConfigError("fenestration.window and .step must be > 0")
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
