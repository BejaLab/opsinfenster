import pytest
import yaml

from opsinfenster import config


def test_defaults_validate(cfg):
    assert cfg["ligands"]["ECHI"] == 5281236  # echinenone; 281236 was a typo in the prior work
    assert len(cfg["ligands"]) == 9
    assert set(cfg["backbone"]["core_atoms"]) <= set(cfg["backbone"]["atom_names"])


def test_user_override_merges(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"docking": {"exhaustiveness": 4}, "ligands": {"SXN": 6443741}}))
    cfg = config.load(p)
    assert cfg["docking"]["exhaustiveness"] == 4
    assert cfg["docking"]["num_modes"] == 20          # untouched default survives
    assert cfg["ligands"]["SXN"] == 6443741            # open section accepts new keys
    assert cfg["ligands"]["LUT"] == 5281243


@pytest.mark.parametrize("override, msg", [
    ({"docking": {"exhaustivness": 4}}, "unknown config key 'docking.exhaustivness'"),
    ({"dokcing": {}}, "unknown config key 'dokcing'"),
    ({"docking": 3}, "'docking' must be a mapping"),
    ({"docking": {"num_modes": 0}}, "num_modes"),
    ({"ligands": {"X": "abc"}}, "PubChem CID"),
    ({"backbone": {"core_atoms": ["C99"]}}, "core_atoms not in"),
    ({"channel": {"enclosed_to": 3.0}}, "inner < enclosed_to <= wall"),
    ({"channel": {"enclosed_to": -0.5}}, "inner < enclosed_to <= wall"),
    ({"channel": {"frame_spacing": [9.0, 6.5]}}, "frame_spacing"),
    ({"channel": {"frame_spacing": [7.0]}}, "frame_spacing"),
    ({"channel": {"blocker_reach": 0}}, "channel.blocker_reach must be > 0"),
])
def test_bad_overrides_rejected(tmp_path, override, msg):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(override))
    with pytest.raises(config.ConfigError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        config.load(p)
