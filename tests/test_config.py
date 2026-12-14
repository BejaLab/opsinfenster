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
    ({"fenestration": {"enclosed_to": 3.0}}, "inner < enclosed_to <= wall"),
    ({"fenestration": {"enclosed_to": -0.5}}, "inner < enclosed_to <= wall"),
    ({"fenestration": {"frame_spacing": [9.0, 6.5]}}, "frame_spacing"),
    ({"fenestration": {"frame_spacing": [7.0]}}, "frame_spacing"),
    ({"fenestration": {"blocker_reach": 0}}, "fenestration.blocker_reach must be > 0"),
    ({"fenestration": {"min_placement_score": "high"}}, "min_placement_score must be a number"),
    ({"fenestration": {"placement_helices": []}}, "placement_helices"),
    ({"fenestration": {"max_register_offset": -1}}, "max_register_offset"),
    ({"fenestration": {"min_sequence_identity": 130}}, "min_sequence_identity"),
    # a config written before the renaming of 2026-12-01 is told where its keys went
    ({"channel": {"wall": 2.5}}, "unknown config key 'channel' (renamed 'fenestration'"),
    ({"gate": {"min_channel_radius": 1.5}}, "renamed 'gate.min_clearance'"),
    ({"fenestration": {"window": 9.0}}, "renamed 'route.window'"),
    ({"gate": {"fenestration_measure": "channel"}}, "'channel' was renamed 'clearance'"),
    ({"snapshot": {"centre": "middle"}}, "snapshot.centre must be"),
    ({"snapshot": {"surface_transparency": 1.0}}, "surface_transparency"),
])
def test_bad_overrides_rejected(tmp_path, override, msg):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(override))
    with pytest.raises(config.ConfigError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        config.load(p)
