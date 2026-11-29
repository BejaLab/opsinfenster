import pandas as pd
import pytest
from conftest import AF3_REFS, make_unk_model, needs_file, needs_usalign, obabel_exe, smina_exe
from typer.testing import CliRunner

from opsinfenster import resources
from opsinfenster.cli import app

runner = CliRunner()

needs_docking = pytest.mark.skipif(smina_exe() is None or obabel_exe() is None,
                                   reason="smina or obabel not found")


def test_help_lists_commands():
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0
    for c in ("run", "check", "dock", "calibrate", "build-refs", "fengeom", "doctor"):
        assert c in r.output


def test_doctor_runs():
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code == 0, r.output
    assert "smina" in r.output and "USalign" in r.output


def test_unimplemented_commands_say_so(frame, tmp_path):
    r = runner.invoke(app, ["calibrate", "-o", str(tmp_path)])
    assert r.exit_code == 3
    assert "milestone 5" in r.output


def test_bad_config_exit_code(tmp_path, frame):
    c = tmp_path / "c.yaml"
    c.write_text("docking: {exhaustivness: 2}\n")
    r = runner.invoke(app, ["check", str(frame / "8I2Z_A_protein.pdb"), "-o", str(tmp_path),
                            "-c", str(c)])
    assert r.exit_code == 2
    assert "exhaustivness" in r.output


@needs_docking
@needs_usalign
def test_dock_rejects_a_ligand_outside_the_panel(frame, tmp_path):
    r = runner.invoke(app, ["dock", str(frame / "8I2Z_A_protein.pdb"), "-o", str(tmp_path),
                            "-L", "RETINAL"])
    assert r.exit_code == 1
    assert "RETINAL" in r.output


@pytest.mark.slow
@needs_docking
@needs_usalign
def test_dock_reports_every_class_it_reached(frame, tmp_path):
    """The whole command on one structure: ensemble, smina, orientation, per-class report."""
    cfgfile = tmp_path / "small.yaml"
    cfgfile.write_text("ensemble: {n_confs: 12, keep: 2}\ndocking: {exhaustiveness: 4,"
                       " num_modes: 6}\n")
    out = tmp_path / "out"
    r = runner.invoke(app, ["dock", str(frame / "8I2Z_A_protein.pdb"), "-o", str(out),
                            "-c", str(cfgfile), "-L", "ZEA", "-j", "2"])
    assert r.exit_code == 0, r.output
    calls = pd.read_csv(out / "calls.tsv", sep="\t")
    assert list(calls["query"]) == ["8I2Z_A_protein"]
    assert "PR/XR" in calls["plausible"].iloc[0]
    classes = pd.read_csv(out / "classes.tsv", sep="\t")
    assert classes["delta"].iloc[0] == 0.0           # the leader trails nobody
    assert (classes["delta"].iloc[1:] > 0).all()
    assert (out / "poses.tsv.gz").is_file()


@needs_usalign
def test_check_reports_the_gate_and_does_not_dock(frame, tmp_path):
    """One open structure, one closed: the gate decides, and nothing is docked."""
    hsbr = resources.af3_models("af3_opsinfenster_refs")["HsBR"]
    small = tmp_path / "small.yaml"
    small.write_text("snapshot: {size: 96}\n")
    r = runner.invoke(app, ["check", str(frame / "8I2Z_A_protein.pdb"), str(hsbr),
                            "-o", str(tmp_path), "-c", str(small)])
    assert r.exit_code == 0, r.output
    df = pd.read_csv(tmp_path / "checks.tsv", sep="\t").set_index("query")
    # the AlphaFold 3 model is named for its directory, not query_model.cif
    assert bool(df.loc["8I2Z_A_protein", "gate_passed"]) is True
    assert bool(df.loc["HsBR", "gate_passed"]) is False
    assert "no fenestration" in df.loc["HsBR", "gate"]
    assert df.loc["HsBR", "bottleneck_residue"].startswith("W151.")
    assert df.loc["8I2Z_A_protein", "xr156"] == "G"
    assert not (tmp_path / "poses.tsv.gz").exists()
    assert "milestone 3" in r.output          # it says what it did not check
    try:
        from pymol import cmd  # noqa: F401
    except ImportError:
        return
    shots = tmp_path / "snapshots"
    assert {p.name for p in shots.glob("*.png")} == {
        f"{q}_{v}.png" for q in ("8I2Z_A_protein", "HsBR") for v in ("face", "section")}
    assert (shots / "views.json").is_file()


@needs_usalign
@needs_file(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif")
def test_check_reads_a_model_with_unk_residues_like_the_original(tmp_path):
    """UNK HETATM before TM1 and in a helix must not shift the numbering after them."""
    unk = make_unk_model(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif", tmp_path / "Kin4B8_UNK.cif")
    small = tmp_path / "small.yaml"
    small.write_text("snapshot: {size: 96}\n")
    out = tmp_path / "out"
    r = runner.invoke(app, ["check", str(unk), "-o", str(out), "-c", str(small)])
    assert r.exit_code == 0, r.output
    assert not (out / "errors.tsv").exists()
    df = pd.read_csv(out / "checks.tsv", sep="\t").set_index("query")
    assert df.loc["Kin4B8_UNK", "xr156_query_number"] == 153
    assert df.loc["Kin4B8_UNK", "retinal_lysine"] == "K233"


@pytest.mark.slow
@needs_docking
@needs_usalign
def test_run_docks_what_passes_the_gate_and_skips_the_rest(frame, tmp_path):
    cfgfile = tmp_path / "small.yaml"
    cfgfile.write_text("ensemble: {n_confs: 12, keep: 2}\ndocking: {exhaustiveness: 4,"
                       " num_modes: 6}\n")
    hsbr = resources.af3_models("af3_opsinfenster_refs")["HsBR"]
    out = tmp_path / "out"
    r = runner.invoke(app, ["run", str(frame / "8I2Z_A_protein.pdb"), str(hsbr),
                            "-o", str(out), "-c", str(cfgfile), "-L", "ZEA", "-j", "2"])
    assert r.exit_code == 0, r.output
    calls = pd.read_csv(out / "calls.tsv", sep="\t").set_index("query")
    assert bool(calls.loc["8I2Z_A_protein", "docked"]) is True
    assert bool(calls.loc["HsBR", "docked"]) is False
    assert "no fenestration" in calls.loc["HsBR", "skipped"]
    assert "PR/XR" in calls.loc["8I2Z_A_protein", "plausible"]
    # nothing of the skipped structure was docked
    poses = pd.read_csv(out / "poses.tsv.gz", sep="\t")
    assert set(poses["query"]) == {"8I2Z_A_protein"}
    assert not (out / "docking" / "HsBR").exists()
