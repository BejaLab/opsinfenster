"""``--workers``: several structures at once, and nothing else changes."""

import pandas as pd
import pytest
from conftest import needs_usalign
from typer.testing import CliRunner

from opsinfenster import parallel, resources
from opsinfenster.cli import app
from opsinfenster.failures import Failures


def _square(name, x, log):
    """A stage function: module level, so a spawned worker can import it."""
    if x < 0:
        raise ValueError(f"{name} is negative")
    log(f"{name}: {x * x}")
    return x * x


JOBS = [(f"q{i}", f"q{i}.pdb", (f"q{i}", x)) for i, x in enumerate([3, -1, 2, -5, 4])]


@pytest.mark.parametrize("workers", [1, 3])
def test_results_and_failures_come_back_in_input_order(workers):
    failures, lines = Failures(), []
    with parallel.pool(workers) as ex:
        got = parallel.each(ex, _square, JOBS, "checks", failures, lines.append)
    assert got == [9, None, 4, None, 16]
    assert [(f.query, f.stage, f.error) for f in failures.items] == [
        ("q1", "checks", "q1 is negative"), ("q3", "checks", "q3 is negative")]
    assert sorted(lines) == sorted(["q0: 9", "q2: 4", "q4: 16",
                                    "q1: FAILED at checks -- q1 is negative",
                                    "q3: FAILED at checks -- q3 is negative"])


@pytest.mark.parametrize("workers", [1, 2])
def test_without_failures_an_error_propagates(workers):
    with pytest.raises(ValueError, match="negative"), parallel.pool(workers) as ex:
        parallel.each(ex, _square, JOBS, "checks", None, lambda _: None)


@needs_usalign
def test_check_with_workers_writes_what_a_serial_run_writes(frame, tmp_path):
    hsbr = resources.af3_models("af3_opsinfenster_refs")["HsBR"]
    bad = tmp_path / "water.pdb"
    bad.write_text("HETATM    1  O   HOH W   1      10.000  10.000  10.000  1.00 20.00"
                   "           O\nEND\n")
    small = tmp_path / "small.yaml"
    small.write_text("snapshot: {enabled: false}\n")     # PyMOL is slow; it has its own tests
    inputs = [str(frame / "8I2Z_A_protein.pdb"), str(bad), str(hsbr)]
    tables = {}
    for w in (1, 2):
        out = tmp_path / f"w{w}"
        r = CliRunner().invoke(app, ["check", *inputs, "-o", str(out), "-c", str(small),
                                     "-w", str(w)])
        assert r.exit_code == 1, r.output               # the water fails, the rest goes on
        tables[w] = {t: pd.read_csv(out / f"{t}.tsv", sep="\t")
                     for t in ("checks", "sections", "outlines", "errors")}
    for t in tables[1]:
        pd.testing.assert_frame_equal(tables[1][t], tables[2][t], obj=t)
    assert list(tables[2]["checks"]["query"]) == ["8I2Z_A_protein", "HsBR"]
