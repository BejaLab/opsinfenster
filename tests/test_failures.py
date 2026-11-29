import pytest

from opsinfenster.failures import ERRORS, Failures, guard, message


def test_guard_records_and_goes_on(tmp_path):
    f = Failures()
    done = []
    for name in ("a", "b", "c"):
        with f.guard(name, tmp_path / f"{name}.cif", "prepare", log=lambda _: None):
            if name == "b":
                raise RuntimeError("residue list out of step")
            done.append(name)
    assert done == ["a", "c"]
    assert f.failed("b") and not f.failed("a")
    assert [(x.query, x.stage, x.error) for x in f.items] == [
        ("b", "prepare", "residue list out of step")]


def test_without_failures_the_exception_propagates(tmp_path):
    with pytest.raises(ValueError):
        with guard(None, "a", tmp_path / "a.cif", "checks"):
            raise ValueError("no protein chain found")


def test_interrupt_is_not_swallowed(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with Failures().guard("a", tmp_path / "a.cif", "dock", log=lambda _: None):
            raise KeyboardInterrupt


def test_unexpected_errors_are_named():
    assert message(RuntimeError("smina failed")) == "smina failed"
    assert message(KeyError("CA")) == "KeyError: 'CA'"
    assert message(IndexError()) == "IndexError"


def test_errors_tsv_written_and_a_stale_one_removed(tmp_path):
    f = Failures()
    with f.guard("bad", tmp_path / "bad.pdb", "prepare", log=lambda _: None):
        raise ValueError("no protein chain found")
    path = f.write(tmp_path)
    assert path == tmp_path / ERRORS
    assert path.read_text().splitlines() == [
        "query\tpath\tstage\terror",
        f"bad\t{tmp_path / 'bad.pdb'}\tprepare\tno protein chain found"]
    assert Failures().write(tmp_path) is None
    assert not path.exists()
