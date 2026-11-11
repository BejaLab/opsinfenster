import pytest
from conftest import AF3_REFS, CACHE, needs_file

from opsinfenster import io, refs


@needs_file(AF3_REFS / "DeNaR_best" / "query_model.cif")
def test_af3_model_provenance():
    st = io.read_structure(AF3_REFS / "DeNaR_best" / "query_model.cif")
    ch = io.pick_chain(st)
    assert ch == "A"
    assert io.retinal_state(st, ch) == "LYR"
    assert io.looks_predicted(st, ch)


def test_pick_chain_errors(frame):
    st = io.read_structure(frame / "XR_3DDL_numbering.pdb")
    with pytest.raises(ValueError, match="not found"):
        io.pick_chain(st, "Z")


@needs_file(CACHE / "3DDL.cif")
def test_extract_salinixanthin_not_retinal(tmp_path):
    """SXN is non-covalent and is kept; RET is bonded to Lys NZ and is not (prior PyMOL logic)."""
    st = io.read_structure(CACHE / "3DDL.cif")
    ligs = refs.noncovalent_ligands(st)
    names = {(l.chain, l.resname) for l in ligs}
    assert ("A", "SXN") in names and ("B", "SXN") in names
    assert not any(l.resname == "RET" for l in ligs)
    assert io.retinal_state(st, "A") == "RET"
    sxn = [l for l in ligs if l.resname == "SXN" and l.chain == "A"]
    out = tmp_path / "sxn.sdf"
    refs.write_sdf(sxn, out)
    from opsinfenster.dock import poses
    mol = poses.read_sdf(out)[0]
    assert mol.GetNumAtoms() == len(sxn[0].names)
