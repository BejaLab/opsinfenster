import numpy as np
import pytest
from conftest import AF3_REFS, make_unk_model, needs_file, needs_usalign, usalign_exe

from opsinfenster import align, io


@pytest.fixture(scope="module")
def xr(frame):
    return io.read_structure(frame / "XR_3DDL_numbering.pdb")


@needs_usalign
def test_8i2z_reproduces_das_table2(frame, xr):
    """Kin4B8 -> XR: G153->156, Y204->207, A205->208, S208->211, Y209->212 (Das et al. 2025)."""
    q = io.read_structure(frame / "8I2Z_A_protein.pdb")
    aln = align.usalign(q, io.pick_chain(q), xr, "A", usalign_exe())
    m = aln.mapping()
    assert {p: m[p].label() for p in (156, 207, 208, 211, 212)} == {
        156: "G153", 207: "Y204", 208: "A205", 211: "S208", 212: "Y209"}
    assert aln.tm_ref == pytest.approx(0.946, abs=0.002)


@needs_usalign
@needs_file(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif")
def test_lyr_stays_in_the_alignment(xr):
    """The retinal lysine (LYR in AF3 models) must align to XR K240, with no off-by-one after it."""
    q = io.read_structure(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif")
    assert io.retinal_state(q, "A") == "LYR"
    aln = align.usalign(q, "A", xr, "A", usalign_exe())
    m = aln.mapping()
    assert m[240].label() == "K233"
    assert m[156].label() == "G153"


@needs_usalign
@needs_file(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif")
def test_unk_hetatm_stays_in_the_alignment(xr, tmp_path):
    """AF3 writes X as UNK HETATM; numbering after a run of them must not shift."""
    unk = set(range(8, 26)) | {100}
    path = make_unk_model(AF3_REFS / "Kin4B8_WT_best" / "query_model.cif",
                          tmp_path / "unk.cif", unk=unk)
    q = io.read_structure(path)
    aln = align.usalign(q, "A", xr, "A", usalign_exe())
    m = aln.mapping()
    assert m[156].label() == "G153"
    assert m[240].label() == "K233"
    aligned = {qr.num for qr, rr in aln.pairs if qr is not None and rr is not None}
    assert 100 in aligned                      # an UNK inside a helix is aligned, not dropped
    assert any(r.aa == "X" for r, _ in aln.pairs if r is not None)


@needs_usalign
def test_transform_superposes(frame, xr):
    q = io.read_structure(frame / "HeimdallR1_Fuco_protein.pdb")
    aln = align.usalign(q, io.pick_chain(q), xr, "A", usalign_exe())
    moved = align.superpose(q, aln)
    qa = {r.seqid.num: r for r in moved[0][io.pick_chain(q)]}
    ra = {r.seqid.num: r for r in xr[0]["A"]}
    d = []
    for qr, rr in aln.pairs:
        if qr is None or rr is None:
            continue
        a, b = qa[qr.num].find_atom("CA", "*"), ra[rr.num].find_atom("CA", "*")
        d.append(a.pos.dist(b.pos))
    rmsd = float(np.sqrt(np.mean(np.square(d))))
    assert rmsd == pytest.approx(aln.rmsd, abs=0.05)
