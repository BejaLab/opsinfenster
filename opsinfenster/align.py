"""Superposition onto a reference with US-align (replaces the prior work's PyMOL align).

One run gives both what numbering needs (the residue correspondence) and what
docking needs (the rigid transform into the reference frame). The prior work
aligned with PyMOL and carried a 4x4 matrix file between steps; here the
transform is a value, and the query is moved into the XR frame once.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

# Modified residues US-align must still see as polymer. gemmi writes LYR as
# HETATM; US-align then drops it, and because our own residue list still holds
# it, every position after the retinal lysine is read off by one and the
# reference lysine (XR 240 / BR 216) aligns to a gap. US-align reads CA only, so
# renaming is enough for superposition (see scripts/map_to_xr.py, 9777d69).
# LYR is not the only polymer residue that comes as HETATM -- AlphaFold 3 writes the
# X of its input sequence as UNK HETATM, and crystal structures carry MSE -- so
# ``write_chain_for_usalign`` writes every residue it keeps as ATOM.
MODRES = {"LYR": "LYS"}


@dataclass(frozen=True)
class Residue:
    num: int
    icode: str
    aa: str  # one-letter code

    def label(self) -> str:
        return f"{self.aa}{self.num}{self.icode.strip()}"


@dataclass
class Alignment:
    tm_query: float          # normalised by the query length
    tm_ref: float            # normalised by the reference length -- the one to report
    rmsd: float
    n_aligned: int
    seq_id: float            # n_identical / n_aligned; NOT a clade criterion (PLAN.md 5.3)
    rotation: np.ndarray     # 3x3, query -> reference
    translation: np.ndarray  # 3
    pairs: list[tuple[Residue | None, Residue | None]] = field(repr=False)

    def mapping(self) -> dict[int, Residue]:
        """Reference residue number -> aligned query residue (aligned pairs only)."""
        return {r.num: q for q, r in self.pairs if q is not None and r is not None}

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(xyz) @ self.rotation.T + self.translation

    def gemmi_transform(self) -> gemmi.Transform:
        return gemmi.Transform(gemmi.Mat33(self.rotation.tolist()),
                               gemmi.Vec3(*self.translation.tolist()))


def chain_residues(st: gemmi.Structure, chain: str) -> list[Residue]:
    out = []
    for res in st[0][chain]:
        if res.find_atom("CA", "*") is None:
            continue
        name = MODRES.get(res.name, res.name)
        info = gemmi.find_tabulated_residue(name)
        if info is None or not info.is_amino_acid():
            continue
        out.append(Residue(res.seqid.num, res.seqid.icode, info.one_letter_code.upper()))
    return out


def write_chain_for_usalign(st: gemmi.Structure, chain: str, out: Path) -> list[Residue]:
    """Write one protein chain as PDB, as US-align should see it; return its residues."""
    st = st.clone()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    for name in [ch.name for ch in model if ch.name != chain]:
        model.remove_chain(name)
    for res in model[chain]:
        if res.name in MODRES:
            res.name = MODRES[res.name]
    # keep amino acids with a CA only, so our residue list and US-align's agree
    ch = model[chain]
    for i in reversed(range(len(ch))):
        res = ch[i]
        info = gemmi.find_tabulated_residue(res.name)
        if res.find_atom("CA", "*") is None or info is None or not info.is_amino_acid():
            del ch[i]
    # ... and as ATOM, every one of them. US-align skips HETATM: an UNK or MSE left
    # as HETATM would be missing from its alignment row but not from our list, and
    # every residue after it would be read off by one.
    for res in ch:
        res.het_flag = "A"
    st.setup_entities()
    st.write_pdb(str(out))
    return chain_residues(st, chain)


_MAT = re.compile(r"^\s*([012])\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")


def parse_usalign(stdout: str, matrix_text: str, q_res: list[Residue],
                  r_res: list[Residue]) -> Alignment:
    def grab(pattern: str) -> float:
        m = re.search(pattern, stdout)
        if not m:
            raise RuntimeError(f"US-align output lacks {pattern!r}")
        return float(m.group(1))

    n_aligned = int(grab(r"Aligned length=\s*(\d+)"))
    rmsd = grab(r"RMSD=\s*([\d.]+)")
    seq_id = grab(r"Seq_ID=n_identical/n_aligned=\s*([\d.]+)")
    tm_q = grab(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_1")
    tm_r = grab(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_2")

    lines = stdout.splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.startswith('(":" denotes'))
    except StopIteration as exc:
        raise RuntimeError("US-align output lacks the alignment block") from exc
    qa, ra = lines[i + 1].rstrip("\n"), lines[i + 3].rstrip("\n")
    if len(qa) != len(ra):
        raise RuntimeError("US-align alignment rows differ in length")

    pairs: list[tuple[Residue | None, Residue | None]] = []
    qi = ri = 0
    for cq, cr in zip(qa, ra):
        q = r = None
        if cq != "-":
            q = q_res[qi]
            if q.aa != cq and cq != "X":
                raise RuntimeError(f"residue list out of step with US-align at query {q.label()}"
                                   f" (alignment says {cq})")
            qi += 1
        if cr != "-":
            r = r_res[ri]
            ri += 1
        pairs.append((q, r))
    if qi != len(q_res) or ri != len(r_res):
        raise RuntimeError("US-align alignment does not cover every residue we wrote")

    rows = {}
    for ln in matrix_text.splitlines():
        m = _MAT.match(ln)
        if m:
            rows[int(m.group(1))] = [float(x) for x in m.groups()[1:]]
    if sorted(rows) != [0, 1, 2]:
        raise RuntimeError("could not parse the US-align rotation matrix")
    t = np.array([rows[k][0] for k in range(3)])
    u = np.array([rows[k][1:] for k in range(3)])
    return Alignment(tm_q, tm_r, rmsd, n_aligned, seq_id, u, t, pairs)


def usalign(query: gemmi.Structure, query_chain: str, ref: gemmi.Structure, ref_chain: str,
            exe: Path | str = "USalign") -> Alignment:
    """Align ``query_chain`` onto ``ref_chain``; the transform maps query -> reference."""
    with tempfile.TemporaryDirectory(prefix="opsinfenster-usalign-") as td:
        tdp = Path(td)
        q_res = write_chain_for_usalign(query, query_chain, tdp / "query.pdb")
        r_res = write_chain_for_usalign(ref, ref_chain, tdp / "ref.pdb")
        r = subprocess.run([str(exe), str(tdp / "query.pdb"), str(tdp / "ref.pdb"),
                            "-m", str(tdp / "matrix.txt")],
                           check=False, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"US-align failed ({r.returncode}): {r.stderr.strip()}")
        return parse_usalign(r.stdout, (tdp / "matrix.txt").read_text(), q_res, r_res)


def superpose(st: gemmi.Structure, aln: Alignment) -> gemmi.Structure:
    """A copy of ``st`` with every atom (ligands included) moved into the reference frame."""
    out = st.clone()
    tr = aln.gemmi_transform()
    for model in out:
        model.transform_pos_and_adp(tr)
    return out
