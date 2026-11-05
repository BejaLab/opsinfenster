#!/usr/bin/env python3
"""Report what a sequence has at given XR (3DDL) positions.

Used to read the fenestration position (XR 156) and the Das et al. TM6
positions (XR 207/208/211/212) off a sequence that has no structure yet.

The XR reference sequence is taken from 3DDL with its author numbering, so a
position here is the position quoted in the literature. 3DDL chain A is
disordered at 212, so chains A and B are merged for the reference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gemmi
from Bio import Align, SeqIO
from Bio.Align import substitution_matrices

DEFAULT_POSITIONS = [156, 207, 208, 211, 212]


def xr_reference(cif: Path) -> tuple[str, list[int]]:
    """XR sequence and the author number of each residue, chains A+B merged."""
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    merged: dict[int, str] = {}
    for chain_name in ("A", "B"):
        try:
            chain = st[0][chain_name]
        except Exception:  # noqa: BLE001
            continue
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            if info and info.is_amino_acid():
                merged.setdefault(res.seqid.num, gemmi.find_tabulated_residue(
                    res.name).one_letter_code.upper())
    nums = sorted(merged)
    return "".join(merged[n] for n in nums), nums


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fasta", type=Path, nargs="+")
    ap.add_argument("--xr", type=Path, default=Path("cache/structures/3DDL.cif"))
    ap.add_argument("--positions", type=int, nargs="+", default=DEFAULT_POSITIONS)
    args = ap.parse_args()

    ref_seq, ref_nums = xr_reference(args.xr)
    index = {n: i for i, n in enumerate(ref_nums)}

    aligner = Align.PairwiseAligner(
        open_gap_score=-11, extend_gap_score=-1, mode="global",
        substitution_matrix=substitution_matrices.load("BLOSUM62"))

    header = ["sequence", "len", "%id"] + [f"XR{p}" for p in args.positions]
    print("\t".join(header))
    for path in args.fasta:
        for rec in SeqIO.parse(path, "fasta"):
            q = str(rec.seq).replace("*", "")
            aln = aligner.align(ref_seq, q)[0]
            ref_idx, q_idx = aln.indices  # aligned column -> original index
            ident = sum(1 for a, b in zip(ref_idx, q_idx)
                        if a >= 0 and b >= 0 and ref_seq[a] == q[b])
            cells = []
            for pos in args.positions:
                i = index.get(pos)
                if i is None:
                    cells.append("n/a")
                    continue
                col = [c for c, a in enumerate(ref_idx) if a == i]
                if not col:
                    cells.append("?")
                    continue
                b = q_idx[col[0]]
                cells.append(f"{q[b]}{b + 1}" if b >= 0 else "-")
            pct = 100 * ident / min(len(ref_seq), len(q))
            print("\t".join([rec.id, str(len(q)), f"{pct:.1f}"] + cells))


if __name__ == "__main__":
    main()
