#!/usr/bin/env python3
"""Rotamers at the XR positions that obstruct the antenna in apo models.

The clash-breadth scan of 2026-11-16 found that the side chains sitting inside *all
eight* superposed reference antennae occur at only three XR positions -- 163 and 157 on
TM5, 201 on TM6 -- in 14 of 20 double-opener models, and at none of them in any of the
eight crystals (each crystal's own antenna held out, since it packs against it at
3.1-3.5 A and would otherwise be given a free pass).

That says *where*, not *what*. This script asks whether the crystals agree with each
other on a rotamer at those positions and whether the models depart from it. If they
do, the fix need not be flexible docking at all: setting the side chain to the crystal
consensus and docking rigid is one torsion fixed instead of one torsion searched, and
costs nothing.

Positions are located structurally, through the same US-align mapping onto
`XR_3DDL_numbering.pdb` that every other XR lookup uses -- not by sequence offset.

    python scripts/measure_groove_rotamers.py [-p 157 -p 163 -p 201] [-o OUT.tsv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from opsinfenster import align, config, io, resources, tools
from opsinfenster.dock import pipeline

#: chi1 is N-CA-CB-X and chi2 CA-CB-X-Y, where X and Y depend on the residue. Only the
#: branches that matter here are listed; anything else gets chi1 alone or nothing.
CHI1_3RD = {"VAL": "CG1", "THR": "OG1", "SER": "OG", "CYS": "SG", "ILE": "CG1"}
CHI2_4TH = {"TRP": "CD1", "PHE": "CD1", "TYR": "CD1", "HIS": "ND1", "LEU": "CD1",
            "ILE": "CD1", "MET": "SD", "GLU": "CD", "GLN": "CD", "LYS": "CD",
            "ARG": "CD", "ASP": "OD1", "ASN": "OD1"}


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n = np.linalg.norm(b1)
    if n == 0:
        return float("nan")
    b1 = b1 / n
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def _pos(res: gemmi.Residue, name: str):
    a = res.find_atom(name, "*")
    return None if a is None else np.array([a.pos.x, a.pos.y, a.pos.z])


def chis(res: gemmi.Residue) -> tuple[float, float]:
    """(chi1, chi2) in degrees, NaN where the residue has no such torsion."""
    name = res.name.upper()
    third = CHI1_3RD.get(name, "CG")
    pts = [_pos(res, n) for n in ("N", "CA", "CB", third)]
    chi1 = dihedral(*pts) if all(p is not None for p in pts) else float("nan")
    fourth = CHI2_4TH.get(name)
    chi2 = float("nan")
    if fourth is not None:
        pts2 = [_pos(res, n) for n in ("CA", "CB", third, fourth)]
        if all(p is not None for p in pts2):
            chi2 = dihedral(*pts2)
    return chi1, chi2


def rotamer(chi1: float) -> str:
    """The three staggered chi1 wells."""
    if np.isnan(chi1):
        return "-"
    if -120 <= chi1 < 0:
        return "g-"          # gauche minus, ~ -60
    if 0 <= chi1 < 120:
        return "g+"          # gauche plus, ~ +60
    return "t"               # trans, ~ 180


def side_chain_xyz(res: gemmi.Residue) -> np.ndarray:
    bb = {"N", "CA", "C", "O", "OXT"}
    out = [[a.pos.x, a.pos.y, a.pos.z] for a in res
           if a.name not in bb and a.element != gemmi.Element("H")]
    return np.array(out, dtype=float).reshape(-1, 3)


def measure(paths: dict[str, tuple[Path, str]], positions: list[int],
            usalign: Path, refs: dict[str, np.ndarray], own: dict[str, str],
            kind: str) -> list[dict]:
    frame = io.read_structure(resources.frame_dir() / "XR_3DDL_numbering.pdb")
    rows = []
    for label, (path, chain) in sorted(paths.items()):
        st = io.read_structure(path)
        st.setup_entities()
        st.remove_ligands_and_waters()
        ch = chain if any(c.name == chain for c in st[0]) else st[0][0].name
        aln = align.usalign(st, ch, frame, "A", usalign)
        moved = align.superpose(st, aln)
        mapping = aln.mapping()
        by_num = {r.seqid.num: r for r in moved[0][ch]}
        held = [k for k in refs if k != own.get(label) and k != "HeimdallR1_Fuco_src"]
        for xr in positions:
            at = mapping.get(xr)
            if at is None:
                rows.append({"kind": kind, "struct": label, "xr": xr, "res": None})
                continue
            res = by_num.get(at.num)
            if res is None:
                rows.append({"kind": kind, "struct": label, "xr": xr, "res": None})
                continue
            c1, c2 = chis(res)
            sc = side_chain_xyz(res)
            d = {k: float(np.min(np.linalg.norm(refs[k][:, None] - sc[None], axis=2)))
                 for k in held} if len(sc) else {}
            rows.append({"kind": kind, "struct": label, "xr": xr,
                         "res": f"{res.name}{res.seqid.num}", "aa": res.name,
                         "chi1": c1, "chi2": c2, "rot": rotamer(c1),
                         "nearest_held": min(d.values()) if d else float("nan"),
                         "n_held_clash": sum(v < 2.5 for v in d.values()),
                         "n_held": len(held)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--position", type=int, action="append", default=None,
                    help="XR position (repeatable); default 156 157 160 163 201")
    ap.add_argument("-o", "--out", type=Path,
                    default=Path("analysis/groove_rotamers.tsv"))
    ap.add_argument("--models", type=Path,
                    default=Path("analysis/exp_double_openers_flex/receptors"))
    args = ap.parse_args()
    positions = args.position or [156, 157, 160, 163, 201]

    cfg = config.load(None)
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    data = pipeline.FrameData.load(cfg)
    refs = {r.name: r.xyz for r in data.references}

    frame = resources.frame_dir()
    own = {"3DDL_A": "3DDL.A", "8I2Z_A": "8I2Z.A", "9JOU_A": "9JOU.A", "9JOV_A": "9JOV.A",
           "9JOW_A": "9JOW.A", "9WFA_A": "9WFA.A",
           "HeimdallR1_Fuco": "HeimdallR1_Fuco_src",
           "HeimdallR1_Luteo": "HeimdallR1_Luteo"}
    crystals = {p.stem.replace("_protein", ""): (p, "A")
                for p in sorted(frame.glob("*_protein.pdb"))
                if p.stem.replace("_protein", "") != "HeimdallR1_Fuco_src"}
    models = {p.stem: (p, "A") for p in sorted(args.models.glob("*.pdb"))}

    rows = measure(crystals, positions, usalign, refs, own, "crystal")
    rows += measure(models, positions, usalign, refs, own, "model")
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    for xr in positions:
        s = df[(df.xr == xr) & df.res.notna()]
        if s.empty:
            continue
        print(f"\n===== XR {xr} =====")
        for kind in ("crystal", "model"):
            k = s[s.kind == kind]
            if k.empty:
                continue
            counts = k.rot.value_counts().to_dict()
            print(f"  {kind:8s} n={len(k):2d}  chi1 rotamers {counts}"
                  f"   residues {dict(k.aa.value_counts())}")
            print(f"           chi1 {k.chi1.min():7.1f}..{k.chi1.max():7.1f}   "
                  f"nearest held-out antenna {k.nearest_held.min():.2f}.."
                  f"{k.nearest_held.max():.2f} A")
    print(f"\nwrote {args.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
