#!/usr/bin/env python3
"""Map query residues onto XR (3DDL) numbering with US-align.

This is PLAN.md section 5 step 2 in miniature: superpose the query on XR and
read the residue correspondence, so a position quoted in XR numbering can be
looked up in any structure. Sequence alignment is not good enough for this --
at 25-35% identity it wanders by a residue or two exactly in the loops, which
is where the fenestration position sits.

Usage:
  python scripts/map_to_xr.py STRUCT[:CHAIN] ... --positions 156 207
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import gemmi

XR_DEFAULT = Path("cache/structures/3DDL.cif")


# Modified residues that US-align must still see as polymer. The retinal-binding
# lysine is the one that matters: gemmi writes LYR as HETATM, US-align then drops
# it from the alignment, and because the residue is still in our own CA list every
# position *after* it is read off by one -- silently, on every retinal-bound
# structure. It also makes the reference lysine (XR 240 / BR 216) align to a gap,
# which is exactly what the BR 216 sanity check of PLAN 5 step 2 is there to catch.
# The production path splits LYR into LYS + RET during cleanup; this prototype just
# renames it so the backbone stays visible.
MODRES = {"LYR": "LYS"}


def chain_to_pdb(path: Path, chain: str, out: Path) -> list[int]:
    """Write one chain as PDB; return the author seq numbers of its residues."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    for ch in list(model):
        if ch.name != chain:
            model.remove_chain(ch.name)
    for ch in model:
        for res in ch:
            if res.name in MODRES:
                # Renaming is enough: US-align reads CA only. The retinal atoms ride
                # along, so this PDB is for superposition, not for chemistry.
                res.name = MODRES[res.name]
                res.het_flag = "A"
    nums = []
    for ch in model:
        for res in ch:
            if res.find_atom("CA", "*"):
                nums.append(res.seqid.num)
    st.setup_entities()
    st.write_pdb(str(out))
    return nums


def usalign(query: Path, ref: Path) -> tuple[str, str]:
    r = subprocess.run(["USalign", str(query), str(ref)],
                       capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith('(":" denotes'):
            return lines[i + 1].strip(), lines[i + 3].strip()
    raise RuntimeError("could not find the alignment block in US-align output")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("targets", nargs="+", help="file.cif[:CHAIN]")
    ap.add_argument("--xr", type=Path, default=XR_DEFAULT)
    ap.add_argument("--xr-chain", default="A")
    ap.add_argument("--positions", type=int, nargs="+", default=[156])
    args = ap.parse_args()

    aa3 = {v: k for k, v in gemmi.ResidueInfo.__dict__.items()} if False else None
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ref_pdb = tdp / "xr.pdb"
        ref_nums = chain_to_pdb(args.xr, args.xr_chain, ref_pdb)

        print("\t".join(["structure", "chain", "TM", "RMSD", "%id"]
                        + [f"XR{p}" for p in args.positions]))
        for target in args.targets:
            path, _, chain = target.partition(":")
            p = Path(path)
            chain = chain or "A"
            q_pdb = tdp / f"{p.stem}_{chain}.pdb"
            try:
                q_nums = chain_to_pdb(p, chain, q_pdb)
                qa, ra = usalign(q_pdb, ref_pdb)
            except Exception as exc:  # noqa: BLE001
                print(f"{p.stem}\t{chain}\tFAILED: {exc}")
                continue

            qi = ri = 0
            mapping: dict[int, str] = {}
            for cq, cr in zip(qa, ra):
                if cr != "-" and cq != "-":
                    mapping[ref_nums[ri]] = f"{cq}{q_nums[qi]}"
                if cq != "-":
                    qi += 1
                if cr != "-":
                    ri += 1

            out = subprocess.run(["USalign", str(q_pdb), str(ref_pdb)],
                                 capture_output=True, text=True).stdout
            tm = re.search(r"TM-score=\s*([\d.]+).*Structure_2", out)
            rms = re.search(r"RMSD=\s*([\d.]+)", out)
            sid = re.search(r"Seq_ID=n_identical/n_aligned=\s*([\d.]+)", out)
            cells = [mapping.get(pos, "-") for pos in args.positions]
            print("\t".join([p.stem, chain,
                             tm.group(1) if tm else "?",
                             rms.group(1) if rms else "?",
                             sid.group(1) if sid else "?"] + cells))


if __name__ == "__main__":
    main()
