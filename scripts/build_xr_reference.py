#!/usr/bin/env python3
"""Build the complete XR numbering reference from 3DDL.

PLAN.md section 4 makes XR (3DDL) the reference for numbering. Neither chain of
3DDL is complete: chain A is missing residues 212-217 and chain B is missing
213-219. That matters, because XR 212 is one of the TM6 positions Das et al.
identify (it is Tyr209 in Kin4B8, whose mutation drops energy transfer to
~18%), and a reference without it cannot report that position at all. Worse, a
US-align run against chain A silently shifts the local correspondence by one
residue there, so Kin4B8 Ser208/Tyr209 come out mapped to XR 211/-- instead of
XR 211/212.

So: take chain A as the frame, superpose chain B onto it, and graft in the
residues chain A lacks. The grafted residues are identical copies of the same
protein, so this is a completion, not a chimera -- but every grafted residue is
listed on stderr so it is never silent.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gemmi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif", type=Path, default=Path("cache/structures/3DDL.cif"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/reference_frame/XR_3DDL_numbering.pdb"))
    ap.add_argument("--frame-chain", default="A")
    ap.add_argument("--donor-chain", default="B")
    args = ap.parse_args()

    st = gemmi.read_structure(str(args.cif))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]

    frame = model[args.frame_chain]
    donor = model[args.donor_chain]

    have = {r.seqid.num for r in frame if r.find_atom("CA", "*")}
    donor_have = {r.seqid.num: r for r in donor if r.find_atom("CA", "*")}
    missing = sorted(set(donor_have) - have)

    # superpose donor onto frame on their shared CA atoms
    shared = sorted(have & set(donor_have))
    frame_res = {r.seqid.num: r for r in frame if r.find_atom("CA", "*")}
    a = [frame_res[n].find_atom("CA", "*").pos for n in shared]
    b = [donor_have[n].find_atom("CA", "*").pos for n in shared]
    sup = gemmi.superpose_positions(a, b)
    print(f"superposed chain {args.donor_chain} onto {args.frame_chain}: "
          f"{len(shared)} CA, RMSD {sup.rmsd:.3f} A")

    out_st = gemmi.Structure()
    out_st.spacegroup_hm = "P 1"
    out_model = gemmi.Model("1")
    out_chain = gemmi.Chain("A")
    grafted = []
    for num in sorted(have | set(donor_have)):
        if num in frame_res:
            out_chain.add_residue(frame_res[num])
        elif num in donor_have:
            src = donor_have[num]
            res = gemmi.Residue()
            res.name, res.seqid, res.het_flag = src.name, src.seqid, src.het_flag
            for atom in src:
                new = gemmi.Atom()
                new.name, new.element = atom.name, atom.element
                new.b_iso, new.occ = atom.b_iso, atom.occ
                new.pos = gemmi.Position(sup.transform.apply(atom.pos))
                res.add_atom(new)
            out_chain.add_residue(res)
            grafted.append(num)
    out_model.add_chain(out_chain)
    out_st.add_model(out_model)
    out_st.setup_entities()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_st.write_pdb(str(args.out))
    n = len([r for r in out_chain if r.find_atom("CA", "*")])
    print(f"grafted from chain {args.donor_chain}: {grafted or 'none'}")
    print(f"wrote {args.out}: {n} residues "
          f"(chain A alone had {len(have)})")
    still = [x for x in range(min(have), max(have) + 1)
             if x not in {r.seqid.num for r in out_chain}]
    print(f"still missing: {still or 'none'}")


if __name__ == "__main__":
    main()
