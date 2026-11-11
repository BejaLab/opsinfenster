#!/usr/bin/env python3
"""Add every deposited PR/XR antenna complex to the XR reference frame, rebuild the box.

``build_reference_frame.py`` put the prior work's session (8I2Z, 9JOW, two
HeimdallR1 QM/MM models) into the 3DDL:A frame. PLAN.md section 6 makes every
known PR/XR-type complex a reference of its class, and the box is built from
all known antennas (2026-11-08, user). This script adds the other four:

    3DDL.A  salinixanthin (SXN)  -- the frame structure itself, no transform
    9JOU.A  zeaxanthin    (K3I)
    9JOV.A  myxol         (A1L4O)
    9WFA.A  lutein        (LUT)

Each is superposed onto deposited 3DDL chain A with US-align (opsinfenster.align),
its carotenoid taken as the copy nearest the frame's retinal anchor, and written
next to the existing references. The manifest's HeimdallR1_Fuco (the session
copy) is marked as a duplicate of HeimdallR1_Fuco_src -- the same coordinates to
1e-4 A -- so it is neither scored twice nor counted twice.

The box is rebuilt from the union of all distinct reference carotenoids with
smina's convention, ``size = extent + 2 * autobox_add`` (padding on all six sides).

Usage: python scripts/extend_reference_frame.py [--autobox-add 2.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from opsinfenster import align, config, io, refs, resources, tools
from opsinfenster.dock import poses
from opsinfenster.dock.box import Box

NEW = {  # name -> (PDB id, chain, CCD, carotenoid)
    "3DDL.A": ("3DDL", "A", "SXN", "salinixanthin"),
    "9JOU.A": ("9JOU", "A", "K3I", "zeaxanthin"),
    "9JOV.A": ("9JOV", "A", "A1L4O", "myxol"),
    "9WFA.A": ("9WFA", "A", "LUT", "lutein"),
}
DUPLICATES = {"HeimdallR1_Fuco": "HeimdallR1_Fuco_src"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("cache/structures"))
    ap.add_argument("--autobox-add", type=float, default=2.0)
    args = ap.parse_args()

    cfg = config.load()
    anchor = np.array(cfg["anchor"]["xyz"])
    bb = poses.Backbone.from_config(cfg["backbone"])
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    out = resources.frame_dir()
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text())

    frame = io.read_structure(args.cache / "3DDL.cif")
    for name, (pdb, chain, ccd, carotenoid) in NEW.items():
        st = io.read_structure(args.cache / f"{pdb}.cif")
        entry = {"orientation_class": "PR/XR", "carotenoid_ccd": ccd, "carotenoid": carotenoid,
                 "source": f"PDB:{pdb} chain {chain}"}
        if pdb == "3DDL":
            entry["usalign_to_3DDL_A"] = "identity (the frame itself)"
        else:
            aln = align.usalign(st, chain, frame, "A", usalign)
            st = align.superpose(st, aln)
            entry["usalign_to_3DDL_A"] = {"tm_ref": aln.tm_ref, "rmsd": aln.rmsd,
                                          "n_aligned": aln.n_aligned}
        cands = refs.noncovalent_ligands(st, {ccd})
        if not cands:
            raise SystemExit(f"{name}: no {ccd} found")
        lig = min(cands, key=lambda c: float(np.linalg.norm(c.xyz.mean(0) - anchor)))
        stem = f"{name.replace('.', '_')}_{ccd}"
        refs.write_sdf([lig], out / f"{stem}.sdf")
        # protein chain only, in the frame, like the existing *_protein.pdb
        prot = st.clone()
        prot.remove_ligands_and_waters()
        model = prot[0]
        for other in [c.name for c in model if c.name != chain]:
            model.remove_chain(other)
        prot.setup_entities()
        prot.write_pdb(str(out / f"{name.replace('.', '_')}_protein.pdb"))
        entry.update({"atoms": len(lig.names), "ligand_sdf": f"{stem}.sdf",
                      "ligand_chain": lig.chain, "ligand_seqnum": lig.seqnum})
        manifest["references"][name] = entry
        print(f"{name}: {ccd} {len(lig.names)} atoms from chain {lig.chain}, "
              f"{entry['usalign_to_3DDL_A']}")

    for dup, orig in DUPLICATES.items():
        manifest["references"][dup]["duplicate_of"] = orig

    distinct = {k: v for k, v in manifest["references"].items() if "duplicate_of" not in v}
    from rdkit import Chem

    mols, xyz = [], []
    for name, e in distinct.items():
        m = poses.read_sdf(out / e["ligand_sdf"])[0]
        m.SetProp("_Name", name)
        mols.append(m)
        xyz.append(m.GetConformer().GetPositions())
    with Chem.SDWriter(str(out / "reference_carotenoids.sdf")) as w:
        for m in mols:
            w.write(m)
    allxyz = np.vstack(xyz)
    box = Box.around(allxyz, args.autobox_add)
    manifest["box"] = {
        "convention": "smina: size = extent + 2 * autobox_add (padding on all six sides)",
        "built_from": sorted(distinct),
        "autobox_add": args.autobox_add,
        "center": [round(c, 3) for c in box.center],
        "size": [round(s, 3) for s in box.size],
        "n_atoms": int(len(allxyz)),
        "smina_flags": " ".join(box.smina_args()),
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")

    loaded = poses.load_references(man_path, bb, anchor)
    print(f"\n{len(loaded)} distinct references:",
          ", ".join(f"{r.name} ({r.orientation_class})" for r in loaded))
    print("box:", manifest["box"]["smina_flags"])


if __name__ == "__main__":
    main()
