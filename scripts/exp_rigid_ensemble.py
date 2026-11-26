#!/usr/bin/env python3
"""Rigid docking of a realistic conformer ensemble, against the flexible baseline.

Why: smina samples every polyene single bond as a free torsion with no torsional
potential, so it invents conformations that cannot exist. Measured over the eight
real antenna complexes, the main-chain torsions sit at median 3.3 deg from planar
(p90 16.1, only 6 % beyond 30 deg, those being the ring-chain junctions); the
flexible docking output sits at median 0.9 but p90 78.1, with 37 % beyond 30 deg.

The fix is to take the torsions out of the search and into the input: a PDBQT with
one rigid ROOT freezes them at the conformer's values, and conformational freedom
comes from docking an *ensemble* instead. The machinery -- the envelope, the two
relaxation protocols, the spread selection and the torsion tree -- is now
``opsinfenster.dock.confs``, with its parameters under ``ensemble:`` in the config;
this script is the experiment that produced them and the harness that re-measures
them on the 12 native protein-antenna pairs.

What it tests that the package does not: whether the best assigned pose is the right
orientation class for a protein whose answer is known. ``opsinfenster dock`` runs the
same chain on structures whose answer is not.

Usage: python scripts/exp_rigid_ensemble.py [--n-confs 300] [--keep 20]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

from opsinfenster import config, resources, tools
from opsinfenster.dock import confs, poses, run, select
from opsinfenster.dock.box import Box

# protein, source, structure, its own antenna
NATIVE = [("Kin4B8", "crystal", "8I2Z", "ZEA"), ("Kin4B8", "model", "Kin4B8_WT", "ZEA"),
          ("psXR", "crystal", "9WFA", "LUT"), ("psXR", "model", "psXR", "LUT"),
          ("NM-R1", "crystal", "9JOU", "ZEA"), ("NM-R1", "model", "NM-R1", "ZEA"),
          ("GR", "crystal", "6NWD", "ECHI"), ("GR", "model", "GR", "ECHI"),
          ("HeimdallR1", "crystal", "9JTQ", "FUCO"), ("HeimdallR1", "model", "HeimdallR1", "FUCO"),
          ("NM-R3", "crystal", "9JOW", "MYXOL"), ("NM-R3", "model", "NM-R3", "MYXOL")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("analysis/exp_rigid_ensemble"))
    ap.add_argument("--dock-dir", type=Path, default=Path("analysis/exp_model_retinal"))
    ap.add_argument("--n-confs", type=int, default=300)
    ap.add_argument("--keep", type=int, default=20)
    ap.add_argument("--cpu", type=int, default=4)
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    cfg = config.load()
    found = tools.probe(cfg["tools"])
    smina = tools.require(found, "smina")
    obabel = tools.require(found, "obabel")
    fd = resources.frame_dir()
    spec = confs.ChainSpec.from_config(cfg)
    envelope = confs.Envelope.from_config(cfg["ensemble"]["envelope"])
    refs = poses.load_references(fd / "manifest.json", spec.backbone, spec.anchor)
    box, _ = Box.from_manifest(fd / "manifest.json")
    params = run.DockParams(int(cfg["docking"]["exhaustiveness"]),
                            int(cfg["docking"]["num_modes"]), 1, args.cpu)
    (args.out / "confs").mkdir(parents=True, exist_ok=True)

    # 1. one ensemble per ligand, reused for every receptor
    ens = {}
    for lig in sorted({name for *_, name in NATIVE}):
        mol, picked = confs.generate(resources.data_path("ligands", f"{lig}.sdf"), spec,
                                     envelope, args.n_confs, args.keep,
                                     int(cfg["ensemble"]["seed"]))
        ens[lig] = (mol, picked)
        if picked:
            bend = [c.shape.bend for c in picked]
            op = [c.shape.out_plane for c in picked]
            nr = sum(c.protocol == confs.RESTRAINED for c in picked)
            print(f"{lig}: {len(picked)} conformers kept ({len(picked) - nr} free MMFF, "
                  f"{nr} restrained), bend {min(bend):.0f}-{max(bend):.0f} deg, "
                  f"out-of-plane {min(op):.2f}-{max(op):.2f} A", flush=True)
        else:
            print(f"{lig}: NO conformer inside the envelope", flush=True)

    # 2. rigid-dock each conformer, pool the poses per receptor
    rows, t0 = [], time.time()
    for protein, source, structure, lig in NATIVE:
        rec = args.dock_dir / "receptors" / f"{protein}__{source}__{structure}__ret+.pdb"
        if not rec.is_file():
            print(f"[skip] {rec} missing")
            continue
        mol, picked = ens[lig]
        pooled = []
        for j, c in enumerate(picked):
            tag = f"{protein}__{source}__{structure}__{lig}__c{j:02d}"
            pq = confs.write_rigid_pdbqt(mol, c.cid, args.out / "confs" / f"{tag}.pdbqt",
                                         obabel, spec)
            out = args.out / "docking" / f"{tag}.sdf"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.is_file():
                run.dock(smina, rec, pq, out, box, params, log=out.with_suffix(".log"))
            ms = poses.read_sdf(out)
            if not ms:
                continue
            sc = poses.score_poses(ms, refs, spec.backbone, spec.anchor, ligand=lig)
            a = select.assign_orientations(sc, cfg["selection"]["max_orientation_rmsd"])
            a["conformer"], a["bend"], a["conf_p90"] = j, c.shape.bend, c.shape.p90
            pooled.append(a)
        if not pooled:
            continue
        p = pd.concat(pooled, ignore_index=True)
        p["protein"], p["source"], p["structure"], p["ligand"] = protein, source, structure, lig
        rows.append(p)
        print(f"  {protein} {source} {structure} + {lig}: {len(p)} pooled poses "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
    allp = pd.concat(rows, ignore_index=True)
    allp.to_csv(args.out / "poses.tsv.gz", sep="\t", index=False)
    print(f"wrote {args.out / 'poses.tsv.gz'} ({len(allp)} poses)")


if __name__ == "__main__":
    main()
