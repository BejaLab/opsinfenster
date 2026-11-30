#!/usr/bin/env python3
"""How much do the structure source (crystal vs AlphaFold 3) and retinal change docking?

Two calibration experiments run as one factorial design:

    source   crystal | AF3 model        (method-matched models of the same proteins)
    retinal  kept    | removed          (kept or removed at preparation)
    ligand   the nine-carotenoid panel
    seed     2 docking seeds            (the noise floor every effect is judged against)

Everything else is the production setting: the shared 8-antenna box (smina
convention, 2 A padding), exhaustiveness 16, 20 modes. Each pose is scored
against all eight reference carotenoids and given an orientation class on the
whole-backbone RMSD (cutoff from the config).

Holo crystal structures are docked with their native carotenoid removed, so
"crystal" here partly means "groove pre-shaped by a carotenoid": the apo crystal
structures (NM-R3 9JOX and 5B2N, GR 6NWD, HeimdallR1 9JTQ, and every non-binder)
are what separate the method from induced fit.

Resumable: a receptor or docking output already on disk is not recomputed.

Usage: python scripts/exp_model_retinal.py [--out analysis/exp_model_retinal] [-j 5] [--cpu 4]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import config, io, resources, tools
from opsinfenster.dock import poses, prep, run, select
from opsinfenster.dock.box import Box

CACHE = Path("cache/structures")
AF3 = resources.data_dir() / "af3"

# protein, binder (yes/no), expected class if binder, crystal (pdb, chain, state), model
PROTEINS = [
    ("SrXR",       "yes", "PR/XR", [("3DDL", "A", "holo")],                 "af3_opsinfenster_refs/best/SrXR_best"),
    ("Kin4B8",     "yes", "PR/XR", [("8I2Z", "A", "holo")],                 "af3_opsinfenster_refs/best/Kin4B8_WT_best"),
    ("psXR",       "yes", "PR/XR", [("9WFA", "A", "holo")],                 "af3_opsinfenster_refs/best/psXR_best"),
    ("NM-R1",      "yes", "PR/XR", [("9JOU", "A", "holo")],                 "af3_opsinfenster_refs/best/NM-R1_best"),
    ("NM-R3",      "yes", "NQ",    [("9JOW", "A", "holo"), ("9JOX", "A", "apo"),
                                    ("5B2N", "A", "apo")],                  "af3_opsinfenster_refs/best/NM-R3_best"),
    ("GR",         "yes", "PR/XR", [("6NWD", "A", "apo")],                  "af3_opsinfenster_refs/best/GR_best"),
    ("HeimdallR1", "yes", "PR/XR", [("9JTQ", "A", "apo")],                  "af3_opsinfenster_refs/best/HeimdallR1_best"),
    ("DeNaR",      "no",  None,    [("3X3B", "A", "apo")],                  "af3_opsinfenster_refs/best/DeNaR_best"),
    ("GPR",        "no",  None,    [("8CQC", "A", "apo")],                  "af3_opsinfenster_constructs/best/GPR_8CQC_best"),
    ("BPR",        "no",  None,    [("4KNF", "A", "apo")],                  "af3_opsinfenster_constructs/best/BPR_4KNF_best"),
    ("Med12",      "no",  None,    [("4JQ6", "A", "apo")],                  "af3_opsinfenster/best/Med12_WT_best"),
    ("MACR",       "no",  None,    [("8RSO", "A", "apo")],                  "af3_opsinfenster_refs/best/MACR_WT_best"),
    ("PsPR",       "no",  None,    [("9R22", "A", "apo")],                  "af3_opsinfenster_refs/best/PsPR_WT_best"),
    ("ESR",        "no",  None,    [("4HYJ", "A", "apo")],                  "af3_opsinfenster_refs/best/ESR_WT_best"),
]
SEEDS = (1, 2)


def structures() -> list[dict]:
    out = []
    for protein, binder, expected, crystals, model in PROTEINS:
        for pdb, chain, state in crystals:
            out.append(dict(protein=protein, binder=binder, expected=expected, source="crystal",
                            structure=pdb, state=state, chain=chain,
                            path=CACHE / f"{pdb}.cif"))
        out.append(dict(protein=protein, binder=binder, expected=expected, source="model",
                        structure=Path(model).name.removesuffix("_best"), state="apo",
                        chain="A", path=AF3 / model / "query_model.cif"))
    return out


def dock_one(job: dict) -> dict:
    t = time.time()
    if not job["out"].is_file():
        run.dock(job["smina"], job["receptor"], job["ligand_sdf"], job["out"], job["box"],
                 job["params"], log=job["out"].with_suffix(".log"))
    return {**{k: job[k] for k in ("key",)}, "seconds": time.time() - t}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("analysis/exp_model_retinal"))
    # jobs * cpu is what the machine actually carries: keep it well under the core
    # count, since smina saturates every thread it is given (2026-11-26, user).
    ap.add_argument("-j", "--jobs", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="limit to these proteins (pilot)")
    ap.add_argument("--ligands", nargs="*", help="limit to these ligands (pilot)")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = ap.parse_args()

    cfg = config.load()
    found = tools.probe(cfg["tools"])
    usalign, smina = tools.require(found, "usalign"), tools.require(found, "smina")
    frame_dir = resources.frame_dir()
    frame = io.read_structure(frame_dir / "XR_3DDL_numbering.pdb")
    box, _ = Box.from_manifest(frame_dir / "manifest.json")
    bb = poses.Backbone.from_config(cfg["backbone"])
    anchor = np.array(cfg["anchor"]["xyz"])
    refs = poses.load_references(frame_dir / "manifest.json", bb, anchor)
    params = run.DockParams(int(cfg["docking"]["exhaustiveness"]), int(cfg["docking"]["num_modes"]),
                            0, args.cpu)
    ligands = {k: resources.data_path("ligands", f"{k}.sdf") for k in cfg["ligands"]
               if not args.ligands or k in args.ligands}

    # 1. receptors
    recs = []
    for s in structures():
        if args.only and s["protein"] not in args.only:
            continue
        if not s["path"].is_file():
            print(f"[skip] {s['structure']}: {s['path']} missing")
            continue
        for keep in (True, False):
            tag = f"{s['protein']}__{s['source']}__{s['structure']}__ret{'+' if keep else '-'}"
            path = args.out / "receptors" / f"{tag}.pdb"
            meta_p = path.with_suffix(".json")
            if meta_p.is_file():
                meta = json.loads(meta_p.read_text())
            else:
                r, _ = prep.prepare(s["path"], path, frame, usalign, keep, s["chain"])
                meta = dict(retinal_in=r.retinal_in, retinal_kept=r.retinal_kept,
                            tm_to_frame=r.tm_to_frame, rmsd_to_frame=r.rmsd_to_frame,
                            removed_hetero=r.n_removed_hetero)
                meta_p.write_text(json.dumps(meta))
            if keep and not meta["retinal_kept"]:
                print(f"[note] {tag}: input has no retinal, the 'kept' arm is skipped")
                continue
            recs.append({**s, "retinal": "kept" if keep else "removed", "tag": tag,
                         "receptor": path, **meta})
    print(f"{len(recs)} receptors")

    # 2. docking
    jobs = []
    for r, (lig, sdf), seed in itertools.product(recs, ligands.items(), args.seeds):
        out = args.out / "docking" / r["tag"] / f"{lig}__s{seed}.sdf"
        jobs.append(dict(key=(r["tag"], lig, seed), smina=smina, receptor=r["receptor"],
                         ligand_sdf=sdf, out=out, box=box,
                         params=run.DockParams(params.exhaustiveness, params.num_modes, seed,
                                               args.cpu)))
    todo = [j for j in jobs if not j["out"].is_file()]
    print(f"{len(jobs)} docking runs, {len(todo)} to do, {args.jobs} workers x {args.cpu} cpu")
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(dock_one, j) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()                       # re-raise anything the worker hit
            if i % 10 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"  {i}/{len(futs)} done, {el/60:.1f} min, ~{el/i*(len(futs)-i)/60:.0f} min left",
                      flush=True)

    # 3. scoring
    rows = []
    rec_by_tag = {r["tag"]: r for r in recs}
    for j in jobs:
        tag, lig, seed = j["key"]
        r = rec_by_tag[tag]
        mols = poses.read_sdf(j["out"])
        sc = poses.score_poses(mols, refs, bb, anchor, ligand=lig)
        asg = select.assign_orientations(sc, cfg["selection"]["max_orientation_rmsd"])
        heavy = [m.GetConformer().GetPositions()[[a.GetIdx() for a in m.GetAtoms()
                                                  if a.GetAtomicNum() > 1]] for m in mols]
        asg["wall_atoms"] = [int((~box.contains(x, margin=1.0)).sum()) for x in heavy]
        for k in ("protein", "binder", "expected", "source", "structure", "state", "retinal",
                  "tm_to_frame"):
            asg[k] = r[k]
        asg["seed"] = seed
        rows.append(asg)
    allp = pd.concat(rows, ignore_index=True)
    allp.to_csv(args.out / "poses.tsv.gz", sep="\t", index=False)
    print(f"wrote {args.out / 'poses.tsv.gz'} ({len(allp)} poses)")


if __name__ == "__main__":
    main()
