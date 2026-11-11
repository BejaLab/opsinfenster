#!/usr/bin/env python3
"""Can occupancy tell the Kin4B8-like pose from the NM-R3-like pose? A fair 1-vs-1 test.

The panel-wide occupancy ratio is biased: the PR/XR class has **seven** reference
antennas and NQ has **one**, and a pose's distance to a class is the minimum over that
class's references. A minimum over seven is systematically smaller than a minimum over
one, so the ratio n_PRXR / (n_PRXR + n_NQ) is inflated for every structure.

This rescores every pose against exactly **two** references -- 8I2Z.A (the Kin4B8-like
pose) and 9JOW.A (the NM-R3-like pose) -- so each class gets one reference and the
comparison is symmetric. Everything else (box, cutoff, backbone metric) is unchanged.

Usage: python scripts/exp_pairwise_orientation.py [--dir analysis/exp_model_retinal]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import config, resources
from opsinfenster.dock import poses, select

PAIR = {"8I2Z.A": "PR/XR", "9JOW.A": "NQ"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("analysis/exp_model_retinal"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.dir / "poses_pairwise.tsv.gz"

    cfg = config.load()
    fd = resources.frame_dir()
    bb = poses.Backbone.from_config(cfg["backbone"])
    anchor = np.array(cfg["anchor"]["xyz"])
    refs = [r for r in poses.load_references(fd / "manifest.json", bb, anchor)
            if r.name in PAIR]
    assert len(refs) == 2, [r.name for r in refs]          # one per class, symmetric
    assert {r.name: r.orientation_class for r in refs} == PAIR

    meta = {p.stem: json.loads(p.read_text())
            for p in (args.dir / "receptors").glob("*.json")}
    rows = []
    sdfs = sorted((args.dir / "docking").rglob("*.sdf"))
    for i, sdf in enumerate(sdfs, 1):
        tag = sdf.parent.name
        lig, seed = sdf.stem.split("__s")
        protein, source, structure, ret = tag.split("__")
        sc = poses.score_poses(poses.read_sdf(sdf), refs, bb, anchor, ligand=lig)
        a = select.assign_orientations(sc, cfg["selection"]["max_orientation_rmsd"])
        a["protein"], a["source"], a["structure"] = protein, source, structure
        a["retinal"] = "kept" if ret == "ret+" else "removed"
        a["seed"] = int(seed)
        a["tm_to_frame"] = meta.get(tag, {}).get("tm_to_frame")
        rows.append(a)
        if i % 100 == 0:
            print(f"  {i}/{len(sdfs)}", flush=True)
    allp = pd.concat(rows, ignore_index=True)
    allp.to_csv(out, sep="\t", index=False)
    print(f"wrote {out} ({len(allp)} poses, references {[r.name for r in refs]})")


if __name__ == "__main__":
    main()
