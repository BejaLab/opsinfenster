#!/usr/bin/env python3
"""How much of a carotenoid's docking score comes from the half we never score on?

The orientation call is defined on 32 atoms -- ring A and the chain out to C6' -- so
everything past C6' is docked but never measured. That raises a fair question (user,
2026-11-11): if the distal half contributes little, drop it from the ligand. Truncation
would remove degrees of freedom we do not care about, stop pretending to know tails that
vary between antennas and are often unresolved, make salinixanthin dockable at all (41
rotatable bonds, undockable as a whole), and collapse the panel, since several
carotenoids share one ring-plus-chain.

This script measures the contribution rather than arguing about it. smina's scoring
function is a sum over atom pairs, so `--atom_terms` gives each ligand atom's share of
every term, and adding those up splits the total into what the descriptor atoms earn and
what the rest do.

Note the per-atom values are **already weighted**, which the file does not say: their
column sums equal smina's own "term values, before weighting" times the weights it
prints (48.46855 x -0.035579 = -1.7245 for gauss(o=0) on 8I2Z, and so for every term).
Weighting them again is the obvious mistake and it flips the sign of the result.

Three groups, by graph attachment to the descriptor:

* **descriptor** -- the 32 atoms the orientation RMSD is computed on;
* **distal** -- everything hanging off C6', i.e. the far ring and its substituents:
  the part truncation would remove;
* **proximal substituents** -- anything else (ring A's hydroxyl, for instance), which
  truncation keeps.

Usage: python scripts/measure_distal_contribution.py [--out analysis/distal_contribution.tsv]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from opsinfenster import config, resources, tools
from opsinfenster.dock import confs, poses

WEIGHT = re.compile(r"^(-?\d+\.\d+)\s+(\S+)$")


def smina_atom_terms(smina: Path, receptor: Path, ligand: Path,
                     tmp: Path) -> tuple[pd.DataFrame, dict, float]:
    """Per-atom term values, smina's own weights, and the affinity it reports."""
    out = tmp / "terms.txt"
    r = subprocess.run([str(smina), "--score_only", "-r", str(receptor), "-l", str(ligand),
                        "--atom_terms", str(out)], check=True, capture_output=True, text=True)
    weights = {}
    for line in r.stdout.splitlines():
        m = WEIGHT.match(line.strip())
        if m:
            weights[m.group(2)] = float(m.group(1))
    affinity = float(re.search(r"Affinity:\s*(-?\d+\.\d+)", r.stdout).group(1))

    lines = out.read_text().splitlines()
    cols = lines[0].split()
    rows = []
    for line in lines[1:]:
        if not line.strip() or line.strip() == "END" or "<" not in line:
            continue
        el, rest = line.split(None, 1)
        pos, rest = rest.split(">", 1)
        xyz = [float(v) for v in pos.strip().lstrip("<").split(",")]
        rows.append({"el": el, "x": xyz[0], "y": xyz[1], "z": xyz[2],
                     **dict(zip(cols[3:], [float(v) for v in rest.split()]))})
    return pd.DataFrame(rows), weights, affinity


def groups(mol, spec: confs.ChainSpec) -> dict[int, str]:
    """Label every heavy atom: descriptor, distal (hanging off C6') or substituent."""
    match = spec.match(mol)
    if match is None:
        raise ValueError("the backbone SMARTS does not match")
    names = dict(zip(spec.backbone.atom_names, match))
    desc = set(match)
    c6prime = names["C6'"]
    label = {i: "descriptor" for i in desc}
    # breadth-first from each non-descriptor atom back to the descriptor it hangs off
    for start in range(mol.GetNumAtoms()):
        if start in desc:
            continue
        seen, q, hit = {start}, deque([start]), None
        while q and hit is None:
            a = q.popleft()
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if j in desc:
                    hit = j
                    break
                if j not in seen:
                    seen.add(j)
                    q.append(j)
        label[start] = "distal" if hit == c6prime else "substituent"
    return label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("analysis/distal_contribution.tsv"))
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    cfg = config.load()
    smina = tools.require(tools.probe(cfg["tools"]), "smina")
    spec = confs.ChainSpec.from_config(cfg)
    fd = resources.frame_dir()
    manifest = json.loads((fd / "manifest.json").read_text())["references"]
    tmp = Path(tempfile.mkdtemp(prefix="opsinfenster-terms-"))

    rows = []
    for name, entry in manifest.items():
        if "duplicate_of" in entry:
            continue
        lig = fd / entry["ligand_sdf"]
        rec = fd / (entry["ligand_sdf"].replace(f"_{Path(lig).stem.split('_')[-1]}", "")
                    .replace(".sdf", "_protein.pdb"))
        if not rec.is_file():
            rec = fd / f"{Path(lig).stem.rsplit('_', 1)[0]}_protein.pdb"
        if not rec.is_file():
            print(f"[skip] {name}: no receptor next to {lig.name}")
            continue
        mol = poses.read_sdf(lig)[0]
        label = groups(mol, spec)
        terms, weights, affinity = smina_atom_terms(smina, rec, lig, tmp)
        term_cols = [c for c in terms.columns if c in weights]

        xyz = mol.GetConformer().GetPositions()
        per = {"descriptor": 0.0, "distal": 0.0, "substituent": 0.0}
        counts = {k: 0 for k in per}
        for _, t in terms.iterrows():
            d = np.linalg.norm(xyz - np.array([t.x, t.y, t.z]), axis=1)
            k = int(np.argmin(d))
            if d[k] > 0.1:                      # a hydrogen smina added: skip
                continue
            score = sum(t[c] for c in term_cols)
            per[label[k]] += score
            counts[label[k]] += 1
        total = sum(per.values())
        rows.append({"reference": name, "carotenoid": entry["carotenoid"],
                     "affinity": affinity, "sum_atom_terms": round(total, 3),
                     **{f"{k}_score": round(v, 3) for k, v in per.items()},
                     **{f"n_{k}": v for k, v in counts.items()},
                     "distal_fraction": round(per["distal"] / total, 3) if total else None})
        print(f"{name:22s} {entry['carotenoid']:14s} affinity {affinity:7.2f}  "
              f"descriptor {per['descriptor']:7.2f} ({counts['descriptor']:2d} atoms)  "
              f"distal {per['distal']:6.2f} ({counts['distal']:2d})  "
              f"subst {per['substituent']:5.2f} ({counts['substituent']:2d})  "
              f"-> distal {100 * per['distal'] / total:4.1f} %", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out}")
    print(f"distal share of the score: {100 * df.distal_fraction.min():.1f} - "
          f"{100 * df.distal_fraction.max():.1f} %, median "
          f"{100 * df.distal_fraction.median():.1f} %")


if __name__ == "__main__":
    main()
