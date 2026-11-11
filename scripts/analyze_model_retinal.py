#!/usr/bin/env python3
"""Summarise exp_model_retinal: effect of retinal, of structure source, and docking noise.

Reads ``poses.tsv.gz`` written by ``exp_model_retinal.py``. Per docking run
(structure x retinal x ligand x seed) it takes

* the **top pose** (best ``minimizedAffinity`` of all poses) and its orientation;
* the **best assigned pose** (best affinity among poses that fit an orientation);
* the fraction of poses in each class, and wall contact of the top pose;

and per structure x retinal x seed the **winner** across the panel (best assigned
pose), as PLAN.md section 6 defines it. Then it compares matched pairs:

    retinal   kept vs removed, same structure, ligand, seed
    source    crystal vs model, same protein, ligand, retinal, seed (holo and apo apart)
    seed      seed 1 vs seed 2, same everything else -- the noise floor

An effect means something only where it exceeds the seed-to-seed disagreement.

Usage: python scripts/analyze_model_retinal.py [--dir analysis/exp_model_retinal]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AFF = "minimizedAffinity"
RUN = ["protein", "binder", "expected", "source", "structure", "state", "retinal", "ligand",
       "seed"]


def per_run(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in p.groupby(RUN, dropna=False, sort=False):
        g = g.sort_values(AFF)
        top = g.iloc[0]
        a = g[g.orientation.notna()]
        best = a.iloc[0] if len(a) else None
        rows.append({**dict(zip(RUN, key)),
                     "top_orientation": top.orientation if isinstance(top.orientation, str)
                     else "none",
                     "top_affinity": top[AFF], "top_wall": top.wall_atoms,
                     "best_orientation": best.orientation if best is not None else "none",
                     "best_affinity": best[AFF] if best is not None else np.nan,
                     "best_rmsd": best.rmsd if best is not None else np.nan,
                     "frac_PRXR": (g.orientation == "PR/XR").mean(),
                     "frac_NQ": (g.orientation == "NQ").mean(),
                     "frac_wall": (g.wall_atoms > 0).mean()})
    return pd.DataFrame(rows)


def winners(r: pd.DataFrame) -> pd.DataFrame:
    """Per structure x retinal x seed: the panel's best assigned pose (PLAN.md section 6)."""
    keys = ["protein", "binder", "expected", "source", "structure", "state", "retinal", "seed"]
    out = []
    for key, g in r.groupby(keys, dropna=False, sort=False):
        a = g.dropna(subset=["best_affinity"]).sort_values("best_affinity")
        w = a.iloc[0] if len(a) else None
        out.append({**dict(zip(keys, key)),
                    "winner": w.ligand if w is not None else "none",
                    "winner_orientation": w.best_orientation if w is not None else "none",
                    "winner_affinity": w.best_affinity if w is not None else np.nan,
                    "n_assigned": len(a)})
    return pd.DataFrame(out)


def pairs(r: pd.DataFrame, by: str, a: str, b: str, keys: list[str]) -> pd.DataFrame:
    """Matched pairs of runs differing only in ``by`` (value ``a`` vs ``b``)."""
    left = r[r[by] == a].set_index(keys)
    right = r[r[by] == b].set_index(keys)
    idx = left.index.intersection(right.index)
    left, right = left.loc[idx], right.loc[idx]
    return pd.DataFrame({
        "d_top": (right.top_affinity - left.top_affinity).values,
        "d_best": (right.best_affinity - left.best_affinity).values,
        "top_flip": (right.top_orientation.values != left.top_orientation.values),
        "best_flip": (right.best_orientation.values != left.best_orientation.values),
        "a_top": left.top_orientation.values, "b_top": right.top_orientation.values,
    }, index=idx)


def describe(name: str, d: pd.DataFrame) -> dict:
    return {"comparison": name, "n": len(d),
            "median_|d_top|": d.d_top.abs().median(),
            "p90_|d_top|": d.d_top.abs().quantile(0.9),
            "max_|d_top|": d.d_top.abs().max(),
            "top_flip_%": 100 * d.top_flip.mean(),
            "best_flip_%": 100 * d.best_flip.mean()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("analysis/exp_model_retinal"))
    args = ap.parse_args()

    p = pd.read_csv(args.dir / "poses.tsv.gz", sep="\t")
    r = per_run(p)
    r.to_csv(args.dir / "runs.tsv", sep="\t", index=False)
    w = winners(r)
    w.to_csv(args.dir / "winners.tsv", sep="\t", index=False)
    print(f"{len(p)} poses, {len(r)} runs, {len(w)} structure x retinal x seed cells\n")

    # --- 1. the noise floor, and the two effects, as matched pairs -------------
    base = ["protein", "structure", "source", "state", "ligand"]
    rows = [describe("seed 1 vs 2", pairs(r, "seed", 1, 2, base + ["retinal"])),
            describe("retinal kept vs removed", pairs(r, "retinal", "kept", "removed",
                                                     base + ["seed"]))]
    # crystal vs model: match on protein, ligand, retinal, seed; one row per crystal
    cr = r[r.source == "crystal"].copy()
    mo = r[r.source == "model"].copy()
    k = ["protein", "ligand", "retinal", "seed"]
    m = cr.merge(mo, on=k, suffixes=("_c", "_m"))
    src = pd.DataFrame({"d_top": m.top_affinity_m - m.top_affinity_c,
                        "d_best": m.best_affinity_m - m.best_affinity_c,
                        "top_flip": m.top_orientation_m != m.top_orientation_c,
                        "best_flip": m.best_orientation_m != m.best_orientation_c})
    rows.append(describe("crystal vs model (all)", src))
    for st in ("holo", "apo"):
        s = m[m.state_c == st]
        rows.append(describe(f"crystal vs model ({st} crystals)", pd.DataFrame({
            "d_top": s.top_affinity_m - s.top_affinity_c,
            "d_best": s.best_affinity_m - s.best_affinity_c,
            "top_flip": s.top_orientation_m != s.top_orientation_c,
            "best_flip": s.best_orientation_m != s.best_orientation_c})))
    eff = pd.DataFrame(rows)
    print("Effects against the seed-to-seed noise floor "
          "(affinities in kcal/mol, flips = the orientation class changed):")
    print(eff.round(3).to_string(index=False), "\n")
    eff.to_csv(args.dir / "effects.tsv", sep="\t", index=False)

    # --- 2. does the orientation call survive? --------------------------------
    piv = (w.assign(cell=w.protein + " " + w.source + "/" + w.structure)
            .pivot_table(index=["protein", "binder", "expected", "source", "structure", "state"],
                         columns=["retinal", "seed"], values="winner_orientation",
                         aggfunc="first"))
    print("Winning orientation per structure (columns: retinal x seed):")
    print(piv.to_string(), "\n")
    piv.to_csv(args.dir / "orientation_table.tsv", sep="\t")

    # agreement of the winning orientation with what the protein should do
    ok = w[w.binder == "yes"]
    agree = (ok.winner_orientation == ok.expected).mean() * 100
    print(f"binders whose winning pose has the expected orientation: {agree:.0f}% "
          f"of {len(ok)} cells")
    nb = w[w.binder == "no"]
    print(f"non-binders: {(nb.winner_orientation == 'none').mean()*100:.0f}% of {len(nb)} cells "
          f"have no assignable pose; affinity median "
          f"{nb.winner_affinity.median():.2f} vs binders {ok.winner_affinity.median():.2f}\n")

    # --- 3. the pose population, which separates binders better than affinity --
    k = ["protein", "binder", "expected", "source", "structure", "state", "retinal", "seed"]
    rows = []
    for key, g in p.groupby(k, dropna=False, sort=False):
        pr, nq = g[g.orientation == "PR/XR"], g[g.orientation == "NQ"]
        rows.append({**dict(zip(k, key)), "top": g[AFF].min(),
                     "best_PRXR": pr[AFF].min() if len(pr) else np.nan,
                     "best_NQ": nq[AFF].min() if len(nq) else np.nan,
                     "n_PRXR": len(pr), "n_NQ": len(nq), "n_poses": len(g),
                     "best_PRXR_rmsd": pr.rmsd.min() if len(pr) else np.nan})
    d = pd.DataFrame(rows)
    d["gap_PRXR"] = d.best_PRXR - d.top
    d.to_csv(args.dir / "orientation_gap.tsv", sep="\t", index=False)
    print("Poses of each class per structure x retinal x seed (over the whole panel):")
    print(d.groupby(["binder", "expected"], dropna=False)
           .agg(n=("top", "size"), top=("top", "median"), best_PRXR=("best_PRXR", "median"),
                gap=("gap_PRXR", "median"), n_PRXR=("n_PRXR", "median"),
                rmsd=("best_PRXR_rmsd", "median")).round(2).to_string(), "\n")
    print("n_PRXR per structure (retinal kept, seed 1), the separating quantity:")
    q = d[(d.retinal == "kept") & (d.seed == 1)].sort_values(["binder", "protein", "source"])
    print(q[["protein", "binder", "expected", "source", "structure", "state", "top",
             "best_PRXR", "gap_PRXR", "n_PRXR", "best_PRXR_rmsd"]].round(2).to_string(index=False),
          "\n")

    # --- 4. which ligand wins, and how often ----------------------------------
    print("winning ligand, binders:")
    print(ok.winner.value_counts().to_string())
    print("\nwinning ligand, non-binders:")
    print(nb.winner.value_counts().to_string())


if __name__ == "__main__":
    main()
