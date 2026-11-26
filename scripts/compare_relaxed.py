#!/usr/bin/env python
"""Experimental structures against their own AF3 models on the shape map, before and after
relaxing both with one protocol (scripts/relax_structures.py; PLAN.md section 9).

Reads an `opsinfenster fengeom` output fitted on the AF3 best models, with the crystals
and the relaxed structures (<name>.<mode>.cif) projected, and writes per crystal and
state the shift from its own model *in the same state*: shifts.tsv and shifts.png.

    env/bin/python scripts/compare_relaxed.py analysis/relaxed/fengeom
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from opsinfenster import resources

STATES = ("original", "restrained", "sidechains")
METHOD_COLOURS = {"EM": "#7b3294", "X-ray": "#1b7837"}


def main(out: Path) -> int:
    sec = pd.read_csv(out / "sections.tsv", sep="\t").set_index("query")
    sc = pd.read_csv(out / "scores.tsv", sep="\t").set_index("query")
    meth = (pd.read_csv(resources.data_path("pdb_candidates.tsv"), sep="\t", dtype=str)
            .drop_duplicates("pdb_id").set_index("pdb_id"))
    crystals = [q for q in sec.index if "." not in q and q in meth.index]

    def at(name, state):
        return name if state == "original" else f"{name}.{state}"

    rows = []
    for c in crystals:
        model = sec.loc[c, "protein"]
        for st in STATES:
            q, m = at(c, st), at(model, st)
            if q not in sc.index or m not in sc.index:
                continue
            rows.append(dict(entry=c, model=model, method=meth.loc[c, "method"],
                             resolution=meth.loc[c, "resolution"],
                             antenna=sec.loc[c, "bound"] if isinstance(sec.loc[c, "bound"], str)
                             else "-", state=st,
                             dPC1=sc.loc[q, "PC1"] - sc.loc[m, "PC1"],
                             dPC2=sc.loc[q, "PC2"] - sc.loc[m, "PC2"],
                             dArea=sec.loc[q, "area"] - sec.loc[m, "area"],
                             PC1=sc.loc[q, "PC1"], PC2=sc.loc[q, "PC2"],
                             mPC1=sc.loc[m, "PC1"], mPC2=sc.loc[m, "PC2"]))
    d = pd.DataFrame(rows)
    d.round(3).to_csv(out / "shifts.tsv", sep="\t", index=False)
    wide = d.pivot(index=["entry", "model", "method", "antenna"], columns="state",
                   values="dPC1")[list(STATES)]
    print("dPC1 (crystal - own model, same state); SD of PC1 over the fitted models "
          f"{sc[sc.fitted].PC1.std():.2f}\n" + wide.round(2).to_string())
    print("\nmean by method:\n" + d.groupby(["state", "method"])[["dPC1", "dPC2", "dArea"]]
          .mean().round(2).to_string())

    fit = sc[sc.fitted]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), sharex=True, sharey=True)
    for ax, st in zip(axes, STATES):
        ax.scatter(fit.PC1, fit.PC2, s=8, color="0.85", zorder=0)
        g = d[d.state == st]
        for _, r in g.iterrows():
            c = METHOD_COLOURS.get(r.method, "0.4")
            ax.plot([r.mPC1, r.PC1], [r.mPC2, r.PC2], color=c, lw=1, ls="--", zorder=1)
            ax.scatter(r.PC1, r.PC2, marker="*", s=200, zorder=3,
                       facecolor="white" if r.antenna != "-" else c, edgecolor=c, lw=1.4)
            ax.annotate(r.entry, (r.PC1, r.PC2), fontsize=7, xytext=(5, 3),
                        textcoords="offset points")
        mods = g.drop_duplicates("model")
        ax.scatter(mods.mPC1, mods.mPC2, s=45, color="k", zorder=2)
        for _, r in mods.iterrows():
            ax.annotate(r.model, (r.mPC1, r.mPC2), fontsize=7, weight="bold",
                        xytext=(5, -9), textcoords="offset points")
        ax.axhline(0, color="0.9", lw=.6, zorder=0)
        ax.axvline(0, color="0.9", lw=.6, zorder=0)
        ax.set_title(f"{st}: crystals vs their AF3 models, both {st}"
                     if st != "original" else "original structures", fontsize=9)
        ax.set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    for m, c in METHOD_COLOURS.items():
        axes[0].scatter([], [], marker="*", s=120, color=c, label=m)
    axes[0].scatter([], [], marker="*", s=120, facecolor="white", edgecolor="0.4",
                    label="carotenoid bound")
    axes[0].scatter([], [], s=40, color="k", label="AF3 model (same state)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Shape map (fitted on the unrelaxed AF3 best models); relaxed "
                 "structures projected", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "shifts.png", dpi=90)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
