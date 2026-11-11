#!/usr/bin/env python3
"""Does the AlphaFold 3 sampling spread swamp the WT-vs-opened difference?

PLAN.md section 7 decides to score the best-ranked model and use the ensemble
spread as a confidence filter. That decision is only safe if the spread is
actually known, so it is measured here rather than assumed.

Metric: solvent-accessible surface area of the retinal (the LYR residue). The
fenestration is the lipid-facing opening through which a carotenoid reaches the
retinal, so retinal SASA is a direct proxy for "is there a way in" -- and it
needs none of the machinery the package has yet to grow. It is a PROXY: the
pipeline's real call is the fenestration bottleneck plus the docking score, and
the numbers here will not carry over unchanged.

Usage:
  python scripts/measure_ensemble_spread.py MODELS_DIR -o opsinfenster/data/af3/ensemble_spread.tsv

MODELS_DIR holds one directory per query, each with one directory per
seed-sample, each containing query_model.cif -- i.e. the layout of
<job>/batch*/predict/ on the GPU server:

  tar -cf - --transform 's|^batch[0-9]*/predict/||' batch*/predict/*/*/query_model.cif
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import freesasa
import gemmi
import numpy as np

# Element radii, as used by freesasa's default (ProtOr-like) classifier.
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}


def retinal_sasa(path: Path) -> float:
    """SASA of the LYR residue (retinylidene-lysine) in square angstrom."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    coords: list[float] = []
    radii: list[float] = []
    is_lyr: list[bool] = []
    for res in st[0]["A"]:
        for at in res:
            coords += [at.pos.x, at.pos.y, at.pos.z]
            radii.append(RADII.get(at.element.name, 1.70))
            is_lyr.append(res.name == "LYR")
    result = freesasa.calcCoord(coords, radii)
    return sum(result.atomArea(i) for i, flag in enumerate(is_lyr) if flag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("opsinfenster/data/af3/ensemble_spread.tsv"))
    ap.add_argument("--per-model", type=Path, default=None,
                    help="also write every individual model's value here")
    args = ap.parse_args()

    values: dict[str, np.ndarray] = {}
    for qdir in sorted(args.models.iterdir()):
        if not qdir.is_dir():
            continue
        vals = [retinal_sasa(sd / "query_model.cif") for sd in sorted(qdir.iterdir())
                if (sd / "query_model.cif").exists()]
        if vals:
            values[qdir.name] = np.array(vals)
            print(f"{qdir.name:16s} n={len(vals):3d} "
                  f"{np.mean(vals):6.2f} +/- {np.std(vals, ddof=1):4.2f}", flush=True)

    pairs = []
    for name in values:
        m = re.search(r"^(.+)_([WF])(\d+)G$", name)
        if m and f"{m.group(1)}_WT" in values:
            pairs.append((m.group(1), f"{m.group(1)}_WT", name, m.group(2), int(m.group(3))))

    rows = []
    for base, wt, op, aa, pos in sorted(pairs):
        a, b = values[wt], values[op]
        delta = b.mean() - a.mean()
        sd = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
        # probability that one randomly drawn WT model looks at least as open as
        # one randomly drawn opened model -- i.e. the error rate of deciding this
        # pair from a single model each, which is what 1 seed would give.
        wrong = float(np.mean([x >= y for x in a for y in b]))
        rows.append(dict(
            pair=base, substitution=f"{aa}{pos}G", n=len(a),
            wt_mean=round(float(a.mean()), 2), wt_sd=round(float(a.std(ddof=1)), 2),
            opened_mean=round(float(b.mean()), 2), opened_sd=round(float(b.std(ddof=1)), 2),
            delta=round(float(delta), 2), pooled_sd=round(sd, 2),
            cohen_d=round(float(delta / sd), 2),
            single_model_error=round(wrong, 4),
        ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out} ({len(rows)} pairs)")

    if args.per_model:
        with args.per_model.open("w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["query", "model_index", "retinal_sasa"])
            for q, v in values.items():
                for i, x in enumerate(v):
                    w.writerow([q, i, round(float(x), 3)])
        print(f"wrote {args.per_model}")


if __name__ == "__main__":
    main()
