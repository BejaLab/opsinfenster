#!/usr/bin/env python
"""Fit the bundled fenestration shape maps and write them into `opsinfenster/data/` (PLAN.md section 9).

Section 9 asks for a PCA **fitted once on references and only projected thereafter**:
re-fitting with the query included shifts the space on every run and gives two users
different pictures of the same references. This is the "once". It writes two bases
(2026-11-26, user), because an experimental structure and its own AlphaFold 3 model sit
measurably apart on PC1 -- by method more than by antenna -- so which cloud a query
should be read against depends on what the query is:

- **af3** -- the 37 natural wild types among the bundled AlphaFold 3 best models. The
  designed variants (the W/F156->G openers, the double openers, the reference variants
  and the crystal constructs) are left out: a query's nearest neighbour should be a
  protein that exists.
- **all** -- those 37 plus the experimental entries of `reference_structures.tsv`.
  Carotenoid-bound entries are **in**, but only for the PR-XR clade: an antenna holds
  the groove open, so a bound structure is a different thing from an apo one, and
  bacterioruberin in a haloarchaeal trimer interface (2EI4, 3A7K) is not the same site
  at all. 7YTB is left out for the reason the table gives -- 3.0 A, superseded by 8I2Z.

Each base is written as `<base>.json` (the fit, plus the `section` parameters it was
built with and the provenance) and `<base>.tsv` (one row per reference: its scores,
family, binder status, method and what it carries). The parameters are recorded because
a query measured under other ones is not comparable: `opsinfenster.shapemap.load_base`
refuses the mismatch rather than projecting into a space that does not fit.

    python scripts/build_shape_map.py --cache cache/structures -o opsinfenster/data/shape_map

Needs US-align. Experimental entries are read from `--cache`; `scripts/fetch_pdb_references.py`
or a plain `curl https://files.rcsb.org/download/<id>.cif` puts them there.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from opsinfenster import config as cfgmod
from opsinfenster import resources, section, shapemap, tools
from opsinfenster.dock import pipeline

# A designed variant: one or more substitutions in the name (ABL4_F135G, MACR_F129G_M133T).
VARIANT = re.compile(r"_[A-Z]\d+[A-Z]$")
AF3_RUNS = ("af3_opsinfenster", "af3_opsinfenster_refs")
# Left out of every base: see the module docstring.
SKIP_ENTRIES = {"7YTB"}
BASES = ("af3", "all")


def wild_type_models() -> dict[str, Path]:
    """The natural wild types among the bundled AlphaFold 3 best models."""
    out = {}
    for run in AF3_RUNS:
        for name, path in resources.af3_models(run).items():
            if not VARIANT.search(name):
                out.setdefault(name, path)
    return out


def experimental(cache: Path) -> tuple[dict[str, Path], pd.DataFrame]:
    """The entries of the curated table that belong in the `all` base, and their labels."""
    t = shapemap.reference_structures()
    survey = (pd.read_csv(resources.data_path("pdb_candidates.tsv"), sep="\t", dtype=str)
              .drop_duplicates("pdb_id").set_index("pdb_id"))
    clade = pd.read_csv(resources.data_path("reference_structures.tsv"), sep="\t",
                        comment="#", dtype=str)
    clade["pdb"] = clade.source.str.removeprefix("PDB:").str.upper()
    pr_xr = set(clade.loc[clade.clade == "PR-XR", "pdb"])

    paths, rows = {}, []
    for pdb, r in t.iterrows():
        if pdb in SKIP_ENTRIES:
            continue
        # NB pandas gives NaN, not None, for the apo entries of this column.
        if not pd.isna(r.carotenoid) and pdb not in pr_xr:
            continue                      # a bound non-PR-XR entry is a different site
        path = cache / f"{pdb}.cif"
        if not path.is_file():
            print(f"  missing from the cache, skipped: {pdb} ({r['name']})")
            continue
        paths[pdb] = path
        rows.append({"query": pdb, "name": r["name"], "family": r.family,
                     "binder": r.binder == "yes",
                     "carotenoid": None if pd.isna(r.carotenoid) else r.carotenoid,
                     "method": survey.at[pdb, "method"] if pdb in survey.index else None,
                     "resolution": (survey.at[pdb, "resolution"]
                                    if pdb in survey.index else None),
                     "kind": "experimental"})
    return paths, pd.DataFrame(rows)


def outlines_of(paths: dict[str, Path], cfg: dict, frame, out: Path, usalign: Path,
                diamond: Path | None) -> tuple[dict, pd.DataFrame]:
    """Run the pipeline's own path over a set of structures and keep the closed outlines."""
    names = list(paths)
    queries = pipeline.prepare([paths[n] for n in names], out, cfg, frame, usalign,
                               None, lambda _: None)
    for q, n in zip(queries, names):
        q.name = n                                  # the table's name, not the file stem
    pipeline.assess(queries, cfg, frame, lambda _: None, diamond=diamond)
    sections, outlines = pipeline.measure_sections(queries, cfg, lambda _: None)
    sections["candidate"] = [q.checks.candidate.passed for q in queries]
    sections["gate_passed"] = [q.checks.gate.passed for q in queries]
    return outlines, sections


def fit(names: list[str], outlines: dict, k: int, n_components: int = 3):
    """The ordination, the references' scores, and their slid landmark configurations."""
    X, consensus = section.configurations([outlines[n] for n in names], k)
    o, scores = section.Ordination.fit(X, consensus, n_components)
    return o, scores, X


def write_base(base: str, names: list[str], outlines: dict, labels: pd.DataFrame,
               sections: pd.DataFrame, cfg: dict, out: Path) -> None:
    sec = cfg["section"]
    k = int(sec["landmarks"])
    o, scores, configs = fit(names, outlines, k)
    pcs = [f"PC{i + 1}" for i in range(scores.shape[1])]
    t = pd.DataFrame(scores.round(4), columns=pcs)
    t.insert(0, "query", names)
    t = (t.merge(labels, on="query", how="left")
          .merge(sections[["query", "area", "removed_as_exit", "at_156", "at_160"]],
                 on="query", how="left"))
    t.to_csv(out / f"{base}.tsv", sep="\t", index=False)
    (out / f"{base}.json").write_text(json.dumps({
        "base": base,
        "built": date.today().isoformat(),
        "n_references": len(names),
        "section": {key: sec[key] for key in sorted(sec)},
        "explained": [round(float(v), 6) for v in o.explained],
        "consensus": np.round(o.consensus, 6).tolist(),
        "mean": np.round(o.mean, 6).tolist(),
        "components": np.round(o.components, 6).tolist(),
        # The references' own slid landmarks, so a query's nearest shapes can be ranked
        # by the distance between outlines rather than by a distance in the PC plane.
        "configurations": {n: np.round(c, 4).tolist() for n, c in zip(names, configs)},
    }, indent=1) + "\n")
    print(f"{base}: {len(names)} references, "
          + ", ".join(f"PC{i + 1} {v:.0%}" for i, v in enumerate(o.explained)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, default=Path("opsinfenster/data/shape_map"))
    ap.add_argument("--cache", type=Path, default=Path("cache/structures"))
    ap.add_argument("--work", type=Path, default=Path("analysis/shape_map_build"))
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    found = tools.probe(cfg["tools"])
    usalign = tools.require(found, "usalign")
    diamond = found["diamond"].path

    frame = pipeline.FrameData.load(cfg)

    models = wild_type_models()
    print(f"{len(models)} wild-type AlphaFold 3 models")
    entries, exp_labels = experimental(args.cache)
    print(f"{len(entries)} experimental entries")

    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    model_out, model_sec = outlines_of(models, cfg, frame, args.work / "af3",
                                       usalign, diamond)
    entry_out, entry_sec = outlines_of(entries, cfg, frame, args.work / "exp",
                                       usalign, diamond)

    refs = shapemap.bundled_references()
    model_labels = pd.DataFrame([
        {"query": n, "name": n,
         "family": refs[n].family if n in refs else None,
         "binder": bool(refs[n].binder) if n in refs else False,
         "carotenoid": None, "method": "AlphaFold 3", "resolution": None,
         "kind": "model"} for n in models])

    for base in BASES:
        if base == "af3":
            names = [n for n in models if n in model_out]
            out_all, labels = model_out, model_labels
            secs = model_sec
        else:
            names = ([n for n in models if n in model_out]
                     + [n for n in entries if n in entry_out])
            out_all = {**model_out, **entry_out}
            labels = pd.concat([model_labels, exp_labels], ignore_index=True)
            secs = pd.concat([model_sec, entry_sec], ignore_index=True)
        dropped = [n for n in (models if base == "af3" else {**models, **entries})
                   if n not in out_all]
        if dropped:
            print(f"{base}: no closed outline, left out: {', '.join(dropped)}")
        write_base(base, names, out_all, labels, secs, cfg, args.out)
    print(f"wrote {args.out}/{{{', '.join(f'{b}.json, {b}.tsv' for b in BASES)}}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
