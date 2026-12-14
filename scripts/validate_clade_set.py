#!/usr/bin/env python
"""Validate the bundled clade representative set on atlas members held out by construction.

This is needed before the call is trusted: the set holds one
representative per 90% protein cluster for PR-XR-like domains and per 50% cluster for
the rest (``build_clade_set.py``), so every *other* atlas member is a held-out test case,
and the question is whether the nearest representative carries the member's own class.
The set guarantees each member a representative within its own cluster; what it does
not guarantee is that the nearest hit comes from that cluster, and a cluster can mix
classes.

The sample is taken deterministically by `domain_id % --every`, not by `ORDER BY RAND()`
over 6.3 M rows, so a rerun tests the same domains. Both sides are sampled separately so
neither drowns the other. The two scans cost over an hour, so the sampled sequences are
kept beside the output (`--cache`) and a rerun reads them instead of the atlas.

Needs the tunnel of `scripts/build_clade_set.py`:

    python scripts/validate_clade_set.py -o analysis/clade_validation.tsv

Reports the confusion matrix of the PR-XR call, accuracy by identity band, and the
families the errors come from -- plus the one named case the set must get right: the
*Hymenobacter psoromatis* P6 rhodopsin that falsified the reference-identity threshold
(called `LC531_RS14850` after its NCBI locus tag, and held by
the atlas as `GTDB_bac3|NZ_JAIFAG010000001.1_3417877_3438747_10`). It is a genuine
PR-XR-like member at 28.6% identity to every bundled reference structure, so every
threshold read off those references rejects it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from opsinfenster import clade

MYSQL = Path.home() / ".local/share/bejalab-agent/env/bin/mysql"
# The falsifier, by what the atlas knows it as rather than by the
# NCBI locus tag: the P6 rhodopsin of Hymenobacter psoromatis.
FALSIFIER = ("Hymenobacter psoromatis", "P6")

SAMPLE = """
SELECT CONCAT(p.source_database, '|', p.record_id, '/', d.start_pos, '-', d.end_pos) AS id,
       d.classification_class, d.classification_family, d.completeness,
       SUBSTRING(p.protein_seq, d.start_pos, d.end_pos - d.start_pos + 1) AS seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id = p.protein_id AND d.domain_type = 'rhodopsin'
WHERE IF(d.classification_class = 'PR-XR-like_rhodopsins',
         p.protein_cluster_id_90, p.protein_cluster_id_50)
      <> CONCAT(p.source_database, '|', p.record_id)
  AND d.domain_id %% %(every)d = %(offset)d
  AND d.classification_class %(side)s '%(prxr)s'
LIMIT %(limit)d
"""

NAMED = """
SELECT CONCAT(p.source_database, '|', p.record_id, '/', d.start_pos, '-', d.end_pos) AS id,
       d.classification_class, d.classification_family, d.completeness,
       SUBSTRING(p.protein_seq, d.start_pos, d.end_pos - d.start_pos + 1) AS seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id = p.protein_id AND d.domain_type = 'rhodopsin'
JOIN metadata m ON m.proteins_protein_id = p.protein_id
WHERE m.species_name = '%(species)s' AND d.classification_family = '%(family)s'
LIMIT 5
"""


def sql(query: str, args) -> pd.DataFrame:
    cmd = [str(args.mysql), "-h", args.host, "-P", str(args.port), "-u", args.user,
           "--raw", "-B", args.db, "-e", query]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode:
        sys.exit(f"mysql failed ({out.returncode}); is the tunnel open?\n{out.stderr.strip()}")
    from io import StringIO
    if not out.stdout.strip():
        return pd.DataFrame()
    return pd.read_csv(StringIO(out.stdout), sep="\t", dtype=str)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, default=Path("analysis/clade_validation.tsv"))
    ap.add_argument("--cache", type=Path, default=None,
                    help="sampled sequences; read when present, written otherwise "
                         "(default: OUT with .sample.tsv.gz)")
    ap.add_argument("--refresh", action="store_true", help="query the atlas even with a cache")
    ap.add_argument("--every", type=int, default=300, help="take one domain in EVERY")
    ap.add_argument("--offset", type=int, default=7)
    ap.add_argument("--limit", type=int, default=4000, help="cap per side")
    ap.add_argument("--diamond", type=Path, default=Path(sys.prefix) / "bin" / "diamond")
    ap.add_argument("--mysql", type=Path, default=MYSQL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3308)
    ap.add_argument("--user", default="atlas_guest")
    ap.add_argument("--db", default="atlas")
    args = ap.parse_args()

    cache = args.cache or args.out.with_suffix(".sample.tsv.gz")
    if cache.is_file() and not args.refresh:
        t = pd.read_csv(cache, sep="\t", dtype=str)
        named = t[t.named == "1"] if "named" in t else pd.DataFrame()
        print(f"{len(t)} held-out domains from {cache}")
        return report(t, named, args)

    parts = []
    for side, op in (("pr_xr", "="), ("other", "<>")):
        q = SAMPLE % {"every": args.every, "offset": args.offset, "side": op,
                      "prxr": clade.PR_XR_CLASS, "limit": args.limit}
        t = sql(q, args)
        print(f"{len(t)} held-out domains on the {side} side")
        parts.append(t)
    species, family = FALSIFIER
    named = sql(NAMED % {"species": species, "family": family}, args)
    if len(named):
        print(f"{species} {family}: {len(named)} domain(s), "
              f"{named.classification_class.iloc[0]}")
        parts.append(named)
    else:
        print(f"WARNING: {species} {family} not found in the atlas")
    for i, part in enumerate(parts):
        part["named"] = "1" if (len(named) and i == len(parts) - 1) else "0"
    t = pd.concat(parts, ignore_index=True).drop_duplicates("id")
    cache.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(cache, sep="\t", index=False)
    return report(t, named, args)


def report(t: pd.DataFrame, named: pd.DataFrame, args) -> int:
    species, family = FALSIFIER
    calls = clade.call(dict(zip(t.id, t.seq)), args.diamond)
    t["truth_pr_xr"] = t.classification_class == clade.PR_XR_CLASS
    t["called_pr_xr"] = [calls[i].is_pr_xr for i in t.id]
    t["best_pident"] = [None if calls[i].best is None else calls[i].best.pident for i in t.id]
    t["best_family"] = [None if calls[i].best is None else calls[i].best.family for i in t.id]
    t["margin"] = [calls[i].margin for i in t.id]
    t = t.drop(columns=["seq"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, sep="\t", index=False)

    decided = t[t.called_pr_xr.notna()]
    print("\nconfusion (rows: truth PR-XR, columns: called PR-XR)")
    print(pd.crosstab(decided.truth_pr_xr, decided.called_pr_xr).to_string())
    wrong = decided[decided.truth_pr_xr != decided.called_pr_xr]
    print(f"\n{len(decided)} decided, {len(wrong)} wrong "
          f"({len(wrong) / max(len(decided), 1):.2%}); "
          f"{t.called_pr_xr.isna().sum()} undecided (below {clade.FAR:.0f}% identity)")
    if len(wrong):
        print("\nwrong calls by true family:")
        print(wrong.groupby(["classification_family", "best_family"]).size()
              .sort_values(ascending=False).head(15).to_string())
    band = pd.cut(decided.best_pident.astype(float), [0, 30, 50, 70, 90, 100])
    print("\naccuracy by identity to the nearest representative:")
    print(decided.groupby(band, observed=True)
          .apply(lambda g: pd.Series({"n": len(g),
                                      "correct": (g.truth_pr_xr == g.called_pr_xr).mean()}),
                 include_groups=False).to_string())
    for i in getattr(named, "id", []):
        print(f"\n{species} {family} ({i}): {calls[i].why()}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
