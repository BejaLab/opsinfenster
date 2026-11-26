#!/usr/bin/env python
"""Build the bundled clade representative set from the Rhodopsin Atlas (PLAN.md section 4).

The clade call is a precondition, not a family assignment: the only question a query has
to answer is whether it belongs to the PR-XR clade. Neither TM-score (flat at 0.7-0.85
across all microbial rhodopsins) nor identity to the bundled reference structures can
answer it -- the latter was falsified by `LC531_RS14850`, a genuine PR-XR-like member at
28.6% identity (PLAN.md section 11). So the call is a DIAMOND search against a set of
atlas representatives, bundled with the package; the atlas itself is never contacted at
run time.

**What is taken** (2026-11-26, user: the smaller of the two sets section 4 considered).
One representative per **50% protein cluster**, for every class -- including
PR-XR-like, where section 4 originally proposed 90% clusters (126 042 of them, ~37 MB).
At 50% the PR-XR side is 27 020 representatives and the whole set 52 053, about 14 MB of
FASTA and 4 MB gzipped. The coarser PR-XR sampling is the cost; `scripts/validate_clade_set.py`
measures what it costs on atlas members held out by construction.

**The rhodopsin domain, not the protein**, trimmed with `start_pos`/`end_pos`, and
labelled by *its own* domain's class and family: clusters are per protein and classes
per domain, so a fused protein (cyclase, kinase, bestrhodopsin) would otherwise carry a
hit outside the rhodopsin, and a 50% cluster can mix classes.

Needs an SSH tunnel to the atlas, which this script does not open:

    agent-ssh <server> -f -N -L 127.0.0.1:3308:localhost:3308
    python scripts/build_clade_set.py -o opsinfenster/data/clade_representatives.faa.gz

The output is one gzipped FASTA, the single source of truth for both the sequences and
their labels: `>r000001 <class> <family> <source>|<record>/<start>-<end> <completeness>`.
Serial ids keep the first word clean (52 of the atlas record ids carry characters that
would need escaping), so DIAMOND's `sseqid` is usable as is and the labels are read from
the headers.
"""

from __future__ import annotations

import argparse
import gzip
import subprocess
import sys
from collections import Counter
from pathlib import Path

MYSQL = Path.home() / ".local/share/bejalab-agent/env/bin/mysql"

# One row per rhodopsin domain of a protein that is its own 50% cluster representative.
QUERY = """
SELECT p.source_database, p.record_id, d.start_pos, d.end_pos,
       d.classification_class, d.classification_family, d.completeness,
       SUBSTRING(p.protein_seq, d.start_pos, d.end_pos - d.start_pos + 1) AS seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id = p.protein_id AND d.domain_type = 'rhodopsin'
WHERE p.protein_cluster_id_50 = CONCAT(p.source_database, '|', p.record_id)
"""


def fetch(args) -> list[list[str]]:
    cmd = [str(args.mysql), "-h", args.host, "-P", str(args.port), "-u", args.user,
           "--skip-column-names", "--raw", "-B", args.db, "-e", QUERY]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode:
        sys.exit(f"mysql failed ({out.returncode}); is the tunnel open?\n{out.stderr.strip()}")
    return [line.split("\t") for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--mysql", type=Path, default=MYSQL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3308)
    ap.add_argument("--user", default="atlas_guest")
    ap.add_argument("--db", default="atlas")
    args = ap.parse_args()

    rows = fetch(args)
    if not rows:
        sys.exit("the atlas returned no representatives")
    classes = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as fh:
        for i, (src, rec, start, end, cls, fam, completeness, seq) in enumerate(rows, 1):
            cls = cls or "unclassified"
            fam = fam or "unclassified"
            classes[cls] += 1
            fh.write(f">r{i:06d} {cls} {fam} {src}|{rec}/{start}-{end} {completeness}\n")
            for j in range(0, len(seq), 60):
                fh.write(seq[j:j + 60] + "\n")
    size = args.out.stat().st_size / 1e6
    print(f"{len(rows)} representatives, {size:.1f} MB gzipped -> {args.out}")
    for cls, n in classes.most_common(8):
        print(f"  {n:>7} {cls}")
    print(f"  {sum(classes.values()) - sum(n for _, n in classes.most_common(8)):>7} other classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
