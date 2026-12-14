#!/usr/bin/env python
"""Build the bundled clade representative set from the Rhodopsin Atlas.

The clade call is a precondition, not a family assignment: the only question a query has
to answer is whether it belongs to the PR-XR clade. Neither TM-score (flat at 0.7-0.85
across all microbial rhodopsins) nor identity to the bundled reference structures can
answer it -- the latter was falsified by `LC531_RS14850`, a genuine PR-XR-like member at
28.6% identity. So the call is a DIAMOND search against a set of
atlas representatives, bundled with the package; the atlas itself is never contacted at
run time.

**What is taken** (2026-12-14, user). One representative per **90% protein cluster** for
PR-XR-like domains and per **50% cluster** for every other class.

Until then the set was one representative per 50% cluster for every class (2026-11-26,
user: the smaller of two sets considered; 27 020 PR-XR-like representatives of 52 053,
4 MB gzipped). Data commit 223b51d (2026-12-08) clusters much more coarsely: 50% clusters
would leave 1 558 PR-XR-like representatives of 19 799, and 90% everywhere 71 028 of
153 230. The PR-XR side is where the tool works and where the nearest representative
also places XR 156 from the sequence, so it is sampled at 90%; elsewhere the call only
has to say "not PR-XR", which 50% does. `scripts/validate_clade_set.py` measures what
the sampling costs on atlas members held out by construction.

**The rhodopsin domain, not the protein**, trimmed with `start_pos`/`end_pos`, and
labelled by *its own* domain's class and family: clusters are per protein and classes
per domain, so a fused protein (cyclase, kinase, bestrhodopsin) would otherwise carry a
hit outside the rhodopsin, and a 50% cluster can mix classes.

Needs an SSH tunnel to the atlas, which this script does not open:

    agent-ssh <server> -f -N -L 127.0.0.1:3308:localhost:3308
    python scripts/build_clade_set.py -o opsinfenster/data/clade_representatives.faa.gz

**Where BR 138 is** (2026-12-14). Each header also carries the representative's own BR 138
(= XR 156), as a position in its sequence, from the atlas's master alignment:
`master_aln_pos` holds each domain's position (1-based, from the start of the domain;
`000` for a gap) at 162 columns that map onto BR numbering, and BR 138 is column 96 (BR
132-154 are columns 90-112). Where a representative has a gap there, the nearest TM5
column it has is taken and shifted by its distance from BR 138; with no TM5 column at
all the field is `-`. The clade call's alignment of a query to its representative then
places XR 156 from the sequence, which ``checks.assess`` holds against the structural
placement. Taken in the same query as the sequences, so the two come from one release.

The output is one gzipped FASTA, the single source of truth for both the sequences and
their labels:
`>r000001 <class> <family> <source>|<record>/<start>-<end> <completeness> <br138>`.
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
TM5_COLUMN, TM5_BR, TM5_LEN = 90, 132, 23      # master alignment columns of BR 132-154
BR_XR156 = 138

# One row per rhodopsin domain of a protein that is its own 50% cluster representative.
QUERY = f"""
SELECT p.source_database, p.record_id, d.start_pos, d.end_pos,
       d.classification_class, d.classification_family, d.completeness,
       SUBSTRING(d.master_aln_pos, {3 * TM5_COLUMN - 2}, {3 * TM5_LEN}) AS tm5,
       SUBSTRING(p.protein_seq, d.start_pos, d.end_pos - d.start_pos + 1) AS seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id = p.protein_id AND d.domain_type = 'rhodopsin'
WHERE IF(d.classification_class = 'PR-XR-like_rhodopsins',
         p.protein_cluster_id_90, p.protein_cluster_id_50)
      = CONCAT(p.source_database, '|', p.record_id)
"""


def br138(tm5: str) -> int | None:
    """The domain position at BR 138, or at the nearest TM5 column shifted to it."""
    have = {}
    for k in range(len(tm5) // 3):
        pos = tm5[3 * k:3 * k + 3]
        if pos.isdigit() and int(pos) > 0:
            have[TM5_BR + k] = int(pos)
    if not have:
        return None
    br = min(have, key=lambda b: (abs(b - BR_XR156), b))
    return have[br] + BR_XR156 - br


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
    classes, placed = Counter(), Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as fh:
        for i, (src, rec, start, end, cls, fam, completeness, tm5, seq) in enumerate(rows, 1):
            cls = cls or "unclassified"
            fam = fam or "unclassified"
            classes[cls] += 1
            at = br138(tm5)
            placed["exact" if tm5[3 * (BR_XR156 - TM5_BR):][:3] not in ("", "000")
                   else "shifted" if at is not None else "none"] += 1
            fh.write(f">r{i:06d} {cls} {fam} {src}|{rec}/{start}-{end} {completeness} "
                     f"{'-' if at is None else at}\n")
            for j in range(0, len(seq), 60):
                fh.write(seq[j:j + 60] + "\n")
    size = args.out.stat().st_size / 1e6
    print(f"{len(rows)} representatives, {size:.1f} MB gzipped -> {args.out}")
    print("  BR 138: " + ", ".join(f"{n} {k}" for k, n in placed.most_common()))
    for cls, n in classes.most_common(8):
        print(f"  {n:>7} {cls}")
    print(f"  {sum(classes.values()) - sum(n for _, n in classes.most_common(8)):>7} other classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
