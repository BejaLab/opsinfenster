#!/usr/bin/env python3
"""Build "opened" variants of characterized non-fenestrated PRs and XRs.

PLAN.md section 7 needs negatives that can be opened: characterized rhodopsins
of the PR and XR families that carry a bulky residue at the fenestration
position, mutated to glycine so the docking should start to succeed.

The fenestration position is XR 156, which is **BR 138** -- one of the 24
reference positions the Rhodopsin Atlas stores for every classified domain.
That was established by structural alignment (scripts/map_to_xr.py) and then
cross-checked against the atlas, which agrees on every structure tested:
HsBR W, GPR F, BPR F, ESR Y, and XR / GR / AAP5-XR / ActR-13023 all G.

Taking the residue from the atlas rather than from our own alignment matters:
a pairwise sequence alignment to XR puts G here for several proteins that
actually have F (8RSO, 4KNF, 9R23, 8CQC), because the position sits in a loop.

Every substitution is verified against the sequence before it is written.

Usage: python scripts/build_negative_variants.py [--out opsinfenster/data/af3]
"""
from __future__ import annotations

import os

import argparse
import subprocess
import textwrap
from pathlib import Path

SKILL = Path(os.environ.get("RHODOPSIN_ATLAS_SKILL", "rhodopsin-atlas"))

# Characterized PRs and XRs with W or F at BR 138. Chosen for having a name, a
# measured lambda-max and a confirmed activity; ABL3 is left out because its
# experiment records "failed" (no activity found), so it is not a usable
# non-binder control.
SELECTED = [
    # XR family -- the antenna-binding family itself, so its non-fenestrated
    # members are the most informative negatives.
    "Q8GZE7", "A7WQE1", "F6K461", "A0A0A7RP02", "S5P0D3", "OEU10445.1", "F1VXN1",
    # PR family -- named, well characterized.
    "Q9F7P4", "Q9AFF7", "WP_014952819.1", "Q99QJ3", "Q4PK46",
    "AAT09901.1", "A8T1H9", "PR_Tara76", "A4GI53",
]

QUERY = """
SELECT p.record_id, COALESCE(p.protein_symbol,'') , d.classification_family,
       h.residue, d.start_pos + CAST(h.domain_pos AS UNSIGNED) - 1,
       COALESCE(MAX(e.lambda_max_exp),''), p.protein_seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id=p.protein_id AND d.domain_type='rhodopsin'
JOIN homologous_positions h ON h.domains_domain_id=d.domain_id
JOIN reference_proteins r ON r.ref_pos_id=h.reference_proteins_ref_pos_id
                         AND r.pos_in_ref=138
LEFT JOIN experiments e ON e.proteins_protein_id=p.protein_id
WHERE p.record_id IN ({ids})
GROUP BY p.protein_id,p.record_id,p.protein_symbol,d.classification_family,
         h.residue,d.start_pos,h.domain_pos,p.protein_seq
"""


def atlas(sql: str) -> list[list[str]]:
    r = subprocess.run(
        ["bash", str(SKILL / "scripts/atlas_sql.sh"), "--raw",
         "--skip-column-names", "-e", sql],
        capture_output=True, text=True, check=True)
    return [ln.split("\t") for ln in r.stdout.splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("opsinfenster/data/af3"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ids = ", ".join(f"'{x}'" for x in SELECTED)
    rows = atlas(QUERY.format(ids=ids))
    by_id = {r[0]: r for r in rows}
    missing = [x for x in SELECTED if x not in by_id]
    if missing:
        print(f"WARNING: not found in the atlas: {missing}")

    wt_path = args.out / "nonfenestrated_wt.fasta"
    op_path = args.out / "nonfenestrated_opened.fasta"
    n = 0
    with wt_path.open("w") as wt, op_path.open("w") as op:
        for rec in SELECTED:
            if rec not in by_id:
                continue
            record_id, symbol, family, residue, pos_s, lmax, seq = by_id[rec]
            pos = int(pos_s)
            actual = seq[pos - 1]
            if actual != residue:
                print(f"SKIP {record_id}: atlas says {residue}{pos} but the "
                      f"sequence has {actual} there")
                continue
            if residue not in ("W", "F"):
                print(f"SKIP {record_id}: residue {residue} is not W/F")
                continue
            name = (symbol.split(",")[0].strip() or record_id).replace(" ", "_")
            mut = f"{residue}{pos}G"
            opened = seq[:pos - 1] + "G" + seq[pos:]
            assert opened[pos - 1] == "G" and len(opened) == len(seq)
            lam = f" | lambda_max {lmax} nm" if lmax else ""
            desc = (f"{family} | {record_id} | BR138={residue} (XR156) "
                    f"| non-fenestrated{lam}")
            wt.write(f">{name}_WT {desc}\n" +
                     "\n".join(textwrap.wrap(seq, 70)) + "\n")
            op.write(f">{name}_{mut} {desc} | OPENED {mut}\n" +
                     "\n".join(textwrap.wrap(opened, 70)) + "\n")
            print(f"  {name:12s} {family:3s} {record_id:16s} {mut:8s} "
                  f"len={len(seq)}{lam}")
            n += 1
    print(f"\nwrote {n} pairs:\n  {wt_path}\n  {op_path}")


if __name__ == "__main__":
    main()
