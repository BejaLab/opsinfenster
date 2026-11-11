#!/usr/bin/env python3
"""FASTA of known carotenoid-antenna binders that have no structure.

PLAN.md section 7 docks known binders as positives. These five have published
antenna binding but no deposited structure, so they are folded with AlphaFold 3.

Sequences come from the Rhodopsin Atlas, which is also the authority for the
fenestration residue: XR 156 is BR 138, one of the 24 reference positions the
atlas stores per domain. All five carry glycine there, as a binder should.

On AAP5: Sphingomonas glacialis AAP5 has two xanthorhodopsins. The one with
experimental data (proton pump, lambda-max 544 nm, "nostoxanthin antenna",
Kopejtka 2022) is UniProt A0A4P6X9T5, the atlas's AAP5-XR. GenBank GHH23836.1
differs from it by a single residue and TPG52660.1 by ten, so the characterized
record is used here and the GenBank entries are not.

Usage: python scripts/build_binder_targets.py [--out opsinfenster/data/af3/antenna_binders.fasta]
"""
from __future__ import annotations

import os

import argparse
import subprocess
import textwrap
from pathlib import Path

SKILL = Path(os.environ.get("RHODOPSIN_ATLAS_SKILL", "rhodopsin-atlas"))

TARGETS = {
    "A0A4P6X9T5": ("AAP5_XR", "nostoxanthin",
                   "Sphingomonas glacialis AAP5; proton pump, lmax 544 nm; "
                   "Kopejtka 2022 PNAS 119:e2211018119"),
    "WP_040324815.1": ("ActR_13023", "actinobacterial carotenoid",
                       "actinorhodopsin; lmax 566 nm; Chuon 2021 "
                       "Front Microbiol 12:652328"),
    "PQJ23084.1": ("TsPR", "zeaxanthin",
                   "Tenacibaculum sp. SG-28; Chazan 2023 Nature 615:535 Fig.3"),
    "BAN14807.1": ("KR1", "zeaxanthin, lutein",
                   "Dokdonia eikasta; Chazan 2023; Das 2025 Table 2 (T,D at "
                   "Kin4B8 208/209)"),
    "UJI09384.1": ("EinA29G6", "zeaxanthin, lutein",
                   "uncultured Flavobacteriales, fosmid EIN29G6 (MW650840.1); "
                   "Chazan 2023; Das 2025 Table 2 (T,E at Kin4B8 208/209)"),
}

QUERY = """
SELECT p.record_id, d.classification_family, h.residue,
       d.start_pos + CAST(h.domain_pos AS UNSIGNED) - 1, p.protein_seq
FROM proteins p
JOIN domains d ON d.proteins_protein_id=p.protein_id AND d.domain_type='rhodopsin'
JOIN homologous_positions h ON h.domains_domain_id=d.domain_id
JOIN reference_proteins r ON r.ref_pos_id=h.reference_proteins_ref_pos_id
                         AND r.pos_in_ref=138
WHERE p.record_id IN ({ids})
GROUP BY p.record_id, d.classification_family, h.residue, d.start_pos,
         h.domain_pos, p.protein_seq
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path("opsinfenster/data/af3/antenna_binders.fasta"))
    args = ap.parse_args()

    ids = ", ".join(f"'{x}'" for x in TARGETS)
    r = subprocess.run(
        ["bash", str(SKILL / "scripts/atlas_sql.sh"), "--raw",
         "--skip-column-names", "-e", QUERY.format(ids=ids)],
        capture_output=True, text=True, check=True)
    rows = {ln.split("\t")[0]: ln.split("\t")
            for ln in r.stdout.splitlines() if ln.strip()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for rec, (name, antenna, note) in TARGETS.items():
            if rec not in rows:
                print(f"MISSING from the atlas: {rec}")
                continue
            _, family, residue, pos_s, seq = rows[rec]
            pos = int(pos_s)
            if seq[pos - 1] != residue:
                raise SystemExit(f"{rec}: atlas says {residue}{pos}, "
                                 f"sequence has {seq[pos-1]}")
            if residue != "G":
                print(f"WARNING {rec}: BR138 is {residue}, not G")
            fh.write(f">{name} {family} | {rec} | antenna: {antenna} | "
                     f"BR138(XR156)={residue}{pos} | {note}\n")
            fh.write("\n".join(textwrap.wrap(seq, 70)) + "\n")
            print(f"  {name:12s} {family:3s} {rec:16s} {residue}{pos:<5d} "
                  f"len={len(seq):3d}  {antenna}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
