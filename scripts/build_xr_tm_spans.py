#!/usr/bin/env python3
"""Write the seven transmembrane spans of XR (3DDL) in XR numbering.

PLAN.md section 5 step 2 measures **per-TM completeness**: the fraction of each XR
transmembrane span that has an aligned counterpart in the query. That needs the spans,
and they are reference data -- built once here, shipped as
``opsinfenster/data/xr_tm_spans.tsv``, never recomputed at run time.

Source: the helix annotation deposited with 3DDL (``_struct_conf``), chain A, which is
the crystallographer's own reading of the structure the whole frame is built on. The
selection rule is **helices of at least 20 residues**, which picks exactly seven and
drops the three short connector helices (38-41, 42-44, 174-179 -- 4, 3 and 6 residues).
They are then numbered TM1-TM7 in sequence order.

Checked here, not assumed: there are exactly seven, the fenestration position (XR 156)
falls in TM5 and the retinal lysine (XR 240 = BR 216) in TM7. A rhodopsin whose
annotation does not satisfy that is not XR, and the script refuses to write.

Note these are crystallographic helices, not a membrane-slab assignment: the ends may
run a little past the bilayer. That is acceptable for a *completeness* measure, which
asks whether a query has residues aligned over the span at all, and it is the same span
for every query.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gemmi

MIN_HELIX = 20
FENESTRATION, RETINAL_LYSINE = 156, 240


def tm_spans(cif: Path, chain: str = "A") -> list[tuple[int, int]]:
    block = gemmi.cif.read(str(cif)).sole_block()
    rows = block.find("_struct_conf.", ["conf_type_id", "beg_auth_asym_id",
                                        "beg_auth_seq_id", "end_auth_seq_id"])
    spans = [(int(r[2]), int(r[3])) for r in rows
             if r[0].startswith("HELX") and r[1] == chain
             and int(r[3]) - int(r[2]) + 1 >= MIN_HELIX]
    return sorted(spans)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif", type=Path, default=Path("cache/structures/3DDL.cif"))
    ap.add_argument("--chain", default="A")
    ap.add_argument("--out", type=Path, default=Path("opsinfenster/data/xr_tm_spans.tsv"))
    args = ap.parse_args()

    spans = tm_spans(args.cif, args.chain)
    if len(spans) != 7:
        raise SystemExit(f"expected seven transmembrane helices, got {len(spans)}: {spans}")
    which = {n: i + 1 for i, (lo, hi) in enumerate(spans) for n in range(lo, hi + 1)}
    if which.get(FENESTRATION) != 5:
        raise SystemExit(f"XR {FENESTRATION} is not in TM5 but TM{which.get(FENESTRATION)}")
    if which.get(RETINAL_LYSINE) != 7:
        raise SystemExit(f"XR {RETINAL_LYSINE} is not in TM7 but TM{which.get(RETINAL_LYSINE)}")

    lines = [f"# Transmembrane spans of XR (3DDL chain {args.chain}) in XR numbering.",
             "# Built by scripts/build_xr_tm_spans.py from the deposited _struct_conf",
             f"# annotation, helices of >= {MIN_HELIX} residues. Used for the per-TM",
             "# completeness of PLAN.md section 5 step 2 and the docking gate of step 6.",
             "helix\tstart\tend\tlength"]
    lines += [f"TM{i + 1}\t{lo}\t{hi}\t{hi - lo + 1}" for i, (lo, hi) in enumerate(spans)]
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")
    for i, (lo, hi) in enumerate(spans):
        print(f"  TM{i + 1}  {lo:4d}-{hi:<4d} {hi - lo + 1:3d} residues")


if __name__ == "__main__":
    main()
