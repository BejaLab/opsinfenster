#!/usr/bin/env python3
"""A PyMOL session of the opener constructs and NM-R1, all in the SrXR frame.

Why look rather than measure: of the 19 W/F156->G opener constructs only the 7
XR-family ones read open (bottleneck 1.03-1.53 A); the 9 PR-family ones gain the same
+0.06 to +0.76 A and stay shut. That is not the readability gate -- that was retired on
2026-11-12 (PLAN.md section 5 step 6) and they still fail on "no fenestration".

`checks.tsv` says what blocks each one, and the answer is the same residue nearly every
time: a **methionine one helical turn along TM5** (position + 4) takes over as the
bottleneck in 7 of the 9 PR openers -- M157 in BPR, M158 in PalE6, M137 in Tara76 -- and
in three of those (ABL4 M139, APR M161, Med12 M138) that methionine was already the
limiting residue before the substitution, so the aromatic at 156 was never what shut the
groove. The XR openers scatter instead (W, M, L) and none of them closes it.

NM-R1 (9JOU) is in the session as the control that matters: a *proteorhodopsin* with a
real antenna, in the same frame, so the PR openers can be read against a PR that works
rather than only against XRs.

Objects: `refs` (SrXR 3DDL with salinixanthin, NM-R1 9JOU with zeaxanthin),
`openers_XR` and `openers_PR` (the constructs, split by family and coloured by whether
they read open), and `wt` (the wild-type partners, loaded but hidden). Sticks are shown
for the XR 156 equivalent and for whatever `checks.tsv` names as the bottleneck residue.

    opsinfenster check <opener and WT models>.cif -o OUT
    python scripts/build_opener_session.py --checks OUT [-o analysis/opener_session.pse]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from opsinfenster import resources

# The seven XR-family non-fenestrated wild types of opsinfenster/data/af3/nonfenestrated_wt.fasta;
# everything else in that file is a proteorhodopsin.
XR_FAMILY = {"Pyro-XR", "OR1", "PGr1", "PngR", "XR34", "FcR1", "F1VXN1"}

OPEN_COLOUR = "palegreen"       # reads open: bottleneck >= 1.0 A
SHUT_COLOUR = "salmon"          # reads shut despite the substitution


def base_name(query: str) -> str:
    """`BPR_F153G` and `BPR_WT` both come from BPR."""
    stem = query.rsplit("_", 1)
    return stem[0] if len(stem) == 2 and (stem[1] == "WT" or stem[1][-1] == "G") else query


def build(checks_dir: Path, out: Path, min_bottleneck: float) -> None:
    from pymol import cmd

    cmd.reinitialize()
    frame = resources.frame_dir()
    checks = pd.read_csv(checks_dir / "checks.tsv", sep="\t")
    receptors = checks_dir / "receptors"

    # --- the two references, already in the frame -------------------------------------
    cmd.load(frame / "3DDL_A_protein.pdb", "SrXR_3DDL")
    cmd.load(frame / "3DDL_A_SXN.sdf", "SXN_salinixanthin")
    cmd.load(frame / "9JOU_A_protein.pdb", "NM-R1_9JOU")
    cmd.load(frame / "9JOU_A_K3I.sdf", "ZEA_NM-R1")
    cmd.color("grey70", "SrXR_3DDL")
    cmd.color("marine", "NM-R1_9JOU")
    cmd.color("yellow", "SXN_salinixanthin")
    cmd.color("cyan", "ZEA_NM-R1")
    cmd.show_as("cartoon", "SrXR_3DDL NM-R1_9JOU")
    cmd.show_as("sticks", "SXN_salinixanthin ZEA_NM-R1")
    cmd.group("refs", "SrXR_3DDL SXN_salinixanthin NM-R1_9JOU ZEA_NM-R1")

    # --- the constructs ---------------------------------------------------------------
    groups: dict[str, list[str]] = {"openers_XR": [], "openers_PR": [], "wt": []}
    for row in checks.itertuples():
        pdb = receptors / f"{row.query}.pdb"
        if not pdb.is_file():
            print(f"[skip] {row.query}: no superposed receptor in {receptors}")
            continue
        obj = str(row.query)
        cmd.load(pdb, obj)
        cmd.show_as("cartoon", obj)
        cmd.set("cartoon_transparency", 0.55, obj)

        is_wt = obj.endswith("_WT")
        fam = "XR" if base_name(obj) in XR_FAMILY else "PR"
        if is_wt:
            cmd.color("grey50", obj)
            groups["wt"].append(obj)
        else:
            cmd.color(OPEN_COLOUR if row.bottleneck >= min_bottleneck else SHUT_COLOUR, obj)
            groups[f"openers_{fam}"].append(obj)

        # the fenestration position, and whatever actually blocks the route
        shown = []
        if pd.notna(row.xr156_query_number):
            shown.append(f"resi {int(row.xr156_query_number)}")
        if isinstance(row.bottleneck_residue, str):          # e.g. "M157.SD"
            resi = "".join(c for c in row.bottleneck_residue.split(".")[0] if c.isdigit())
            if resi:
                shown.append(f"resi {resi}")
        if shown:
            sele = f"{obj} and ({' or '.join(shown)}) and not hydro"
            cmd.show("sticks", sele)
            cmd.util.cnc(sele)

    for name, members in groups.items():
        if members:
            cmd.group(name, " ".join(members))
    for obj in groups["wt"]:          # disabling the group alone does not persist
        cmd.disable(obj)
    cmd.disable("wt")

    # --- a view on the opening itself -------------------------------------------------
    cmd.pseudoatom("xr156_CA", pos=cmd.get_atom_coords("SrXR_3DDL and resi 156 and name CA"))
    cmd.hide("everything", "xr156_CA")
    cmd.orient("SrXR_3DDL within 16 of xr156_CA")
    cmd.turn("z", 0)
    cmd.set("ray_opaque_background", 0)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.deselect()

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out))
    n_open = len(groups["openers_XR"]) + len(groups["openers_PR"])
    print(f"wrote {out}: {n_open} openers ({len(groups['openers_XR'])} XR, "
          f"{len(groups['openers_PR'])} PR), {len(groups['wt'])} wild types, 2 references")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", type=Path, required=True,
                    help="an `opsinfenster check` output directory (checks.tsv + receptors/)")
    ap.add_argument("-o", "--out", type=Path, default=Path("analysis/opener_session.pse"))
    ap.add_argument("--min-bottleneck", type=float, default=1.0,
                    help="A, the cutoff the colouring splits on (gate.min_bottleneck)")
    args = ap.parse_args()
    build(args.checks, args.out, args.min_bottleneck)


if __name__ == "__main__":
    main()
