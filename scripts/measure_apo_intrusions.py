#!/usr/bin/env python3
"""Which XR positions does apo folding actually push into the antenna?

Paired design, which the earlier scans lacked. For each protein whose crystal holds a
resolved antenna AND whose AlphaFold 3 model we have, every TM5/TM6 side chain is
measured against **that protein's own antenna** -- not the union of all eight superposed
ones, which cannot separate the two groups (crystals read 0.94-1.61 A there, models
0.25-1.26 A, fully overlapping) because a residue is scored against antennae that
protein never binds.

Against its own antenna the separation is clean: in every crystal the closest TM5/TM6
side chain is 3.1-3.5 A, an ordinary contact, so a model side chain inside ~2.5 A is
the model's error and not the groove being tight.

What this is for: the positions where that happens are the ones worth handing to smina
as flexible. Selecting instead on pLDDT releases the wrong residues (measured
2026-11-16: of 125 in-box side chains overlapping a reference antenna, 1 scored under
80, and the rank correlation between pLDDT and intrusion depth is -0.18 -- the wrong
sign, because groove liners are buried and therefore confident). Selecting on clash
breadth against the union points at XR 163 and 201, where this paired test shows the
model and the crystal agree to 0.3 A: those are not folding errors but larger residues
than any crystallised binder carries (TRP x11 at 163 against PHE/TYR in all eight
crystals), so there is nothing there to relax.

    python scripts/measure_apo_intrusions.py [-o analysis/apo_intrusions.tsv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import align, config, io, resources, tools
from opsinfenster.dock import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_groove_rotamers import chis, rotamer, side_chain_xyz  # noqa: E402

#: AF3 model in `af3_opsinfenster_refs` -> the crystal antennae of the SAME protein.
#: 8I2Z is Kin4B8 and 9JOU/9JOV are both NM-R1 (zeaxanthin and myxol), PLAN.md 165-172.
PAIRS: dict[str, tuple[str, list[str]]] = {
    "SrXR":       ("3DDL_A",           ["3DDL.A"]),
    "psXR":       ("9WFA_A",           ["9WFA.A"]),
    "NM-R1":      ("9JOU_A",           ["9JOU.A", "9JOV.A"]),
    "NM-R3":      ("9JOW_A",           ["9JOW.A"]),
    "Kin4B8_WT":  ("8I2Z_A",           ["8I2Z.A"]),
    "HeimdallR1": ("HeimdallR1_Fuco",  ["HeimdallR1_Fuco_src", "HeimdallR1_Luteo"]),
}


def scan(path: Path, antennae: np.ndarray, usalign: Path, frame, spans, tag: str,
         prot: str) -> pd.DataFrame:
    st = io.read_structure(path)
    st.setup_entities()
    st.remove_ligands_and_waters()
    ch = st[0][0].name
    aln = align.usalign(st, ch, frame, "A", usalign)
    moved = align.superpose(st, aln)
    inv = {at.num: xr for xr, at in aln.mapping().items()}
    rows = []
    for res in moved[0][ch]:
        xr = inv.get(res.seqid.num)
        if xr is None:
            continue
        helix = next((h for h, (lo, hi) in spans.items() if lo <= xr <= hi), None)
        if helix not in ("TM5", "TM6"):
            continue
        sc = side_chain_xyz(res)
        if not len(sc):
            continue
        c1, c2 = chis(res)
        rows.append({"protein": prot, "kind": tag, "xr": xr, "helix": helix,
                     "res": f"{res.name}{res.seqid.num}", "aa": res.name,
                     "chi1": c1, "rot": rotamer(c1),
                     "d": float(np.min(np.linalg.norm(antennae[:, None] - sc[None], axis=2)))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", type=Path, default=Path("analysis/apo_intrusions.tsv"))
    ap.add_argument("--cut", type=float, default=2.5,
                    help="A, a model side chain closer than this to its own antenna")
    ap.add_argument("--ok", type=float, default=3.0,
                    help="A, and whose crystal counterpart is at least this far")
    args = ap.parse_args()

    cfg = config.load(None)
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    data = pipeline.FrameData.load(cfg)
    refs = {r.name: r.xyz for r in data.references}
    frame = io.read_structure(resources.frame_dir() / "XR_3DDL_numbering.pdb")
    models = resources.af3_models("af3_opsinfenster_refs")

    out = []
    for prot, (xtal, ants) in PAIRS.items():
        ant = np.vstack([refs[a] for a in ants])
        out.append(scan(resources.frame_dir() / f"{xtal}_protein.pdb", ant, usalign,
                        frame, data.spans, "crystal", prot))
        out.append(scan(models[prot], ant, usalign, frame, data.spans, "model", prot))
    df = pd.concat(out, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print("closest TM5/TM6 side chain to its OWN antenna:\n")
    piv = df.pivot_table(index="protein", columns="kind", values="d", aggfunc="min")
    print(piv.round(2).to_string())

    m = df[df.kind == "model"].set_index(["protein", "xr"])
    c = df[df.kind == "crystal"].set_index(["protein", "xr"])
    both = m.join(c, rsuffix="_x", how="inner")
    hit = both[(both.d < args.cut) & (both.d_x >= args.ok)]
    print(f"\napo intrusions -- model < {args.cut} A, crystal >= {args.ok} A:\n")
    cols = ["res", "aa", "chi1", "rot", "d", "res_x", "chi1_x", "rot_x", "d_x"]
    print(hit[cols].round(1).to_string())
    print(f"\n{len(hit)} over {hit.index.get_level_values('protein').nunique()} "
          f"of {len(PAIRS)} proteins, at XR "
          f"{sorted(set(hit.index.get_level_values('xr')))}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
