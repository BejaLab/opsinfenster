#!/usr/bin/env python3
"""Measure the fenestration on every structure whose answer is known.

This is the evidence behind `gate.min_clearance` (and `gate.min_bottleneck` for the
route measure): the thresholds are read off these numbers, not chosen. Three groups:

* the nine reference complexes of the frame, which hold an antenna -- the only direct
  observation of what an open groove measures;
* the AlphaFold 3 models of the known binders, which say what a *model* of an open
  groove measures (the same protein reads tighter as a model: side chains are packed
  without a ligand in place);
* everything known to be closed -- non-PR-XR rhodopsins, the non-fenestrated wild-type
  PRs and XRs, and the Kin4B8 G153F closing control.

And the controlled comparison: each non-fenestrated wild type against its own W/F156->G
opener, which differ by one substitution, so a measure that reads the fenestration must
move in the same direction in every pair.

Every structure goes through the pipeline's own path (`dock.prep` -> US-align into the
frame -> `fenestration.measure` and `route.measure`), so the numbers are the ones the
gate will see. Both measures are recorded; `gate.fenestration_measure` picks one.

Usage: python scripts/measure_fenestration.py [--out analysis/fenestration.tsv]
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from opsinfenster import checks, config, fenestration, io, resources, route, tools
from opsinfenster.dock import confs, prep

# What the literature says about each structure, and nothing inferred from the measure.
BINDERS = {"Kin4B8_WT", "NM-R1", "NM-R3", "SrXR", "psXR", "GR", "HeimdallR1",
           "AAP5_XR", "ActR_13023", "EinA29G6", "KR1", "TsPR"}
CLOSED = {"HsBR", "HsHR", "NpHR", "ASR", "aR2", "Kin4B8_G153F"}
UNKNOWN = {"DeNaR"}          # reclassified, not a negative


def label(name: str) -> str:
    if name in BINDERS:
        return "binder"
    if name in CLOSED:
        return "closed"
    if name in UNKNOWN:
        return "unknown"
    if name.endswith("_WT") or name in ("ESR_WT", "MACR_WT", "PsPR_WT"):
        return "closed"      # the non-fenestrated wild types
    return "opener"          # a W/F156->G or Y147G construct: the open arm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path("opsinfenster/data/fenestration_calibration.tsv"))
    args = ap.parse_args()

    cfg = config.load()
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    fd = resources.frame_dir()
    frame = io.read_structure(fd / "XR_3DDL_numbering.pdb")
    spec = confs.ChainSpec.from_config(cfg)
    rt_cfg = cfg["route"]
    routes = route.routes(fd / "manifest.json", spec,
                          route.frame_position(frame, int(rt_cfg["position"])),
                          float(rt_cfg["window"]), float(rt_cfg["step"]))
    td = Path(tempfile.mkdtemp(prefix="opsinfenster-fen-"))

    jobs = [("complex", p.stem.replace("_protein", ""), p) for p in sorted(fd.glob("*_protein.pdb"))]
    for run in ("af3_opsinfenster_refs", "af3_opsinfenster"):
        jobs += [("model", n, p) for n, p in sorted(resources.af3_models(run).items())]

    spans = checks.load_spans(resources.data_path("xr_tm_spans.tsv"))
    rows = []
    for kind, name, path in jobs:
        rec, aln = prep.prepare(path, td / f"{kind}_{name}.pdb", frame, usalign,
                                keep_retinal=bool(cfg["docking"]["keep_retinal"]))
        st = io.read_structure(rec.path)
        f = route.measure(st, routes, rec.chain)
        ch = fenestration.measure(st, rec.chain, aln.mapping(), cfg["fenestration"])
        need = float(cfg["gate"]["min_clearance"])
        blk = (None if ch.is_open(need) else "; ".join(fenestration.blockers(
            st, rec.chain, aln.mapping(), cfg["fenestration"], need,
            small=tuple(cfg["candidate"]["residues"]))))
        dev = checks.helix_deviations(st, rec.chain, frame, aln, spans)
        comp = checks.tm_completeness(aln, spans)
        tm56 = checks.helix_rmsd(dev)
        rows.append({"kind": kind, "name": name,
                     "label": "binder" if kind == "complex" else label(name),
                     "fenestration": "open" if ch.is_open(need) else "shut",
                     "fenestration_clearance": ch.clearance,
                     "fenestration_narrowest_offset": (
                         None if ch.offset is None else round(ch.offset, 2)),
                     "fenestration_narrowest_atom": ch.lining,
                     "fenestration_rimmed": ch.rimmed if ch.is_open(need) else None,
                     "fenestration_blockers": blk,
                     "route_bottleneck": round(f.bottleneck, 2), "route": f.route,
                     "frame_spacing": ",".join(f"{d:.2f}" for d in ch.frame.spacing),
                     "tm_to_frame": rec.tm_to_frame, "rmsd_to_frame": rec.rmsd_to_frame,
                     "tm5_rmsd": round(checks.rmsd(dev["TM5"]), 2),
                     "tm6_rmsd": round(checks.rmsd(dev["TM6"]), 2),
                     "tm56_rmsd": round(tm56, 2),
                     "tm5_completeness": round(comp["TM5"], 3),
                     "tm6_completeness": round(comp["TM6"], 3),
                     "retinal_in": rec.retinal_in})
        cr = "  none" if ch.clearance is None else f"{ch.clearance:6.2f}"
        print(f"{kind:8s} {name:16s} route {f.bottleneck:6.2f} clearance {cr}  TM {rec.tm_to_frame:.3f}  "
              f"TM5-6 RMSD {tm56:.2f}", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print(f"\nwrote {args.out}")
    for lab, g in df.groupby("label"):
        print(f"  {lab:8s} n={len(g):3d}  route bottleneck {g.route_bottleneck.min():6.2f} to "
              f"{g.route_bottleneck.max():6.2f}   TM5-6 RMSD {g.tm56_rmsd.min():.2f} to "
              f"{g.tm56_rmsd.max():.2f}")
    print("\n  fenestration clearance through the wall (opsinfenster.fenestration):")
    for lab, g in df.groupby("label"):
        has = g.fenestration_clearance.notna()
        print(f"  {lab:8s} a probe passes in {int(has.sum()):3d}/{len(g):3d}, open in "
              f"{int((g.fenestration == 'open').sum()):3d}"
              + (f"  clearance {g.fenestration_clearance.min():5.2f} to "
                 f"{g.fenestration_clearance.max():5.2f}"
                 if has.any() else ""))
    opened = df[df.label == "opener"].set_index("name").route_bottleneck
    wt = df[df.label == "closed"].set_index("name").route_bottleneck
    print("\n  wild type -> opener, one substitution apart:")
    pairs, up, moves = 0, 0, []
    for name, v in opened.items():
        stem = name.rsplit("_", 1)[0]
        base = f"{stem}_WT" if f"{stem}_WT" in wt.index else stem
        if base not in wt.index:
            continue
        pairs += 1
        up += int(v > wt[base])
        moves.append(v - wt[base])
        print(f"    {base:14s} {wt[base]:6.2f} -> {name:16s} {v:6.2f}  "
              f"{'up' if v > wt[base] else 'DOWN':4s} {v - wt[base]:+.2f}")
    med = sorted(moves)[len(moves) // 2] if moves else float("nan")
    print(f"    {up} of {pairs} pairs open up, median {med:+.2f} A")


if __name__ == "__main__":
    main()
