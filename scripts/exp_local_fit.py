#!/usr/bin/env python3
"""Should the query be superposed on TM5-TM6 instead of globally? **No** (2026-11-11).

The fenestration routes are fixed in the XR frame, so a query whose TM5/TM6 sit away
from the frame has its groove read in the wrong place. The obvious fix is to superpose
on those two helices rather than on the whole chain -- US-align gives the residue
correspondence either way, and only the rigid fit's weighting changes. This script
tries it on all 66 structures whose answer is known and measures both what it buys and
what it costs.

**What it buys: nothing.**

| | global fit | TM5-TM6 fit |
|---|---|---|
| binders called open | 21/21 | 21/21, but the range narrows 1.16-2.41 -> 1.07-1.98 |
| known closed called open | 0/25 | 0/25 |
| opener constructs called open | 7/19 | **5/19** |

Two openers are rescued (ESR_Y147G 0.47 -> 1.14, Med12_W134G 0.07 -> 1.03) and four
are lost (F1VXN1 1.53 -> 0.94, FcR1 1.36 -> 0.94, OR1 1.08 -> 0.92, PGr1 1.03 -> 0.92),
and every binder's margin over the threshold shrinks -- TsPR to 1.07, which is 0.07
above the cutoff. The reason is structural: the bottleneck is set by a **side chain**
sitting in the groove, and rotating the helices into better agreement with XR does not
remove a tryptophan.

**What it costs: the other end of the molecule.** A carotenoid runs from the
lipid-facing opening at TM5/TM6 to the retinal pocket, and the docking box, the anchor
atom and the orientation references are all fixed in the frame. Fitting on TM5-TM6
alone moves the rest of the protein away: over TM1-4 and TM7 the median CA RMSD goes
from 1.38 to 2.32 A for binders, and the retinal lysine from 0.72 to 1.25 A, reaching
2.7-2.8 A for HeimdallR1, TsPR, NM-R1 and EinA29G6. Poses would then be compared with
reference ligands against a protein rotated away at exactly the end where ring A sits.

So the global superposition stays, and TM5-TM6 is used for the **gate** instead: not to
place the query, but to say when the query cannot be placed well enough for the
measurement to mean anything (PLAN.md section 5 step 6).

It also settles a hedge. The earlier note that a closed call "may be the superposition"
is now bounded: refitting on exactly the helices in question rescues 2 of the 12
low-TM-score openers and breaks 4 others, so those readings are mostly the models, not
the fit.

Usage: python scripts/exp_local_fit.py
"""
import tempfile
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from opsinfenster import checks, config, fenestration, io, resources, tools
from opsinfenster.dock import confs, prep

cfg = config.load()
usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
fd = resources.frame_dir()
frame = io.read_structure(fd / "XR_3DDL_numbering.pdb")
spec = confs.ChainSpec.from_config(cfg)
f = cfg["fenestration"]
routes = fenestration.routes(fd / "manifest.json", spec,
                             fenestration.frame_position(frame, int(f["position"])),
                             float(f["window"]), float(f["step"]))
spans = checks.load_spans(resources.data_path("xr_tm_spans.tsv"))
td = Path(tempfile.mkdtemp())


def ca_pairs(st, chain, aln, helices):
    """(query CA, frame CA) for the aligned pairs inside the given XR spans."""
    qres = {(r.seqid.num, r.seqid.icode.strip()): r for r in st[0][chain]}
    fres = {r.seqid.num: r for r in frame[0]["A"]}
    q, r = [], []
    mapping = aln.mapping()
    for h in helices:
        lo, hi = spans[h]
        for n in range(lo, hi + 1):
            qq, ff = mapping.get(n), fres.get(n)
            if qq is None or ff is None:
                continue
            qa = qres.get((qq.num, qq.icode.strip()))
            fa = ff.find_atom("CA", "*")
            qa = qa.find_atom("CA", "*") if qa else None
            if qa is None or fa is None:
                continue
            q.append([qa.pos.x, qa.pos.y, qa.pos.z])
            r.append([fa.pos.x, fa.pos.y, fa.pos.z])
    return np.array(q), np.array(r)


def kabsch(moving, fixed):
    cm, cf = moving.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((moving - cm).T @ (fixed - cf))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    return rot, cf - rot @ cm


def apply(st, rot, trans):
    out = st.clone()
    tr = gemmi.Transform(gemmi.Mat33(rot.tolist()), gemmi.Vec3(*trans.tolist()))
    for model in out:
        model.transform_pos_and_adp(tr)
    return out


def lysine_offset(st, chain, aln):
    """How far the query's retinal lysine sits from XR 240 -- the far end of the antenna."""
    q = aln.mapping().get(checks.RETINAL_LYSINE)
    ff = next((r for r in frame[0]["A"] if r.seqid.num == checks.RETINAL_LYSINE), None)
    if q is None or ff is None:
        return None
    qres = {(r.seqid.num, r.seqid.icode.strip()): r for r in st[0][chain]}
    qa = qres.get((q.num, q.icode.strip()))
    qa, fa = (qa.find_atom("CA", "*") if qa else None), ff.find_atom("CA", "*")
    return None if qa is None or fa is None else qa.pos.dist(fa.pos)


cal = pd.read_csv(resources.data_path("fenestration_calibration.tsv"), sep="\t")
jobs = [("complex", p.stem.replace("_protein", ""), p) for p in sorted(fd.glob("*_protein.pdb"))]
for run in ("af3_opsinfenster_refs", "af3_opsinfenster"):
    jobs += [("model", n, p) for n, p in sorted(resources.af3_models(run).items())]

rows = []
for kind, name, path in jobs:
    rec, aln = prep.prepare(path, td / f"{name}.pdb", frame, usalign, keep_retinal=True)
    st = io.read_structure(rec.path)
    q, r = ca_pairs(st, rec.chain, aln, ("TM5", "TM6"))
    if len(q) < 10:
        continue
    rot, trans = kabsch(q, r)
    local = apply(st, rot, trans)
    dev_g = checks.helix_deviations(st, rec.chain, frame, aln, spans)
    dev_l = checks.helix_deviations(local, rec.chain, frame, aln, spans)
    rows.append({
        "kind": kind, "name": name,
        "label": cal.set_index("name").label.get(name),
        "bottleneck_global": round(fenestration.measure(st, routes, rec.chain).bottleneck, 2),
        "bottleneck_local": round(fenestration.measure(local, routes, rec.chain).bottleneck, 2),
        "tm56_global": round(checks.helix_rmsd(dev_g), 2),
        "tm56_local": round(checks.helix_rmsd(dev_l), 2),
        "rest_global": round(checks.helix_rmsd(dev_g, ("TM1", "TM2", "TM3", "TM4", "TM7")), 2),
        "rest_local": round(checks.helix_rmsd(dev_l, ("TM1", "TM2", "TM3", "TM4", "TM7")), 2),
        "lysine_global": round(lysine_offset(st, rec.chain, aln) or np.nan, 2),
        "lysine_local": round(lysine_offset(local, rec.chain, aln) or np.nan, 2),
    })
    print(f"{name:20s} {rows[-1]['bottleneck_global']:6.2f} -> {rows[-1]['bottleneck_local']:6.2f}"
          f"   TM5-6 {rows[-1]['tm56_global']:.2f}->{rows[-1]['tm56_local']:.2f}"
          f"   rest {rows[-1]['rest_global']:.2f}->{rows[-1]['rest_local']:.2f}"
          f"   LYS {rows[-1]['lysine_global']:.2f}->{rows[-1]['lysine_local']:.2f}", flush=True)

out = Path("analysis/exp_local_fit.tsv")
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
print(f"\nwrote {out}")
