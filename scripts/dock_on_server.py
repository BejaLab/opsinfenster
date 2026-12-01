#!/usr/bin/env python3
"""Dock on the lab CPU server: prepare and score here, run smina there.

The server's conda environment is read-only and has no smina, gnina, vina, openbabel or
RDKit, and nothing may be installed on it. So the work splits:

* **here** -- receptor preparation (gemmi + US-align), the conformer ensembles and the
  rigid PDBQTs (RDKit + obabel), and all of the scoring (RDKit + pandas);
* **there** -- nothing but smina, from the relocatable bundle of
  `scripts/make_smina_bundle.sh`, dropped into the job directory and never installed.

Two stages, because the docking itself outlives a single command:

    python scripts/dock_on_server.py prepare -o OUT INPUTS...   # prep, ship, print the command
    <run the printed bio.sh command in the background>
    python scripts/dock_on_server.py collect -o OUT             # fetch and score

`prepare` writes the same `checks.tsv` the local pipeline does and applies the same gate
unless `--no-gate`; `collect` writes the same `poses.tsv.gz`, `classes.tsv` and
`calls.tsv`. The only thing that differs from `opsinfenster run` is where smina ran.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import config, resources, tools
from opsinfenster.dock import flex, pipeline, poses, run, select

def _bio() -> Path:
    """Where `bio.sh` is. $BIO_SH wins; a skill sync can move the directory, and the
    old copy lands in `.claude/skills/.trash/`, so look there too rather than fail."""
    if env := os.environ.get("BIO_SH"):
        return Path(env)
    for pat in (".claude/skills/synced/*/bejabioinfo/scripts/bio.sh",
                ".claude/skills/*/bejabioinfo/scripts/bio.sh",
                ".claude/skills/.trash/*/bejabioinfo/scripts/bio.sh"):
        if found := sorted(Path.home().glob(pat)):
            return found[-1]
    raise SystemExit("bio.sh not found; set BIO_SH to its path")


BIO = _bio()
BUNDLE = Path("build/smina-bundle")


def bio(*args: str, capture: bool = True) -> str:
    r = subprocess.run(["bash", str(BIO), *args], check=True, text=True,
                       capture_output=capture)
    return (r.stdout or "").strip()


def stage_prepare(args) -> None:
    cfg = config.load(args.config)
    found = tools.probe(cfg["tools"])
    exes = {k: tools.require(found, k) for k in ("obabel", "usalign")}
    data = pipeline.FrameData.load(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    queries = pipeline.prepare(args.inputs, out, cfg, data, exes["usalign"], args.chain)
    pipeline.assess(queries, cfg, data)
    if not args.no_gate:
        pipeline.apply_gate(queries)
    pipeline.write_outputs(queries, out)
    todo = [q for q in queries if q.skipped is None]
    print(f"{len(todo)} of {len(queries)} structures to dock")

    panel = {k: resources.data_path("ligands", f"{k}.sdf") for k in cfg["ligands"]
             if not args.ligand or k in args.ligand}
    ens = pipeline.build_ensembles(cfg, out / "conformers", exes["obabel"], panel,
                                   resume=True)
    box = data.box
    params = run.DockParams.from_config(cfg["docking"])

    # One smina command per (receptor, ligand, conformer), with paths relative to the
    # job directory. smina picks its output format from the extension, so the poses go
    # straight to .sdf -- a .part temporary fails with "Invalid format".
    # Side chains smina may move, chosen per receptor (dock/flex.py). The flags belong to
    # the receptor, so they go into every command for it, and the choice is written out
    # next to the results -- a run is not reproducible if this is only in the command.
    antennae = np.vstack([r.xyz for r in data.references]) if data.references else None
    flex_rows = []
    flexargs: dict[str, list[str]] = {}
    for q in todo:
        picked, why = flex.pick(q.receptor.path, q.receptor.chain, q.alignment, box,
                                data.spans, cfg, source=q.path, antennae=antennae)
        flexargs[q.name] = flex.smina_args(picked)
        if picked:
            print(f"  {q.name}: flexible " + ", ".join(
                f"{r.name}{r.num} (XR {r.xr}, {r.helix}, pLDDT {r.plddt:.0f}, {r.why})"
                for r in picked))
            flex_rows += [{"query": q.name, **vars(r)} for r in picked]
        else:
            print(f"  {q.name}: rigid -- {why}")
            flex_rows.append({"query": q.name, "num": None, "name": None, "why": why})
    pd.DataFrame(flex_rows).to_csv(out / "flexible.tsv", sep="\t", index=False)

    cmds, pairs = [], []
    for q in todo:
        for lig, e in ens.items():
            for j, pq in enumerate(e.pdbqt):
                tag = f"{q.name}__{lig}__c{j:02d}"
                cmds.append(" ".join(shlex.quote(str(x)) for x in [
                    "./smina-bundle/smina", "-r", f"receptors/{q.name}.pdb",
                    "-l", f"conformers/{pq.name}", "-o", f"poses/{tag}.sdf",
                    *box.smina_args(),
                    "--exhaustiveness", params.exhaustiveness, "--num_modes",
                    params.num_modes, "--seed", params.seed, "--cpu", args.threads,
                    *flexargs[q.name],
                ]) + f" > logs/{tag}.log 2>&1")
                pairs.append({"query": q.name, "ligand": lig, "conformer": j, "tag": tag,
                              "flexres": " ".join(flexargs[q.name])})

    (out / "server").mkdir(exist_ok=True)
    if args.no_ship:
        # Everything that does not need the server: receptors, ensembles, the flexible
        # selection and the command list, so a blocked server costs no local work. The
        # job name is assigned by `bio new`, so the commands are written without one and
        # `--ship` fills it in later.
        (out / "server" / "cmds.txt").write_text("\n".join(cmds) + "\n")
        (out / "server" / "pairs.json").write_text(json.dumps({"job": None, "pairs": pairs}))
        print(f"\n{len(cmds)} docking runs prepared in {out}, nothing shipped "
              f"(--no-ship).\nWhen the server has room:\n")
        print(f"  python scripts/dock_on_server.py prepare -o {out} --ship ...")
        return

    job = bio("new", args.label)
    (out / "server" / "cmds.txt").write_text("\n".join(cmds) + "\n")
    (out / "server" / "pairs.json").write_text(json.dumps({"job": job, "pairs": pairs}))
    bio("put", job, str(out / "receptors"))
    bio("put", job, str(out / "conformers"))
    bio("put", job, str(out / "server" / "cmds.txt"))
    bio("put", job, str(BUNDLE))
    bio("run", job, "mkdir -p poses logs")
    print(f"\njob {job}: {len(cmds)} docking runs, {args.jobs} at a time x "
          f"{args.threads} threads\n\nrun this in the background, then `collect`:\n")
    print(f"  bash {BIO} run --log smina {job} "
          f"'xargs -P {args.jobs} -I CMD sh -c CMD < cmds.txt; echo done'")


def stage_collect(args) -> None:
    cfg = config.load(args.config)
    out = Path(args.out)
    meta = json.loads((out / "server" / "pairs.json").read_text())
    job = meta["job"]
    if args.local:
        print(f"re-scoring the poses already in {out / 'docking' / 'poses'}, no fetch")
    else:
        bio("get", job, "poses", "-C", str(out / "docking"))
    data = pipeline.FrameData.load(cfg)
    checks = pd.read_csv(out / "checks.tsv", sep="\t")

    sdfs = sorted((out / "docking" / "poses").glob("*.sdf"))
    print(f"{len(sdfs)} pose files of {len(meta['pairs'])} runs")
    rows = {}
    for p in sdfs:
        q, lig, conf = p.stem.rsplit("__", 2)
        ms = poses.read_sdf(p)
        if not ms:
            continue
        sc = poses.score_poses(ms, data.references, data.backbone, data.anchor, ligand=lig)
        a = select.assign_orientations(sc, float(cfg["selection"]["max_orientation_rmsd"]),
                                       min_span_trans=cfg["selection"].get("min_span_trans"))
        a["conformer"] = int(conf.removeprefix("c"))
        a.insert(0, "query", q)
        rows.setdefault(q, []).append(a)

    results = []
    for q, frames in sorted(rows.items()):
        df = pd.concat(frames, ignore_index=True)
        rep = select.class_report(df)
        summary = select.call_summary(rep, float(cfg["selection"]["min_margin"]))
        results.append((q, df, rep, summary))
        print(f"\n{q}")
        for _, r in rep.iterrows():
            print(f"    {r.orientation:6s} n={r.n_poses:4d}  best {r.best_affinity:7.2f}  "
                  f"rmsd {r.best_rmsd:4.2f}  {r.ligand:6s} ref {r.reference:12s} "
                  f"delta {r.delta:+.2f}")
        print(f"    -> {summary['note']}")

    pd.concat([d for _, d, _, _ in results], ignore_index=True).to_csv(
        out / "poses.tsv.gz", sep="\t", index=False)
    pd.concat([r.assign(query=q) for q, _, r, _ in results], ignore_index=True).to_csv(
        out / "classes.tsv", sep="\t", index=False)
    calls = pd.DataFrame([{"query": q, "docked": True,
                           "plausible": ",".join(s["plausible"]) or None, "top": s["top"],
                           "margin": s["margin"], "separated": s["separated"],
                           "note": s["note"]} for q, _, _, s in results])
    calls = calls.merge(checks[["query", "fenestration", "fenestration_clearance",
                                "route_bottleneck", "tm_to_frame", "tm56_rmsd",
                                "route_residue"]], on="query", how="right")
    calls.to_csv(out / "calls.tsv", sep="\t", index=False)
    print(f"\nwrote {out}/poses.tsv.gz, {out}/classes.tsv, {out}/calls.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "collect"):
        s = sub.add_parser(name)
        s.add_argument("-o", "--out", required=True, type=Path)
        s.add_argument("-c", "--config", type=Path, default=None)
        if name == "collect":
            s.add_argument("--local", action="store_true",
                           help="score the poses already downloaded instead of fetching "
                                "them again (for re-scoring after a filter changes)")
        if name == "prepare":
            s.add_argument("inputs", nargs="+", type=Path)
            s.add_argument("--no-ship", action="store_true",
                           help="do the local work and write cmds.txt, but do not create "
                                "a job or upload anything (for when the server is full)")
            s.add_argument("-L", "--ligand", action="append")
            s.add_argument("--chain", default=None)
            s.add_argument("--label", default="dock")
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--threads", type=int, default=4)
            s.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()
    (stage_prepare if args.stage == "prepare" else stage_collect)(args)


if __name__ == "__main__":
    main()
