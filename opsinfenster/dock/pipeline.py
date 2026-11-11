"""The docking run: receptors, ensembles, smina, and the per-class report.

This is `opsinfenster dock` (PLAN.md section 3): what happens to structures that have
already passed the checks. In order, per run:

1. **Receptors.** Each input is reduced to one chain in the XR frame, retinal removed
   (``dock.prep``). Retinal is dropped rather than transplanted so that inputs with and
   without it are treated identically; the anchor that orients the carotenoid is read
   from the reference frame, never from the query (PLAN.md section 5 step 4).
2. **Ensembles.** One conformer ensemble per carotenoid (``dock.confs``), generated once
   and docked into every receptor, each conformer written as a PDBQT whose conjugated
   chain is rigid.
3. **Docking.** smina, one run per (receptor, carotenoid, conformer), into the one shared
   box of the reference frame.
4. **Orientation.** Every pose is scored against every reference of both classes and
   assigned to a class, or to none (``dock.poses``, ``dock.select``).
5. **The report.** Per query: which orientation classes the groove reached at all, how
   each one scores, and whether the gap between them clears the noise floor
   (``select.class_report`` / ``select.call_summary``).

**What this command does not do.** The gate of PLAN.md section 5 step 6 -- no
fenestration, TM5 or TM6 incomplete -- belongs to `check`, which is not written yet, so
`dock` docks whatever it is given. It is the caller's business whether that structure
should have been docked.

**Nothing is silently reused.** Docking is the expensive step and the obvious temptation
is to skip any output file that already exists, but a stale file is indistinguishable
from a fresh one and the ensemble parameters that produced it are not in its name. So a
rerun regenerates everything unless ``resume=True``, and a resume refuses to continue
into a directory whose recorded parameters differ from the current ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import io, resources
from opsinfenster.dock import confs, poses, prep, run, select
from opsinfenster.dock.box import Box

RUN_RECORD = "run.json"
# Config sections that decide what the files in an output directory mean. A resume
# into a directory recorded with different values is refused rather than mixed.
PINNED = ("ensemble", "docking", "backbone", "anchor", "selection", "ligands")


@dataclass
class Ensemble:
    ligand: str
    pdbqt: list[Path]
    picked: list[confs.Conformer]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"ligand": self.ligand, "conformer": j, "protocol": c.protocol,
                              "bend": c.shape.bend, "torsion_p90": c.shape.p90,
                              "in_plane": c.shape.in_plane, "out_plane": c.shape.out_plane,
                              "pdbqt": str(p.name)}
                             for j, (c, p) in enumerate(zip(self.picked, self.pdbqt))])


@dataclass
class QueryResult:
    name: str
    receptor: prep.Receptor
    poses: pd.DataFrame        # one row per pose, every ligand pooled
    report: pd.DataFrame       # one row per orientation class reached
    summary: dict              # select.call_summary


def _record(out: Path, cfg: dict, resume: bool) -> None:
    """Pin the parameters an output directory was built with; refuse a mixed resume."""
    rec = {k: cfg[k] for k in PINNED}
    path = out / RUN_RECORD
    if resume and path.is_file():
        old = json.loads(path.read_text())
        differ = [k for k in PINNED if old.get(k) != rec[k]]
        if differ:
            raise RuntimeError(
                f"--resume into {out}, but it was built with different "
                f"{', '.join(differ)}; use a fresh output directory")
        return
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, sort_keys=True))


def build_ensembles(cfg: dict, out: Path, obabel: Path, ligands: dict[str, Path],
                    resume: bool = False,
                    log: Callable[[str], None] = print) -> dict[str, Ensemble]:
    """One ensemble per carotenoid, written as rigid-chain PDBQT files."""
    spec = confs.ChainSpec.from_config(cfg)
    env = confs.Envelope.from_config(cfg["ensemble"]["envelope"])
    ens_cfg = cfg["ensemble"]
    out.mkdir(parents=True, exist_ok=True)
    built = {}
    for lig, sdf in ligands.items():
        paths = [out / f"{lig}__c{j:02d}.pdbqt" for j in range(int(ens_cfg["keep"]))]
        meta = out / f"{lig}.json"
        if resume and meta.is_file() and all(p.is_file() for p in paths):
            picked = [confs.Conformer(c["cid"], c["protocol"], confs.Shape(**c["shape"]))
                      for c in json.loads(meta.read_text())]
            built[lig] = Ensemble(lig, paths[:len(picked)], picked)
            log(f"  {lig}: {len(picked)} conformers reused")
            continue
        mol, picked = confs.generate(sdf, spec, env, int(ens_cfg["n_confs"]),
                                     int(ens_cfg["keep"]), int(ens_cfg["seed"]))
        if not picked:
            log(f"  {lig}: NO conformer inside the envelope -- skipped")
            continue
        written = [confs.write_rigid_pdbqt(mol, c.cid, paths[j], obabel, spec)
                   for j, c in enumerate(picked)]
        meta.write_text(json.dumps([{"cid": c.cid, "protocol": c.protocol,
                                     "shape": vars(c.shape)} for c in picked], indent=1))
        built[lig] = Ensemble(lig, written, picked)
        nr = sum(c.protocol == confs.RESTRAINED for c in picked)
        bend = [c.shape.bend for c in picked]
        op = [c.shape.out_plane for c in picked]
        log(f"  {lig}: {len(picked)} conformers ({len(picked) - nr} free MMFF, {nr} restrained), "
            f"bend {min(bend):.0f}-{max(bend):.0f} deg, "
            f"out-of-plane {min(op):.2f}-{max(op):.2f} A")
    return built


def dock_query(name: str, receptor: Path, ensembles: dict[str, Ensemble], smina: Path,
               box: Box, params: run.DockParams, refs: list[poses.Reference],
               backbone: poses.Backbone, anchor: np.ndarray, max_rmsd: float, out: Path,
               resume: bool = False,
               log: Callable[[str], None] = print) -> pd.DataFrame:
    """Dock every conformer of every carotenoid into one receptor; return assigned poses."""
    pooled = []
    for lig, ens in ensembles.items():
        for j, pq in enumerate(ens.pdbqt):
            sdf = out / f"{lig}__c{j:02d}.sdf"
            if not (resume and sdf.is_file()):
                run.dock(smina, receptor, pq, sdf, box, params, log=sdf.with_suffix(".log"))
            ms = poses.read_sdf(sdf)
            if not ms:
                continue
            scored = poses.score_poses(ms, refs, backbone, anchor, ligand=lig)
            a = select.assign_orientations(scored, max_rmsd)
            a["conformer"] = j
            pooled.append(a)
        log(f"  {name} + {lig}: done")
    if not pooled:
        return pd.DataFrame()
    df = pd.concat(pooled, ignore_index=True)
    df.insert(0, "query", name)
    return df


def query_names(inputs: Iterable[Path]) -> list[str]:
    """One name per input: the file stem, made unique if two inputs share it."""
    names, seen = [], {}
    for p in inputs:
        stem = Path(p).stem
        seen[stem] = seen.get(stem, 0) + 1
        names.append(stem if seen[stem] == 1 else f"{stem}__{seen[stem]}")
    return names


def dock_structures(inputs: list[Path], out: Path, cfg: dict, exes: dict[str, Path],
                    jobs: int = 1, resume: bool = False, chain: str | None = None,
                    ligands: list[str] | None = None,
                    log: Callable[[str], None] = print) -> list[QueryResult]:
    """The whole of `opsinfenster dock`. ``exes`` holds smina, obabel and usalign."""
    _record(out, cfg, resume)
    frame_dir = resources.frame_dir()
    frame = io.read_structure(frame_dir / "XR_3DDL_numbering.pdb")
    box, _ = Box.from_manifest(frame_dir / "manifest.json")
    backbone = poses.Backbone.from_config(cfg["backbone"])
    anchor = np.asarray(cfg["anchor"]["xyz"], dtype=float)
    refs = poses.load_references(frame_dir / "manifest.json", backbone, anchor)
    params = run.DockParams.from_config(cfg["docking"])
    if params.cpu is None:                       # -j is what smina gets, it threads itself
        params = run.DockParams(params.exhaustiveness, params.num_modes, params.seed, jobs)

    panel = {k: resources.data_path("ligands", f"{k}.sdf") for k in cfg["ligands"]
             if ligands is None or k in ligands}
    missing = set(ligands or []) - set(panel)
    if missing:
        raise RuntimeError(f"not in the configured panel: {', '.join(sorted(missing))}")
    log(f"{len(panel)} carotenoids, {int(cfg['ensemble']['keep'])} conformers each, "
        f"{len(inputs)} structures")

    log("ensembles:")
    ens = build_ensembles(cfg, out / "conformers", exes["obabel"], panel, resume, log)
    if not ens:
        raise RuntimeError("no carotenoid produced a conformer inside the envelope")
    pd.concat([e.table() for e in ens.values()], ignore_index=True).to_csv(
        out / "conformers" / "ensembles.tsv", sep="\t", index=False)

    results = []
    for name, path in zip(query_names(inputs), inputs):
        rec_path = out / "receptors" / f"{name}.pdb"
        meta_path = rec_path.with_suffix(".json")
        if resume and rec_path.is_file() and meta_path.is_file():
            receptor = prep.Receptor(rec_path, **json.loads(meta_path.read_text()))
        else:
            receptor = prep.prepare(path, rec_path, frame, exes["usalign"],
                                    keep_retinal=False, chain=chain)
            meta_path.write_text(json.dumps(
                {"retinal_in": receptor.retinal_in, "retinal_kept": receptor.retinal_kept,
                 "tm_to_frame": receptor.tm_to_frame, "rmsd_to_frame": receptor.rmsd_to_frame,
                 "n_removed_hetero": receptor.n_removed_hetero}))
        log(f"{name}: TM-score to the XR frame {receptor.tm_to_frame:.3f}, "
            f"retinal in the input: {receptor.retinal_in or 'none'}")
        p = dock_query(name, receptor.path, ens, exes["smina"], box, params, refs, backbone,
                       anchor, float(cfg["selection"]["max_orientation_rmsd"]),
                       out / "docking" / name, resume, log)
        report = select.class_report(p)
        summary = select.call_summary(report, float(cfg["selection"]["min_margin"]))
        results.append(QueryResult(name, receptor, p, report, summary))

    write_outputs(results, out)
    return results


def write_outputs(results: list[QueryResult], out: Path) -> None:
    """``poses.tsv.gz`` (every pose), ``classes.tsv`` (per class) and ``calls.tsv``."""
    out.mkdir(parents=True, exist_ok=True)
    frames = [r.poses for r in results if not r.poses.empty]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out / "poses.tsv.gz", sep="\t", index=False)
    rows = []
    for r in results:
        rep = r.report.copy()
        rep.insert(0, "query", r.name)
        rows.append(rep)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "classes.tsv", sep="\t", index=False)
    pd.DataFrame([{"query": r.name,
                   "plausible": ",".join(r.summary["plausible"]) or None,
                   "top": r.summary["top"], "margin": r.summary["margin"],
                   "separated": r.summary["separated"], "note": r.summary["note"],
                   "retinal_in": r.receptor.retinal_in,
                   "tm_to_frame": r.receptor.tm_to_frame,
                   "rmsd_to_frame": r.receptor.rmsd_to_frame} for r in results]).to_csv(
        out / "calls.tsv", sep="\t", index=False)
