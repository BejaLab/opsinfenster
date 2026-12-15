"""The run: prepare, check, gate, dock, report.

Three commands share these stages, and differ only in which they run:

| | prepare | check | gate | dock |
|---|---|---|---|---|
| `opsinfenster check` | yes | yes | reported | no |
| `opsinfenster dock`  | yes | no  | no       | yes, everything given |
| `opsinfenster run`   | yes | yes | enforced | yes, what passed |

1. **Prepare.** Each input is reduced to one chain in the XR frame, keeping retinal
   (``docking.keep_retinal``; measured 2026-11-09 to matter). The anchor that orients a
   carotenoid is read from the reference frame, never from the query.
2. **Check.** Per-TM completeness, the fenestration's clearance and the route
   bottleneck, the residue at XR 156
   and the retinal lysine (``opsinfenster.checks``), plus the PR-XR clade call, made for
   every query in **one** DIAMOND batch (``opsinfenster.clade``) because the database is
   what costs, not the query. What is still missing: the TM3 motif and the critical
   positions.
3. **Gate.** Only three conditions skip docking: no fenestration, TM5 incomplete, TM6
   incomplete. Everything else flags. `run` enforces it; `check` reports what it would
   have decided; `dock` does not consult it, because by its contract the checks already
   happened.
4. **Dock.** One conformer ensemble per carotenoid (``dock.confs``), generated once and
   docked into every receptor that passed, by smina, into the one shared box.
5. **Report.** Which orientation classes the groove reached, how each scores, and
   whether the gap clears the noise floor (``dock.select``).

**What is reused and what is not.** Receptors and checks are cheap and deterministic, so
they are always recomputed; ``--resume`` reuses only the expensive parts, the conformer
ensembles and the docked poses. A resume into a directory whose recorded parameters
differ from the current ones is refused: a stale ``.sdf`` is indistinguishable from a
fresh one, and we have been caught by exactly that.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from opsinfenster import align, checks, clade, io, parallel, resources, route, section
from opsinfenster.dock import confs, flex, poses, prep, run, select
from opsinfenster.dock.box import Box
from opsinfenster.failures import Failures

RUN_RECORD = "run.json"
# Config sections that decide what the files in an output directory mean. A resume
# into a directory recorded with different values is refused rather than mixed.
PINNED = ("ensemble", "docking", "backbone", "anchor", "selection", "ligands")


@dataclass
class FrameData:
    """Everything read once from the bundled reference frame."""

    frame: gemmi.Structure
    box: Box
    references: list[poses.Reference]
    backbone: poses.Backbone
    anchor: np.ndarray
    spec: confs.ChainSpec
    routes: list[route.Route]
    spans: dict[str, tuple[int, int]]

    @classmethod
    def load(cls, cfg: dict) -> FrameData:
        d = resources.frame_dir()
        frame = io.read_structure(d / "XR_3DDL_numbering.pdb")
        backbone = poses.Backbone.from_config(cfg["backbone"])
        anchor = np.asarray(cfg["anchor"]["xyz"], dtype=float)
        spec = confs.ChainSpec.from_config(cfg)
        rt = cfg["route"]
        centre = route.frame_position(frame, int(rt["position"]))
        return cls(frame, Box.from_manifest(d / "manifest.json")[0],
                   poses.load_references(d / "manifest.json", backbone, anchor),
                   backbone, anchor, spec,
                   route.routes(d / "manifest.json", spec, centre,
                                float(rt["window"]), float(rt["step"])),
                   checks.load_spans(resources.data_path("xr_tm_spans.tsv")))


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
class Query:
    """One input structure, carrying whatever the stages that ran have found."""

    name: str
    path: Path
    receptor: prep.Receptor
    alignment: align.Alignment
    checks: checks.Checks | None = None
    poses: pd.DataFrame = field(default_factory=pd.DataFrame)
    report: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict | None = None
    skipped: str | None = None        # why docking did not run, if it did not

    @property
    def docked(self) -> bool:
        return self.summary is not None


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


# AlphaFold 3 writes every model to the same file name and puts the identity in the
# directory (``<query>_best/query_model.cif``), as ``resources.af3_models`` already
# assumes. Taking the stem there would name a whole run query_model, query_model__2, ...
AF3_GENERIC = {"query_model", "model"}


def query_names(inputs: Iterable[Path]) -> list[str]:
    """One name per input: the file stem, or the directory when the stem says nothing.

    Made unique if two inputs still land on the same name, so a run never silently
    merges two structures into one row.
    """
    names, seen = [], {}
    for p in inputs:
        p = Path(p)
        stem = p.stem
        if stem in AF3_GENERIC and p.parent.name:
            stem = p.parent.name.removesuffix("_best")
        seen[stem] = seen.get(stem, 0) + 1
        names.append(stem if seen[stem] == 1 else f"{stem}__{seen[stem]}")
    return names


def _prepare_one(name: str, path: Path, out: Path, cfg: dict, data: FrameData,
                 usalign: Path, chain: str | None, log: Callable[[str], None]) -> Query:
    receptor, aln = prep.prepare(path, out / "receptors" / f"{name}.pdb", data.frame,
                                 usalign, bool(cfg["docking"]["keep_retinal"]), chain)
    log(f"{name}: chain {receptor.chain}, TM-score to the XR frame "
        f"{receptor.tm_to_frame:.3f}, retinal in the input: "
        f"{receptor.retinal_in or 'none'}")
    return Query(name, Path(path), receptor, aln)


def prepare(inputs: list[Path], out: Path, cfg: dict, data: FrameData, usalign: Path,
            chain: str | None = None, log: Callable[[str], None] = print,
            failures: Failures | None = None, pool: Executor | None = None) -> list[Query]:
    """One chain per input, in the XR frame. Always recomputed: it is cheap and exact.

    With ``failures``, an input that cannot be prepared is recorded there and left out;
    without, its exception propagates. Names are given to all inputs first, so a failure
    never renames the structures after it. ``pool`` (``parallel.pool``) prepares several
    at once.
    """
    jobs = [(name, path, (name, path, out, cfg, data, usalign, chain))
            for name, path in zip(query_names(inputs), inputs)]
    return [q for q in parallel.each(pool, _prepare_one, jobs, "prepare", failures, log)
            if q is not None]


def sequences(queries: list[Query]) -> dict[str, str]:
    """The one-letter sequence of each query's chain, as the clade call searches it."""
    out = {}
    for q in queries:
        st = io.read_structure(q.receptor.path)
        out[q.name] = "".join(r.aa for r in align.chain_residues(st, q.receptor.chain))
    return out


def clade_calls(queries: list[Query], diamond: Path | None,
                log: Callable[[str], None] = print) -> dict:
    """One DIAMOND batch for every query, or nothing when DIAMOND is not there."""
    if diamond is None:
        log("no clade call: DIAMOND was not found (`opsinfenster doctor`)")
        return {}
    return clade.call(sequences(queries), diamond)


def _check_one(q: Query, cfg: dict, data: FrameData, call: clade.Call | None,
               log: Callable[[str], None]) -> checks.Checks:
    st = io.read_structure(q.receptor.path)
    c = checks.assess(q.name, st, q.receptor.chain, q.alignment, q.receptor.retinal_in,
                      data.frame, data.routes, data.spans, cfg, clade=call)
    f = c.fenestration_columns()
    fen = (f["fenestration"] if f["fenestration_clearance"] is None
           else f"{f['fenestration']} ({f['fenestration_clearance']:.2f} A)")
    log(f"{q.name}: fenestration {fen}, route bottleneck {c.route.bottleneck:.2f} A "
        f"(via {c.route.route}), TM5-6 RMSD "
        f"{'-' if c.tm56_rmsd is None else format(c.tm56_rmsd, '.2f')} A "
        f"-> gate {c.gate.why()}")
    return c


def assess(queries: list[Query], cfg: dict, data: FrameData,
           log: Callable[[str], None] = print, diamond: Path | None = None,
           failures: Failures | None = None, pool: Executor | None = None) -> list[Query]:
    """Fill in each query's checks, in place; return the queries that have them.

    ``diamond`` enables the clade call and with it the PR-XR candidacy call; without it
    both are reported as not determined, and nothing else changes. The clade call is one
    search for the batch and is not guarded. With ``failures``, a query whose checks
    fail is recorded there, keeps ``checks = None`` and is left out of what is returned.
    ``pool`` (``parallel.pool``) checks several at once; the clade call stays one batch.
    """
    if not queries:
        return []
    calls = clade_calls(queries, diamond, log)
    jobs = [(q.name, q.path, (q, cfg, data, calls.get(q.name))) for q in queries]
    for q, c in zip(queries, parallel.each(pool, _check_one, jobs, "checks", failures, log)):
        q.checks = c
    return [q for q in queries if q.checks is not None]


SECTION_COLUMNS = ["query", "candidate", "gate", "fenestration", "fenestration_clearance",
                   "at_156", "at_160", "section", "area", "removed_as_exit"]


def _section_one(q: Query, sec: dict, log: Callable[[str], None]) -> section.Section:
    st = io.read_structure(q.receptor.path)
    return section.measure(st, q.receptor.chain, q.alignment.mapping(), sec,
                           q.checks.fenestration.frame)


def measure_sections(queries: list[Query], cfg: dict,
                     log: Callable[[str], None] = print,
                     failures: Failures | None = None,
                     pool: Executor | None = None) -> tuple[pd.DataFrame, dict]:
    """The CA-plane cross-section of every query, **gate or no gate**.

    The shape of the opening is a description, not a test, so it is measured for any
    rhodopsin that can be put in the frame (2026-11-26, user) -- where `fengeom` once
    measured only what passed the gate. What a shut structure gives is a small region or
    none, and the status column says which; what no structure gives is a section without
    the CA frame, so a query missing one of XR 156, 160 and 204 is reported as having no
    frame rather than measured in a frame built from something else.

    Returns one row per query and the outlines of those that closed, by name. With
    ``failures``, a query whose section cannot be measured keeps its row, with
    ``section = "failed"``, and is recorded there. ``pool`` measures several at once.
    """
    sec = cfg["section"]
    framed = [q for q in queries if q.checks.fenestration is not None]
    measured = dict(zip([q.name for q in framed], parallel.each(
        pool, _section_one, [(q.name, q.path, (q, sec)) for q in framed], "section",
        failures, log)))
    rows, outlines = [], {}
    for q in queries:
        c = q.checks
        at160 = None if c.refused else q.alignment.mapping().get(int(sec["positions"][1]))
        row = {"query": q.name, "candidate": c.candidate.passed, "gate": c.gate.why(),
               "fenestration": c.row()["fenestration"],
               "fenestration_clearance": c.row()["fenestration_clearance"],
               "at_156": c.xr156, "at_160": None if at160 is None else at160.aa,
               "section": None, "area": None, "removed_as_exit": None}
        s = measured.get(q.name)
        if c.fenestration is None:
            row["section"] = "no frame"
        elif s is None:
            row["section"] = "failed"
        else:
            row.update(section=s.status,
                       area=None if s.area is None else round(s.area, 2),
                       removed_as_exit=None if s.removed is None else round(s.removed, 2))
            if s.closed:
                outlines[q.name] = s.outline
        rows.append(row)
        log(f"{q.name}: " + (f"{row['section']}, area {row['area']} A2"
                             + (f" ({row['removed_as_exit']} A2 cut as exit)"
                                if row["removed_as_exit"] else "")
                             if row["area"] is not None else f"no section: {row['section']}"))
    return pd.DataFrame(rows, columns=SECTION_COLUMNS), outlines


def outline_table(outlines: dict) -> pd.DataFrame:
    """Every outline as a closed polyline in its own CA frame: query, point, x, y."""
    return pd.DataFrame([{"query": n, "point": i, "x": round(float(x), 3),
                          "y": round(float(y), 3)}
                         for n, o in outlines.items() for i, (x, y) in enumerate(o)])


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


def dock_one(q: Query, ensembles: dict[str, Ensemble], smina: Path, data: FrameData,
             params: run.DockParams, max_rmsd: float, min_span_trans: float | None,
             out: Path, resume: bool,
             log: Callable[[str], None], cfg: dict | None = None) -> pd.DataFrame:
    """Dock every conformer of every carotenoid into one receptor; return assigned poses."""
    extra: list[str] = []
    if cfg is not None:
        antennae = (np.vstack([r.xyz for r in data.references]) if data.references else None)
        picked, why = flex.pick(q.receptor.path, q.receptor.chain, q.alignment, data.box,
                                data.spans, cfg, source=q.path, antennae=antennae)
        extra = flex.smina_args(picked)
        log(f"  {q.name}: " + (", ".join(
            f"flexible {r.name}{r.num} (XR {r.xr}, {r.helix}, pLDDT {r.plddt:.0f}, {r.why})"
            for r in picked) if picked else f"rigid -- {why}"))
    pooled = []
    for lig, ens in ensembles.items():
        for j, pq in enumerate(ens.pdbqt):
            sdf = out / f"{lig}__c{j:02d}.sdf"
            if not (resume and sdf.is_file()):
                run.dock(smina, q.receptor.path, pq, sdf, data.box, params,
                         log=sdf.with_suffix(".log"), extra=extra)
            ms = poses.read_sdf(sdf)
            if not ms:
                continue
            scored = poses.score_poses(ms, data.references, data.backbone, data.anchor,
                                       ligand=lig)
            a = select.assign_orientations(scored, max_rmsd, min_span_trans=min_span_trans)
            a["conformer"] = j
            pooled.append(a)
        log(f"  {q.name} + {lig}: done")
    if not pooled:
        return pd.DataFrame()
    df = pd.concat(pooled, ignore_index=True)
    df.insert(0, "query", q.name)
    return df


def _dock_task(q: Query, ens: dict[str, Ensemble], smina: Path, data: FrameData,
               params: run.DockParams, cfg: dict, out: Path, resume: bool,
               log: Callable[[str], None]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    p = dock_one(q, ens, smina, data, params,
                 float(cfg["selection"]["max_orientation_rmsd"]), _span_cut(cfg),
                 out / "docking" / q.name, resume, log, cfg)
    report = select.class_report(p)
    return p, report, select.call_summary(report, float(cfg["selection"]["min_margin"]))


def dock_queries(queries: list[Query], out: Path, cfg: dict, data: FrameData,
                 exes: dict[str, Path], jobs: int = 1, resume: bool = False,
                 ligands: list[str] | None = None,
                 log: Callable[[str], None] = print,
                 failures: Failures | None = None, pool: Executor | None = None) -> None:
    """Dock the queries not already skipped, and fill in their poses and report.

    With ``failures``, a receptor that smina or the pose assignment fails on is recorded
    there and marked skipped ("docking failed: ..."), and the others are still docked.
    The ensembles are shared by every receptor and are not guarded. ``pool`` docks several
    receptors at once, each with ``jobs`` cores.
    """
    _record(out, cfg, resume)
    todo = [q for q in queries if q.skipped is None]
    if not todo:
        log("nothing to dock: every structure was skipped by the gate")
        return
    params = run.DockParams.from_config(cfg["docking"])
    if params.cpu is None:                       # -j is what smina gets, it threads itself
        params = run.DockParams(params.exhaustiveness, params.num_modes, params.seed, jobs)

    panel = {k: resources.data_path("ligands", f"{k}.sdf") for k in cfg["ligands"]
             if ligands is None or k in ligands}
    missing = set(ligands or []) - set(panel)
    if missing:
        raise RuntimeError(f"not in the configured panel: {', '.join(sorted(missing))}")
    log(f"{len(panel)} carotenoids, {int(cfg['ensemble']['keep'])} conformers each, "
        f"{len(todo)} structures to dock")

    log("ensembles:")
    ens = build_ensembles(cfg, out / "conformers", exes["obabel"], panel, resume, log)
    if not ens:
        raise RuntimeError("no carotenoid produced a conformer inside the envelope")
    pd.concat([e.table() for e in ens.values()], ignore_index=True).to_csv(
        out / "conformers" / "ensembles.tsv", sep="\t", index=False)

    n_before = len(failures) if failures is not None else 0
    jobs_ = [(q.name, q.path, (q, ens, exes["smina"], data, params, cfg, out, resume))
             for q in todo]
    done = parallel.each(pool, _dock_task, jobs_, "dock", failures, log)
    why = {f.query: f.error for f in (failures.items[n_before:] if failures else [])}
    for q, r in zip(todo, done):
        if r is None:
            q.skipped = f"docking failed: {why[q.name]}"
        else:
            q.poses, q.report, q.summary = r


def _span_cut(cfg: dict) -> float | None:
    """``selection.min_span_trans``, or None when a config predating it is in use."""
    v = cfg["selection"].get("min_span_trans")
    return None if v is None else float(v)


def apply_gate(queries: list[Query], log: Callable[[str], None] = print) -> None:
    """Mark the queries the gate stops. They are reported, not dropped."""
    for q in queries:
        if q.checks is not None and not q.checks.gate.passed:
            q.skipped = q.checks.gate.why()
            log(f"{q.name}: docking skipped -- {q.skipped}")


def write_outputs(queries: list[Query], out: Path) -> None:
    """``checks.tsv``, ``poses.tsv.gz``, ``classes.tsv`` and ``calls.tsv``."""
    out.mkdir(parents=True, exist_ok=True)
    rows = [q.checks.row() for q in queries if q.checks is not None]
    if rows:
        df = pd.DataFrame(rows)
        # ints with a missing value would become float64 and be written as "133.0"
        for col in df.columns:
            got = [r[col] for r in rows if r.get(col) is not None]
            if got and all(isinstance(v, int) and not isinstance(v, bool) for v in got):
                df[col] = df[col].astype("Int64")
        df.to_csv(out / "checks.tsv", sep="\t", index=False)
    frames = [q.poses for q in queries if not q.poses.empty]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out / "poses.tsv.gz", sep="\t", index=False)
    reports = []
    for q in queries:
        if q.report.empty:
            continue
        rep = q.report.copy()
        rep.insert(0, "query", q.name)
        reports.append(rep)
    if reports:
        pd.concat(reports, ignore_index=True).to_csv(out / "classes.tsv", sep="\t", index=False)
    calls = []
    for q in queries:
        s = q.summary
        calls.append({"query": q.name, "docked": q.docked,
                      "skipped": q.skipped,
                      "plausible": ",".join(s["plausible"]) if s and s["plausible"] else None,
                      "top": s["top"] if s else None,
                      "margin": s["margin"] if s else None,
                      "separated": s["separated"] if s else None,
                      "note": s["note"] if s else f"docking skipped: {q.skipped}",
                      "fenestration": q.checks.row()["fenestration"] if q.checks else None,
                      "fenestration_clearance": (q.checks.row()["fenestration_clearance"]
                                                 if q.checks else None),
                      "route_bottleneck": (q.checks.row()["route_bottleneck"]
                                           if q.checks else None),
                      "retinal_in": q.receptor.retinal_in,
                      "tm_to_frame": q.receptor.tm_to_frame,
                      "rmsd_to_frame": q.receptor.rmsd_to_frame})
    pd.DataFrame(calls).to_csv(out / "calls.tsv", sep="\t", index=False)
