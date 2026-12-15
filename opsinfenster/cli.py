"""Command line: ``opsinfenster <command>``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from opsinfenster import __version__, parallel
from opsinfenster import config as cfgmod
from opsinfenster.failures import Failures

app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="Carotenoid-antenna binding potential of PR-XR-clade rhodopsins.")

ConfigOpt = Annotated[Path | None, typer.Option(
    "--config", "-c", exists=True, dir_okay=False, help="YAML merged over the defaults.")]
Inputs = Annotated[list[Path], typer.Argument(exists=True, dir_okay=False,
                                              help="Structures (PDB/mmCIF).")]
OutOpt = Annotated[Path, typer.Option("--out", "-o", help="Output directory.")]
JobsOpt = Annotated[int, typer.Option("--jobs", "-j", min=1,
                                      help="Cores handed to each smina run as --cpu.")]
WorkersOpt = Annotated[int, typer.Option(
    "--workers", "-w", min=1,
    help="Structures processed at once, each in its own process. Docking gives each "
         "--jobs cores, so up to workers x jobs in all.")]
LigandOpt = Annotated[list[str] | None, typer.Option(
    "--ligand", "-L", help="Dock only these carotenoids (default: the whole panel).")]
ChainOpt = Annotated[str | None, typer.Option(
    "--chain", help="Chain to use (default: the first protein chain).")]
ResumeOpt = Annotated[bool, typer.Option(
    "--resume", help="Reuse the conformers and docked poses already in OUT. Refused if "
                     "OUT was built with other parameters.")]
NoAntennaOpt = Annotated[bool, typer.Option(
    "--without-antenna", help="Also write the face snapshot without the transplanted "
                              "antenna, as <query>_face_noantenna.png.")]


def _load_config(path: Path | None, without_antenna: bool = False) -> dict:
    try:
        cfg = cfgmod.load(path)
    except cfgmod.ConfigError as exc:
        typer.secho(f"config error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    if without_antenna:
        cfg["snapshot"]["without_antenna"] = True
    return cfg


def _not_yet(command: str, what: str) -> None:
    typer.secho(f"`opsinfenster {command}` is not implemented yet: {what}.",
                fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(3)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"opsinfenster {__version__}")
        raise typer.Exit()


@app.callback()
def main(version: Annotated[bool, typer.Option("--version", callback=_version,
                                               is_eager=True, help="Print the version.")]
         = False) -> None:
    pass


@app.command()
def run(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
        workers: WorkersOpt = 1, ligand: LigandOpt = None, chain: ChainOpt = None,
        resume: ResumeOpt = False, without_antenna: NoAntennaOpt = False) -> None:
    """Checks, then the gate, then docking of whatever passed it.

    The gate stops three things and nothing else: no
    fenestration, TM5 incomplete, TM6 incomplete. A structure it stops is reported with
    the reason, in `checks.tsv` and in `calls.tsv`, not dropped. Everything else --
    a low TM-score to the frame, a missing retinal lysine, an input without retinal --
    is a flag, and that structure is docked.

    `report.xlsx` is not written yet: this command
    stops at the per-class report and the TSVs.
    """
    cfg = _load_config(config, without_antenna)
    with parallel.pool(workers) as pool:
        _run(inputs, out, cfg, jobs, ligand, chain, resume, pool)


def _run(inputs, out, cfg, jobs, ligand, chain, resume, pool) -> None:
    failures = Failures()
    try:
        queries, data = _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate=True,
                              failures=failures, pool=pool)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"run failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_checks(q)
        if q.skipped is None:
            _print_report(q)
    n = sum(q.docked for q in queries)
    typer.echo(f"\n{n} of {len(queries)} structures docked, "
               f"{len(queries) - n} skipped by the gate"
               + (" or failed in docking" if any(f.stage == "dock" for f in failures.items)
                  else ""))
    _wrote(out, queries)
    _snapshots(queries, cfg, data, out, failures, pool)
    _sections(queries, cfg, out, failures, pool)
    typer.secho("not run: TM3 motif, critical positions; "
                "report.xlsx is not written yet", fg=typer.colors.YELLOW)
    _finish(failures, out)


def _finish(failures: Failures, out: Path) -> None:
    """``errors.tsv``, and exit 1, if any input failed; everything else is written by now.

    One structure a stage cannot handle no longer stops the batch: it is reported here,
    with the stage and the message, and left out of what follows that stage.
    """
    path = failures.write(out)
    if not failures:
        return
    n = len({f.query for f in failures.items})
    typer.secho(f"\n{n} input(s) failed, listed in {path}:", fg=typer.colors.RED, err=True)
    for f in failures.items:
        typer.secho(f"    {f.query} ({f.stage}): {f.error}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _print_checks(q) -> None:
    """One query: what the structure is, what the gate decided and why."""
    c = q.checks
    typer.secho(f"\n{q.name}", bold=True)
    typer.echo(f"    chain {c.chain}, TM-score to the XR frame {c.tm_to_frame:.3f} "
               f"(RMSD {c.rmsd_to_frame:.2f} A"
               + ("" if c.placement_score is None else
                  f", BLOSUM62 {c.placement_score:+.2f} a pair where XR 156 is placed")
               + f"), retinal in the input: {c.retinal_in or 'none'}")
    typer.echo(f"    placement        {c.placement or '-'}"
               + (f" (XR 156 by sequence {c.xr156_by_sequence or '-'}, offset "
                  f"{c.xr156_offset:+d})" if c.xr156_offset is not None else ""))
    if c.refused:
        typer.echo("    TM completeness, CA RMSD to frame, route probe and residues: "
                   "withheld with the placement")
    else:
        typer.echo("    TM completeness  "
                   + "  ".join(f"{k} {v:.2f}" for k, v in sorted(c.completeness.items())))
        typer.echo("    CA RMSD to frame "
                   + "  ".join(f"{k} {'-' if v is None else format(v, '.2f')}"
                               for k, v in sorted(c.helix_rmsd.items()))
                   + (f"   TM5-6 pooled {c.tm56_rmsd:.2f} A"
                      if c.tm56_rmsd is not None else ""))
    f = c.fenestration
    typer.echo("    fenestration     "
               + ("not measured" if f is None else
                  ("open" if f.open else "shut") + ", "
                  + ("no probe passes the wall" if f.clearance is None else
                     f"clearance {f.clearance:.2f} A, narrowest {f.offset:+.2f} A from "
                     f"the plane at {f.lining}"
                     + ("  (no rim on the lipid side)" if f.rimmed is False else "")))
               + (f", blocked by {'; '.join(f.blockers)}"
                  if f is not None and f.blockers else "")
               + (f"  (plane of {', '.join(f.frame.residues)})" if f is not None else ""))
    if not c.refused:
        typer.echo(f"    route probe      bottleneck {c.route.bottleneck:5.2f} A "
                   f"along {c.route.route}"
                   + (f", tightest at {c.route.blocked_by}"
                      if c.route.blocked_by else ""))
        typer.echo(f"    XR 156 {c.xr156 or '-'}{c.xr156_query_number or ''}, "
                   f"XR {c.turn_position} {c.turn_residue or '-'}"
                   f"{c.turn_query_number or ''}, "
                   f"retinal lysine (XR 240) {c.retinal_lysine or 'not aligned'}")
    typer.echo("    clade            "
               + ("not called (no DIAMOND)" if c.clade is None else c.clade.why()))
    for f in c.flags:
        typer.secho(f"    flag: {f}", fg=typer.colors.YELLOW)
    cand = c.candidate
    typer.secho(f"    -> PR-XR candidate: {cand.why()}",
                fg=typer.colors.GREEN if cand.passed else
                typer.colors.BLUE if cand.passed is None else typer.colors.YELLOW)
    if c.gate.passed:
        typer.secho("    -> gate passed, docking would run", fg=typer.colors.GREEN)
    else:
        typer.secho(f"    -> docking skipped: {c.gate.why()}", fg=typer.colors.YELLOW)


def _prepared(inputs, out, cfg, chain, log, needs=("smina", "obabel", "usalign"),
              failures: Failures | None = None, pool=None):
    """Tools, frame data and one prepared receptor per input.

    ``needs`` is what the command actually uses: `check` superposes and measures, so it
    asks for US-align alone and runs on a machine with no docking software at all. The
    tools it does *not* require are returned too, as None when missing, so a command can
    use one if it is there -- DIAMOND and the clade call being the case in point.
    """
    from opsinfenster import tools
    from opsinfenster.dock import pipeline

    found = tools.probe(cfg["tools"])
    exes = {k: t.path for k, t in found.items()}
    exes.update({k: tools.require(found, k) for k in needs})
    data = pipeline.FrameData.load(cfg)
    return exes, data, pipeline.prepare(list(inputs), out, cfg, data, exes["usalign"],
                                        chain, log, failures, pool)


def _snapshots(queries, cfg: dict, data, out: Path, failures: Failures | None = None,
               pool=None) -> None:
    """Both fenestration views per query, if PyMOL is there and they are not switched off."""
    if not cfg["snapshot"]["enabled"] or not queries:
        return
    try:
        from pymol import cmd  # noqa: F401
    except ImportError:
        typer.secho("no snapshots: PyMOL is not installed", fg=typer.colors.YELLOW)
        return
    from opsinfenster import snapshot

    snapshot.snapshot_queries(queries, data, cfg, out, lambda _: None, failures, pool)
    extra = (", <query>_face_noantenna.png" if cfg["snapshot"]["without_antenna"]
             and cfg["snapshot"]["yardstick"] else "")
    typer.echo(f"wrote {out}/snapshots/ (<query>_face.png{extra}, <query>_section.png, "
               "views.json)")


def _sections(queries, cfg: dict, out: Path, failures: Failures | None = None,
              pool=None) -> None:
    """The cross-section of every structure's opening, measured gate or no gate.

    The outline beside the two snapshots: a
    description of the shape, not a test, so it is written for any rhodopsin that can be
    put in its own CA frame. `fengeom` is where outlines are ordinated against each other.
    """
    from opsinfenster import shapemap
    from opsinfenster.dock import pipeline

    if not queries:
        return
    sections, outlines = pipeline.measure_sections(queries, cfg, lambda _: None, failures,
                                                   pool)
    sections.to_csv(out / "sections.tsv", sep="\t", index=False)
    pipeline.outline_table(outlines).to_csv(out / "outlines.tsv", sep="\t", index=False)
    written = "sections.tsv, outlines.tsv"
    if outlines:
        try:
            sec = cfg["section"]
            shapemap.draw_outlines(
                outlines, sections, out / "sections.png",
                f"Fenestration cross-section in each structure's own CA plane at XR "
                f"{', '.join(str(p) for p in sec['positions'])} "
                f"({sec['probe']} A probe, exit appendix cut)",
                outside=cfg["snapshot"]["outside"])
            written += ", sections.png"
        except ImportError:
            typer.secho("no section picture: matplotlib is not installed",
                        fg=typer.colors.YELLOW)
    n = int(sections.section.eq("closed").sum())
    typer.echo(f"wrote {out}/{{{written}}}: {n} of {len(sections)} have a closed outline")


@app.command()
def check(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
          workers: WorkersOpt = 1, chain: ChainOpt = None,
          without_antenna: NoAntennaOpt = False) -> None:
    """Checks only, no docking: TM completeness, fenestration and what the gate decides.

    Also the PR-XR candidacy call -- the clade and the residue at XR 156 -- which says
    whether this is a protein of the kind the tool is about, and decides what `fengeom`
    places on the bundled shape map. It is **not** the gate: a structure can fail
    candidacy and still be docked, and is.

    The TM3 motif and the critical positions are not implemented, and this
    command does not pretend otherwise.
    """
    cfg = _load_config(config, without_antenna)
    with parallel.pool(workers) as pool:
        _check(inputs, out, cfg, chain, pool)


def _check(inputs, out, cfg, chain, pool) -> None:
    from opsinfenster.dock import pipeline

    failures = Failures()
    try:
        exes, data, queries = _prepared(inputs, out, cfg, chain, typer.echo, ("usalign",),
                                        failures, pool)
        queries = pipeline.assess(queries, cfg, data, typer.echo,
                                  diamond=exes.get("diamond"), failures=failures, pool=pool)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"check failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_checks(q)
    pipeline.write_outputs(queries, out)
    n = sum(q.checks.gate.passed for q in queries)
    typer.echo(f"\n{n} of {len(queries)} would be docked; wrote {out}/checks.tsv")
    _snapshots(queries, cfg, data, out, failures, pool)
    _sections(queries, cfg, out, failures, pool)
    typer.secho("not run: TM3 motif, critical positions",
                fg=typer.colors.YELLOW)
    _finish(failures, out)


def _print_report(result) -> None:
    """One query: every orientation class it reached, best first, then the verdict."""
    typer.secho(f"\n{result.name}", bold=True)
    if result.skipped:
        typer.secho(f"    docking skipped: {result.skipped}", fg=typer.colors.YELLOW)
        return
    if result.report.empty:
        typer.echo("    no pose matched any reference orientation")
        return
    for _, row in result.report.iterrows():
        typer.echo(f"    {row.orientation:6s} n={row.n_poses:4d}  best {row.best_affinity:7.2f} "
                   f"kcal/mol  rmsd {row.best_rmsd:4.2f} A  {row.ligand:6s} "
                   f"ref {row.reference:12s} delta {row.delta:+.2f}")
    s = result.summary
    typer.secho(f"    -> {s['note']}",
                fg=typer.colors.GREEN if s["separated"] else typer.colors.YELLOW)


def _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate: bool,
          failures: Failures | None = None, pool=None):
    """`dock` and `run` differ only in whether the gate may stop a structure."""
    from opsinfenster.dock import pipeline

    exes, data, queries = _prepared(inputs, out, cfg, chain, typer.echo, failures=failures,
                                    pool=pool)
    if gate:
        queries = pipeline.assess(queries, cfg, data, typer.echo,
                                  diamond=exes.get("diamond"), failures=failures, pool=pool)
        pipeline.apply_gate(queries, typer.echo)
    if queries:
        pipeline.dock_queries(queries, out, cfg, data, exes, jobs=jobs, resume=resume,
                              ligands=list(ligand) if ligand else None, log=typer.echo,
                              failures=failures, pool=pool)
    pipeline.write_outputs(queries, out)
    return queries, data


def _wrote(out: Path, queries) -> None:
    files = ["poses.tsv.gz", "classes.tsv", "calls.tsv"]
    if any(q.checks is not None for q in queries):
        files.insert(0, "checks.tsv")
    typer.echo(f"\nwrote {', '.join(f'{out}/{f}' for f in files)}")


@app.command()
def dock(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
         workers: WorkersOpt = 1, ligand: LigandOpt = None, chain: ChainOpt = None,
         resume: ResumeOpt = False) -> None:
    """Docking only, on structures that already passed the checks.

    Reports, per structure, which orientation classes its groove reached and how each
    one scores -- not a single winner. It does **not** run the gate:
    by this command's contract the checks already happened, and `opsinfenster run` is
    the one that checks, gates and docks in succession.
    """
    cfg = _load_config(config)
    failures = Failures()
    try:
        with parallel.pool(workers) as pool:
            queries, _ = _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate=False,
                               failures=failures, pool=pool)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"docking failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_report(q)
    _wrote(out, queries)
    _finish(failures, out)


@app.command()
def calibrate(out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1) -> None:
    """Rebuild the thresholds from the calibration set."""
    _load_config(config)
    _not_yet("calibrate", "calibration follows docking")


@app.command("build-refs")
def build_refs(out: OutOpt = Path("data"), config: ConfigOpt = None) -> None:
    """Maintainer command: regenerate the bundled reference data."""
    _load_config(config)
    _not_yet("build-refs", "the reference data build")


ProjectOpt = Annotated[list[Path] | None, typer.Option(
    "--project", "-p", exists=True, dir_okay=False,
    help="With `--base inputs` only: a structure placed on the map without fitting it "
         "(repeatable), e.g. an experimental structure beside the models.")]
BaseOpt = Annotated[str, typer.Option(
    "--base", "-b", help="The reference map to place the structures on: a bundled one "
                         "(`af3`, `all`) or `inputs` to fit a fresh map on the inputs.")]
PlaceAllOpt = Annotated[bool, typer.Option(
    "--place-all", help="Place every structure on the bundled map, not only the PR-XR "
                        "candidates.")]


def _map_title(cfg: dict, base, n_placed: int) -> str:
    sec = cfg["section"]
    return (f"Fenestration cross-section at the CA plane, {base.ordination.k} arc-length "
            f"points ({sec['probe']} A probe, exit cut).\n"
            f"Map '{base.name}': fitted {base.built} on {len(base.references)} references, "
            f"{n_placed} structure(s) projected onto it. Colour = family, "
            "marker = residue at XR 160.")


@app.command()
def fengeom(inputs: Inputs, out: OutOpt, base: BaseOpt = "af3",
            project: ProjectOpt = None, config: ConfigOpt = None,
            chain: ChainOpt = None, place_all: PlaceAllOpt = False,
            workers: WorkersOpt = 1) -> None:
    """The shape of each fenestration, and where it sits among the references.

    Per structure, whatever the gate decides: the cross-section in the plane of its own
    CAs at XR 156/160/204, with the exit appendix cut, its area and its outline
    (`sections.tsv`, `outlines.tsv`, `sections.png`). A map, not a test: nothing here
    says whether a structure binds.

    Then the map. `--base af3` and `--base all` are **fitted once** and bundled
    (`scripts/build_shape_map.py`): `af3` on the natural wild-type
    AlphaFold 3 models, `all` on those plus the experimental entries. Which to use
    depends on what the query is -- a structure and its own model sit measurably apart
    on PC1. Only PR-XR candidates are placed, since the axes mean nothing for a protein
    of another kind; `--place-all` overrides that.

    `--base inputs` fits a fresh map on the inputs instead, which is the exploratory
    mode: it moves with its inputs, so two sets of queries give two different pictures
    of the same references. There `-p` projects further structures without fitting them,
    and the fit should be given ligand-free structures only -- a bound carotenoid leaves
    room no query model has.
    """
    from opsinfenster import shapemap
    from opsinfenster.dock import pipeline

    cfg = _load_config(config)
    sec = cfg["section"]
    project = list(project or [])
    known = [*shapemap.bases(), "inputs"]
    if base not in known:
        typer.secho(f"unknown base {base!r}; bundled maps: {', '.join(known)}",
                    fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    if project and base != "inputs":
        typer.secho("--project applies to `--base inputs` only: on a bundled map every "
                    "structure is projected and none is fitted.",
                    fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    failures = Failures()
    with parallel.pool(workers) as pool:
        try:
            exes, data, queries = _prepared(list(inputs) + project, out, cfg, chain,
                                            typer.echo, ("usalign",), failures, pool)
            queries = pipeline.assess(queries, cfg, data, lambda _: None,
                                      diamond=exes.get("diamond"), failures=failures,
                                      pool=pool)
        except (RuntimeError, ValueError) as exc:
            typer.secho(f"fengeom failed: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from exc
        if not queries:
            _finish(failures, out)
        sections, outlines = pipeline.measure_sections(queries, cfg, typer.echo, failures,
                                                       pool)
    sections = shapemap.label_structures(queries, sections, exes.get("diamond"),
                                         lambda m: typer.secho(m, fg=typer.colors.YELLOW))
    out.mkdir(parents=True, exist_ok=True)
    pipeline.outline_table(outlines).to_csv(out / "outlines.tsv", sep="\t", index=False)
    written = ["sections.tsv", "outlines.tsv"]
    try:
        shapemap.draw_outlines(outlines, sections, out / "sections.png",
                               f"Cross-section in each structure's own CA plane at XR "
                               f"{', '.join(str(p) for p in sec['positions'])}",
                               outside=cfg["snapshot"]["outside"])
        written.append("sections.png")
    except ImportError:
        typer.secho("no section picture: matplotlib is not installed", fg=typer.colors.YELLOW)

    if base == "inputs":
        tabs = _fit_on_inputs(sections, outlines, inputs, project, cfg, out)
    else:
        tabs = _place_on_base(base, sections, outlines, cfg, out, place_all)
    for name, tab in (tabs or {}).items():
        tab.to_csv(out / f"{name}.tsv", sep="\t", index=False)
        written.append(f"{name}.tsv")
    if tabs and (out / "shape_map.png").is_file():
        written.append("shape_map.png")
    sections.to_csv(out / "sections.tsv", sep="\t", index=False)
    typer.echo(f"\nwrote {out}/{{{', '.join(written)}}}")
    _finish(failures, out)


def _draw_map(scores, sections, ordination, out: Path, title: str, outside: str) -> None:
    from opsinfenster import shapemap

    try:
        shapemap.draw(scores, sections, ordination, out / "shape_map.png", title, outside)
    except ImportError:
        typer.secho("no picture: matplotlib is not installed", fg=typer.colors.YELLOW)


def _place_on_base(name: str, sections, outlines: dict, cfg: dict, out: Path,
                   place_all: bool):
    """Project onto a bundled map: the references stay where they are."""
    import pandas as pd

    from opsinfenster import shapemap

    try:
        base = shapemap.load_base(name, cfg["section"])
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    ok = dict(zip(sections["query"], sections["candidate"]))
    placed = {q: o for q, o in outlines.items() if place_all or ok.get(q) is True}
    skipped = [q for q in outlines if q not in placed]
    if skipped:
        typer.secho(f"not placed, not a PR-XR candidate (--place-all overrides): "
                    f"{', '.join(skipped)}", fg=typer.colors.YELLOW)
    if not placed:
        typer.secho("nothing placed on the map", fg=typer.colors.YELLOW)
        return None
    pcs = [f"PC{i + 1}" for i in range(len(base.ordination.components))]
    refs = base.references.copy()
    refs["fitted"] = True
    mine = base.project(placed)
    mine["fitted"] = False
    scores = pd.concat([refs[["query", "fitted", *pcs]], mine], ignore_index=True)
    axes = pd.DataFrame({"axis": pcs, "explained": base.ordination.explained.round(4)})
    typer.echo(f"\nmap '{base.name}', fitted {base.built} on {len(refs)} references: "
               + ", ".join(f"PC{i + 1} {v:.0%}"
                           for i, v in enumerate(base.ordination.explained)))
    for _, r in mine.iterrows():
        typer.echo(f"    {r['query']}: " + "  ".join(f"{p} {r[p]:+.2f}" for p in pcs))
    placed_labels = sections.copy()
    placed_labels["fitted"] = False
    labels = pd.concat([_base_labels(refs), placed_labels], ignore_index=True)
    _draw_map(scores, labels, base.ordination, out, _map_title(cfg, base, len(placed)),
              cfg["snapshot"]["outside"])
    return {"axes": axes, "scores": scores, "nearest": base.nearest(placed)}


def _base_labels(refs):
    """The bundled references in the columns `shapemap.draw` reads."""
    t = refs.rename(columns={"name": "label", "carotenoid": "bound"}).copy()
    t["predicted"] = t["kind"].eq("model") if "kind" in t else False
    t["protein"] = t["label"]
    return t


def _fit_on_inputs(sections, outlines: dict, inputs, project, cfg: dict, out: Path):
    """The exploratory map: fitted on the inputs, with `-p` structures projected onto it."""
    from opsinfenster import section
    from opsinfenster.dock import pipeline

    sec = cfg["section"]
    # by name, not by position among the queries: an input that failed is not a query
    fitted = set(pipeline.query_names([*inputs, *project])[:len(inputs)])
    fit = {n: o for n, o in outlines.items() if n in fitted}
    extra = {n: o for n, o in outlines.items() if n not in fitted}
    sections["fitted"] = sections["query"].isin(fitted)
    bound = sections[sections.fitted & sections.bound.notna()]
    if len(bound):
        typer.secho("fitted on carotenoid-bound structure(s), which the map should not be: "
                    + ", ".join(bound["query"]), fg=typer.colors.YELLOW)
    if len(fit) < 3:
        typer.secho(f"\nno map: {len(fit)} closed outline(s), at least 3 are needed",
                    fg=typer.colors.YELLOW)
        return None
    o, tabs = section.shape_map(fit, int(sec["landmarks"]), projected=extra)
    typer.echo(f"\nPCA of {len(fit)} outlines, fitted on these"
               + (f" ({len(extra)} more projected)" if extra else "") + ": "
               + ", ".join(f"PC{i + 1} {v:.0%}" for i, v in enumerate(o.explained)))
    title = (f"Fenestration cross-section at the CA plane, {o.k} arc-length points "
             f"({sec['probe']} A probe, exit cut). PCA fitted on {len(fit)}"
             + (f", {len(extra)} projected" if extra else "")
             + ".\nColour = family of the nearest bundled reference (DIAMOND; a proxy "
               "for queries)")
    _draw_map(tabs["scores"], sections, o, out, title, cfg["snapshot"]["outside"])
    return tabs


@app.command()
def doctor(config: ConfigOpt = None) -> None:
    """Report which external tools were found and what each enables."""
    from opsinfenster import resources, tools

    cfg = _load_config(config)
    typer.echo(f"opsinfenster {__version__}")
    for k, v in tools.python_versions().items():
        typer.echo(f"  {k:8s} {v}")
    try:
        typer.echo(f"  data     {resources.data_dir()}")
        data_ok = True
    except resources.DataNotFound as exc:
        typer.secho(f"  data     MISSING: {exc}", fg=typer.colors.RED)
        data_ok = False
    tag, fetched = resources.release()["tag"], resources.fetched_dir()
    if fetched.is_dir():
        typer.echo(f"  release  {tag}  {fetched}")
    else:
        typer.secho(f"  release  {tag} not installed: run `opsinfenster fetch-data`",
                    fg=typer.colors.YELLOW)
    typer.echo("")
    found = tools.probe(cfg["tools"])
    for t in found.values():
        if t.ok:
            mark = typer.style("ok     ", fg=typer.colors.GREEN)
            detail = f"{t.version or '?'}  {t.path}  ({t.found_via})"
        else:
            mark = typer.style("missing", fg=typer.colors.YELLOW)
            detail = "disables: " + ", ".join(t.enables)
        typer.echo(f"  {mark} {t.name:8s} {detail}")
    if not data_ok:
        raise typer.Exit(1)


@app.command("fetch-data")
def fetch_data(
        source: Annotated[str | None, typer.Option(
            "--from", help="The release tarball's URL or a local copy of it (default: "
                           "download it from the repository's release).")] = None,
        force: Annotated[bool, typer.Option(
            "--force", help="Install again over an installed copy.")] = False) -> None:
    """Install the reference data too large for the package (the clade set, the
    AlphaFold 3 models), as pinned in data/release.json, into this env."""
    from opsinfenster import resources

    rel, dest = resources.release(), resources.fetched_dir()
    if dest.is_dir() and not force:
        typer.echo(f"{rel['tag']} is already installed in {dest}")
        return
    typer.echo(f"fetching {rel['tag']} ({rel['bytes'] / 2**20:.1f} MiB) from "
               f"{source or resources.release_url(rel)}")
    try:
        dest = resources.fetch_data(source, force=force)
    except (OSError, resources.DataMismatch) as exc:
        typer.secho(f"failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"installed in {dest}")


if __name__ == "__main__":
    app()
