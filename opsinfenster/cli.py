"""Command line: ``opsinfenster <command>`` (PLAN.md section 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from opsinfenster import __version__
from opsinfenster import config as cfgmod

app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="Carotenoid-antenna binding potential of PR-XR-clade rhodopsins.")

ConfigOpt = Annotated[Path | None, typer.Option(
    "--config", "-c", exists=True, dir_okay=False, help="YAML merged over the defaults.")]
Inputs = Annotated[list[Path], typer.Argument(exists=True, dir_okay=False,
                                              help="Structures (PDB/mmCIF).")]
OutOpt = Annotated[Path, typer.Option("--out", "-o", help="Output directory.")]
JobsOpt = Annotated[int, typer.Option("--jobs", "-j", min=1,
                                      help="Cores handed to smina as --cpu.")]
LigandOpt = Annotated[list[str] | None, typer.Option(
    "--ligand", "-L", help="Dock only these carotenoids (default: the whole panel).")]
ChainOpt = Annotated[str | None, typer.Option(
    "--chain", help="Chain to use (default: the first protein chain).")]
ResumeOpt = Annotated[bool, typer.Option(
    "--resume", help="Reuse the conformers and docked poses already in OUT. Refused if "
                     "OUT was built with other parameters.")]


def _load_config(path: Path | None) -> dict:
    try:
        return cfgmod.load(path)
    except cfgmod.ConfigError as exc:
        typer.secho(f"config error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc


def _not_yet(command: str, milestone: int, what: str) -> None:
    typer.secho(f"`opsinfenster {command}` is not implemented yet: {what} "
                f"(PLAN.md section 10, milestone {milestone}).", fg=typer.colors.YELLOW, err=True)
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
        ligand: LigandOpt = None, chain: ChainOpt = None,
        resume: ResumeOpt = False) -> None:
    """Checks, then the gate, then docking of whatever passed it.

    The gate stops three things and nothing else (PLAN.md section 5 step 6): no
    fenestration, TM5 incomplete, TM6 incomplete. A structure it stops is reported with
    the reason, in `checks.tsv` and in `calls.tsv`, not dropped. Everything else --
    a low TM-score to the frame, a missing retinal lysine, an input without retinal --
    is a flag, and that structure is docked.

    `report.xlsx` (PLAN.md section 8, milestone 6) is not written yet: this command
    stops at the per-class report and the TSVs.
    """
    cfg = _load_config(config)
    try:
        queries, data = _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate=True)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"run failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_checks(q)
        if q.skipped is None:
            _print_report(q)
    n = sum(q.docked for q in queries)
    typer.echo(f"\n{n} of {len(queries)} structures docked, "
               f"{len(queries) - n} skipped by the gate")
    _wrote(out, queries)
    _snapshots(queries, cfg, data, out)
    typer.secho("not run (milestone 3): clade call, TM3 motif, critical positions; "
                "report.xlsx is milestone 6", fg=typer.colors.YELLOW)


def _print_checks(q) -> None:
    """One query: what the structure is, what the gate decided and why."""
    c = q.checks
    typer.secho(f"\n{q.name}", bold=True)
    typer.echo(f"    chain {c.chain}, TM-score to the XR frame {c.tm_to_frame:.3f} "
               f"(RMSD {c.rmsd_to_frame:.2f} A), retinal in the input: {c.retinal_in or 'none'}")
    typer.echo("    TM completeness  "
               + "  ".join(f"{k} {v:.2f}" for k, v in sorted(c.completeness.items())))
    typer.echo("    CA RMSD to frame "
               + "  ".join(f"{k} {'-' if v is None else format(v, '.2f')}"
                           for k, v in sorted(c.helix_rmsd.items()))
               + (f"   TM5-6 pooled {c.tm56_rmsd:.2f} A" if c.tm56_rmsd is not None else ""))
    typer.echo(f"    route probe      bottleneck {c.fenestration.bottleneck:5.2f} A "
               f"along {c.fenestration.route}"
               + (f", tightest at {c.fenestration.blocked_by}"
                  if c.fenestration.blocked_by else ""))
    ch = c.channel
    typer.echo("    channel          "
               + ("not measured" if ch is None else
                  "none through the wall" if ch.radius is None else
                  f"{ch.radius:5.2f} A, tightest {ch.offset:+.2f} A from the plane"
                  f" at {ch.lining}")
               + (f"  (plane of {', '.join(ch.frame.residues)})" if ch is not None else ""))
    typer.echo(f"    XR 156 {c.xr156 or '-'}{c.xr156_query_number or ''}, "
               f"XR {c.turn_position} {c.turn_residue or '-'}{c.turn_query_number or ''}, "
               f"retinal lysine (XR 240) {c.retinal_lysine or 'not aligned'}")
    for f in c.flags:
        typer.secho(f"    flag: {f}", fg=typer.colors.YELLOW)
    if c.gate.passed:
        typer.secho("    -> gate passed, docking would run", fg=typer.colors.GREEN)
    else:
        typer.secho(f"    -> docking skipped: {c.gate.why()}", fg=typer.colors.YELLOW)


def _prepared(inputs, out, cfg, chain, log, needs=("smina", "obabel", "usalign")):
    """Tools, frame data and one prepared receptor per input.

    ``needs`` is what the command actually uses: `check` superposes and measures, so it
    asks for US-align alone and runs on a machine with no docking software at all.
    """
    from opsinfenster import tools
    from opsinfenster.dock import pipeline

    found = tools.probe(cfg["tools"])
    exes = {k: tools.require(found, k) for k in needs}
    data = pipeline.FrameData.load(cfg)
    return exes, data, pipeline.prepare(list(inputs), out, cfg, data, exes["usalign"],
                                        chain, log)


def _snapshots(queries, cfg: dict, data, out: Path) -> None:
    """Both fenestration views per query, if PyMOL is there and they are not switched off."""
    if not cfg["snapshot"]["enabled"]:
        return
    try:
        from pymol import cmd  # noqa: F401
    except ImportError:
        typer.secho("no snapshots: PyMOL is not installed", fg=typer.colors.YELLOW)
        return
    from opsinfenster import snapshot

    snapshot.snapshot_queries(queries, data, cfg, out, lambda _: None)
    typer.echo(f"wrote {out}/snapshots/ (<query>_face.png, <query>_section.png, views.json)")


@app.command()
def check(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
          chain: ChainOpt = None) -> None:
    """Checks only, no docking: TM completeness, fenestration and what the gate decides.

    Milestone 3 -- the clade call, the TM3 motif and the critical positions -- is not
    implemented, and this command does not pretend otherwise: it reports the checks that
    the superposition into the XR frame supports today.
    """
    from opsinfenster.dock import pipeline

    cfg = _load_config(config)
    try:
        _, data, queries = _prepared(inputs, out, cfg, chain, typer.echo, ("usalign",))
        pipeline.assess(queries, cfg, data, lambda _: None)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"check failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_checks(q)
    pipeline.write_outputs(queries, out)
    n = sum(q.checks.gate.passed for q in queries)
    typer.echo(f"\n{n} of {len(queries)} would be docked; wrote {out}/checks.tsv")
    _snapshots(queries, cfg, data, out)
    typer.secho("not run (milestone 3): clade call, TM3 motif, critical positions",
                fg=typer.colors.YELLOW)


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


def _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate: bool):
    """`dock` and `run` differ only in whether the gate may stop a structure."""
    from opsinfenster.dock import pipeline

    exes, data, queries = _prepared(inputs, out, cfg, chain, typer.echo)
    if gate:
        pipeline.assess(queries, cfg, data, typer.echo)
        pipeline.apply_gate(queries, typer.echo)
    pipeline.dock_queries(queries, out, cfg, data, exes, jobs=jobs, resume=resume,
                          ligands=list(ligand) if ligand else None, log=typer.echo)
    pipeline.write_outputs(queries, out)
    return queries, data


def _wrote(out: Path, queries) -> None:
    files = ["poses.tsv.gz", "classes.tsv", "calls.tsv"]
    if any(q.checks is not None for q in queries):
        files.insert(0, "checks.tsv")
    typer.echo(f"\nwrote {', '.join(f'{out}/{f}' for f in files)}")


@app.command()
def dock(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
         ligand: LigandOpt = None, chain: ChainOpt = None,
         resume: ResumeOpt = False) -> None:
    """Docking only, on structures that already passed the checks.

    Reports, per structure, which orientation classes its groove reached and how each
    one scores -- not a single winner (PLAN.md section 6). It does **not** run the gate:
    by this command's contract the checks already happened, and `opsinfenster run` is
    the one that checks, gates and docks in succession.
    """
    cfg = _load_config(config)
    try:
        queries, _ = _dock(inputs, out, cfg, jobs, chain, resume, ligand, gate=False)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"docking failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for q in queries:
        _print_report(q)
    _wrote(out, queries)


@app.command()
def calibrate(out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1) -> None:
    """Rebuild the thresholds from the calibration set."""
    _load_config(config)
    _not_yet("calibrate", 5, "calibration follows docking")


@app.command("build-refs")
def build_refs(out: OutOpt = Path("data"), config: ConfigOpt = None) -> None:
    """Maintainer command: regenerate the bundled reference data."""
    _load_config(config)
    _not_yet("build-refs", 2, "the reference data build")


ProjectOpt = Annotated[list[Path] | None, typer.Option(
    "--project", "-p", exists=True, dir_okay=False,
    help="A structure placed on the map without fitting it (repeatable), e.g. an "
         "experimental structure beside the models the map is fitted on.")]


@app.command()
def fengeom(inputs: Inputs, out: OutOpt, project: ProjectOpt = None,
            config: ConfigOpt = None, chain: ChainOpt = None) -> None:
    """The shape of each fenestration, and a map of the shapes (PLAN.md section 9).

    Per structure that passes the gate: the cross-section in the plane of its own CAs
    at XR 156/160/204, with the exit appendix cut (`opsinfenster/section.py`), its area
    and its outline. A map, not a test: nothing here says whether a structure binds.

    The PCA is fitted on INPUTS; `--project` structures are placed on it without moving
    it. PLAN.md section 9 asks for one fitted once on bundled references and only
    projected thereafter; that reference set is not built yet. Fit it on ligand-free
    structures only: a bound carotenoid leaves room no query model has. A structure
    with one may be projected; it is marked on the map.

    With DIAMOND, each structure is labelled by its nearest bundled reference
    (`opsinfenster/shapemap.py`); a file named by a PDB accession in the curated
    reference table takes that entry's name and carotenoid. The map is drawn as
    shape_map.png.
    """
    import pandas as pd

    from opsinfenster import align, io, section, shapemap, tools
    from opsinfenster.dock import pipeline

    cfg = _load_config(config)
    sec = cfg["section"]
    project = list(project or [])
    try:
        _, data, queries = _prepared(list(inputs) + project, out, cfg, chain, typer.echo,
                                     ("usalign",))
        pipeline.assess(queries, cfg, data, lambda _: None)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"fengeom failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    fitted = {q.name for q in queries[:len(inputs)]}
    rows, outlines, extra, seqs = [], {}, {}, {}
    for q in queries:
        c = q.checks
        st = io.read_structure(q.receptor.path)
        mapping = q.alignment.mapping()
        at160 = mapping.get(int(sec["positions"][1]))
        seqs[q.name] = "".join(r.aa for r in align.chain_residues(st, q.receptor.chain))
        row = {"query": q.name, "fitted": q.name in fitted, "gate": c.gate.why(),
               "channel_radius": c.row()["channel_radius"],
               "at_160": None if at160 is None else at160.aa,
               "section": None, "area": None, "removed_as_exit": None}
        if c.gate.passed:
            s = section.measure(st, q.receptor.chain, mapping, sec, c.channel.frame)
            row.update(section=s.status,
                       area=None if s.area is None else round(s.area, 2),
                       removed_as_exit=None if s.removed is None else round(s.removed, 2))
            if s.closed:
                (outlines if q.name in fitted else extra)[q.name] = s.outline
        rows.append(row)
        typer.echo(f"{q.name}: " + (f"{row['section']}, area {row['area']} A2"
                                    + (f" ({row['removed_as_exit']} A2 cut as exit)"
                                       if row["removed_as_exit"] else "")
                                    if row["section"] else f"not measured: {row['gate']}"))
    sections = pd.DataFrame(rows)
    table = shapemap.reference_structures()
    pdb = sections["query"].str.split(".").str[0].str.upper()      # 3DDL.relaxed -> 3DDL
    sections["label"] = [f"{table.loc[p, 'name']} {q}" if p in table.index else None
                         for p, q in zip(pdb, sections["query"])]
    codes = shapemap.carotenoid_codes()
    given = [io.read_structure(q.path) for q in queries]
    sections["bound"] = [shapemap.bound_carotenoid(st, codes) for st in given]
    sections["predicted"] = [shapemap.is_model(st, q.receptor.chain)
                             for st, q in zip(given, queries)]
    bound = sections[sections.fitted & sections.bound.notna()]
    if len(bound):
        typer.secho("fitted on carotenoid-bound structure(s), which the map should not be: "
                    + ", ".join(bound["query"]), fg=typer.colors.YELLOW)
    diamond = tools.probe(cfg["tools"])["diamond"].path
    if diamond is not None:
        sections = sections.merge(shapemap.nearest_references(seqs, diamond), on="query",
                                  how="left")
    else:
        typer.secho("no reference labels: DIAMOND not found", fg=typer.colors.YELLOW)
    out.mkdir(parents=True, exist_ok=True)
    sections.to_csv(out / "sections.tsv", sep="\t", index=False)
    written = ["sections.tsv"]
    if len(outlines) >= 3:
        o, tabs = section.shape_map(outlines, int(sec["landmarks"]), projected=extra)
        for name, tab in tabs.items():
            tab.to_csv(out / f"{name}.tsv", sep="\t", index=False)
            written.append(f"{name}.tsv")
        typer.echo(f"\nPCA of {len(outlines)} outlines, fitted on these"
                   + (f" ({len(extra)} more projected)" if extra else "") + ": "
                   + ", ".join(f"PC{i + 1} {v:.0%}" for i, v in enumerate(o.explained)))
        try:
            title = (f"Fenestration cross-section at the CA plane, {o.k} arc-length points "
                     f"({sec['probe']} A probe, exit cut). PCA fitted on {len(outlines)}"
                     + (f", {len(extra)} projected" if extra else "")
                     + ".\nColour = family of the nearest bundled reference (DIAMOND; a "
                       "proxy for queries)")
            shapemap.draw(tabs["scores"], sections, o, out / "shape_map.png", title)
            written.append("shape_map.png")
        except ImportError:
            typer.secho("no picture: matplotlib is not installed", fg=typer.colors.YELLOW)
    else:
        typer.secho(f"\nno map: {len(outlines)} closed outline(s), at least 3 are needed",
                    fg=typer.colors.YELLOW)
    typer.echo(f"wrote {', '.join(f'{out}/{f}' for f in written)}")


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


if __name__ == "__main__":
    app()
