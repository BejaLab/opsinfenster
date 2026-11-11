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
JobsOpt = Annotated[int, typer.Option("--jobs", "-j", min=1, help="Parallel workers.")]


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
def run(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1) -> None:
    """The full pipeline: checks, fenestration, docking, report."""
    _load_config(config)
    _not_yet("run", 6, "the report ties every step together")


@app.command()
def check(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1) -> None:
    """Checks only (numbering, clade, TMs, lysine, motif, fenestration), no docking."""
    _load_config(config)
    _not_yet("check", 3, "numbering, clade call and structural checks")


def _print_report(result) -> None:
    """One query: every orientation class it reached, best first, then the verdict."""
    typer.secho(f"\n{result.name}", bold=True)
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


@app.command()
def dock(inputs: Inputs, out: OutOpt, config: ConfigOpt = None, jobs: JobsOpt = 1,
         ligand: Annotated[list[str] | None, typer.Option(
             "--ligand", "-L", help="Dock only these carotenoids (default: the whole panel).")]
         = None,
         chain: Annotated[str | None, typer.Option(
             "--chain", help="Chain to dock into (default: the first protein chain).")] = None,
         resume: Annotated[bool, typer.Option(
             "--resume", help="Reuse conformers, receptors and poses already in OUT. "
                              "Refused if OUT was built with other parameters.")] = False
         ) -> None:
    """Docking only, on structures that already passed the checks.

    Reports, per structure, which orientation classes its groove reached and how each
    one scores -- not a single winner (PLAN.md section 6). The gate of section 5 belongs
    to `check`: this command docks whatever it is given.
    """
    from opsinfenster import tools
    from opsinfenster.dock import pipeline

    cfg = _load_config(config)
    found = tools.probe(cfg["tools"])
    try:
        exes = {k: tools.require(found, k) for k in ("smina", "obabel", "usalign")}
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(4) from exc
    try:
        results = pipeline.dock_structures(
            list(inputs), out, cfg, exes, jobs=jobs, resume=resume, chain=chain,
            ligands=list(ligand) if ligand else None, log=typer.echo)
    except RuntimeError as exc:
        typer.secho(f"docking failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    for r in results:
        _print_report(r)
    typer.echo(f"\nwrote {out}/poses.tsv.gz, {out}/classes.tsv, {out}/calls.tsv")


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


@app.command()
def fengeom(inputs: Inputs, out: OutOpt, config: ConfigOpt = None) -> None:
    """Exploratory fenestration geometry and ordination."""
    _load_config(config)
    _not_yet("fengeom", 7, "the exploratory geometry module")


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
