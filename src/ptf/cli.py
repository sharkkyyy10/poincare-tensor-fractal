"""Command line interface."""

from __future__ import annotations

from pathlib import Path

import typer

from ptf import __version__, bench

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("bench")
def bench_command(
    quick: bool = typer.Option(False, "--quick/--full", help="Small configuration for CI, or the full one."),
    out: Path = typer.Option(Path("results/mbb.json"), help="Where to write the MBB file."),
) -> None:
    """Run the benchmark and write an MBB file."""
    mode = "quick" if quick else "full"
    bench.run(quick, out, f"ptf bench --{mode} --out results/mbb.json")
    typer.echo(f"wrote {out}")
