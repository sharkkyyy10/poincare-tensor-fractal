"""Command line interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from ptf import __version__, bench, datasets
from ptf import train as training
from ptf.eval import average_precision

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


def _hierarchy(name: str) -> datasets.Hierarchy:
    try:
        return datasets.load(name)
    except KeyError as error:
        raise typer.BadParameter(str(error.args[0])) from error


@app.command("datasets")
def datasets_command() -> None:
    """List the bundled hierarchies with their size and shape."""
    for name in datasets.DATASETS:
        h = datasets.load(name)
        widest = max(len(c) for c in h.children())
        typer.echo(
            f"{name:13s} {len(h):5d} nodes  depth {int(np.max(h.depth)):2d}  widest {widest:4d}  "
            f"{len(h.closure):6d} ancestor pairs  {h.fingerprint[:12]}"
        )


@app.command("train")
def train_command(
    dataset: str = typer.Option(..., help="Dataset name."),
    dim: int = typer.Option(10, min=1, help="Embedding dimension."),
    geometry: str = typer.Option("poincare", help="poincare or euclidean."),
    epochs: int = typer.Option(300, min=1),
    seed: int = typer.Option(1234),
    out: Path = typer.Option(..., help="Where to write the run (.pt)."),
) -> None:
    """Train an embedding table for a hierarchy."""
    if geometry not in training.GEOMETRIES:
        raise typer.BadParameter(f"unknown geometry '{geometry}'")
    h = _hierarchy(dataset)
    config = training.TrainConfig(geometry=geometry, dim=dim, epochs=epochs, seed=seed)
    table = training.train(h, config)
    training.save_run(out, dataset, config, table)
    quality = float(average_precision(h, table, geometry).mean())
    typer.echo(f"{h.name}: {len(h)} nodes, dim {dim}, {geometry}, MAP {quality:.4f}, wrote {out}")


@app.command("bench")
def bench_command(
    quick: bool = typer.Option(False, "--quick/--full", help="Small configuration for CI, or the full one."),
    out: Path = typer.Option(Path("results/mbb.json"), help="Where to write the MBB file."),
) -> None:
    """Run the benchmark and write an MBB file."""
    mode = "quick" if quick else "full"
    bench.run(quick, out, f"ptf bench --{mode} --out results/mbb.json")
    typer.echo(f"wrote {out}")
