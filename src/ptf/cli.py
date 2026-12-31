"""Command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from ptf import __version__, align, bench, container, datasets, disk, grow, mbb, report, tt
from ptf import train as training
from ptf import tune as tuning
from ptf.eval import average_precision, distortion, pair_distance, sample_pairs, tree_distance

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
    epochs: int = typer.Option(100, min=1),
    seed: int = typer.Option(1234, min=0),
    out: Path = typer.Option(..., help="Where to write the run (.pt)."),
) -> None:
    """Train an embedding table for a hierarchy."""
    if geometry not in training.GEOMETRIES:
        raise typer.BadParameter(f"unknown geometry '{geometry}'")
    h = _hierarchy(dataset)
    config = training.TrainConfig(geometry=geometry, dim=dim, epochs=epochs, seed=seed)
    table = training.train(h, config)
    training.save_run(out, training.Run(dataset, h.fingerprint, config, table))
    quality = float(average_precision(h, table, geometry).mean())
    typer.echo(f"{h.name}: {len(h)} nodes, dim {dim}, {geometry}, MAP {quality:.4f}, wrote {out}")


@app.command("compress")
def compress_command(
    run: Path = typer.Argument(..., exists=True, dir_okay=False, help="A run written by `ptf train`."),
    tt_rank: int = typer.Option(8, min=0, help="Tensor-train rank cap; 0 stores the plain table."),
    quant: str = typer.Option("int8", help="fp32, fp16, int2..int12, or cf4..cf64 (continued fractions)."),
    tune: bool = typer.Option(True, help="Retrain the cores on the hierarchy loss after TT-SVD."),
    als: int = typer.Option(0, min=0, help="Alternating least-squares sweeps after TT-SVD."),
    out: Path = typer.Option(..., help="Where to write the .ptf file."),
) -> None:
    """Compress a trained table into a .ptf file."""
    try:
        source = training.load_run(run)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    dataset, config, table = source.dataset, source.config, source.table
    h = _hierarchy(dataset)
    if h.fingerprint != source.fingerprint or len(h) != len(table):
        raise typer.BadParameter(f"the run was trained on a different version of '{dataset}'")
    arrays = [training.to_chart(config.geometry, table)]
    if tt_rank:
        tensor = tt.tensorize(arrays[0])
        cores = tt.tt_svd(tensor, tt_rank)
        if als:
            cores = tt.als(tensor, cores, len(h), als)
        cores = tt.balance(cores)
        arrays = tt.balance(tuning.tune(h, cores, config.geometry, tuning.TuneConfig())) if tune else cores
    try:
        data = container.pack(arrays, quant, config.geometry, len(h), dataset, h.fingerprint)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    typer.echo(f"wrote {out}: {len(data)} bytes (table as fp32: {table.size * 4} bytes)")


@app.command("grow")
def grow_command(
    dataset: str = typer.Option(..., help="Dataset name."),
    dim: int = typer.Option(grow.DIM, min=1, max=grow.MAX_DIM),
    steps: int = typer.Option(grow.STEPS, min=0, max=grow.MAX_STEPS),
    seed: int = typer.Option(grow.SEED, min=0, max=2**32 - 1),
    out: Path = typer.Option(..., help="Where to write the .ptf file."),
) -> None:
    """Write a file that holds only the tree; readers grow the vectors from it, bit for bit."""
    h = _hierarchy(dataset)
    try:
        data, table = grow.pack(h.parent, dataset, h.fingerprint, dim, steps, seed)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    typer.echo(f"wrote {out}: {len(data)} bytes for {table.size:,} numbers, table {grow.digest(table)[:16]}")


@app.command("eval")
def eval_command(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="A .ptf file."),
) -> None:
    """Score a .ptf file against the hierarchy it was made from."""
    data = file.read_bytes()
    packed: container.Packed | grow.Seed
    try:
        packed = grow.unpack(data) if data[:4] == grow.MAGIC else container.unpack(data)
        points = packed.points()
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if isinstance(packed, grow.Seed) and packed.dataset not in datasets.DATASETS:
        # The file brings its own tree, for example one drawn in the browser.
        labels = [str(i) for i in range(packed.nodes)]
        h = datasets.from_parents(packed.dataset, labels, packed.parent.tolist())
    else:
        h = _hierarchy(packed.dataset)
        if packed.nodes != len(h) or not h.fingerprint.startswith(packed.fingerprint):
            raise typer.BadParameter(f"the file was made from a different version of '{packed.dataset}'")
    if len(h) < 2:
        raise typer.BadParameter("a tree with a single node has nothing to score")
    if isinstance(packed, grow.Seed):
        geometry, form = "poincare", f"table, grown in {packed.steps} steps, digest verified"
    else:
        geometry = packed.geometry
        form = f"{'table' if len(packed.arrays) == 1 else 'tensor train'}, {packed.fmt}"
    mean, low, high = mbb.interval(average_precision(h, points, geometry), 1234)
    pairs = sample_pairs(h, 10_000, 1234)
    drift = distortion(pair_distance(points, pairs, geometry), tree_distance(h, pairs), rescale=True)
    typer.echo(f"{packed.dataset}: {packed.nodes} nodes, {geometry} {form}")
    typer.echo(f"size        {file.stat().st_size} bytes")
    typer.echo(f"MAP         {mean:.4f} (95% interval {low:.4f} to {high:.4f})")
    typer.echo(f"distortion  {drift:.4f} against tree distance, after the best global rescaling")


@app.command("bench")
def bench_command(
    quick: bool = typer.Option(False, "--quick/--full", help="Small configuration for CI, or the full one."),
    out: Path = typer.Option(Path("results/mbb.json"), help="Where to write the MBB file."),
) -> None:
    """Run the benchmark and write an MBB file."""
    mode = "quick" if quick else "full"
    bench.run(quick, out, f"ptf bench --{mode} --out results/mbb.json")
    typer.echo(f"wrote {out} and {out.with_name('frontier.json')}")


@app.command("report")
def report_command(
    results: Path = typer.Option(Path("results"), help="Folder that holds mbb.json and frontier.json."),
    site: Path = typer.Option(Path("site/public/data"), help="Folder that receives the site's copies."),
    readme: Path = typer.Option(Path("README.md"), help="Document whose marked tables are filled in."),
) -> None:
    """Draw the conclusions from the results: report.json, the site's copies and the README's tables."""
    frontier = json.loads((results / "frontier.json").read_text(encoding="utf-8"))
    built = report.build(frontier)
    (results / "report.json").write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    for name in ("mbb.json", "frontier.json", "report.json"):
        (site / name).write_bytes((results / name).read_bytes())
    readme.write_text(
        report.fill(readme.read_text(encoding="utf-8"), report.markdown(frontier, built)), encoding="utf-8"
    )
    typer.echo(f"wrote {results / 'report.json'}, the copies in {site} and the tables in {readme}")


@app.command("export-disk")
def export_disk_command(
    dataset: str = typer.Option("animals", help="Dataset name."),
    since: str = typer.Option("", help="An earlier version to compare with; empty for the dataset's own."),
    dim: int = typer.Option(2, min=2, max=2, help="The disk has two dimensions."),
    out: Path = typer.Option(Path("site/public/data/disk.json"), help="Where to write the browser's data."),
) -> None:
    """Build the 2-d embedding for the browser."""
    now = _hierarchy(dataset)
    then = _hierarchy(since or (f"{dataset}-1990" if f"{dataset}-1990" in datasets.DATASETS else dataset))
    data = align.export(then, now)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out}: {len(data['labels'])} nodes, {data['now']['quality']}")


@app.command("export-vectors")
def export_vectors_command(
    out: Path = typer.Option(Path("site/tests/fixtures/mobius.json"), help="Where to write the vectors."),
) -> None:
    """Write reference values for the browser's geometry tests."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(disk.vectors()) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out}")
