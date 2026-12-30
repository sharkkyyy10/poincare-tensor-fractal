"""The benchmark: hierarchy quality against stored bytes, for every method, geometry and format.

``run`` writes two files. The MBB file holds one curve per method on the headline dataset; the frontier file
next to it holds every measured configuration on every dataset.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from ptf import container, contfrac, datasets, grow, mbb, succinct, tt
from ptf.datasets import Hierarchy
from ptf.eval import average_precision, distortion, pair_distance, sample_pairs, tree_distance
from ptf.rng import rng
from ptf.train import TrainConfig, to_chart, train
from ptf.tt import FloatArray
from ptf.tune import TuneConfig, tune

SEED = 1234
PAIRS = 10_000
TABLE_FORMATS = ("fp32", "fp16", "int8", "int6", "int4")
CORE_FORMATS = ("fp32", "fp16", "int8", "int7", "int6", "int5", "int4")
CONTFRAC_FORMATS = ("cf6", "cf8", "cf10", "cf12", "cf14", "cf16", "cf20", "cf24")


@dataclass(frozen=True)
class Plan:
    """What one benchmark mode covers."""

    datasets: tuple[str, ...]
    headline: str
    dims: tuple[int, ...]
    tt_dims: tuple[int, ...]
    ranks: tuple[int, ...]
    seeds: tuple[int, ...]
    epochs: int
    steps: int


FULL = Plan(
    datasets=("animals", "catalogue", "modules", "balanced"),
    headline="animals",
    dims=(2, 5, 10, 20),
    tt_dims=(10, 20),
    ranks=(2, 4, 8, 16),
    seeds=(SEED, SEED + 1, SEED + 2),
    epochs=100,
    steps=1500,
)
QUICK = Plan(
    datasets=("small",),
    headline="small",
    dims=(5,),
    tt_dims=(5,),
    ranks=(2, 4, 8),
    seeds=(SEED,),
    epochs=30,
    steps=150,
)


@dataclass(frozen=True)
class Job:
    """One trained table and everything derived from it."""

    dataset: str
    geometry: str
    dim: int
    seed: int
    plan: Plan


@dataclass(frozen=True)
class Result:
    """One measured configuration."""

    dataset: str
    kind: str
    geometry: str
    dim: int
    rank: int
    fmt: str
    seed: int
    size: int
    values: int
    bits_per_value: float
    tree_distortion: float
    table_distortion: float
    precision: FloatArray

    @property
    def key(self) -> tuple[str, str, str, int, int, str]:
        return self.dataset, self.kind, self.geometry, self.dim, self.rank, self.fmt


def _load(name: str) -> Hierarchy:
    return datasets.balanced(3, 4) if name == "small" else datasets.load(name)


def shuffled(h: Hierarchy, seed: int) -> tuple[Hierarchy, datasets.IntArray]:
    """The same tree with ids that say nothing about it, and the order: new id ``i`` is old node ``order[i]``.

    The result deliberately breaks the depth-first rule, so only its closure and mask may be used.
    """
    order = rng(seed).permutation(len(h))
    position = np.argsort(order)
    twin = object.__new__(Hierarchy)
    twin.__dict__.update(name=h.name, labels=tuple(h.labels[i] for i in order), parent=h.parent[order])
    twin.__dict__["closure"] = position[h.closure]
    twin.__dict__["ancestor_mask"] = h.ancestor_mask[np.ix_(order, order)]
    return twin, order


def measure(job: Job) -> list[Result]:
    """Train one table, compress it every way the plan asks for, and score each file's decoded content."""
    h = _load(job.dataset)
    config = TrainConfig(geometry=job.geometry, dim=job.dim, epochs=job.plan.epochs, seed=job.seed)
    table = train(h, config)
    coordinates = to_chart(job.geometry, table)
    pairs = sample_pairs(h, PAIRS, SEED)
    tree = tree_distance(h, pairs)
    original = pair_distance(table, pairs, job.geometry)
    results = []

    def score(
        kind: str, rank: int, fmt: str, points: FloatArray, size: int, values: int, bits: float
    ) -> None:
        measured = pair_distance(points, pairs, job.geometry)
        results.append(
            Result(
                dataset=job.dataset,
                kind=kind,
                geometry=job.geometry,
                dim=job.dim,
                rank=rank,
                fmt=fmt,
                seed=job.seed,
                size=size,
                values=values,
                bits_per_value=bits,
                tree_distortion=distortion(measured, tree, rescale=True),
                table_distortion=distortion(measured, original),
                precision=average_precision(h, points, job.geometry),
            )
        )

    def record(kind: str, rank: int, arrays: list[FloatArray], fmt: str, place: Any = None) -> None:
        data = container.pack(arrays, fmt, job.geometry, len(h), job.dataset, h.fingerprint)
        points = container.unpack(data).points()
        if place is not None:
            points = points[place]
        values = sum(a.size for a in arrays)
        if fmt.startswith("cf"):
            bits = sum(contfrac.stream_bits(a, int(fmt[2:])) for a in arrays) / values
        else:
            bits = float(fmt[3:]) if fmt.startswith("int") else float(fmt[2:])
        score(kind, rank, fmt, points, len(data), values, bits)

    tuning = TuneConfig(steps=job.plan.steps, seed=job.seed)
    retrained = tune(h, [coordinates], job.geometry, tuning)
    for fmt in TABLE_FORMATS:
        record("table", 0, [coordinates], fmt)
        record("table_tuned", 0, retrained, fmt)
    if job.dim not in job.plan.tt_dims:
        return results
    first = job.geometry == "poincare" and job.dim == job.plan.tt_dims[0]
    for rank in job.plan.ranks:
        cores = tt.balance(tt.tt_svd(tt.tensorize(coordinates), rank))
        record("tt_svd", rank, cores, "int8")
        tuned = tt.balance(tune(h, cores, job.geometry, tuning))
        for fmt in CORE_FORMATS + (CONTFRAC_FORMATS if first else ()):
            record("tt", rank, tuned, fmt)
        if first:
            twin, order = shuffled(h, job.seed)
            cores = tt.balance(tt.tt_svd(tt.tensorize(coordinates[order]), rank))
            tuned = tt.balance(tune(twin, cores, job.geometry, tuning))
            record("tt_shuffled", rank, tuned, "int8", np.argsort(order))
    if first:
        data, grown = grow.pack(h.parent, job.dataset, h.fingerprint, job.dim, job.plan.steps, job.seed)
        score("grown", 0, "grown", grown, len(data), grown.size, 8 * len(data) / grown.size)
        # Controls: the same vectors stored as a table, and trains that start from them.
        coordinates = to_chart(job.geometry, grown)
        record("table_grown", 0, [coordinates], "int8")
        for rank in job.plan.ranks:
            cores = tt.balance(tt.tt_svd(tt.tensorize(coordinates), rank))
            record("tt_grown", rank, tt.balance(tune(h, cores, job.geometry, tuning)), "int8")
    return results


def free_baselines(dataset: str) -> list[Result]:
    """Methods without training: the exact tree in parentheses, and the bare node numbering."""
    h = _load(dataset)
    data = succinct.encode(h.parent)
    if not np.array_equal(succinct.decode(data), h.parent):
        raise RuntimeError("the succinct tree did not round-trip")
    scores = []
    for u in range(1, len(h)):
        # Guess that a node's ancestors are the ids just before its own, nearest first.
        ranks = u - np.sort(h.closure[h.closure[:, 0] == u, 1])[::-1]
        scores.append(float((np.arange(1, len(ranks) + 1) / ranks).mean()))
    base = Result(
        dataset=dataset,
        kind="parentheses",
        geometry="none",
        dim=0,
        rank=0,
        fmt="bits",
        seed=SEED,
        size=len(data),
        values=len(h),
        bits_per_value=2.0,
        tree_distortion=0.0,
        table_distortion=0.0,
        precision=np.ones(len(h) - 1),
    )
    order = replace(
        base,
        kind="id_order",
        size=0,
        bits_per_value=0.0,
        tree_distortion=float("nan"),
        table_distortion=float("nan"),
        precision=np.array(scores),
    )
    return [base, order]


@contextmanager
def _single_threaded_workers() -> Iterator[None]:
    """Workers inherit these variables, so that parallel jobs do not fight over the same cores."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name)
            else:
                os.environ[name] = value


def collect(plan: Plan, workers: int) -> list[Result]:
    """Run every job of the plan; the outcome does not depend on the number of workers."""
    jobs = [
        Job(dataset, geometry, dim, seed, plan)
        for dataset in plan.datasets
        for geometry in ("poincare", "euclidean")
        for dim in plan.dims
        for seed in plan.seeds
    ]
    # Longest first, so that no worker is left alone with a big job at the end.
    jobs.sort(key=lambda job: (job.dim not in plan.tt_dims, plan.datasets.index(job.dataset) not in (0, 3)))
    with _single_threaded_workers(), ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        measured = [result for results in pool.map(measure, jobs) for result in results]
    return measured + [result for dataset in plan.datasets for result in free_baselines(dataset)]


def summarise(results: list[Result]) -> list[dict[str, Any]]:
    """One row per configuration. Precision is averaged over seeds per node, then bootstrapped over nodes."""
    groups: dict[tuple[str, str, str, int, int, str], list[Result]] = {}
    for result in sorted(results, key=lambda r: (*r.key, r.seed)):
        groups.setdefault(result.key, []).append(result)
    rows = []
    for (dataset, kind, geometry, dim, rank, fmt), group in groups.items():
        per_seed = [float(r.precision.mean()) for r in group]
        point = mbb.point(round(float(np.mean([r.size for r in group]))), _nodewise(group), SEED)
        row = {
            "dataset": dataset,
            "kind": kind,
            "geometry": geometry,
            "dim": dim,
            "rank": rank,
            "format": fmt,
            "bytes": point["budget"],
            "values": round(float(np.mean([r.values for r in group]))),
            "bits_per_value": round(float(np.mean([r.bits_per_value for r in group])), 3),
            "map": point["quality"],
            "ci_low": point["ci_low"],
            "ci_high": point["ci_high"],
            "seed_min": round(min(per_seed), 6),
            "seed_max": round(max(per_seed), 6),
            "seeds": len(group),
            "n": point["n"],
        }
        for name in ("tree_distortion", "table_distortion"):
            value = float(np.mean([getattr(r, name) for r in group]))
            row[name] = round(value, 5) if np.isfinite(value) else None
        rows.append(row)
    return rows


def _nodewise(group: list[Result]) -> FloatArray:
    return np.asarray(np.mean([r.precision for r in group], axis=0), dtype=np.float64)


def curves(plan: Plan) -> dict[str, dict[str, Any]]:
    """Which configurations form each MBB curve. Settings are fixed in advance, never picked by score."""
    low, high = plan.tt_dims[0], plan.tt_dims[-1]
    return {
        "ours": {"kind": "tt", "geometry": "poincare", "dim": low, "format": "int8"},
        "ours:grown": {"kind": "grown"},
        "baseline:tt_svd": {"kind": "tt_svd", "geometry": "poincare", "dim": low, "format": "int8"},
        "baseline:euclid_tt": {"kind": "tt", "geometry": "euclidean", "dim": high, "format": "int8"},
        "baseline:poincare_table": {"kind": "table_tuned", "geometry": "poincare", "format": "int8"},
        "baseline:euclid_table": {"kind": "table_tuned", "geometry": "euclidean", "format": "int8"},
        "baseline:parentheses": {"kind": "parentheses"},
    }


def mbb_runs(plan: Plan, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The MBB curves on the headline dataset."""
    runs = []
    for method, wanted in curves(plan).items():
        chosen = [
            row
            for row in rows
            if row["dataset"] == plan.headline and all(row[name] == value for name, value in wanted.items())
        ]
        points = [
            {
                "budget": row["bytes"],
                "quality": row["map"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "n": row["n"],
            }
            for row in sorted(chosen, key=lambda row: row["bytes"])
        ]
        runs.append({"method": method, "points": points})
    return runs


def run(quick: bool, out: Path, command: str, workers: int | None = None) -> dict[str, Any]:
    """Run the benchmark and write the MBB file and, beside it, the frontier file."""
    plan = QUICK if quick else FULL
    started = time.perf_counter()
    rows = summarise(collect(plan, workers or min(14, max(1, (os.cpu_count() or 2) - 2))))
    doc = mbb.document("hierarchy_reconstruction", "map", mbb_runs(plan, rows), SEED, command)
    doc["dataset"] = plan.headline
    mbb.write(doc, out)
    frontier = {
        "generated_by": command,
        "environment": doc["environment"],
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "datasets": {name: _describe(_load(name)) for name in plan.datasets},
        "rows": rows,
    }
    path = out.with_name("frontier.json")
    compact = ",\n    ".join(json.dumps(row) for row in rows)
    text = json.dumps({**frontier, "rows": []}, indent=2).replace(
        '"rows": []', f'"rows": [\n    {compact}\n  ]'
    )
    path.write_text(text + "\n", encoding="utf-8")
    return doc


def _describe(h: Hierarchy) -> dict[str, Any]:
    return {
        "nodes": len(h),
        "max_depth": int(np.max(h.depth)),
        "mean_depth": round(float(np.mean(h.depth)), 3),
        "ancestor_pairs": len(h.closure),
        "fingerprint": h.fingerprint,
    }
