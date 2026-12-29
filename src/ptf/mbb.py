"""Meaning Budget Benchmark (MBB) documents: points with bootstrap intervals, and the file format."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ptf import __version__
from ptf.rng import rng

PROTOCOL = "poincare-tensor-fractal"
RESAMPLES = 1000


def interval(values: npt.NDArray[np.float64], seed: int) -> tuple[float, float, float]:
    """Mean of ``values`` with a seeded bootstrap 95% interval over 1,000 resamples."""
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    gen = rng(seed)
    means = np.array([values[gen.integers(0, len(values), len(values))].mean() for _ in range(RESAMPLES)])
    low, high = np.percentile(means, [2.5, 97.5])
    return mean, min(float(low), mean), max(float(high), mean)


def point(budget: float, values: npt.NDArray[np.float64], seed: int) -> dict[str, Any]:
    """One MBB point: ``budget`` spent, mean quality and its interval."""
    mean, low, high = interval(values, seed)
    return {
        "budget": budget,
        "quality": round(mean, 6),
        "ci_low": round(low, 6),
        "ci_high": round(high, 6),
        "n": len(values),
    }


def document(task: str, metric: str, runs: list[dict[str, Any]], seed: int, command: str) -> dict[str, Any]:
    """Assemble an MBB version 1 document."""
    return {
        "mbb_version": 1,
        "protocol": PROTOCOL,
        "protocol_version": __version__,
        "task": task,
        "quality_metric": metric,
        "budget_unit": "bytes",
        "runs": runs,
        "environment": {
            "python": platform.python_version(),
            "platform": f"{sys.platform}-{platform.machine()}",
            "seed": seed,
        },
        "generated_by": command,
    }


def write(doc: dict[str, Any], out: Path) -> None:
    """Write ``doc`` as stable, readable JSON."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
