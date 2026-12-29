"""Benchmark driver that writes a Meaning Budget Benchmark (MBB) file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ptf import mbb
from ptf.rng import rng

SEED = 1234


def run(quick: bool, out: Path, command: str) -> dict[str, Any]:
    """Scaffold benchmark: per-value fidelity of two storage formats on a seeded random table."""
    table = rng(SEED).uniform(-1, 1, size=(500, 10))
    runs = []
    for name, dtype in (("baseline:fp16", np.float16), ("baseline:fp32", np.float32)):
        stored = table.astype(dtype)
        fidelity = 1 - np.abs(stored - table).mean(axis=1) / np.abs(table).mean(axis=1)
        runs.append({"method": name, "points": [mbb.point(stored.nbytes, fidelity, SEED)]})
    doc = mbb.document("scaffold_scalar_storage", "relative_fidelity", runs, SEED, command)
    mbb.write(doc, out)
    return doc
