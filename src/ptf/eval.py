"""Quality of an embedding: mean average precision of the hierarchy, and distance distortion."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from ptf.datasets import Hierarchy
from ptf.train import GEOMETRIES

FloatArray = npt.NDArray[np.float64]


def average_precision(h: Hierarchy, table: FloatArray, geometry: str, chunk: int = 256) -> FloatArray:
    """Average precision of every node that has ancestors.

    All other nodes are ranked by distance and the node's proper ancestors are the relevant ones. Ties count
    against the embedding: nodes at equal distance share the worst rank of their group.
    """
    if not np.isfinite(table).all():
        raise ValueError("the embedding contains non-finite coordinates")
    space = GEOMETRIES[geometry]
    points = torch.from_numpy(np.asarray(table, dtype=np.float64))
    pairs = h.closure
    starts = [int(s) for s in np.searchsorted(pairs[:, 0], np.arange(len(h) + 1))]
    out: list[float] = []
    for low in range(1, len(h), chunk):
        high = min(low + chunk, len(h))
        d = space.distance(points[low:high].unsqueeze(1), points.unsqueeze(0)).numpy()
        d[np.arange(high - low), np.arange(low, high)] = np.inf
        for u in range(low, high):
            row = d[u - low]
            relevant = np.sort(row[pairs[starts[u] : starts[u + 1], 1]])
            hits = np.searchsorted(relevant, relevant, side="right")
            ranks = (row[None, :] <= relevant[:, None]).sum(axis=1)
            out.append(float((hits / ranks).mean()))
    return np.array(out, dtype=np.float64)
