"""Quality of an embedding: mean average precision of the hierarchy, and distance distortion."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from ptf.datasets import Hierarchy, IntArray
from ptf.rng import rng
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
    # A file may bring a tree of 100,000 nodes; fewer rows at a time keep the memory flat.
    chunk = max(1, min(chunk, 2**21 // len(h)))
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


def sample_pairs(h: Hierarchy, count: int, seed: int) -> IntArray:
    """Random pairs of distinct nodes, shape ``(count, 2)``."""
    gen = rng(seed)
    first = gen.integers(0, len(h), count)
    second = (first + gen.integers(1, len(h), count)) % len(h)
    return np.stack([first, second], axis=1)


def tree_distance(h: Hierarchy, pairs: IntArray) -> FloatArray:
    """Number of edges between the two nodes of every pair."""
    a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
    steps = np.zeros(len(pairs))
    while (moving := a != b).any():
        # In depth-first numbering the larger id is never an ancestor of the smaller one.
        lift_a = moving & (a > b)
        lift_b = moving & (b > a)
        a[lift_a] = h.parent[a[lift_a]]
        b[lift_b] = h.parent[b[lift_b]]
        steps += moving
    return steps


def pair_distance(table: FloatArray, pairs: IntArray, geometry: str) -> FloatArray:
    """Embedding distance of every pair."""
    points = torch.from_numpy(table)
    first, second = torch.from_numpy(pairs[:, 0]), torch.from_numpy(pairs[:, 1])
    d = GEOMETRIES[geometry].distance(points[first], points[second])
    return np.asarray(d.numpy(), dtype=np.float64)


def distortion(measured: FloatArray, true: FloatArray, rescale: bool = False) -> float:
    """Mean ``|measured - true| / true``. ``rescale`` first applies the factor that minimises it.

    Embeddings only fix distances up to a unit of length, so comparisons with tree distances need the factor.
    """
    ratio = measured / true
    if rescale:
        order = np.argsort(ratio)
        weight = np.cumsum(ratio[order])
        ratio = ratio / max(ratio[order][np.searchsorted(weight, weight[-1] / 2)], 1e-300)
    return float(np.abs(ratio - 1).mean())
