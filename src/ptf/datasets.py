"""Hierarchies. Nodes are numbered in depth-first order, so every subtree is a contiguous range of ids."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Hierarchy:
    """A rooted tree: ``parent[i] < i`` for every node but the root, whose parent is ``-1``."""

    name: str
    labels: tuple[str, ...]
    parent: IntArray

    def __post_init__(self) -> None:
        n = len(self.parent)
        if n == 0 or len(self.labels) != n:
            raise ValueError("a hierarchy needs at least one node and one label per node")
        if self.parent[0] != -1 or np.any(self.parent[1:] < 0) or np.any(self.parent >= np.arange(n)):
            raise ValueError("parents must precede their children and node 0 must be the only root")

    def __len__(self) -> int:
        return len(self.parent)

    @cached_property
    def depth(self) -> IntArray:
        depth = np.zeros(len(self), dtype=np.int64)
        for i in range(1, len(self)):
            depth[i] = depth[self.parent[i]] + 1
        return depth

    @cached_property
    def closure(self) -> IntArray:
        """Every (node, proper ancestor) pair, sorted by node, nearest ancestor first."""
        pairs: list[tuple[int, int]] = []
        for i in range(1, len(self)):
            a = int(self.parent[i])
            while a >= 0:
                pairs.append((i, a))
                a = int(self.parent[a])
        return np.array(pairs, dtype=np.int64).reshape(-1, 2)

    @cached_property
    def ancestor_mask(self) -> npt.NDArray[np.bool_]:
        """``mask[u, a]`` is true when ``a`` is a proper ancestor of ``u``."""
        mask = np.zeros((len(self), len(self)), dtype=np.bool_)
        mask[self.closure[:, 0], self.closure[:, 1]] = True
        return mask

    def children(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(len(self))]
        for i in range(1, len(self)):
            out[self.parent[i]].append(i)
        return out


def from_parents(name: str, labels: Sequence[str], parents: Sequence[int]) -> Hierarchy:
    """Renumber an arbitrary parent array depth-first, keeping the given order among siblings."""
    kids: list[list[int]] = [[] for _ in parents]
    roots: list[int] = []
    for i, p in enumerate(parents):
        (roots if p < 0 else kids[p]).append(i)
    if len(roots) != 1:
        raise ValueError(f"expected exactly one root, found {len(roots)}")
    new_labels: list[str] = []
    new_parent: list[int] = []
    stack = [(roots[0], -1)]
    while stack:
        node, parent = stack.pop()
        here = len(new_labels)
        new_labels.append(labels[node])
        new_parent.append(parent)
        stack.extend((k, here) for k in reversed(kids[node]))
    if len(new_labels) != len(parents):
        raise ValueError("the parent array contains a cycle")
    return Hierarchy(name, tuple(new_labels), np.array(new_parent, dtype=np.int64))


def balanced(branching: int = 4, depth: int = 6) -> Hierarchy:
    """A perfect tree in which every inner node has ``branching`` children."""
    labels, parents = ["r"], [-1]
    level = [0]
    for _ in range(depth):
        nxt = []
        for p in level:
            for k in range(branching):
                nxt.append(len(labels))
                labels.append(f"{labels[p]}.{k}")
                parents.append(p)
        level = nxt
    return from_parents(f"balanced-{branching}-{depth}", labels, parents)


DATASETS: dict[str, Callable[[], Hierarchy]] = {"balanced": balanced}


def load(name: str) -> Hierarchy:
    """Build a dataset by name."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}'; choose one of {', '.join(sorted(DATASETS))}")
    return DATASETS[name]()
