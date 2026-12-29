"""Hierarchies. Nodes are numbered in depth-first order, so every subtree is a contiguous range of ids."""

from __future__ import annotations

import hashlib
import sysconfig
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from ptf.rng import rng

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

    @cached_property
    def fingerprint(self) -> str:
        """Hash of structure and labels, so stored results can be tied to the exact tree they describe."""
        text = "\n".join(f"{p}\t{label}" for p, label in zip(self.parent, self.labels, strict=True))
        return hashlib.sha256(text.encode()).hexdigest()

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


def catalogue(nodes: int = 2000, seed: int = 1234) -> Hierarchy:
    """An unbalanced product catalogue with power-law branching.

    Each new category picks its parent with probability proportional to one plus the parent's children, so a
    few categories collect hundreds of entries while most stay empty.
    """
    gen = rng(seed)
    tickets = [0]
    parents = [-1]
    for node in range(1, nodes):
        parent = tickets[int(gen.integers(len(tickets)))]
        parents.append(parent)
        tickets.extend((parent, node))
    return from_parents("catalogue", [f"item-{i}" for i in range(nodes)], parents)


_SKIPPED = {"__pycache__", "site-packages", "dist-packages", "test", "tests", "idlelib", "lib-dynload"}


def modules() -> Hierarchy:
    """This package's source tree next to the standard library's, read from the local installation.

    The result depends on the Python version, so benchmark files record its fingerprint.
    """
    labels, parents = ["modules"], [-1]

    def walk(folder: Path, name: str, parent: int) -> None:
        here = len(labels)
        labels.append(name)
        parents.append(parent)
        for entry in sorted(folder.iterdir(), key=lambda e: e.name):
            if entry.name in _SKIPPED or entry.name.startswith((".", "_sysconfigdata", "config-")):
                continue
            if entry.is_dir() and any(entry.glob("*.py")):
                walk(entry, f"{name}.{entry.name}", here)
            elif entry.suffix == ".py":
                labels.append(f"{name}.{entry.stem}")
                parents.append(here)

    walk(Path(__file__).parent, "ptf", 0)
    walk(Path(sysconfig.get_path("stdlib")), "python", 0)
    return from_parents("modules", labels, parents)


def _read_yaml(name: str) -> Any:
    return yaml.safe_load((files("ptf") / "data" / name).read_text(encoding="utf-8"))


def _flatten(tree: Any, parent: str | None, out: dict[str, str | None]) -> None:
    """Collect ``child -> parent`` names from nested mappings (groups) and lists (leaves)."""
    items = tree.items() if isinstance(tree, dict) else ((leaf, None) for leaf in tree)
    for name, below in items:
        if not isinstance(name, str) or name in out:
            raise ValueError(f"taxon {name!r} is not a unique string")
        out[name] = parent
        if below is not None:
            _flatten(below, name, out)


def _from_names(name: str, parent_of: dict[str, str | None]) -> Hierarchy:
    index = {label: i for i, label in enumerate(parent_of)}
    return from_parents(name, list(parent_of), [-1 if p is None else index[p] for p in parent_of.values()])


def animals() -> Hierarchy:
    """The bundled taxonomy of the animal kingdom (CC0)."""
    out: dict[str, str | None] = {}
    _flatten(_read_yaml("animals.yaml"), None, out)
    return _from_names("animals", out)


def apply_edits(parent_of: dict[str, str | None], edits: dict[str, Any]) -> dict[str, str | None]:
    """Apply an edit script: remove subtrees, add groups, move branches, drop emptied groups."""
    out = dict(parent_of)

    def known(name: str) -> str:
        if name not in out:
            raise ValueError(f"the edit script names an unknown taxon: {name}")
        return name

    doomed = {known(name) for name in edits.get("remove", [])}
    while doomed:
        for name in doomed:
            del out[name]
        doomed = {child for child, parent in out.items() if parent is not None and parent not in out}
    for name, parent in edits.get("add", {}).items():
        if name in out:
            raise ValueError(f"the edit script adds an existing taxon: {name}")
        out[name] = known(parent)
    for name, parent in edits.get("move", {}).items():
        if out[known(name)] == known(parent):
            raise ValueError(f"moving {name} to {parent} changes nothing")
        out[name] = parent
    for name in edits.get("drop", []):
        if name in out.values():
            raise ValueError(f"cannot drop {name}: it still has children")
        del out[known(name)]
    return out


def animals_1990() -> Hierarchy:
    """The same animals under selected textbook placements from around 1990."""
    out: dict[str, str | None] = {}
    _flatten(_read_yaml("animals.yaml"), None, out)
    return _from_names("animals-1990", apply_edits(out, _read_yaml("animals-1990.edits.yaml")))


DATASETS: dict[str, Callable[[], Hierarchy]] = {
    "balanced": balanced,
    "catalogue": catalogue,
    "modules": modules,
    "animals": animals,
    "animals-1990": animals_1990,
}


def load(name: str) -> Hierarchy:
    """Build a dataset by name."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}'; choose one of {', '.join(sorted(DATASETS))}")
    return DATASETS[name]()
