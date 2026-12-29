"""Embed two versions of a hierarchy in one disk, so that only what changed appears to move.

Nodes are matched by label. Every (parent, child) pair of either version gets its own slot around the parent,
and both versions use the same slots: the second embedding starts from the first and keeps every frame that
still applies. A node whose path to the root did not change therefore has the same position in both. A moved
branch has a slot at its old and at its new parent and keeps its inner shape in flight.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ptf.datasets import Hierarchy, IntArray
from ptf.disk import FAN, ComplexArray, FloatArray, edge_length, leaves, place, quality

ABSENT = -2


@dataclass(frozen=True)
class Alignment:
    """Two trees over one list of labels. ``parent`` is ``ABSENT`` for nodes missing from a version."""

    labels: tuple[str, ...]
    old_parent: IntArray
    new_parent: IntArray
    old_frame: FloatArray
    new_frame: FloatArray

    @cached_property
    def status(self) -> list[str]:
        """``same``, ``added``, ``removed``, ``moved`` (new parent) or ``carried`` (an ancestor moved)."""
        out = [""] * len(self.labels)
        for i in top_down(self.new_parent):
            p = int(self.new_parent[i])
            if self.old_parent[i] == ABSENT:
                out[i] = "added"
            elif self.old_parent[i] != p:
                out[i] = "moved"
            else:
                out[i] = "same" if p < 0 or out[p] == "same" else "carried"
        return [s or "removed" for s in out]

    def positions(self) -> tuple[ComplexArray, ComplexArray]:
        """Disk positions of every node in the old and the new version; NaN where a node is absent."""
        return positions(self.old_parent, self.old_frame), positions(self.new_parent, self.new_frame)


def top_down(parent: IntArray) -> list[int]:
    """Present nodes, parents first."""
    kids: dict[int, list[int]] = {}
    for i, p in enumerate(parent.tolist()):
        if p != ABSENT:
            kids.setdefault(p, []).append(i)
    order = list(kids.get(-1, []))
    for node in order:
        order.extend(kids.get(node, []))
    return order


def positions(parent: IntArray, frame: FloatArray) -> ComplexArray:
    """Like :func:`ptf.disk.place`, for a parent array in any order with absent nodes."""
    order = top_down(parent)
    rank = {node: k for k, node in enumerate(order)}
    ordered = np.array([rank[int(parent[i])] if parent[i] >= 0 else -1 for i in order], dtype=np.int64)
    out = np.full(len(parent), np.nan, dtype=np.complex128)
    out[order] = place(ordered, frame[order])
    return out


def align(old: Hierarchy, new: Hierarchy) -> Alignment:
    """Lay both versions out together. Raises if the versions contradict each other (A above B, B above A)."""
    if old.labels[0] != new.labels[0]:
        raise ValueError("both versions need the same root")
    known = set(new.labels)
    labels = [*new.labels, *(label for label in old.labels if label not in known)]
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    parents = []
    kids: list[list[list[int]]] = []
    weight = np.ones(n)
    for h in (old, new):
        parent = np.full(n, ABSENT, dtype=np.int64)
        below: list[list[int]] = [[] for _ in range(n)]
        for i, (label, p) in enumerate(zip(h.labels, h.parent.tolist(), strict=True)):
            parent[index[label]] = -1 if p < 0 else index[h.labels[p]]
            if i:
                below[index[h.labels[p]]].append(index[label])
        ids = [index[label] for label in h.labels]
        weight[ids] = np.maximum(weight[ids], leaves(h))
        parents.append(parent)
        kids.append(below)
    slots = [now + [c for c in past if c not in now] for past, now in zip(*kids, strict=True)]
    frame = np.zeros((2, n, 2))
    origin = np.zeros(1, dtype=np.complex128)
    points: list[list[ComplexArray]] = [[origin] * n, [origin] * n]
    for node in _bottom_up(slots):
        children = slots[node]
        if not children:
            continue
        share = np.sqrt(weight[children]) + 0.5
        share *= (FAN if node else 2 * math.pi) / share.sum()
        start = -share.sum() / 2
        parts: list[list[ComplexArray]] = [[origin], [origin]]
        for child, angle in zip(children, share.tolist(), strict=True):
            uses = [version for version in (0, 1) if parents[version][child] == node]
            r = edge_length(np.concatenate([points[version][child] for version in uses]), angle)
            theta = start + angle / 2
            a = math.tanh(r / 2)
            for version in uses:
                frame[version, child] = r, theta
                inner = points[version][child]
                parts[version].append((inner + a) / (1 + a * inner) * cmath.rect(1, theta))
            start += angle
        for version in (0, 1):
            points[version][node] = np.concatenate(parts[version])
    return Alignment(tuple(labels), parents[0], parents[1], frame[0], frame[1])


def _bottom_up(children: list[list[int]]) -> list[int]:
    """Every node after all of its children, over the edges of both versions at once."""
    waiting = [len(c) for c in children]
    above: list[list[int]] = [[] for _ in children]
    for node, below in enumerate(children):
        for c in below:
            above[c].append(node)
    ready = [i for i, count in enumerate(waiting) if count == 0]
    for node in ready:
        for parent in above[node]:
            waiting[parent] -= 1
            if waiting[parent] == 0:
                ready.append(parent)
    if len(ready) != len(children):
        raise ValueError("the versions contradict each other: two groups swap ancestor and descendant")
    return ready


def export(old: Hierarchy, new: Hierarchy) -> dict[str, Any]:
    """The browser's data file: both versions over one list of labels."""
    a = align(old, new)

    def version(h: Hierarchy, parent: IntArray, frame: FloatArray) -> dict[str, Any]:
        rounded = np.round(frame, 6)
        index = {label: i for i, label in enumerate(a.labels)}
        z = positions(parent, rounded)[[index[label] for label in h.labels]]
        return {
            "dataset": h.name,
            "parent": parent.tolist(),
            "r": rounded[:, 0].tolist(),
            "theta": rounded[:, 1].tolist(),
            "quality": quality(h, z),
        }

    return {
        "labels": list(a.labels),
        "now": version(new, a.new_parent, a.new_frame),
        "past": version(old, a.old_parent, a.old_frame),
    }
