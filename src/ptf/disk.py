"""The two-dimensional embedding behind the browser, built rather than trained.

In the spirit of Sarkar (2011), every node sits at a hyperbolic distance ``r`` from its parent, in the
direction ``theta`` measured from the parent's own forward axis. Children fan out over a half turn, and each
subtree gets a wedge whose angle grows with the square root of its leaves. Working from the leaves up, ``r``
is the shortest edge at which the finished subtree fits inside its wedge. Wedges of one node are disjoint
and convex, so the geodesic edges of two branches can never cross, at any depth.

Only the pairs ``(r, theta)`` are stored. Disk coordinates run out of floating-point digits near the rim;
relative frames do not, because a viewer can start from whichever node it is looking at.
"""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np
import numpy.typing as npt

from ptf import grow
from ptf.datasets import Hierarchy, balanced, catalogue
from ptf.eval import average_precision, distortion, pair_distance, sample_pairs, tree_distance
from ptf.rng import rng

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]

FAN = math.pi
CLEARANCE = 0.22
SHORTEST_EDGE = 0.55


def mobius(a: complex, z: complex) -> complex:
    """The isometry of the disk that carries 0 to ``a`` without turning, applied to ``z``."""
    return (z + a) / (1 + a.conjugate() * z)


def leaves(h: Hierarchy) -> FloatArray:
    """Number of leaves below every node; a leaf counts itself."""
    count = np.zeros(len(h))
    for i in range(len(h) - 1, -1, -1):
        count[i] = max(count[i], 1.0)
        if i:
            count[h.parent[i]] += count[i]
    return count


def edge_length(points: ComplexArray, angle: float) -> float:
    """Shortest edge at which a subtree, given in its root's own frame, fits inside a wedge.

    Every node counts as a disc of hyperbolic radius ``CLEARANCE``, which keeps neighbours apart.
    """
    half = min(angle / 2, math.pi / 2 - 1e-6)

    def fits(r: float) -> bool:
        a = math.tanh(r / 2)
        seen = (points + a) / (1 + a * points)
        distance = 2 * np.arctanh(np.minimum(np.abs(seen), 1 - 1e-16))
        spread = np.arcsin(np.minimum(1.0, math.sinh(CLEARANCE) / np.maximum(np.sinh(distance), 1e-300)))
        return bool((np.abs(np.angle(seen)) + spread <= half).all())

    low, high = SHORTEST_EDGE, 30.0
    if fits(low):
        return low
    while high - low > 1e-4:
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    return high


def frames(h: Hierarchy) -> FloatArray:
    """``(r, theta)`` for every node; the root's frame is ``(0, 0)``."""
    kids = h.children()
    weight = leaves(h)
    out = np.zeros((len(h), 2))
    below: list[ComplexArray] = [np.zeros(1, dtype=np.complex128) for _ in kids]
    for node in range(len(h) - 1, -1, -1):
        if not kids[node]:
            continue
        share = np.sqrt(weight[kids[node]]) + 0.5
        share *= (FAN if node else 2 * math.pi) / share.sum()
        start = -share.sum() / 2
        parts = [below[node]]
        for child, angle in zip(kids[node], share.tolist(), strict=True):
            r, theta = edge_length(below[child], angle), start + angle / 2
            out[child] = r, theta
            a = math.tanh(r / 2)
            parts.append((below[child] + a) / (1 + a * below[child]) * cmath.rect(1, theta))
            below[child] = np.zeros(0, dtype=np.complex128)
            start += angle
        below[node] = np.concatenate(parts)
    return out


def place(parent: npt.NDArray[np.int64], frame: FloatArray) -> ComplexArray:
    """Disk positions seen from the root. Forward for the root is the positive real axis."""
    z = np.zeros(len(parent), dtype=np.complex128)
    heading = np.zeros(len(parent))
    for i in range(1, len(parent)):
        p = int(parent[i])
        r, theta = float(frame[i, 0]), float(frame[i, 1])
        here = complex(z[p])
        z[i] = mobius(here, cmath.rect(math.tanh(r / 2), heading[p] + theta))
        # The child's forward axis continues the edge: away from the parent as seen from the child.
        heading[i] = cmath.phase(-mobius(-complex(z[i]), here))
    return z


def quality(h: Hierarchy, z: ComplexArray) -> dict[str, float]:
    """The same measures the benchmark uses, for the drawn positions."""
    points = np.stack([z.real, z.imag], axis=1)
    pairs = sample_pairs(h, 10_000, 1234)
    measured = pair_distance(points, pairs, "poincare")
    return {
        "map": round(float(average_precision(h, points, "poincare").mean()), 4),
        "tree_distortion": round(distortion(measured, tree_distance(h, pairs), rescale=True), 4),
    }


def vectors(count: int = 40) -> dict[str, Any]:
    """Reference values that keep the browser's geometry in step with this module."""
    gen = rng(7)
    radius, angle = np.sqrt(gen.random((2, count))) * 0.98, gen.uniform(-math.pi, math.pi, (2, count))
    a, b = (radius * np.exp(1j * angle)).tolist()
    pairs = np.arange(2 * count).reshape(2, count).T
    points = np.array([[z.real, z.imag] for z in [*a, *b]])
    tree, irregular = balanced(3, 3), catalogue(120)
    short = grow.grow(irregular.parent, steps=60)
    frame = frames(tree)
    placed = place(tree.parent, frame)
    return {
        "a": [[z.real, z.imag] for z in a],
        "z": [[z.real, z.imag] for z in b],
        "mobius": [[w.real, w.imag] for w in (mobius(p, q) for p, q in zip(a, b, strict=True))],
        "distance": pair_distance(points, pairs, "poincare").tolist(),
        "tree": {
            "parent": tree.parent.tolist(),
            "r": frame[:, 0].tolist(),
            "theta": frame[:, 1].tolist(),
            "x": placed.real.tolist(),
            "y": placed.imag.tolist(),
        },
        "irregular": {
            "parent": irregular.parent.tolist(),
            "r": frames(irregular)[:, 0].tolist(),
            "theta": frames(irregular)[:, 1].tolist(),
        },
        "grown": {
            "parent": irregular.parent.tolist(),
            "steps": 60,
            "sprout": grow.digest(grow.sprout(irregular.parent, grow.DIM, grow.SEED).T),
            "digest": grow.digest(short),
            "map": float(average_precision(irregular, short, "poincare").mean()),
            "file": grow.pack(irregular.parent, "own", "0" * 16, steps=60)[0].hex(),
        },
    }
