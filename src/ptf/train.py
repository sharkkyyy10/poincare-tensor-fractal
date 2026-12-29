"""Hierarchy embeddings by (Riemannian) stochastic gradient descent on the Poincaré loss.

Positives are the transitive closure. For a node ``u``, an ancestor ``v`` and sampled non-ancestors ``N``::

    loss = -log( exp(-d(u, v)) / (exp(-d(u, v)) + sum_{w in N} exp(-d(u, w))) )
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ptf.datasets import Hierarchy
from ptf.euclid import Euclidean
from ptf.hyperbolic import Poincare
from ptf.rng import rng

FloatArray = npt.NDArray[np.float64]


class Geometry(Protocol):
    """What the trainer needs to know about a space."""

    name: str

    @staticmethod
    def distance(u: Tensor, v: Tensor) -> Tensor: ...

    @staticmethod
    def distance_and_gradients(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]: ...

    @staticmethod
    def rescale(theta: Tensor, grad: Tensor) -> Tensor: ...

    @staticmethod
    def project(x: Tensor) -> Tensor: ...


GEOMETRIES: dict[str, Geometry] = {"poincare": Poincare(), "euclidean": Euclidean()}
# Chosen by a sweep over {0.03, 0.1, 0.3, 1, 3} on a balanced tree; both geometries peak at the same rate.
LEARNING_RATE = {"poincare": 0.3, "euclidean": 0.3}


@dataclass(frozen=True)
class TrainConfig:
    """Training settings. ``lr=None`` picks the tuned rate of the geometry."""

    geometry: str = "poincare"
    dim: int = 10
    epochs: int = 300
    lr: float | None = None
    batch: int = 64
    negatives: int = 10
    burn_in: int = 20
    burn_in_factor: float = 0.1
    seed: int = 1234


def ranking_loss(geometry: Geometry, u: Tensor, others: Tensor, invalid: Tensor) -> Tensor:
    """Summed loss; ``others[:, 0]`` is the ancestor and ``invalid`` masks accidental positives."""
    scores = -geometry.distance(u.unsqueeze(1), others)
    scores = scores.masked_fill(invalid, -torch.inf)
    return (torch.logsumexp(scores, dim=1) - scores[:, 0]).sum()


def ranking_gradient(geometry: Geometry, u: Tensor, others: Tensor, invalid: Tensor) -> Tensor:
    """Closed-form gradient of :func:`ranking_loss` for ``[u, others...]``, shape ``(batch, 1 + k, dim)``.

    The loss falls by ``softmax(-d)`` per unit of each distance, plus one for the ancestor's own distance.
    """
    d, in_u, in_others = geometry.distance_and_gradients(u.unsqueeze(1), others)
    weight = -torch.softmax((-d).masked_fill(invalid, -torch.inf), dim=1)
    weight[:, 0] += 1.0
    weight = weight.unsqueeze(-1)
    return torch.cat([(weight * in_u).sum(1, keepdim=True), weight * in_others], dim=1)


@contextmanager
def single_thread() -> Iterator[None]:
    """Run small-tensor code on one thread: faster here, and free of thread-count effects on rounding."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


@single_thread()
def train(h: Hierarchy, config: TrainConfig) -> FloatArray:
    """Embed ``h``; returns an ``(n, dim)`` table. The same config always gives the same table."""
    geometry = GEOMETRIES[config.geometry]
    lr_full = LEARNING_RATE[config.geometry] if config.lr is None else config.lr
    gen = rng(config.seed)
    table = torch.from_numpy(gen.uniform(-1e-3, 1e-3, size=(len(h), config.dim)))
    pairs = torch.from_numpy(h.closure)
    excluded = torch.from_numpy(h.ancestor_mask | np.eye(len(h), dtype=np.bool_))
    for epoch in range(config.epochs):
        lr = lr_full * (config.burn_in_factor if epoch < config.burn_in else 1.0)
        order = torch.from_numpy(gen.permutation(len(pairs)))
        negatives = torch.from_numpy(gen.integers(0, len(h), size=(len(pairs), config.negatives)))
        for start in range(0, len(pairs), config.batch):
            rows = order[start : start + config.batch]
            u, v = pairs[rows, 0], pairs[rows, 1]
            sampled = negatives[start : start + config.batch]
            index = torch.cat([u.unsqueeze(1), v.unsqueeze(1), sampled], dim=1)
            invalid = torch.cat(
                [torch.zeros(len(u), 1, dtype=torch.bool), excluded[u.unsqueeze(1), sampled]], dim=1
            )
            points = table[index]
            grad = ranking_gradient(geometry, points[:, 0], points[:, 1:], invalid)
            flat = index.reshape(-1)
            step = geometry.rescale(points, grad).reshape(-1, config.dim)
            table.index_add_(0, flat, step, alpha=-lr)
            table[flat] = geometry.project(table[flat])
    return np.asarray(table.numpy(), dtype=np.float64)


def save_run(path: Path, dataset: str, config: TrainConfig, table: FloatArray) -> None:
    """Store an uncompressed embedding with everything needed to evaluate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"dataset": dataset, "config": asdict(config), "table": torch.from_numpy(table)}, path)


def load_run(path: Path) -> tuple[str, TrainConfig, FloatArray]:
    """Read a file written by :func:`save_run`; only tensors and plain values are unpickled."""
    raw = torch.load(path, weights_only=True)
    return raw["dataset"], TrainConfig(**raw["config"]), raw["table"].numpy()
