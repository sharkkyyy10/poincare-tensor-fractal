"""Hierarchy embeddings by (Riemannian) stochastic gradient descent on the Poincaré loss.

Positives are the transitive closure. For a node ``u``, an ancestor ``v`` and sampled non-ancestors ``N``::

    loss = -log( exp(-d(u, v)) / (exp(-d(u, v)) + sum_{w in N} exp(-d(u, w))) )
"""

from __future__ import annotations

import pickle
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
    def chart(x: Tensor) -> Tensor:
        """Coordinates in which tables are stored and factored."""
        ...

    @staticmethod
    def unchart(v: Tensor) -> Tensor:
        """Inverse of :meth:`chart`; any input is a valid point."""
        ...

    @staticmethod
    def distance(u: Tensor, v: Tensor) -> Tensor: ...

    @staticmethod
    def distance_and_gradients(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]: ...

    @staticmethod
    def rescale(theta: Tensor, grad: Tensor) -> Tensor: ...

    @staticmethod
    def project(x: Tensor) -> Tensor: ...


GEOMETRIES: dict[str, Geometry] = {"poincare": Poincare(), "euclidean": Euclidean()}


def default_rate(geometry: str, dim: int, mean_depth: float) -> float:
    """Learning rate from sweeps on four hierarchies.

    A node is updated once per ancestor and epoch, so the best rate is inversely proportional to the mean
    depth. In the ball the factor is 1 everywhere; flat space needs 3, and 20 from dimension 20 on.
    """
    factor = 1.0 if geometry == "poincare" else 20.0 if dim >= 20 else 3.0
    return factor / max(mean_depth, 1.0)


@dataclass(frozen=True)
class TrainConfig:
    """Training settings. ``lr=None`` picks :func:`default_rate`."""

    geometry: str = "poincare"
    dim: int = 10
    epochs: int = 100
    lr: float | None = None
    batch: int = 64
    negatives: int = 10
    burn_in: int = 20
    burn_in_factor: float = 0.1
    final_factor: float = 0.1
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


def learning_rate(config: TrainConfig, full: float, epoch: int) -> float:
    """Low during burn-in, then falling linearly from the full rate to ``final_factor`` of it."""
    if epoch < config.burn_in:
        return full * config.burn_in_factor
    progress = (epoch - config.burn_in) / max(1, config.epochs - config.burn_in)
    return full * (1.0 - (1.0 - config.final_factor) * progress)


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
    rate = default_rate(config.geometry, config.dim, float(np.mean(h.depth)))
    full = rate if config.lr is None else config.lr
    gen = rng(config.seed)
    table = torch.from_numpy(gen.uniform(-1e-3, 1e-3, size=(len(h), config.dim)))
    pairs = torch.from_numpy(h.closure)
    excluded = torch.from_numpy(h.ancestor_mask | np.eye(len(h), dtype=np.bool_))
    for epoch in range(config.epochs):
        lr = learning_rate(config, full, epoch)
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


def to_chart(geometry: str, table: FloatArray) -> FloatArray:
    """Storage coordinates of a table: tangent vectors at the origin for the ball, unchanged when flat."""
    return np.asarray(GEOMETRIES[geometry].chart(torch.from_numpy(table)).numpy(), dtype=np.float64)


def from_chart(geometry: str, coordinates: FloatArray) -> FloatArray:
    """Points described by storage coordinates."""
    return np.asarray(GEOMETRIES[geometry].unchart(torch.from_numpy(coordinates)).numpy(), dtype=np.float64)


@dataclass(frozen=True)
class Run:
    """An uncompressed embedding, tied by its fingerprint to the exact tree it was trained on."""

    dataset: str
    fingerprint: str
    config: TrainConfig
    table: FloatArray


def save_run(path: Path, run: Run) -> None:
    """Store an uncompressed embedding with everything needed to evaluate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"dataset": run.dataset, "fingerprint": run.fingerprint, "config": asdict(run.config)}
    torch.save({**content, "table": torch.from_numpy(run.table)}, path)


def load_run(path: Path) -> Run:
    """Read a file written by :func:`save_run`; only tensors and plain values are unpickled."""
    try:
        raw = torch.load(path, weights_only=True)
        config = TrainConfig(**raw["config"])
        return Run(raw["dataset"], raw["fingerprint"], config, raw["table"].numpy())
    except (pickle.UnpicklingError, RuntimeError, EOFError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("not a run written by this version of `ptf train`") from error
