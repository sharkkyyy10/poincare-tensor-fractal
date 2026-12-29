"""Train tensor-train cores on the hierarchy loss itself.

TT-SVD minimises squared error in the table, which is not what the hierarchy needs: at low rank it scatters
points that a small, well-chosen movement would keep in order. Starting from the TT-SVD cores, a short run of
Adam on the same loss that trained the table lets the low-rank format choose its own embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ptf.datasets import Hierarchy
from ptf.rng import rng
from ptf.train import GEOMETRIES, ranking_loss, single_thread
from ptf.tt import FloatArray


@dataclass(frozen=True)
class TuneConfig:
    """Settings of the core training."""

    steps: int = 1500
    lr: float = 0.01
    batch: int = 512
    negatives: int = 20
    seed: int = 1234


def _contract(cores: list[Tensor]) -> Tensor:
    out = cores[0]
    for core in cores[1:]:
        out = torch.tensordot(out, core, dims=([-1], [0]))
    return out.reshape(-1, cores[-1].shape[1])


@single_thread()
def tune(h: Hierarchy, cores: list[FloatArray], geometry: str, config: TuneConfig) -> list[FloatArray]:
    """Return retrained cores of the same shapes. The contracted table is read in the geometry's chart."""
    space = GEOMETRIES[geometry]
    leaves = [torch.tensor(core, dtype=torch.float32, requires_grad=True) for core in cores]
    optimizer = torch.optim.Adam(leaves, lr=config.lr)
    pairs = torch.from_numpy(h.closure)
    excluded = torch.from_numpy(h.ancestor_mask | np.eye(len(h), dtype=np.bool_))
    gen = rng(config.seed)
    never = torch.zeros(config.batch, 1, dtype=torch.bool)
    for step in range(config.steps):
        for group in optimizer.param_groups:
            group["lr"] = config.lr * (1.0 - 0.95 * step / config.steps)
        chosen = pairs[torch.from_numpy(gen.integers(0, len(pairs), config.batch))]
        sampled = torch.from_numpy(gen.integers(0, len(h), (config.batch, config.negatives)))
        invalid = torch.cat([never, excluded[chosen[:, :1], sampled]], dim=1)
        points = space.unchart(_contract(leaves))[torch.cat([chosen, sampled], dim=1)]
        loss = ranking_loss(space, points[:, 0], points[:, 1:], invalid) / config.batch
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    return [np.asarray(leaf.detach().numpy(), dtype=np.float64) for leaf in leaves]
