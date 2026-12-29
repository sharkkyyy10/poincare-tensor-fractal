"""Flat space as a training geometry: the baseline that shares the loss, sampler and schedule."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor


class Euclidean:
    """Ordinary Euclidean space."""

    name = "euclidean"

    @staticmethod
    def chart(x: Tensor) -> Tensor:
        return x

    @staticmethod
    def unchart(v: Tensor) -> Tensor:
        return v

    @staticmethod
    def distance(u: Tensor, v: Tensor) -> Tensor:
        return cast(Tensor, torch.linalg.vector_norm(u - v, dim=-1))

    @staticmethod
    def distance_and_gradients(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        diff = u - v
        d = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
        unit = torch.where(d > 0, diff / d, 0.0)
        return d.squeeze(-1), unit, -unit

    @staticmethod
    def rescale(theta: Tensor, grad: Tensor) -> Tensor:
        return grad

    @staticmethod
    def project(x: Tensor) -> Tensor:
        return x
