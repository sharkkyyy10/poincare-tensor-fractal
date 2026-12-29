"""Poincaré-ball geometry: distance, Riemannian updates and the Möbius maps the browser uses.

All functions take ``torch`` tensors whose last axis holds the coordinates, and broadcast over the rest.
"""

from __future__ import annotations

import torch
from torch import Tensor

EPS = 1e-5
MAX_NORM = 1.0 - EPS
_TINY = 1e-15


def arcosh1p(x: Tensor) -> Tensor:
    """``arcosh(1 + x)`` for ``x >= 0`` without the cancellation of the textbook formula near zero.

    The derivative is infinite at zero, where coincident points have no direction to move in; the ``where``
    pair gives them a zero gradient instead of a NaN.
    """
    positive = x > 0
    safe = torch.where(positive, x, 1.0)
    return torch.where(positive, torch.log1p(safe + torch.sqrt(safe * (safe + 2.0))), 0.0)


def distance(u: Tensor, v: Tensor) -> Tensor:
    """Poincaré distance ``arcosh(1 + 2|u-v|^2 / ((1-|u|^2)(1-|v|^2)))``."""
    gap = ((u - v) ** 2).sum(-1)
    conformal = (1.0 - (u**2).sum(-1)) * (1.0 - (v**2).sum(-1))
    return arcosh1p(2.0 * gap / conformal)


def project(x: Tensor) -> Tensor:
    """Pull points at or beyond the rim back to norm ``1 - EPS``; leave the others untouched."""
    norm = x.norm(dim=-1, keepdim=True)
    return torch.where(norm > MAX_NORM, x * (MAX_NORM / norm.clamp_min(_TINY)) * (1.0 - 1e-12), x)


def riemannian_gradient(theta: Tensor, grad: Tensor) -> Tensor:
    """Rescale a Euclidean gradient by the inverse metric ``((1-|theta|^2)^2)/4``."""
    return grad * ((1.0 - (theta**2).sum(-1, keepdim=True)) ** 2 / 4.0)


def mobius_add(a: Tensor, x: Tensor) -> Tensor:
    """Möbius addition: the isometry that carries the origin to ``a``, applied to ``x``."""
    ax = (a * x).sum(-1, keepdim=True)
    aa = (a * a).sum(-1, keepdim=True)
    xx = (x * x).sum(-1, keepdim=True)
    top = (1.0 + 2.0 * ax + xx) * a + (1.0 - aa) * x
    return top / (1.0 + 2.0 * ax + aa * xx)


def exp_map(x: Tensor, v: Tensor) -> Tensor:
    """Follow the geodesic from ``x`` with initial velocity ``v`` for unit time."""
    norm = v.norm(dim=-1, keepdim=True).clamp_min(_TINY)
    conformal = 2.0 / (1.0 - (x * x).sum(-1, keepdim=True))
    return mobius_add(x, torch.tanh(conformal * norm / 2.0) * v / norm)


def log_map(x: Tensor, y: Tensor) -> Tensor:
    """Inverse of :func:`exp_map`: the velocity at ``x`` whose geodesic reaches ``y``."""
    w = mobius_add(-x, y)
    norm = (w * w).sum(-1, keepdim=True).sqrt().clamp_min(_TINY)
    shrink = 1.0 - (x * x).sum(-1, keepdim=True)
    return torch.atanh(norm.clamp_max(1.0 - 1e-16)) * shrink * w / norm


def distance_and_gradients(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``d(u, v)`` with its Euclidean gradients in ``u`` and ``v`` (zero where the points coincide).

    With ``a = 1-|u|^2``, ``b = 1-|v|^2`` and ``x = 2|u-v|^2/(ab)``, ``dd = dx / sqrt(x(x+2))`` and
    ``dx/du = 4(u-v)/(ab) + 2xu/a``.
    """
    diff = u - v
    a = 1.0 - (u * u).sum(-1, keepdim=True)
    b = 1.0 - (v * v).sum(-1, keepdim=True)
    scale = 2.0 / (a * b)
    x = scale * (diff * diff).sum(-1, keepdim=True)
    root = torch.sqrt(x * (x + 2.0))
    inverse = torch.where(x > 0, 1.0 / root, 0.0)
    pull = 2.0 * scale * inverse * diff
    twist = 2.0 * x * inverse
    return torch.log1p(x + root).squeeze(-1), pull + twist / a * u, twist / b * v - pull


def to_tangent(x: Tensor) -> Tensor:
    """Log map at the origin: ball points become vectors whose length is half their distance from it."""
    norm = (x * x).sum(-1, keepdim=True).sqrt().clamp_min(_TINY)
    return torch.atanh(norm.clamp_max(MAX_NORM)) * x / norm


def from_tangent(v: Tensor) -> Tensor:
    """Exponential map at the origin, stopped at the projection radius: always strictly inside the ball."""
    norm = ((v * v).sum(-1, keepdim=True) + _TINY**2).sqrt()
    return torch.tanh(norm).clamp_max(MAX_NORM) * v / norm


class Poincare:
    """The Poincaré ball as a training geometry."""

    name = "poincare"

    @staticmethod
    def chart(x: Tensor) -> Tensor:
        return to_tangent(x)

    @staticmethod
    def unchart(v: Tensor) -> Tensor:
        return from_tangent(v)

    @staticmethod
    def distance(u: Tensor, v: Tensor) -> Tensor:
        return distance(u, v)

    @staticmethod
    def distance_and_gradients(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return distance_and_gradients(u, v)

    @staticmethod
    def rescale(theta: Tensor, grad: Tensor) -> Tensor:
        return riemannian_gradient(theta, grad)

    @staticmethod
    def project(x: Tensor) -> Tensor:
        return project(x)
