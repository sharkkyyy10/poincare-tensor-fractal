import math

import numpy as np
import torch
from hypothesis import given
from hypothesis import strategies as st

from ptf import hyperbolic as hyp
from ptf.rng import rng


def ball(seed: int, n: int, dim: int = 3, radius: float = 0.999) -> torch.Tensor:
    gen = rng(seed)
    x = gen.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return torch.from_numpy(x * radius * gen.random((n, 1)))


def test_distance_is_a_metric_on_samples() -> None:
    a, b, c = ball(1, 2000), ball(2, 2000), ball(3, 2000)
    ab, bc, ac = hyp.distance(a, b), hyp.distance(b, c), hyp.distance(a, c)
    assert torch.equal(ab, hyp.distance(b, a))
    assert torch.all(ab > 0)
    assert torch.all(hyp.distance(a, a) == 0)
    assert torch.all(ac <= ab + bc + 1e-9)


def test_distance_from_the_origin_matches_the_closed_form() -> None:
    for r in (1e-9, 1e-4, 0.1, 0.5, 0.9, 0.99999):
        x = torch.tensor([r, 0.0], dtype=torch.float64)
        expected = 2 * math.atanh(r)
        assert math.isclose(
            float(hyp.distance(torch.zeros(2, dtype=torch.float64), x)), expected, rel_tol=1e-9
        )


def test_distance_gradient_is_finite_for_coincident_points() -> None:
    x = torch.full((1, 3), 0.2, dtype=torch.float64, requires_grad=True)
    hyp.distance(x, x.detach().clone()).sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.zeros_like(x))


@given(
    st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=1, max_size=8),
)
def test_projection_keeps_every_point_strictly_inside(coords: list[float]) -> None:
    x = torch.tensor([coords], dtype=torch.float64)
    y = hyp.project(x)
    assert float(y.norm()) <= hyp.MAX_NORM < 1
    if float(x.norm()) <= hyp.MAX_NORM:
        assert torch.equal(x, y)


def test_riemannian_gradient_scale() -> None:
    theta = torch.tensor([[0.6, 0.0]], dtype=torch.float64)
    grad = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    assert torch.allclose(hyp.riemannian_gradient(theta, grad), grad * 0.64**2 / 4)


def test_mobius_translation_is_an_isometry_with_an_inverse() -> None:
    a, x, y = ball(4, 500, radius=0.95), ball(5, 500, radius=0.95), ball(6, 500, radius=0.95)
    moved = hyp.distance(hyp.mobius_add(a, x), hyp.mobius_add(a, y))
    assert torch.allclose(moved, hyp.distance(x, y), rtol=1e-8)
    assert torch.allclose(hyp.mobius_add(-a, hyp.mobius_add(a, x)), x, atol=1e-9)
    assert torch.allclose(hyp.mobius_add(a, torch.zeros_like(a)), a)


def test_exponential_map_inverts_and_has_the_right_length() -> None:
    x, y = ball(7, 500, radius=0.9), ball(8, 500, radius=0.9)
    v = hyp.log_map(x, y)
    assert torch.allclose(hyp.exp_map(x, v), y, atol=1e-9)
    length = 2 / (1 - (x * x).sum(-1)) * v.norm(dim=-1)
    assert torch.allclose(length, hyp.distance(x, y), rtol=1e-8)
