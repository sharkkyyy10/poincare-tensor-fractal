import itertools

import numpy as np
import pytest

from ptf import tt
from ptf.datasets import balanced
from ptf.eval import average_precision
from ptf.rng import rng
from ptf.train import TrainConfig, from_chart, to_chart, train
from ptf.tune import TuneConfig, tune


@pytest.mark.parametrize("n", [1, 2, 7, 341, 630, 2000, 2104, 5461])
def test_row_shape_covers_the_rows_with_little_waste(n: int) -> None:
    a, b, c = tt.row_shape(n)
    assert a <= b <= c
    assert n <= a * b * c < n + 12 * (n ** (1 / 3)) ** 2


def test_full_rank_tt_svd_is_exact() -> None:
    table = rng(1).normal(size=(341, 10))
    cores = tt.tt_svd(tt.tensorize(table), max_rank=10_000)
    assert np.abs(tt.contract(cores, 341) - table).max() < 1e-6
    assert np.abs(tt.contract(tt.balance(cores), 341) - table).max() < 1e-6


def test_error_decreases_monotonically_with_rank() -> None:
    table = rng(2).normal(size=(341, 10))
    errors = [tt.relative_error(table, tt.tt_svd(tt.tensorize(table), r)) for r in (1, 2, 4, 8, 16, 32, 64)]
    assert all(b < a for a, b in itertools.pairwise(errors))


def test_low_rank_tables_are_found_exactly() -> None:
    gen = rng(3)
    a, b, c = tt.row_shape(341)
    cores = [gen.normal(size=s) for s in ((1, a, 2), (2, b, 3), (3, c, 2), (2, 10, 1))]
    table = tt.contract(cores, a * b * c)
    found = tt.tt_svd(tt.tensorize(table), 16)
    assert [core.shape for core in found] == [core.shape for core in cores]
    assert tt.relative_error(table, found) < 1e-12


def test_als_never_increases_the_error() -> None:
    table = rng(4).normal(size=(341, 10))
    tensor = tt.tensorize(table)
    cores = tt.tt_svd(tensor, 4)
    errors = [tt.relative_error(table, cores)]
    for _ in range(4):
        cores = tt.als(tensor, cores, rows=341, sweeps=1)
        errors.append(tt.relative_error(table, cores))
    assert errors[-1] < errors[0]
    assert all(b <= a + 1e-9 for a, b in itertools.pairwise(errors))


@pytest.mark.parametrize("geometry", ["poincare", "euclidean"])
def test_charts_round_trip_and_stay_inside(geometry: str) -> None:
    points = rng(5).uniform(-0.4, 0.4, size=(50, 4))
    assert np.allclose(from_chart(geometry, to_chart(geometry, points)), points, atol=1e-12)
    far = from_chart("poincare", rng(6).normal(size=(50, 4)) * 1e3)
    assert np.linalg.norm(far, axis=1).max() < 1


def test_tuning_recovers_what_truncation_loses() -> None:
    h = balanced(4, 4)
    table = train(h, TrainConfig(dim=5, epochs=40))
    coordinates = to_chart("poincare", table)
    cores = tt.balance(tt.tt_svd(tt.tensorize(coordinates), 4))
    config = TuneConfig(steps=200)
    tuned = tune(h, cores, "poincare", config)

    def quality(parts: list[np.ndarray]) -> float:
        points = from_chart("poincare", tt.contract(parts, len(h)))
        return float(average_precision(h, points, "poincare").mean())

    assert quality(tuned) > quality(cores) + 0.2
    again = tune(h, cores, "poincare", config)
    assert all(np.array_equal(a, b) for a, b in zip(tuned, again, strict=True))
