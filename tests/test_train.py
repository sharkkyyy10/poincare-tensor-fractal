from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from ptf.cli import app
from ptf.datasets import balanced, from_parents
from ptf.eval import average_precision
from ptf.train import (
    GEOMETRIES,
    Run,
    TrainConfig,
    load_run,
    ranking_gradient,
    ranking_loss,
    save_run,
    train,
)


def test_small_balanced_tree_reaches_map_090_within_100_epochs() -> None:
    h = balanced(4, 4)
    table = train(h, TrainConfig(dim=5, epochs=100, seed=1234))
    assert np.linalg.norm(table, axis=1).max() < 1
    quality = average_precision(h, table, "poincare").mean()
    assert quality >= 0.9
    flat = train(h, TrainConfig(geometry="euclidean", dim=5, epochs=100, seed=1234))
    assert average_precision(h, flat, "euclidean").mean() < quality


@pytest.mark.parametrize("name", ["poincare", "euclidean"])
def test_closed_form_gradient_matches_autograd(name: str) -> None:
    geometry = GEOMETRIES[name]
    points = torch.from_numpy(np.random.default_rng(3).uniform(-0.55, 0.55, size=(40, 6, 3)))
    points[0, 3] = points[0, 0]
    invalid = torch.zeros(40, 5, dtype=torch.bool)
    invalid[0, 2] = invalid[5, 1] = True
    leaf = points.clone().requires_grad_(True)
    ranking_loss(geometry, leaf[:, 0], leaf[:, 1:], invalid).backward()
    closed = ranking_gradient(geometry, points[:, 0], points[:, 1:], invalid)
    assert leaf.grad is not None
    assert torch.allclose(closed, leaf.grad, rtol=1e-9, atol=1e-12)


def test_training_is_deterministic_and_seeded() -> None:
    h = balanced(3, 3)
    config = TrainConfig(dim=3, epochs=5)
    assert np.array_equal(train(h, config), train(h, config))
    assert not np.array_equal(train(h, config), train(h, TrainConfig(dim=3, epochs=5, seed=1)))


def test_average_precision_matches_a_direct_computation() -> None:
    h = balanced(3, 3)
    table = np.random.default_rng(5).uniform(-0.5, 0.5, size=(len(h), 3))
    expected = []
    for u in range(1, len(h)):
        d = 2 * ((table[u] - table) ** 2).sum(1) / ((1 - (table[u] ** 2).sum()) * (1 - (table**2).sum(1)))
        order = [v for v in np.argsort(d, kind="stable") if v != u]
        hits, precisions = 0, []
        for rank, v in enumerate(order, start=1):
            if h.ancestor_mask[u, v]:
                hits += 1
                precisions.append(hits / rank)
        expected.append(np.mean(precisions))
    assert np.allclose(average_precision(h, table, "poincare", chunk=7), expected)


def test_ties_count_against_the_embedding() -> None:
    h = from_parents("chain", ["a", "b", "c"], [-1, 0, 1])
    collapsed = np.zeros((3, 2))
    assert np.allclose(average_precision(h, collapsed, "poincare"), [0.5, 1.0])
    with pytest.raises(ValueError, match="non-finite"):
        average_precision(h, np.full((3, 2), np.nan), "poincare")


def test_hierarchy_rejects_malformed_parents() -> None:
    with pytest.raises(ValueError, match="root"):
        from_parents("two roots", ["a", "b"], [-1, -1])
    with pytest.raises(ValueError, match="cycle"):
        from_parents("cycle", ["a", "b", "c"], [-1, 2, 1])


def test_train_command_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "run.pt"
    args = ["train", "--dataset", "nope", "--out", str(out)]
    assert CliRunner().invoke(app, args).exit_code != 0
    h = balanced(2, 2)
    config = TrainConfig(dim=2, epochs=2)
    table = train(h, config)
    save_run(out, Run("balanced", h.fingerprint, config, table))
    again = load_run(out)
    assert (again.dataset, again.fingerprint, again.config) == ("balanced", h.fingerprint, config)
    assert np.array_equal(table, again.table)
    assert (
        CliRunner()
        .invoke(app, ["train", "--dataset", "balanced", "--seed", "-1", "--out", str(out)])
        .exit_code
        == 2
    )
