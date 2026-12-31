import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ptf import bench, succinct
from ptf.cli import app
from ptf.datasets import animals, balanced, catalogue
from ptf.eval import distortion, sample_pairs, tree_distance
from ptf.train import Run, TrainConfig, save_run, train


def test_tree_distance_matches_a_breadth_first_walk() -> None:
    h = catalogue(nodes=60)
    neighbours = [set(c) for c in h.children()]
    for i in range(1, len(h)):
        neighbours[i].add(int(h.parent[i]))
    for start in (0, 7, 59):
        seen = {start: 0}
        frontier = [start]
        while frontier:
            nxt = [w for v in frontier for w in neighbours[v] if w not in seen]
            seen.update({w: seen[v] + 1 for v in frontier for w in neighbours[v] if w not in seen})
            frontier = nxt
        pairs = np.array([(start, v) for v in range(len(h))])
        assert tree_distance(h, pairs).tolist() == [seen[v] for v in range(len(h))]


def test_sampled_pairs_are_distinct_nodes() -> None:
    pairs = sample_pairs(balanced(2, 2), 5000, 1)
    assert (pairs[:, 0] != pairs[:, 1]).all()
    assert set(np.unique(pairs)) == set(range(7))


def test_distortion() -> None:
    true = np.array([1.0, 2.0, 4.0])
    assert distortion(true * 1.5, true) == pytest.approx(0.5)
    assert distortion(true * 1.5, true, rescale=True) == pytest.approx(0)
    noisy = true * np.array([1.0, 1.3, 0.8])
    best = min(float(np.abs(noisy / true / s - 1).mean()) for s in np.linspace(0.5, 2, 3001))
    assert distortion(noisy, true, rescale=True) == pytest.approx(best, abs=1e-3)


@pytest.mark.parametrize("h", [animals(), balanced(3, 4), balanced(1, 5), balanced(2, 0)], ids=len)
def test_parentheses_store_the_tree_in_two_bits_per_node(h) -> None:  # type: ignore[no-untyped-def]
    data = succinct.encode(h.parent)
    assert len(data) == 4 + (2 * len(h) + 7) // 8
    assert np.array_equal(succinct.decode(data), h.parent)


def test_shuffling_ids_keeps_the_tree() -> None:
    h = balanced(3, 3)
    twin, order = bench.shuffled(h, 5)
    assert not np.array_equal(order, np.arange(len(h)))
    names = {(h.labels[u], h.labels[a]) for u, a in h.closure}
    assert {(twin.labels[u], twin.labels[a]) for u, a in twin.closure} == names
    assert {(twin.labels[u], twin.labels[a]) for u, a in np.argwhere(twin.ancestor_mask)} == names


def test_quick_bench_is_reproducible_and_complete(tmp_path: Path) -> None:
    first = bench.run(True, tmp_path / "a" / "mbb.json", "test", workers=1)
    second = bench.run(True, tmp_path / "b" / "mbb.json", "test", workers=2)
    assert first == second
    methods = [r["method"] for r in first["runs"]]
    assert methods[0] == "ours"
    assert {"baseline:euclid_tt", "baseline:parentheses"} <= set(methods)
    frontier = json.loads((tmp_path / "a" / "frontier.json").read_text())
    kinds = {row["kind"] for row in frontier["rows"]}
    tables = {"table", "table_tuned", "table_grown"}
    trains = {"tt", "tt_svd", "tt_shuffled", "tt_grown"}
    assert kinds == tables | trains | {"grown", "parentheses", "id_order"}


def test_eval_command_reads_a_compressed_file(tmp_path: Path) -> None:
    config = TrainConfig(dim=3, epochs=1)
    h = bench.datasets.modules()
    save_run(tmp_path / "run.pt", Run("modules", h.fingerprint, config, train(h, config)))
    out = tmp_path / "run.ptf"
    run = CliRunner().invoke(app, ["compress", str(tmp_path / "run.pt"), "--tt-rank", "0", "--out", str(out)])
    assert run.exit_code == 0, run.output
    result = CliRunner().invoke(app, ["eval", str(out)])
    assert result.exit_code == 0, result.output
    assert "MAP" in result.output
    data = bytearray(out.read_bytes())
    data[12] ^= 1
    out.write_bytes(bytes(data))
    changed = CliRunner().invoke(app, ["eval", str(out)])
    assert changed.exit_code != 0
    assert "different" in changed.output
