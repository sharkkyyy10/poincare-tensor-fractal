"""Grown tables must be the same everywhere, to the last bit, and no file may hurt the reader."""

import ast
import contextlib
import struct
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from ptf import grow, succinct
from ptf.cli import app
from ptf.datasets import animals, balanced, catalogue, load
from ptf.eval import average_precision

ROOT = Path(__file__).parents[1]
# Pinned on Linux x64. Any platform or library that rounds differently fails here.
PINNED = {
    "animals": "30beab43d15b023e",
}


def test_the_table_is_the_pinned_one_on_every_platform() -> None:
    data = (ROOT / "site/public/data/animals.ptf").read_bytes()
    seed = grow.unpack(data)
    h = animals()
    assert seed.check == PINNED["animals"]
    assert len(data) == 566
    assert np.array_equal(seed.parent, h.parent)
    assert h.fingerprint.startswith(seed.fingerprint)
    table = seed.points()  # raises when a single bit differs
    assert average_precision(h, table, "poincare").mean() > 0.97


def test_only_exactly_rounded_operations_are_used() -> None:
    tree = ast.parse((ROOT / "src/ptf/grow.py").read_text(encoding="utf-8"))
    called = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    inexact = {"exp", "log", "log1p", "expm1", "tanh", "arctanh", "cosh", "arccosh", "sin", "cos", "power"}
    # Library sums may add in any order, which changes the last bits.
    reordered = {"sum", "mean", "dot", "einsum", "matmul", "tensordot", "norm"}
    assert not called & (inexact | reordered)


def test_growth_starts_at_the_parent_and_stays_inside_the_ball() -> None:
    chain = np.arange(-1, 60)
    seedling = grow.sprout(chain, 4, 7)
    assert not seedling[:, 0].any()
    for table in (seedling.T, grow.grow(chain, 4, 30, 7)):
        assert np.isfinite(table).all()
        assert np.linalg.norm(table, axis=1).max() < 1


def test_growth_learns_the_hierarchy() -> None:
    h = balanced(3, 4)
    before = average_precision(h, grow.grow(h.parent, steps=0), "poincare").mean()
    after = average_precision(h, grow.grow(h.parent, steps=300), "poincare").mean()
    assert after > 0.95 > before + 0.1


def test_files_round_trip_and_detect_a_wrong_table() -> None:
    h = catalogue(60)
    data, table = grow.pack(h.parent, "catalogue", h.fingerprint, dim=3, steps=20, seed=9)
    seed = grow.unpack(data)
    assert (seed.dataset, seed.nodes, seed.dim, seed.steps, seed.seed) == ("catalogue", 60, 3, 20, 9)
    assert np.array_equal(seed.points(), table)
    with pytest.raises(ValueError, match="differs"):
        grow.unpack(data[:8] + bytes([10]) + data[9:]).points()


def test_a_small_file_cannot_ask_for_endless_work() -> None:
    chain = succinct.encode(np.arange(-1, 20_000))
    head = grow.MAGIC + struct.pack("<BBHI", 1, 10, 100, 0) + bytes(17)
    with pytest.raises(ValueError, match="too deep"):
        grow.unpack(head + chain)
    with pytest.raises(ValueError, match="steps"):
        grow.pack(np.array([-1, 0]), "x", "0" * 16, steps=60_000)


@pytest.mark.parametrize(
    "bits",
    ["0110", "1001", "1100 1", "1110", "1010", "1100 0000 0"],
    ids=["closes first", "two roots", "stray", "open", "roots", "too long"],
)
def test_malformed_trees_are_rejected(bits: str) -> None:
    digits = np.array([int(b) for b in bits.replace(" ", "")], dtype=np.uint8)
    with pytest.raises(ValueError, match="not a tree"):
        succinct.decode(struct.pack("<I", 2) + np.packbits(digits).tobytes())


@settings(max_examples=300, deadline=None)
@given(st.binary(max_size=80), st.booleans())
def test_no_bytes_crash_the_reader(tail: bytes, valid_start: bool) -> None:
    with contextlib.suppress(ValueError):
        grow.unpack((grow.MAGIC + b"\x01\x0a" if valid_start else b"") + tail)


def test_grow_command_and_a_file_with_its_own_tree(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "x.ptf"
    result = runner.invoke(app, ["grow", "--dataset", "catalogue", "--steps", "5", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "digest verified" in runner.invoke(app, ["eval", str(out)]).output
    out.write_bytes(grow.pack(balanced(2, 3).parent, "own", "0" * 16, steps=5)[0])
    result = runner.invoke(app, ["eval", str(out)])
    assert result.exit_code == 0, result.output
    assert "own: 15 nodes" in result.output
    out.write_bytes(grow.pack(load("catalogue").parent, "catalogue", "0" * 16, steps=5)[0])
    assert runner.invoke(app, ["eval", str(out)]).exit_code != 0


@pytest.mark.parametrize(
    ("parent", "name", "reason"), [([-1], "own", "single node"), ([-1, 0, 0], "animals", "different version")]
)
def test_eval_explains_files_it_cannot_score(
    tmp_path: Path, parent: list[int], name: str, reason: str
) -> None:
    out = tmp_path / "x.ptf"
    fingerprint = animals().fingerprint if name == "animals" else "0" * 16
    out.write_bytes(grow.pack(np.array(parent), name, fingerprint, steps=5)[0])
    result = CliRunner().invoke(app, ["eval", str(out)])
    assert result.exit_code == 2
    assert reason in result.output
