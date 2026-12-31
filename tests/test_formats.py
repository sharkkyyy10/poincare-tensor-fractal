import itertools
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from ptf import container, contfrac, quant, tt
from ptf.cli import app
from ptf.datasets import balanced
from ptf.rng import rng
from ptf.train import Run, TrainConfig, from_chart, save_run, train


@pytest.mark.parametrize("fmt", ["fp32", "fp16", "int2", "int5", "int8", "int12"])
def test_scalar_formats_round_trip_within_their_precision(fmt: str) -> None:
    values = rng(1).normal(size=(7, 11))
    data = quant.encode(values, fmt)
    assert len(data) == quant.encoded_size(fmt, values.size)
    error = np.abs(quant.decode(data, fmt, values.size) - values.reshape(-1)).max()
    bits = quant.int_bits(fmt)
    step = np.ptp(values) / (2**bits - 1) if bits else {"fp32": 1e-6, "fp16": 4e-3}[fmt]
    assert error <= step / 2 + 1e-6


def test_constant_arrays_and_bad_formats() -> None:
    assert np.allclose(quant.decode(quant.encode(np.full((3, 2), 0.5), "int8"), "int8", 6), 0.5)
    with pytest.raises(ValueError, match="does not fit"):
        quant.encode(np.array([1e6]), "fp16")
    with pytest.raises(ValueError, match="unknown format"):
        quant.encode(np.zeros(1), "int99")


@given(st.lists(st.integers(0, 2**11 - 1), min_size=1, max_size=40))
def test_bit_packing_round_trips(codes: list[int]) -> None:
    array = np.array(codes, dtype=np.int64)
    assert np.array_equal(quant.unpack(quant.pack(array, 11), 11, len(codes)), array)


def test_gamma_codes() -> None:
    assert [contfrac.gamma(n) for n in (1, 2, 3, 4, 5)] == ["1", "010", "011", "00100", "00101"]
    for bits in range(3, 20):
        largest = contfrac.largest_quotient(bits)
        assert len(contfrac.gamma(largest + 1)) <= bits < len(contfrac.gamma(largest + 2))


def test_expansion_of_known_numbers() -> None:
    golden = (math.sqrt(5) - 1) / 2
    assert contfrac.expand(golden, 18) == [1, 1, 1, 1, 1, 1]
    assert contfrac.expand(0.5, 32) == [2]
    assert contfrac.expand(0.0, 32) == []
    assert contfrac.evaluate([3, 7]) == pytest.approx(7 / 22)


@settings(max_examples=60)
@given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=30), st.integers(4, 40))
def test_continued_fractions_round_trip_at_the_cap(values: list[float], cap: int) -> None:
    array = np.array(values)
    data = contfrac.encode(array, cap)
    decoded = contfrac.decode(data, cap, len(values))
    scale = float(np.float32(np.abs(array).max())) or 1.0
    expected = [
        math.copysign(contfrac.evaluate(contfrac.expand(min(1.0, abs(v / scale)), cap - 1)), v) * scale
        for v in values
    ]
    assert np.allclose(decoded, expected, rtol=1e-12, atol=0)
    bits = contfrac.stream_bits(array, cap)
    assert bits <= cap * len(values)
    assert len(data) == 4 + (bits + 7) // 8


def test_more_bits_give_smaller_errors() -> None:
    values = rng(2).uniform(-1, 1, 500)
    errors = [
        np.abs(contfrac.decode(contfrac.encode(values, cap), cap, 500) - values).mean()
        for cap in (6, 10, 16, 24)
    ]
    assert all(b < a / 2 for a, b in itertools.pairwise(errors))


@pytest.mark.parametrize("fmt", ["fp32", "fp16", "int8", "cf14"])
def test_files_round_trip_and_reject_damage(fmt: str) -> None:
    h = balanced(3, 3)
    cores = tt.tt_svd(tt.tensorize(rng(3).normal(size=(len(h), 4))), 3)
    data = container.pack(cores, fmt, "poincare", len(h), "balanced", h.fingerprint)
    packed = container.unpack(data)
    assert (packed.dataset, packed.fmt, packed.nodes) == ("balanced", fmt, len(h))
    assert h.fingerprint.startswith(packed.fingerprint)
    expected = from_chart("poincare", tt.contract(cores, len(h)))
    assert np.abs(packed.points() - expected).max() < 0.1
    for damaged in (b"", b"nope" + data[4:], data[:-1], data + b"x", data[:15]):
        with pytest.raises(ValueError, match="valid"):
            container.unpack(damaged)


def test_compress_command(tmp_path: Path) -> None:
    h = balanced()
    config = TrainConfig(dim=3, epochs=0)
    save_run(tmp_path / "run.pt", Run("balanced", h.fingerprint, config, train(h, config)))
    args = ["compress", str(tmp_path / "run.pt"), "--tt-rank", "2", "--quant", "int8", "--no-tune"]
    out = tmp_path / "run.ptf"
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert container.unpack(out.read_bytes()).points().shape == (len(h), 3)
    assert f"{out.stat().st_size} bytes" in result.output


def test_compress_refuses_files_that_are_not_runs_of_this_tree(tmp_path: Path) -> None:
    h, config = balanced(), TrainConfig(dim=3, epochs=0)
    path = tmp_path / "run.pt"
    args = ["compress", str(path), "--no-tune", "--out", str(tmp_path / "run.ptf")]
    save_run(path, Run("balanced", "0" * 64, config, train(h, config)))
    changed = CliRunner().invoke(app, args)
    assert (changed.exit_code, "different version" in changed.output) == (2, True)
    torch.save({"dataset": "balanced"}, tmp_path / "part.pt")
    for damaged in (b"", b"# not a run", path.read_bytes()[:500], (tmp_path / "part.pt").read_bytes()):
        path.write_bytes(damaged)
        result = CliRunner().invoke(app, args)
        assert (result.exit_code, "not a run" in result.output) == (2, True)


def _damaged_files() -> list[bytes]:
    h = balanced(3, 3)
    table = rng(5).normal(size=(len(h), 4))
    cores = tt.tt_svd(tt.tensorize(table), 3)
    return [
        container.pack(arrays, fmt, "poincare", len(h), "balanced", h.fingerprint)
        for arrays in ([table], cores)
        for fmt in ("int8", "fp16", "cf8")
    ]


def test_damaged_files_are_rejected_or_give_a_complete_table() -> None:
    files, gen = _damaged_files(), rng(11)
    for _ in range(4000):
        data = bytearray(files[gen.integers(len(files))])
        for _ in range(gen.integers(1, 4)):
            data[gen.integers(min(len(data), 70))] = gen.integers(256)
        try:
            packed = container.unpack(bytes(data))
        except ValueError:
            continue
        points = packed.points()
        assert len(points) == packed.nodes
        assert np.isfinite(points).all()


def test_a_header_cannot_claim_more_than_the_file_holds() -> None:
    head = container.MAGIC + struct.pack("<BBBBI", 0, 2, 8, 4, 4_000_000_000) + bytes(9)
    shapes = b"".join(struct.pack("<BIHHI", 3, 1, 1600, 1, 1608) for _ in range(4))
    with pytest.raises(ValueError, match="nodes"):
        container.unpack(head + shapes + bytes(4 * 1608))
