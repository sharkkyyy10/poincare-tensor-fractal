import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from ptf import mbb
from ptf.cli import app
from ptf.rng import rng


def test_rng_is_deterministic() -> None:
    assert np.array_equal(rng(7).random(5), rng(7).random(5))
    assert not np.array_equal(rng(7).random(5), rng(8).random(5))


def test_interval_brackets_the_mean_and_is_seeded() -> None:
    values = rng(1).random(200)
    mean, low, high = mbb.interval(values, 3)
    assert low < mean < high
    assert (mean, low, high) == mbb.interval(values, 3)
    assert mbb.interval(np.ones(10), 0) == (1.0, 1.0, 1.0)


def test_cli_reports_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"


def test_committed_results_have_a_baseline() -> None:
    doc = json.loads(Path("results/mbb.json").read_text(encoding="utf-8"))
    assert any(r["method"].startswith("baseline:") for r in doc["runs"])
