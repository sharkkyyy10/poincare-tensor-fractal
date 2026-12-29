"""The documentation and the site must say what the committed results say."""

import json
from pathlib import Path

import pytest

from ptf import report

ROOT = Path(__file__).parents[1]
FRONTIER = json.loads((ROOT / "results/frontier.json").read_text(encoding="utf-8"))
BUILT = report.build(FRONTIER)


def test_the_committed_report_and_site_copies_are_current() -> None:
    assert json.loads((ROOT / "results/report.json").read_text(encoding="utf-8")) == BUILT
    for name in ("mbb.json", "frontier.json", "report.json"):
        assert (ROOT / "site/public/data" / name).read_bytes() == (ROOT / "results" / name).read_bytes()


def test_the_readme_tables_are_current() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.fill(text, report.markdown(FRONTIER, BUILT)) == text


def test_a_winner_fits_the_budget_and_beats_every_other_curve() -> None:
    for name, cells in BUILT["winners"].items():
        for cell in cells:
            fitting = report.at_budget(FRONTIER["rows"], name, cell["budget"])
            assert cell["bytes"] <= cell["budget"]
            assert cell["map"] == max(row["map"] for _, row in fitting)
            assert all(row["bytes"] <= cell["budget"] for _, row in fitting)


def test_a_tie_is_not_called_a_clear_win() -> None:
    def row(kind: str, low: float, high: float) -> dict[str, object]:
        shared = {"dataset": "d", "geometry": "poincare", "dim": 10, "format": "int8", "bytes": 400}
        return {**shared, "kind": kind, "map": (low + high) / 2, "ci_low": low, "ci_high": high}

    overlapping = report.winners([row("tt", 0.80, 0.90), row("tt_svd", 0.75, 0.81)], "d")
    apart = report.winners([row("tt", 0.80, 0.90), row("tt_svd", 0.70, 0.79)], "d")
    assert not overlapping[0]["clear"]
    assert apart[0]["clear"]


def test_a_missing_place_for_a_table_is_an_error() -> None:
    assert (
        report.fill("<!-- a -->\nold\n<!-- /a -->", {"a": "| new |"})
        == "<!-- a -->\n\n| new |\n\n<!-- /a -->"
    )
    with pytest.raises(ValueError, match="exactly one place"):
        report.fill("no marks", {"a": "x"})
