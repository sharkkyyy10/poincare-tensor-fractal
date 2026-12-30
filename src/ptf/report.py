"""Conclusions drawn from the frontier file by fixed rules, for the README and the site.

No number in the documentation is typed by hand: a test compares the README's tables with this output.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ptf.bench import FULL, curves

Row = dict[str, Any]

BUDGETS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
TOLERANCE = 0.002
NAMES = {
    "ours:grown": "Grown from the tree",
    "ours": "Hyperbolic train, tuned",
    "baseline:tt_svd": "Hyperbolic train, TT-SVD only",
    "baseline:euclid_tt": "Euclidean train, tuned",
    "baseline:poincare_table": "Hyperbolic table, tuned",
    "baseline:euclid_table": "Euclidean table, tuned",
}


def pick(rows: list[Row], **wanted: Any) -> list[Row]:
    """Matching rows, smallest first."""
    found = [r for r in rows if all(r[name] == value for name, value in wanted.items())]
    return sorted(found, key=lambda r: r["bytes"])


def at_budget(rows: list[Row], dataset: str, budget: int) -> list[tuple[str, Row]]:
    """For every method, the largest measured file that fits the budget; best quality first."""
    out = []
    for method, wanted in curves(FULL).items():
        if method in NAMES:
            fitting = [r for r in pick(rows, dataset=dataset, **wanted) if r["bytes"] <= budget]
            if fitting:
                out.append((method, fitting[-1]))
    return sorted(out, key=lambda pair: (-pair[1]["map"], pair[0]))


def winners(rows: list[Row], dataset: str) -> list[dict[str, Any]]:
    """The best embedding at each budget. ``clear`` means its interval does not touch the runner-up's."""
    out = []
    for budget in BUDGETS:
        ranked = at_budget(rows, dataset, budget)
        if not ranked:
            continue
        method, best = ranked[0]
        flat = [r for m, r in ranked if m.startswith("baseline:euclid")]
        out.append(
            {
                "budget": budget,
                "winner": method,
                "map": best["map"],
                "bytes": best["bytes"],
                "runner_up": ranked[1][0] if len(ranked) > 1 else None,
                "runner_up_map": ranked[1][1]["map"] if len(ranked) > 1 else None,
                "clear": len(ranked) < 2 or best["ci_low"] > ranked[1][1]["ci_high"],
                "best_flat_map": max((r["map"] for r in flat), default=None),
            }
        )
    return out


def fractions(rows: list[Row]) -> list[dict[str, Any]]:
    """Bits per value that continued fractions need to match each plain format, over all tuned trains.

    A format is matched when the MAP is at most ``TOLERANCE`` below it. Cases that no tested cap matches are
    counted, not hidden.
    """
    dim = FULL.tt_dims[0]
    out = []
    for fmt in ("int5", "int6", "int7", "int8", "fp16"):
        needed, smaller, cases, plain = [], 0, 0, []
        for dataset in FULL.datasets:
            for rank in FULL.ranks:
                cores = pick(rows, dataset=dataset, kind="tt", geometry="poincare", dim=dim, rank=rank)
                target = next(r for r in cores if r["format"] == fmt)
                enough = [r for r in cores if r["map"] >= target["map"] - TOLERANCE]
                coded = [r["bits_per_value"] for r in enough if r["format"].startswith("cf")]
                cases += 1
                plain.append(min(r["bits_per_value"] for r in enough if not r["format"].startswith("cf")))
                if coded:
                    needed.append(min(coded))
                    smaller += min(coded) < target["bits_per_value"]
        out.append(
            {
                "format": fmt,
                "cases": cases,
                "matched": len(needed),
                "wins": smaller,
                "median_bits": round(float(np.median(needed)), 1) if needed else None,
                "plain_bits": round(float(np.median(plain)), 1),
            }
        )
    return out


def order_value(rows: list[Row], dataset: str) -> list[dict[str, Any]]:
    """What the depth-first ids contribute: the same train with shuffled ids."""
    out = []
    for rank in FULL.ranks:
        shape = {"dataset": dataset, "rank": rank, "format": "int8", "dim": FULL.tt_dims[0]}
        (own,) = pick(rows, kind="tt", geometry="poincare", **shape)
        (shuffled,) = pick(rows, kind="tt_shuffled", **shape)
        out.append({"rank": rank, "bytes": own["bytes"], "map": own["map"], "shuffled": shuffled["map"]})
    return out


def controls(rows: list[Row], dataset: str) -> list[dict[str, Any]]:
    """Where the grown file's quality comes from: the same vectors stored in the other formats."""
    (grown,) = pick(rows, dataset=dataset, kind="grown")
    wide = max(
        pick(rows, dataset=dataset, kind="table_tuned", geometry="poincare", format="int8"),
        key=lambda r: r["map"],
    )
    (stored,) = pick(rows, dataset=dataset, kind="table_grown")
    train = pick(rows, dataset=dataset, kind="tt_grown")[-1]
    (plain,) = pick(
        rows,
        dataset=dataset,
        kind="tt",
        geometry="poincare",
        dim=train["dim"],
        rank=train["rank"],
        format="int8",
    )
    named = {"grown": grown, "stored": stored, "train": train, "best_table": wide, "own_train": plain}
    return [{"name": name, "bytes": r["bytes"], "map": r["map"]} for name, r in named.items()]


def build(frontier: dict[str, Any]) -> dict[str, Any]:
    """Everything the site and the README conclude."""
    rows = frontier["rows"]
    return {
        "generated_by": "ptf report",
        "winners": {name: winners(rows, name) for name in frontier["datasets"]},
        "fractions": fractions(rows),
        "controls": {name: controls(rows, name) for name in frontier["datasets"]},
        "order": {name: order_value(rows, name) for name in frontier["datasets"]},
    }


def _table(head: list[str], body: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *body]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def markdown(frontier: dict[str, Any], report: dict[str, Any]) -> dict[str, str]:
    """The README's generated tables, by name."""
    rows = frontier["rows"]
    head = FULL.headline
    sizes = []
    for method, wanted in curves(FULL).items():
        for r in pick(rows, dataset=head, **wanted):
            setting = f"rank {r['rank']}" if r["rank"] else f"dim {r['dim']}" if r["dim"] else "lossless"
            name = NAMES.get(method, "The bare tree, 2 bits per node")
            interval = f"{r['ci_low']:.3f} to {r['ci_high']:.3f}"
            sizes.append([name, setting, f"{r['bytes']:,}", f"{r['map']:.3f}", interval])
    best = [
        [
            f"{w['budget']:,}",
            *(
                f"{NAMES[cell['winner']]} {cell['map']:.3f}{'' if cell['clear'] else ' (tie)'}"
                for cell in (
                    next(c for c in report["winners"][name] if c["budget"] == w["budget"])
                    for name in frontier["datasets"]
                )
            ),
        ]
        for w in report["winners"][head]
    ]
    coded = [
        [
            f["format"],
            f"{16 if f['format'] == 'fp16' else int(f['format'][3:])}",
            "none" if f["median_bits"] is None else f"{f['median_bits']:.1f}",
            f"{f['plain_bits']:.1f}",
            f"{f['matched']} of {f['cases']}",
            f"{f['wins']} of {f['cases']}",
        ]
        for f in report["fractions"]
    ]
    order = [
        [str(o["rank"]), f"{o['bytes']:,}", f"{o['map']:.3f}", f"{o['shuffled']:.3f}"]
        for o in report["order"][head]
    ]
    what = {
        "grown": "Grown from the tree",
        "stored": "The same vectors, stored as int8",
        "best_table": "Best trained and retrained table",
        "train": "Train started from the grown vectors",
        "own_train": "Train started from the trained table",
    }
    cells = {
        name: {c["name"]: f"{c['map']:.3f} in {c['bytes']:,}" for c in report["controls"][name]}
        for name in frontier["datasets"]
    }
    grown = [[text, *(cells[name][key] for name in frontier["datasets"])] for key, text in what.items()]
    return {
        "grown": _table(["MAP and bytes", *frontier["datasets"]], grown),
        "sizes": _table(["Method", "Setting", "Bytes", "MAP", "95% interval"], sizes),
        "winners": _table(["Budget (bytes)", *frontier["datasets"]], best),
        "fractions": _table(
            [
                "To match",
                "its bits",
                "continued fractions need (median)",
                "best plain format needs (median)",
                "matched",
                "fewer bits than the format",
            ],
            coded,
        ),
        "order": _table(["Rank", "Bytes", "MAP, depth-first ids", "MAP, shuffled ids"], order),
    }


def fill(text: str, tables: dict[str, str]) -> str:
    """Put each table between its ``<!-- name -->`` and ``<!-- /name -->`` marks."""
    for name, table in tables.items():
        mark = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.DOTALL)
        text, count = mark.subn(lambda m, t=table: f"{m[1]}\n{t}\n\n{m[2]}", text)  # type: ignore[misc]
        if count != 1:
            raise ValueError(f"expected exactly one place for the table '{name}', found {count}")
    return text
