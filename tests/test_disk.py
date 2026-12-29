import json
import math
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from ptf import align, disk
from ptf.datasets import Hierarchy, animals, animals_1990, balanced, catalogue


@cache
def layout(name: str) -> tuple[Hierarchy, np.ndarray]:
    h = {"animals": animals, "catalogue": lambda: catalogue(600), "balanced": lambda: balanced(4, 5)}[name]()
    return h, disk.frames(h)


@pytest.mark.parametrize("name", ["animals", "catalogue", "balanced"])
def test_subtrees_of_one_node_fill_disjoint_wedges(name: str) -> None:
    h, frame = layout(name)
    z = disk.place(h.parent, frame)
    assert np.abs(z).max() < 1
    size = np.ones(len(h), dtype=int)
    for i in range(len(h) - 1, 0, -1):
        size[h.parent[i]] += size[i]
    for node, children in enumerate(h.children()):
        if not children:
            continue
        here = complex(z[node])
        heading = 0.0 if node == 0 else np.angle(-disk.mobius(-here, complex(z[h.parent[node]])))
        intervals = []
        for c in children:
            below = z[c : c + size[c]]
            seen = (below - here) / (1 - np.conj(here) * below) * np.exp(-1j * (heading + frame[c, 1]))
            offset = np.angle(seen)
            assert np.abs(offset).max() < np.pi / 2
            intervals.append((frame[c, 1] + offset.min(), frame[c, 1] + offset.max()))
        for (_, end), (begin, _) in pairwise(intervals):
            assert end < begin
        assert intervals[-1][1] - intervals[0][0] < (np.pi if node else 2 * np.pi)


def test_frames_give_the_edge_lengths() -> None:
    h = balanced(3, 4)
    frame = disk.frames(h)
    z = disk.place(h.parent, frame)
    for i in range(1, len(h)):
        measured = 2 * math.atanh(abs(disk.mobius(-complex(z[i]), complex(z[h.parent[i]]))))
        assert measured == pytest.approx(frame[i, 0], rel=1e-9)


def test_committed_browser_files_are_current() -> None:
    committed = json.loads(Path("site/public/data/disk.json").read_text(encoding="utf-8"))
    fresh = align.export(animals_1990(), animals())
    assert committed["labels"] == fresh["labels"]
    for version in ("now", "past"):
        for name in ("parent", "r", "theta"):
            assert committed[version][name] == fresh[version][name]
        assert committed[version]["quality"] == pytest.approx(fresh[version]["quality"], abs=2e-4)
    vectors = json.loads(Path("site/tests/fixtures/mobius.json").read_text(encoding="utf-8"))
    assert np.allclose(vectors["mobius"], disk.vectors()["mobius"], atol=1e-12)
