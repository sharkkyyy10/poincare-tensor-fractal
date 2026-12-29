import numpy as np
import pytest

from ptf import align as aligned
from ptf.datasets import Hierarchy, animals, animals_1990, apply_edits, balanced, from_parents

EPSILON = 1e-9


def names(h: Hierarchy) -> dict[str, str | None]:
    return {label: None if p < 0 else h.labels[p] for label, p in zip(h.labels, h.parent, strict=True)}


def tree(parent_of: dict[str, str | None]) -> Hierarchy:
    labels = list(parent_of)
    return from_parents("t", labels, [-1 if p is None else labels.index(p) for p in parent_of.values()])


def by_status(a: aligned.Alignment, status: str) -> set[str]:
    return {label for label, s in zip(a.labels, a.status, strict=True) if s == status}


def test_moves_of_a_synthetic_edit_script_are_detected() -> None:
    old = balanced(3, 3)
    script = {"remove": ["r.0.0"], "add": {"extra": "r.1"}, "move": {"r.2": "r.1.0", "r.0.1.2": "extra"}}
    new = tree(apply_edits(names(old), script))
    a = aligned.align(old, new)
    assert by_status(a, "moved") == {"r.2", "r.0.1.2"}
    assert by_status(a, "added") == {"extra"}
    assert by_status(a, "removed") == {"r.0.0", "r.0.0.0", "r.0.0.1", "r.0.0.2"}
    assert by_status(a, "carried") == {x for x in old.labels if x.startswith("r.2.")}


def test_unchanged_nodes_do_not_move() -> None:
    a = aligned.align(animals_1990(), animals())
    old, new = a.positions()
    same = np.array([s == "same" for s in a.status])
    assert same.sum() > 1000
    assert np.abs(old[same] - new[same]).max() < EPSILON
    moved = np.array([s in ("moved", "carried") for s in a.status])
    assert np.abs(old[moved] - new[moved]).min() > 1e-6
    assert {"Cetacea", "Aves", "Termites", "Ponginae"} <= by_status(a, "moved")
    assert "Blue whale" in by_status(a, "carried")
    assert "Olinguito" in by_status(a, "added")
    assert by_status(a, "removed") == {"Insectivora", "Pongidae", "Homoptera", "Lophophorata"}


def test_a_moved_branch_keeps_its_shape() -> None:
    a = aligned.align(animals_1990(), animals())
    whale = a.labels.index("Blue whale")
    assert np.array_equal(a.old_frame[whale], a.new_frame[whale])


def test_identical_versions_have_no_changes() -> None:
    h = balanced(2, 3)
    a = aligned.align(h, h)
    assert set(a.status) == {"same"}


def test_contradictory_versions_are_rejected() -> None:
    old = tree({"r": None, "a": "r", "b": "a"})
    new = tree({"r": None, "b": "r", "a": "b"})
    with pytest.raises(ValueError, match="contradict"):
        aligned.align(old, new)
    with pytest.raises(ValueError, match="same root"):
        aligned.align(old, tree({"q": None}))
