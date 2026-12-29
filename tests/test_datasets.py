import numpy as np
import pytest

from ptf import datasets
from ptf.datasets import Hierarchy, apply_edits, load


@pytest.mark.parametrize("name", list(datasets.DATASETS))
def test_every_dataset_is_a_valid_depth_first_tree(name: str) -> None:
    h = load(name)
    assert len(set(h.labels)) == len(h)
    assert h.parent[0] == -1
    assert len(h.closure) == h.depth.sum() == h.ancestor_mask.sum()
    size = np.ones(len(h), dtype=int)
    for i in range(len(h) - 1, 0, -1):
        size[h.parent[i]] += size[i]
    for i in range(1, len(h)):
        assert h.parent[i] < i < h.parent[i] + size[h.parent[i]]
    assert load(name).fingerprint == h.fingerprint


def test_balanced_tree_has_the_planned_shape() -> None:
    h = load("balanced")
    assert len(h) == sum(4**d for d in range(7))
    assert h.depth.max() == 6
    assert {len(c) for c in h.children()} == {0, 4}


def test_catalogue_branching_is_heavy_tailed_and_seeded() -> None:
    h = load("catalogue")
    counts = np.array(sorted((len(c) for c in h.children()), reverse=True))
    assert counts[0] > 40
    assert np.median(counts) == 0
    # A power law is straight on log-log axes: the tail exponent of the branching is close to 2.
    tail = counts[counts >= 2]
    exponent = 1 + len(tail) / np.log(tail / 1.5).sum()
    assert 1.6 < exponent < 2.8
    assert datasets.catalogue(seed=1).fingerprint != h.fingerprint


def test_modules_cover_this_package_and_the_standard_library() -> None:
    labels = load("modules").labels
    assert {"ptf.hyperbolic", "python.json.decoder", "python.argparse"} <= set(labels)


def parent_name(h: Hierarchy, label: str) -> str:
    return h.labels[h.parent[h.labels.index(label)]]


def test_animals_place_well_known_species() -> None:
    h = load("animals")
    assert 1500 <= len(h) <= 2500
    assert parent_name(h, "Lion") == "Felidae"
    assert parent_name(h, "Cetacea") == "Artiodactyla"
    assert parent_name(h, "Aves") == "Archosauria"


def test_1990_placements_differ_where_expected() -> None:
    now, then = load("animals"), load("animals-1990")
    assert parent_name(then, "Cetacea") == "Laurasiatheria"
    assert parent_name(then, "Aves") == "Amniota"
    assert parent_name(then, "Panina") == "Pongidae"
    assert "Olinguito" not in then.labels
    assert "Myxozoa" not in then.labels
    assert "Whirling disease parasite" not in then.labels
    assert set(then.labels) - set(now.labels) == {"Insectivora", "Pongidae", "Homoptera", "Lophophorata"}


def test_edit_scripts_reject_mistakes() -> None:
    tree: dict[str, str | None] = {"a": None, "b": "a", "c": "b"}
    assert apply_edits(tree, {"move": {"c": "a"}, "drop": ["b"]}) == {"a": None, "c": "a"}
    assert apply_edits(tree, {"remove": ["b"]}) == {"a": None}
    for bad in ({"remove": ["x"]}, {"add": {"b": "a"}}, {"move": {"b": "a"}}, {"drop": ["b"]}):
        with pytest.raises(ValueError, match=r"unknown|existing|nothing|children"):
            apply_edits(tree, bad)
