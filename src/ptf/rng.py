"""The single source of randomness: every random draw in the package comes from here."""

from __future__ import annotations

import numpy as np


def rng(seed: int) -> np.random.Generator:
    """Return a deterministic generator for ``seed``."""
    return np.random.default_rng(seed)
