"""Grow the committed file and compare every bit. Needs only NumPy and PyYAML, so it runs on any platform."""

import platform
from pathlib import Path

from ptf import grow

ROOT = Path(__file__).parents[1]
seed = grow.unpack((ROOT / "site/public/data/animals.ptf").read_bytes())
table = seed.points()  # raises when a single bit differs
print(f"{platform.system()} {platform.machine()}: {table.shape} identical, {grow.digest(table)}")
