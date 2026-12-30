"""Grow the embedding from the tree instead of storing it.

A trained table holds no information about the hierarchy that the tree does not already hold. So the file
keeps the bare tree, two bits per node, and the reader trains the table again. That only works if every reader
gets the same bits, and training usually does not: ``exp`` and ``log`` differ between maths libraries.

Here they never occur. With ``u = cosh d``, written as algebra on ball coordinates, ``exp(-d)`` is
``1 / (u + sqrt(u * u - 1))``. The softmax loss, its gradient and the optimiser then need only ``+ - * /`` and
square roots, which IEEE 754 defines to the last bit. All sums run in a fixed order. The browser repeats the
same steps in ``site/src/grow/grow.ts``, and a digest in the file proves that the grown table is right.

Growth starts at the root. Every child sprouts at its parent's direction, slightly turned and closer to the
rim, which already places the branches; a short run of Adam in the ball's metric then orders the ancestors.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ptf import succinct
from ptf.datasets import IntArray

FloatArray = npt.NDArray[np.float64]
Words = npt.NDArray[np.uint32]

MAGIC = b"PTFG"
VERSION = 1
DIM = 10
STEPS = 1500
SEED = 1234
MAX_NODES = 100_000
MAX_DIM = 64
MAX_STEPS = 10_000
MAX_PAIRS = 4_000_000

# The recipe of version 1, chosen on `animals` and `catalogue`. Changing any number needs a new version.
BATCH = 512
NEGATIVES = 20
SHRINK = 0.55
TURN = 0.5
RATE = 0.05
LAST_RATE = 0.02
MOMENTUM = 0.9
SCALE_MEMORY = 0.999
RIM = 1 - 1e-7


def _mix(x: Words) -> Words:
    """A bijection of 32-bit words that scrambles a counter into random bits."""
    x = (x ^ (x >> np.uint32(16))) * np.uint32(0x21F0AAAD)
    x = (x ^ (x >> np.uint32(15))) * np.uint32(0x735A2D97)
    return x ^ (x >> np.uint32(15))


def draws(seed: int, stream: int, count: int) -> FloatArray:
    """``count`` uniform numbers in [0, 1) for one step of one seed."""
    key = _mix(np.array([(stream * 0x9E3779B1 + seed) & 0xFFFFFFFF], dtype=np.uint32))
    words = _mix(np.arange(count, dtype=np.uint32) + key)
    return np.asarray(words / 4294967296.0, dtype=np.float64)


def sprout(parent: IntArray, dim: int, seed: int) -> FloatArray:
    """The seedling: one column per node, each child near its parent's direction and closer to the rim."""
    n = len(parent)
    noise = (draws(seed, 0, n * dim) - 0.5).reshape(n, dim).tolist()
    direction = [[0.0] * dim for _ in range(n)]
    gap = [1.0] * n
    out = np.zeros((dim, n))
    for i in range(1, n):
        p = int(parent[i])
        length = 0.0
        for z in noise[i]:
            length += z * z
        scale = TURN * gap[p] / float(np.sqrt(length))
        turned = [d + z * scale for d, z in zip(direction[p], noise[i], strict=True)]
        length = 0.0
        for z in turned:
            length += z * z
        length = float(np.sqrt(length))
        direction[i] = [z / length for z in turned]
        gap[i] = gap[p] * SHRINK
        for k in range(dim):
            out[k, i] = direction[i][k] * min(1 - gap[i], RIM)
    return out


def _squares(columns: FloatArray) -> FloatArray:
    """Squared length over the first axis, summed in order."""
    total = np.zeros(columns.shape[1:])
    for column in columns:
        total += column * column
    return total


def grow(parent: IntArray, dim: int = DIM, steps: int = STEPS, seed: int = SEED) -> FloatArray:
    """Grow the table of ball coordinates for a tree given as a depth-first parent array."""
    n = len(parent)
    points = sprout(parent, dim, seed)
    end = np.arange(1, n + 1)
    for i in range(n - 1, 0, -1):
        end[parent[i]] = max(end[parent[i]], end[i])
    below, above = [], []
    for i in range(n):
        up = int(parent[i])
        while up >= 0:
            below.append(i)
            above.append(up)
            up = int(parent[up])
    if not below:
        return points.T
    lower, upper = np.array(below), np.array(above)
    drift = np.zeros((dim, n))
    spread = np.zeros(n)
    fade_drift = fade_spread = 1.0
    width = NEGATIVES + 1
    for step in range(steps):
        random = draws(seed, step + 1, BATCH * width).reshape(BATCH, width)
        pick = (random[:, 0] * len(lower)).astype(np.int64)
        node = lower[pick]
        other = (random * n).astype(np.int64)
        other[:, 0] = upper[pick]
        # An ancestor of the node, or the node itself, is not a stranger.
        related = (other <= node[:, None]) & (node[:, None] < end[other])
        related[:, 0] = False

        room = 1 - _squares(points)
        here, there = points[:, node], points[:, other]
        gap = here[:, :, None] - there
        room_here, room_there = room[node][:, None], room[other]
        x = 2 * _squares(gap) / (room_here * room_there)  # cosh d - 1
        root = np.sqrt(x * (x + 2))  # sinh d
        weight = np.where(related, 0.0, 1 / (1 + x + root))  # exp(-d)
        total = np.zeros(BATCH)
        for j in range(width):
            total += weight[:, j]
        slope = -weight / total[:, None]
        slope[:, 0] += 1
        slope /= np.maximum(root, 1e-9)
        pull = slope * 4 / (room_here * room_there)
        stretch = slope * 2 * x
        own = np.zeros(BATCH)
        for j in range(width):
            own += stretch[:, j]
        own /= room_here[:, 0]
        others = stretch / room_there

        fade_drift *= MOMENTUM
        fade_spread *= SCALE_MEMORY
        rate = RATE * (1 - (1 - LAST_RATE) * step / steps)
        half = room / 2
        places = np.concatenate([node, other.ravel()])
        gradient = np.empty((dim, n))
        for k in range(dim):
            force = pull * gap[k]
            mine = np.zeros(BATCH)
            for j in range(width):
                mine += force[:, j]
            mine += own * here[k]
            theirs = others * there[k] - force
            gradient[k] = np.bincount(places, np.concatenate([mine, theirs.ravel()]), n) * half
        drift = MOMENTUM * drift + (1 - MOMENTUM) * gradient
        spread = SCALE_MEMORY * spread + (1 - SCALE_MEMORY) * _squares(gradient)
        size = np.sqrt(spread / (1 - fade_spread)) + 1e-8
        points = points - drift / (1 - fade_drift) / size * rate * half
        length = np.sqrt(_squares(points))
        points = np.where(length > RIM, points / np.maximum(length, RIM) * RIM, points)
    return points.T


def digest(points: FloatArray) -> str:
    """SHA-256 of the table as little-endian doubles, row by row."""
    return hashlib.sha256(np.ascontiguousarray(points, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class Seed:
    """The content of a grown ``.ptf`` file."""

    dataset: str
    fingerprint: str
    dim: int
    steps: int
    seed: int
    check: str
    parent: IntArray

    @property
    def nodes(self) -> int:
        return len(self.parent)

    def points(self) -> FloatArray:
        """Grow the table and prove that it is the one the writer measured."""
        table = grow(self.parent, self.dim, self.steps, self.seed)
        if digest(table)[:16] != self.check:
            raise ValueError("the grown table differs from the one this file describes")
        return table


def _check(parent: IntArray, dim: int, steps: int) -> None:
    """Refuse work that a small file could otherwise blow up without limit."""
    if not (1 <= len(parent) <= MAX_NODES and 1 <= dim <= MAX_DIM and 0 <= steps <= MAX_STEPS):
        raise ValueError(
            f"growth needs 1 to {MAX_NODES} nodes, 1 to {MAX_DIM} dimensions and at most {MAX_STEPS} steps"
        )
    depth = [0] * len(parent)
    for i, up in enumerate(parent[1:].tolist(), 1):
        depth[i] = depth[up] + 1
    if sum(depth) > MAX_PAIRS:
        raise ValueError("the tree is too deep to grow")


def pack(
    parent: IntArray,
    dataset: str,
    fingerprint: str,
    dim: int = DIM,
    steps: int = STEPS,
    seed: int = SEED,
) -> tuple[bytes, FloatArray]:
    """The file and the table it stands for."""
    _check(parent, dim, steps)
    table = grow(parent, dim, steps, seed)
    name = dataset.encode()
    head = MAGIC + struct.pack("<BBHI", VERSION, dim, steps, seed)
    head += bytes.fromhex(digest(table)[:16]) + bytes.fromhex(fingerprint)[:8] + bytes([len(name)]) + name
    return head + succinct.encode(parent), table


def unpack(data: bytes) -> Seed:
    """Read a file written by :func:`pack`; rejects anything truncated or malformed. Does not grow yet."""
    try:
        if data[:4] != MAGIC or data[4] != VERSION:
            raise ValueError("not a grown .ptf file of a known version")
        _, dim, steps, seed = struct.unpack_from("<BBHI", data, 4)
        at = 29 + data[28]
        name = data[29:at].decode()
        if not name.isprintable():
            raise ValueError("not a valid grown .ptf file: unprintable name")
        parent = succinct.decode(data[at:])
    except (struct.error, IndexError, UnicodeDecodeError) as error:
        raise ValueError("not a valid grown .ptf file") from error
    _check(parent, dim, steps)
    return Seed(name, data[20:28].hex(), dim, steps, seed, data[12:20].hex(), parent)
