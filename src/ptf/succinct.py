"""Balanced parentheses: the hierarchy itself in two bits per node, without loss.

This is the yardstick for every learned table here. If all you need is who descends from whom, nothing in this
package beats it; embeddings earn their bytes only when you need distances.
"""

from __future__ import annotations

import struct

import numpy as np

from ptf.datasets import IntArray


def encode(parent: IntArray) -> bytes:
    """Node count (u32), then an opening bit per node on the way down and a closing bit on the way up."""
    bits: list[int] = []
    stack: list[int] = []
    for node, up in enumerate(parent.tolist()):
        while stack and stack[-1] != up:
            stack.pop()
            bits.append(0)
        stack.append(node)
        bits.append(1)
    bits.extend([0] * len(stack))
    return struct.pack("<I", len(parent)) + np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


def decode(data: bytes) -> IntArray:
    """Recover the depth-first parent array."""
    (n,) = struct.unpack_from("<I", data)
    parent: list[int] = []
    stack: list[int] = []
    for bit in np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=4), count=2 * n).tolist():
        if bit:
            stack.append(len(parent))
            parent.append(stack[-2] if len(stack) > 1 else -1)
        else:
            stack.pop()
    return np.array(parent, dtype=np.int64)
