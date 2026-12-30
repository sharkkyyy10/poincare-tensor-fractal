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
    """Recover the depth-first parent array; rejects anything that is not one complete tree."""
    if len(data) < 5:
        raise ValueError("not a tree: too short")
    (n,) = struct.unpack_from("<I", data)
    # Compare lengths first: the count is not trusted, so nothing is allocated from it.
    if n < 1 or len(data) != 4 + (2 * n + 7) // 8:
        raise ValueError("not a tree: wrong length")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=4)).tolist()
    parent: list[int] = []
    stack: list[int] = []
    for bit in bits[: 2 * n]:
        if bit:
            if parent and not stack:
                raise ValueError("not a tree: more than one root")
            parent.append(stack[-1] if stack else -1)
            stack.append(len(parent) - 1)
        elif stack:
            stack.pop()
        else:
            raise ValueError("not a tree: a branch closes before it opens")
    if stack or len(parent) != n or any(bits[2 * n :]):
        raise ValueError("not a tree: a branch never closes")
    return np.array(parent, dtype=np.int64)
