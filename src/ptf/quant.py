"""Scalar formats for arrays of numbers: fp32, fp16, and packed affine integers of 2 to 12 bits.

Every encoder returns the exact bytes that end up in a file; sizes are never estimated.
"""

from __future__ import annotations

import struct

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
_FLOATS = {"fp32": "<f4", "fp16": "<f2"}


def int_bits(fmt: str) -> int | None:
    """Bits per value of an ``intB`` format, or None for any other format."""
    if fmt.startswith("int") and fmt[3:].isdigit() and 2 <= int(fmt[3:]) <= 12:
        return int(fmt[3:])
    return None


def pack(codes: npt.NDArray[np.int64], bits: int) -> bytes:
    """Concatenate ``bits``-bit unsigned integers, most significant bit first."""
    planes = (codes[:, None] >> np.arange(bits - 1, -1, -1)) & 1
    return np.packbits(planes.astype(np.uint8).reshape(-1)).tobytes()


def unpack(data: bytes, bits: int, count: int) -> npt.NDArray[np.int64]:
    """Inverse of :func:`pack`."""
    planes = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count * bits).reshape(count, bits)
    return planes.astype(np.int64) @ (1 << np.arange(bits - 1, -1, -1))


def encode(values: FloatArray, fmt: str) -> bytes:
    """Encode one array (a core or a table) in row-major order."""
    flat = values.reshape(-1)
    if fmt in _FLOATS:
        with np.errstate(over="ignore"):
            stored = flat.astype(_FLOATS[fmt])
        if not np.isfinite(stored).all():
            raise ValueError(f"a value does not fit in {fmt}")
        return stored.tobytes()
    bits = int_bits(fmt)
    if bits is None:
        raise ValueError(f"unknown format '{fmt}'")
    low, high = np.float32(np.min(flat)), np.float32(np.max(flat))
    step = (float(high) - float(low)) / (2**bits - 1)
    codes = np.zeros(len(flat)) if step == 0 else np.rint((flat - float(low)) / step)
    codes = np.clip(codes, 0, 2**bits - 1).astype(np.int64)
    return struct.pack("<ff", low, high) + pack(codes, bits)


def decode(data: bytes, fmt: str, count: int) -> FloatArray:
    """Decode ``count`` values written by :func:`encode`."""
    if fmt in _FLOATS:
        return np.frombuffer(data, dtype=_FLOATS[fmt], count=count).astype(np.float64)
    bits = int_bits(fmt)
    if bits is None:
        raise ValueError(f"unknown format '{fmt}'")
    low, high = struct.unpack_from("<ff", data)
    codes = unpack(data[8:], bits, count).astype(np.float64)
    return np.asarray(low + codes * ((high - low) / (2**bits - 1)), dtype=np.float64)


def encoded_size(fmt: str, count: int) -> int:
    """Bytes :func:`encode` produces for ``count`` values."""
    if fmt in _FLOATS:
        return count * np.dtype(_FLOATS[fmt]).itemsize
    bits = int_bits(fmt)
    if bits is None:
        raise ValueError(f"unknown format '{fmt}'")
    return 8 + (count * bits + 7) // 8
