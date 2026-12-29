"""Continued-fraction coding of real numbers under a bit cap: the declared experiment.

A value is stored as a sign and the partial quotients of ``|x|/max = 1/(a1 + 1/(a2 + ...))``. Quotient ``a``
is written as the Elias gamma code of ``a + 1``; the one-bit code of 1 means "stop". A value never uses more
than ``cap`` bits, and the stop code is implied once the rest of the cap cannot hold another quotient.

What theory predicts: for almost every real number the quotients follow the Gauss-Kuzmin law, whose entropy is
``pi^2 / (6 ln^2 2) = 3.42`` bits, and each quotient refines the value by the same 3.42 bits. Continued
fractions are thus exactly as efficient as binary digits with an ideal code, and worse with a real one.
"""

from __future__ import annotations

import math
import struct

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
_SMALLEST_TERM = 3  # bits of gamma(2), the code of quotient 1


def gamma(n: int) -> str:
    """Elias gamma code of ``n >= 1``: as many zeros as there are digits after the leading one, then ``n``."""
    digits = bin(n)[2:]
    return "0" * (len(digits) - 1) + digits


def largest_quotient(bits: int) -> int:
    """Largest quotient whose code fits in ``bits`` (0 if none does)."""
    return 0 if bits < _SMALLEST_TERM else int(2 ** ((bits + 1) // 2) - 2)


def evaluate(quotients: list[int]) -> float:
    """Value of ``1/(a1 + 1/(a2 + ...))``; the empty fraction is 0."""
    value = 0.0
    for a in reversed(quotients):
        value = 1.0 / (a + value)
    return value


def expand(x: float, cap: int) -> list[int]:
    """Quotients of ``x`` in [0, 1] whose codes fit in ``cap`` bits.

    A quotient too large for the remaining bits is replaced by the largest one that fits when that is closer
    than stopping early.
    """
    out: list[int] = []
    left = cap
    rest = x
    while rest > 1e-12:
        limit = largest_quotient(left)
        if limit == 0:
            break
        a = math.floor(1.0 / rest)
        if a > limit:
            if abs(evaluate([*out, limit]) - x) < abs(evaluate(out) - x):
                out.append(limit)
            break
        out.append(a)
        left -= len(gamma(a + 1))
        rest = 1.0 / rest - a
    return out


def encode_value(x: float, cap: int) -> str:
    """Bits of one value in [-1, 1]."""
    quotients = expand(abs(x), cap - 1)
    bits = "1" if x < 0 else "0"
    for a in quotients:
        bits += gamma(a + 1)
    return bits + "1" if cap - len(bits) >= _SMALLEST_TERM else bits


def encode(values: FloatArray, cap: int) -> bytes:
    """Encode an array: its largest magnitude as fp32, then the bit stream."""
    if not 4 <= cap <= 64:
        raise ValueError("the cap must be between 4 and 64 bits")
    flat = values.reshape(-1)
    scale = float(np.float32(np.max(np.abs(flat)))) or 1.0
    stream = "".join(encode_value(max(-1.0, min(1.0, v / scale)), cap) for v in flat.tolist())
    digits = np.frombuffer(stream.encode(), dtype=np.uint8) - ord("0")
    return struct.pack("<f", scale) + np.packbits(digits).tobytes()


def decode(data: bytes, cap: int, count: int) -> FloatArray:
    """Decode ``count`` values written by :func:`encode`."""
    (scale,) = struct.unpack_from("<f", data)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=4)).tolist()
    out = np.empty(count)
    at = 0
    for i in range(count):
        end = at + cap
        negative = bits[at] == 1
        at += 1
        quotients: list[int] = []
        while end - at >= _SMALLEST_TERM:
            zeros = 0
            while bits[at + zeros] == 0:
                zeros += 1
            value = 0
            for bit in bits[at + zeros : at + 2 * zeros + 1]:
                value = 2 * value + bit
            at += 2 * zeros + 1
            if value == 1:
                break
            quotients.append(value - 1)
        magnitude = evaluate(quotients)
        out[i] = -magnitude if negative else magnitude
    return np.asarray(out * scale, dtype=np.float64)


def stream_bits(values: FloatArray, cap: int) -> int:
    """Exact number of payload bits :func:`encode` spends on the values, without the scale and padding."""
    flat = values.reshape(-1)
    scale = float(np.float32(np.max(np.abs(flat)))) or 1.0
    return sum(len(encode_value(max(-1.0, min(1.0, v / scale)), cap)) for v in flat.tolist())
