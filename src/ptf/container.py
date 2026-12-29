"""The ``.ptf`` file: a table or its tensor-train cores in one scalar format, with a compact header.

Layout (little endian): ``PTF1``, geometry, format, format parameter and array count (one byte each), node
count (u32), eight bytes of the hierarchy's fingerprint, dataset name (length byte + UTF-8); then per array
its rank (one byte), dimensions (u16 each, u32 for the first) and payload length (u32), then the payloads.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from ptf import contfrac, quant
from ptf.train import from_chart
from ptf.tt import FloatArray, contract

MAGIC = b"PTF1"
_GEOMETRIES = ("poincare", "euclidean")
_FORMATS = ("fp32", "fp16", "int", "cf")


@dataclass(frozen=True)
class Packed:
    """Decoded content of a ``.ptf`` file. One array is a plain table, four are tensor-train cores."""

    dataset: str
    fingerprint: str
    geometry: str
    fmt: str
    nodes: int
    arrays: list[FloatArray]

    def points(self) -> FloatArray:
        """The embedding table described by the file."""
        coordinates = self.arrays[0] if len(self.arrays) == 1 else contract(self.arrays, self.nodes)
        return from_chart(self.geometry, coordinates)


def _parse_format(fmt: str) -> tuple[int, int]:
    if fmt in ("fp32", "fp16"):
        return _FORMATS.index(fmt), 0
    bits = quant.int_bits(fmt)
    if bits is not None:
        return 2, bits
    if fmt.startswith("cf") and fmt[2:].isdigit() and 4 <= int(fmt[2:]) <= 64:
        return 3, int(fmt[2:])
    raise ValueError(f"unknown format '{fmt}': use fp32, fp16, int2..int12 or cf4..cf64")


def pack(
    arrays: list[FloatArray], fmt: str, geometry: str, nodes: int, dataset: str, fingerprint: str
) -> bytes:
    """Serialise chart coordinates (one table, or tensor-train cores)."""
    code, parameter = _parse_format(fmt)
    name = dataset.encode()
    head = MAGIC + struct.pack("<BBBBI", _GEOMETRIES.index(geometry), code, parameter, len(arrays), nodes)
    head += bytes.fromhex(fingerprint)[:8] + bytes([len(name)]) + name
    payloads = []
    for array in arrays:
        data = contfrac.encode(array, parameter) if code == 3 else quant.encode(array, fmt)
        head += struct.pack(f"<BI{array.ndim - 1}HI", array.ndim, *array.shape, len(data))
        payloads.append(data)
    return head + b"".join(payloads)


def unpack(data: bytes) -> Packed:
    """Read a file written by :func:`pack`; rejects anything truncated or malformed."""
    try:
        return _unpack(data)
    except (struct.error, IndexError, UnicodeDecodeError) as error:
        raise ValueError("not a valid .ptf file") from error


def _unpack(data: bytes) -> Packed:
    if data[:4] != MAGIC:
        raise ValueError("not a valid .ptf file")
    geometry, code, parameter, count, nodes = struct.unpack_from("<BBBBI", data, 4)
    fingerprint = data[12:20].hex()
    at = 21 + data[20]
    dataset = data[21:at].decode()
    fmt = _FORMATS[code] + (str(parameter) if code >= 2 else "")
    shapes = []
    for _ in range(count):
        rank = data[at]
        fields = struct.unpack_from(f"<I{rank - 1}HI", data, at + 1)
        shapes.append((fields[:-1], fields[-1]))
        at += 1 + 4 + 2 * (rank - 1) + 4
    if len(data) != at + sum(length for _, length in shapes):
        raise ValueError("not a valid .ptf file: wrong length")
    arrays = []
    for shape, length in shapes:
        size = int(np.prod(shape))
        payload = data[at : at + length]
        if code == 3:
            values = contfrac.decode(payload, parameter, size)
        elif length != quant.encoded_size(fmt, size):
            raise ValueError("not a valid .ptf file: wrong payload size")
        else:
            values = quant.decode(payload, fmt, size)
        arrays.append(values.reshape(shape))
        at += length
    return Packed(dataset, fingerprint, _GEOMETRIES[geometry], fmt, nodes, arrays)
