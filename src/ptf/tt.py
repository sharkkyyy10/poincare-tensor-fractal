"""Tensor-train (TT) decomposition of an embedding table.

An ``n x d`` table is padded to ``n1*n2*n3`` rows and read as a tensor of shape ``(n1, n2, n3, d)``. Node ids
are depth-first, so the three row digits address ever smaller subtrees, which is what makes low rank possible.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def row_shape(n: int) -> tuple[int, int, int]:
    """Three near-equal factors whose product covers ``n``, wasting as few rows as possible."""
    best: tuple[int, int, tuple[int, int, int]] | None = None
    root = round(n ** (1 / 3)) + 2
    for a in range(1, root + 1):
        for b in range(a, 2 * root + 1):
            c = max(b, -(-n // (a * b)))
            candidate = (a + b + c, a * b * c, (a, b, c))
            if best is None or candidate < best:
                best = candidate
    assert best is not None
    return best[2]


def tensorize(table: FloatArray) -> FloatArray:
    """Pad with copies of the last row and fold the rows into three axes."""
    shape = row_shape(len(table))
    padding = int(np.prod(shape)) - len(table)
    padded = np.concatenate([table, np.repeat(table[-1:], padding, axis=0)])
    return padded.reshape(*shape, table.shape[1])


def tt_svd(tensor: FloatArray, max_rank: int) -> list[FloatArray]:
    """TT-SVD: sequential truncated SVDs. Exact when ``max_rank`` reaches the unfolding ranks."""
    cores: list[FloatArray] = []
    rank = 1
    rest = tensor.reshape(1, -1)
    for size in tensor.shape[:-1]:
        u, s, vt = np.linalg.svd(rest.reshape(rank * size, -1), full_matrices=False)
        keep = max(1, min(max_rank, int((s > 1e-14 * max(s[0], 1e-300)).sum())))
        cores.append(u[:, :keep].reshape(rank, size, keep))
        rest = s[:keep, None] * vt[:keep]
        rank = keep
    cores.append(rest.reshape(rank, tensor.shape[-1], 1))
    return cores


def contract(cores: list[FloatArray], rows: int) -> FloatArray:
    """Multiply the cores back into a table with ``rows`` rows."""
    out = cores[0]
    for core in cores[1:]:
        out = np.tensordot(out, core, axes=(-1, 0))
    return out.reshape(-1, cores[-1].shape[1])[:rows]


def balance(cores: list[FloatArray]) -> list[FloatArray]:
    """Spread the scale evenly over the bond indices, so no core mixes large and tiny columns.

    TT-SVD leaves every singular value in the last core. Moving its square root across each bond changes
    nothing exactly, but shrinks the damage of quantising a core with one scale.
    """
    out = [core.copy() for core in cores]
    for k in range(len(out) - 1):
        left = np.sqrt((out[k] ** 2).sum(axis=(0, 1)))
        right = np.sqrt((out[k + 1] ** 2).sum(axis=(1, 2)))
        gauge = np.sqrt(np.where((left > 0) & (right > 0), right / np.where(left > 0, left, 1), 1.0))
        out[k] = out[k] * gauge
        out[k + 1] = out[k + 1] / gauge[:, None, None]
    return out


def als(tensor: FloatArray, cores: list[FloatArray], rows: int, sweeps: int = 5) -> list[FloatArray]:
    """Alternating least squares on the real rows only; padding rows cost nothing.

    Every slice of a row core has its own small least-squares problem, because the slices touch disjoint rows.
    A sweep never increases the squared error.
    """
    cores = [core.copy() for core in cores]
    shape = tensor.shape
    weight = (np.arange(int(np.prod(shape[:-1]))) < rows).reshape(shape[:-1]).astype(np.float64)
    for _ in range(sweeps):
        for k in range(4):
            a, b, c, e = cores
            if k == 0:
                right = np.einsum("bjc,ckd,dle->bjkl", b, c, e)
                gram = np.einsum("ijk,bjkl,cjkl->ibc", weight, right, right, optimize=True)
                rhs = np.einsum("ijk,ijkl,bjkl->ib", weight, tensor, right, optimize=True)
                cores[0] = _solve(gram, rhs).reshape(a.shape)
            elif k == 1:
                tail = np.einsum("ckd,dle->ckl", c, e)
                gl = np.einsum("ijk,ib,ip->jkbp", weight, a[0], a[0], optimize=True)
                gram = np.einsum("jkbp,ckl,qkl->jbcpq", gl, tail, tail, optimize=True)
                rhs = np.einsum("ijk,ijkl,ib,ckl->jbc", weight, tensor, a[0], tail, optimize=True)
                size = b.shape[0] * b.shape[2]
                solved = _solve(gram.reshape(-1, size, size), rhs.reshape(-1, size))
                cores[1] = solved.reshape(b.shape[1], b.shape[0], b.shape[2]).transpose(1, 0, 2)
            elif k == 2:
                head = np.einsum("ib,bjc->ijc", a[0], b)
                gl = np.einsum("ijk,ijc,ijp->kcp", weight, head, head, optimize=True)
                gr = np.einsum("dle,qle->dq", e, e)
                rhs = np.einsum("ijk,ijkl,ijc,dl->kcd", weight, tensor, head, e[:, :, 0], optimize=True)
                size = c.shape[0] * c.shape[2]
                gram = np.einsum("kcp,dq->kcdpq", gl, gr).reshape(-1, size, size)
                solved = _solve(gram, rhs.reshape(-1, size))
                cores[2] = solved.reshape(c.shape[1], c.shape[0], c.shape[2]).transpose(1, 0, 2)
            else:
                head = np.einsum("ib,bjc,ckd->ijkd", a[0], b, c, optimize=True)
                gram_all = np.einsum("ijk,ijkd,ijkq->dq", weight, head, head, optimize=True)
                rhs = np.einsum("ijk,ijkl,ijkd->ld", weight, tensor, head, optimize=True)
                gram = np.broadcast_to(gram_all, (rhs.shape[0], *gram_all.shape))
                cores[3] = _solve(gram, rhs).T.reshape(e.shape)
    return cores


def _solve(gram: FloatArray, rhs: FloatArray) -> FloatArray:
    """Batched ridge solve; the tiny ridge only matters for slices that hold padding alone."""
    size = gram.shape[-1]
    scale = np.trace(gram, axis1=-2, axis2=-1)[:, None, None] / size + 1e-300
    solved = np.linalg.solve(gram + 1e-12 * scale * np.eye(size), rhs[..., None])
    return np.asarray(solved[..., 0], dtype=np.float64)


def relative_error(table: FloatArray, cores: list[FloatArray]) -> float:
    """Frobenius error of the reconstruction relative to the table."""
    return float(np.linalg.norm(contract(cores, len(table)) - table) / np.linalg.norm(table))
