"""Shared NumPy storage preparation for optional SciPy LAPACK calls."""

import numpy as np


def shifted_solve(linalg, left, shift, rhs, tolerance, triangular):
    """Solve a shifted triangular or upper Hessenberg system in quadratic work."""
    dtype = np.result_type(left, shift, rhs)
    size = len(left)
    if triangular:
        shifted = left.astype(dtype, copy=True)
        shifted.flat[:: size + 1] += shift
        if np.all(np.abs(shifted.diagonal()) > tolerance):
            return linalg.solve_triangular(shifted, rhs, check_finite=False)
        return None

    lower, upper = min(1, size - 1), size - 1
    main = lower + upper
    bands = np.zeros((main + lower + 1, size), dtype=dtype, order="F")
    for offset in range(-lower, size):
        start = max(0, offset)
        bands[main - offset, start : start + size - abs(offset)] = left.diagonal(offset)
    bands[main] += shift
    factor, solve = linalg.get_lapack_funcs(("gbtrf", "gbtrs"), (bands,))
    lu, pivots, info = factor(bands, lower, upper, overwrite_ab=True)
    if info or not np.all(np.abs(lu[main]) > tolerance):
        return None
    value, info = solve(lu, lower, upper, rhs.astype(dtype, copy=False), pivots)
    return None if info else value


def sylvester_triangular(linalg, left, right, rhs, *, left_triangular, factor_roundoff, order):
    """Solve left @ X + X @ right = rhs for nonempty eager CPU arrays.

    Project storage before checking finiteness. A failed shift affects every
    RHS, while nonfinite solutions invalidate only their own trailing columns.
    """
    m, n = rhs.shape[:2]
    values = rhs.reshape(m, n, -1)
    solution = np.zeros_like(values, order=order)
    left = np.triu(left, 0 if left_triangular else -1)
    right = np.triu(right, -1)
    scale = np.max(np.abs(left))
    relative = 8 * max(m, n) * max(np.finfo(rhs.dtype).eps, factor_roundoff)

    def solve(shift, columns):
        tolerance = relative * max(scale, abs(shift))
        return shifted_solve(linalg, left, shift, columns, tolerance, left_triangular)

    def substitute():
        j = 0
        while j < n:
            if j + 1 < n and right[j + 1, j] != 0:
                pair = slice(j, j + 2)
                upper, basis = linalg.schur(right[pair, pair], output="complex", check_finite=False)
                residual = values[:, pair] - np.einsum(
                    "ink,nj->ijk", solution[:, :j], right[:j, pair]
                )
                rotated = np.einsum("imk,mn->ink", residual, basis)
                first = solve(upper[0, 0], rotated[:, 0])
                if first is None:
                    return False
                second = solve(upper[1, 1], rotated[:, 1] - upper[0, 1] * first)
                if second is None:
                    return False
                columns = np.einsum(
                    "imk,mn->ink", np.stack((first, second), axis=1), basis.conj().T
                )
                solution[:, pair] = columns if np.iscomplexobj(solution) else columns.real
                j += 2
            else:
                residual = values[:, j] - np.einsum("ink,n->ik", solution[:, :j], right[:j, j])
                column = solve(right[j, j], residual)
                if column is None:
                    return False
                solution[:, j] = column
                j += 1
        return True

    try:
        separated = np.isfinite(left).all() and np.isfinite(right).all() and substitute()
    except np.linalg.LinAlgError:
        separated = False
    ok = separated & np.isfinite(solution).all(axis=(0, 1))
    solution[:, :, ~ok] = np.nan
    status = np.where(ok, np.int32(0), np.int32(2))
    return solution.reshape(rhs.shape), status.reshape(rhs.shape[2:])
