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
