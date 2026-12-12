"""Public constructors for sparse factor updates."""

from math import prod

import numpy as np

from .... import kernels as k
from ....backends import canonical_dtype
from ....operators import Operator
from ....operators.helpers import array_input
from .analysis import StaticSparse
from .updates import SparseCholeskyUpdate, _cholesky_storage


def update_sparse_cholesky(factor: Operator, U, *, sign=1) -> SparseCholeskyUpdate:
    """Ask to factor P + sign U Uᴴ from an existing sparse Cholesky factor.

    A vector with a bare lower factor uses its fixed pattern. A matrix or a
    static sparse update can add fill. A supplied factored operator uses the
    original coordinate order for U.
    """
    if _cholesky_storage(factor) is None:
        raise TypeError("update_sparse_cholesky needs a non-unit lower sparse Cholesky factor")
    if not isinstance(U, StaticSparse):
        U = np.asarray(U) if not hasattr(U, "shape") else U
        if len(U.shape) not in (1, 2):
            raise ValueError("the update must be a vector or a matrix")
        U = array_input(U, len(U.shape))
    if U.shape[0] != factor.shape[0]:
        raise ValueError("the update must have one entry per factor row")
    if type(sign) not in (int, float):
        sign = array_input(sign, 0)
        if canonical_dtype(sign).kind == "c":
            raise TypeError("the update weight must be real")
    pattern = shape = None
    if isinstance(U, StaticSparse):
        pattern = U.rows, U.cols, U.size, U.coalesce, U.orientation
        U = U.values
    elif len(U.shape) == 2:
        shape = tuple(U.shape)
        # A query vector's trailing axis would be interpreted as a batched result.
        U = k.reshape(U, shape=(prod(shape),))
    return SparseCholeskyUpdate(
        operator=factor, vector=U, alpha=sign, pattern=pattern, update_shape=shape
    )
