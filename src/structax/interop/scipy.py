"""Convert SciPy sparse matrices to Structax operators."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_array, issparse, sparray, spmatrix

from ..operators import Operator, Sparse, sparse
from ..properties import Property
from ..structures.sparse_direct import StaticSparse, static_sparse


def from_scipy(
    matrix: spmatrix | sparray,
    *properties: Property,
    asarray: Callable = jnp.asarray,
    static_pattern: bool = False,
) -> Operator:
    """Wrap a two-dimensional SciPy sparse matrix or array by its COO entries.

    Duplicate entries add. Pass promises as to `sx.sparse`. `asarray` converts the
    values and coordinates to JAX by default. Enable JAX x64 for 64-bit values or
    wide coordinates, or supply another converter such as `torch.as_tensor`. Set
    `static_pattern=True` to build a `StaticSparse` operator for sparse direct plans.
    """
    if not issparse(matrix):
        raise TypeError("from_scipy expects a SciPy sparse matrix or array")
    if matrix.ndim != 2:
        raise ValueError("from_scipy expects a two-dimensional sparse matrix or array")
    coo = matrix.tocoo()
    if asarray is jnp.asarray and not jax.config.x64_enabled:
        limit = np.iinfo(np.int32).max
        wide = (
            max(coo.shape) > limit + 1
            and max(coo.row.max(initial=0), coo.col.max(initial=0)) > limit
        )
        if jax.dtypes.canonicalize_dtype(coo.dtype) != coo.dtype or wide:
            raise ValueError("Enable JAX x64 or pass asarray to preserve SciPy values and indices")
    if static_pattern:
        return static_sparse(
            asarray(coo.data),
            tuple(coo.row.tolist()),
            tuple(coo.col.tolist()),
            coo.shape,
            *properties,
        )
    return sparse(asarray(coo.data), asarray(coo.row), asarray(coo.col), coo.shape, *properties)


def to_scipy(a: Operator, *, format: str = "coo") -> sparray:
    """Copy sparse entries to a SciPy sparse array, preserving the orientation.

    Duplicate entries add. Torch tensors are detached and copied to the CPU;
    no dense matrix is formed. `format` is "coo", "csr" or "csc".
    """
    if not isinstance(a, (Sparse, StaticSparse)):
        raise TypeError(
            "to_scipy expects a Sparse or StaticSparse operator; "
            "use sx.to_dense(a) for dense conversion"
        )
    if format not in ("coo", "csr", "csc"):
        raise ValueError('format must be "coo", "csr" or "csc"')

    def concrete(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().resolve_conj().resolve_neg().numpy()
        return np.array(value, copy=True)

    values, rows, cols = map(concrete, (a.values, a.rows, a.cols))
    if isinstance(a, StaticSparse) and a.coalesce is not None:
        rows, cols = rows[list(a.coalesce)], cols[list(a.coalesce)]
    if a.orientation in ("transpose", "adjoint"):
        rows, cols = cols, rows
    if a.orientation in ("adjoint", "conjugate"):
        values = values.conj()
    return coo_array((values, (rows, cols)), shape=a.shape).asformat(format)


__all__ = ["from_scipy", "to_scipy"]
