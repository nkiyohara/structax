"""Sparse Cholesky updates and downdates."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype
from ...errors import Unsupported
from ...fields import static
from ...ir import guard, require
from ...kernels.declare import inexact
from ...operators import Array, Factored, Identity, Operator
from ...operators.helpers import array_input
from ...queries import Query
from ...result import Status
from ...rules.core import reduction
from .analysis import (
    SparseOrdering,
    SparseTriangular,
    StaticSparse,
    _analyze,
    _at,
    _inverse_order,
    _pattern,
    _stack,
    stored_values,
)
from .factor import _rows_of_triangle, _sparse_congruence, _sparse_permutation
from .kernels import _indices, _sparse_update

_UPDATE = "T. A. Davis and W. W. Hager, Modifying a Sparse Cholesky Factorization (1999)"


_MULTI_UPDATE = (
    "T. A. Davis and W. W. Hager, Multiple-Rank Modifications of a Sparse Cholesky "
    "Factorization (2001)"
)


def _cholesky_storage(a):
    if isinstance(a, SparseTriangular):
        order, lower = tuple(range(a.shape[0])), a
    else:
        parts = _sparse_congruence(a.factorization if isinstance(a, Factored) else a)
        if parts is None or not isinstance(parts[2], Identity):
            return None
        order, lower, _ = parts
    if lower.lower and not lower.unit and lower.orientation == "plain":
        return order, lower
    return None


@lru_cache(maxsize=128)
def _update_pattern(n, rows, cols, support):
    edges = set(zip(rows, cols, strict=True))
    for column in support:
        edges.update((i, j) for p, i in enumerate(column) for j in column[:p])
    pattern_rows, pattern_cols = zip(*sorted(edges), strict=True) if edges else ((), ())
    analysis = _analyze(n, pattern_rows, pattern_cols, SparseOrdering.NATURAL, None)
    touched = set(i for column in support for i in column)
    for j in range(n):
        if j in touched and analysis.parent[j] != -1:
            touched.add(analysis.parent[j])
    return analysis, tuple(sorted(touched))


def _update_layout(factor, vector, dense_shape=None):
    order, lower = _cholesky_storage(factor)
    n = lower.shape[0]
    if isinstance(vector, StaticSparse):
        inverse = _inverse_order(order)
        rows, cols = _pattern(vector)
        support = [[] for _ in range(vector.shape[1])]
        for i, j in zip(rows, cols, strict=True):
            support[j].append(inverse[i])
        support = tuple(tuple(sorted(column)) for column in support)
    else:
        # Dense update columns may contain an entry in every row.
        support = (tuple(range(n)),) if prod(dense_shape or vector.shape) else ()
    return _update_pattern(n, lower.rows, lower.cols, support)


def _fixed_rank_one(a, vector):
    return (
        isinstance(a, SparseTriangular)
        and not isinstance(vector, StaticSparse)
        and len(vector.shape) == 1
    )


@dataclass(frozen=True, repr=False, kw_only=True)
class SparseCholeskyUpdate(Query):
    """The stored lower factor of P + alpha U Uᴴ."""

    vector: Array
    alpha: Array
    pattern: tuple | None = static(default=None)
    update_shape: tuple[int, int] | None = static(default=None)

    def output_spec(self, properties):
        _, lower = _cholesky_storage(self.operator)
        vector = _update_vector(self.vector, self.pattern, None)
        shape = lower.values.shape
        if self.update_shape is not None or not _fixed_rank_one(self.operator, vector):
            shape = (_update_layout(self.operator, vector, self.update_shape)[0].nnz,)
        return shape, inexact(lower.values, self.vector, self.alpha)

    def factored(self, result) -> Factored:
        """Use the updated factor as an operator in the original coordinate order."""
        a, vector = self.operator, _update_vector(self.vector, self.pattern, self.update_shape)
        order, old = _cholesky_storage(a)
        if _fixed_rank_one(a, vector):
            lower = replace(old, values=result.value)
        else:
            pattern, _ = _update_layout(a, vector)
            lower = replace(old, values=result.value, rows=pattern.rows, cols=pattern.cols)
        column = (
            vector if isinstance(vector, StaticSparse) else _array_for_update(vector, old.shape[0])
        )
        original = (a @ a.H if isinstance(a, SparseTriangular) else a) + self.alpha * (
            column @ column.H
        )
        if order == tuple(range(old.shape[0])):
            root = lower
        else:
            root = _sparse_permutation(order, lower.values).H @ lower
        return Factored(original, root @ root.H, result.status)


def _array_for_update(vector, n):
    from ...operators import dense

    return dense(k.reshape(vector, shape=(n, 1)) if len(vector.shape) == 1 else vector)


def sparse_cholesky_update(factor: Operator, u, alpha=1.0) -> SparseCholeskyUpdate:
    """Ask to factor P + α U Uᴴ from an existing sparse Cholesky factor.

    A vector with a bare lower factor uses its fixed pattern. A matrix or a
    static sparse update can add fill. A supplied factored operator uses the
    original coordinate order for U.
    """
    if _cholesky_storage(factor) is None:
        raise TypeError("sparse_cholesky_update needs a non-unit lower sparse Cholesky factor")
    if not isinstance(u, StaticSparse):
        u = np.asarray(u) if not hasattr(u, "shape") else u
        if len(u.shape) not in (1, 2):
            raise ValueError("the update must be a vector or a matrix")
        u = array_input(u, len(u.shape))
    if u.shape[0] != factor.shape[0]:
        raise ValueError("the update must have one entry per factor row")
    if type(alpha) not in (int, float):
        alpha = array_input(alpha, 0)
        if canonical_dtype(alpha).kind == "c":
            raise TypeError("the update weight must be real")
    pattern = shape = None
    if isinstance(u, StaticSparse):
        pattern = u.rows, u.cols, u.size, u.coalesce, u.orientation
        u = u.values
    elif len(u.shape) == 2:
        shape = tuple(u.shape)
        # A query vector's trailing axis would be interpreted as a batched result.
        u = k.reshape(u, shape=(prod(shape),))
    return SparseCholeskyUpdate(
        operator=factor, vector=u, alpha=alpha, pattern=pattern, update_shape=shape
    )


def _update_vector(values, pattern, shape):
    if shape is not None:
        return k.reshape(values, shape=shape)
    if pattern is None:
        return values
    rows, cols, size, coalesce, orientation = pattern
    return StaticSparse(values, rows, cols, size, coalesce, orientation=orientation)


@reduction(
    SparseCholeskyUpdate,
    proof="Structax.Sparse.cholesky_update",
    reference=_UPDATE,
)
def update_sparse_cholesky(
    a: SparseTriangular, vector: Array, alpha: Array, pattern: tuple, update_shape: tuple
) -> Array:
    """Propagate one rank-one modification through the columns of the existing factor."""
    if pattern is not None or update_shape is not None or not _fixed_rank_one(a, vector):
        raise Unsupported("the fixed-pattern update takes one vector in factor coordinates")
    n = a.shape[0]
    dtype = inexact(a.values, vector, alpha)
    values = k.astype(a.values, dtype=dtype)
    if not n:
        return values
    alpha = k.add(k.real(k.zeros((), dtype=dtype, like=values)), alpha)
    columns = _rows_of_triangle(a.cols, a.rows, n)
    safe_alpha = k.isfinite(alpha)
    vector = k.where(
        k.eq(alpha, 0),
        k.zeros(vector.shape, dtype=dtype, like=vector),
        k.astype(vector, dtype=dtype),
    )
    work = [_at(vector, i) for i in range(n)]
    active = k.sum(k.astype(k.ne(vector, 0), dtype="index"))
    zeros = k.zeros((), dtype="index", like=vector)
    updated, valid, in_pattern = [None] * len(a.rows), [], []
    beta = alpha
    for j, column in enumerate(columns):
        p = next((p for i, p in column if i == j), None)
        if p is None:
            raise Unsupported("a Cholesky update needs a stored diagonal in every column")
        old = k.real(_at(values, p))
        wj = work[j]
        active = k.sub(active, k.astype(k.ne(wj, 0), dtype="index"))
        count, next_count = zeros, zeros
        old_valid = k.isfinite(old) & (old > 0) & k.eq(k.imag(_at(values, p)), 0)
        ratio = k.div(wj, k.where(old_valid, old, 1))
        radicand = k.add(1, k.mul(beta, k.power(k.abs(ratio), exponent=2)))
        holds = old_valid & k.isfinite(radicand) & (radicand > 0)
        root = k.banded_cholesky(k.reshape(k.where(holds, radicand, 1), shape=(1, 1)), width=0)
        root = k.getitem(root, index=(0, 0))
        updated[p] = k.astype(k.mul(old, root), dtype=dtype)
        for i, p in column:
            if i == j:
                continue
            wi = work[i]
            old_entry = _at(values, p)
            count = k.add(count, k.astype(k.ne(wi, 0), dtype="index"))
            # The tail of u in the old Schur complement and the new factor column.
            remaining = k.sub(wi, k.mul(old_entry, ratio))
            numerator = k.add(old_entry, k.mul(k.mul(beta, wi), k.conj(ratio)))
            updated[p] = k.div(numerator, root)
            work[i] = remaining
            next_count = k.add(next_count, k.astype(k.ne(remaining, 0), dtype="index"))
        changes_column = k.ne(beta, 0) & k.ne(wj, 0)
        in_pattern.append(k.where(changes_column, k.eq(active, count), True))
        active = k.add(k.sub(active, count), next_count)
        valid.append(holds)
        beta = k.div(beta, k.where(holds, radicand, 1))

    entries = _stack(updated, values)
    pattern_status = require(k.all(_stack(in_pattern, values)), Status.VIOLATED)
    numerical_status = require(
        safe_alpha & k.all(_stack(valid, values)) & k.all(k.isfinite(entries))
    )
    return guard(entries, pattern_status, numerical_status)


@reduction(
    SparseCholeskyUpdate,
    where=lambda a: _cholesky_storage(a) is not None,
    proof="Structax.Sparse.cholesky_multiple_update",
    reference=_MULTI_UPDATE,
)
def update_sparse_cholesky_columns(
    a: Operator, vector: Array, alpha: Array, pattern: tuple, update_shape: tuple
) -> Array:
    """Update the factor on a static fill envelope using the carried rank-k correction."""
    vector = _update_vector(vector, pattern, update_shape)
    if _fixed_rank_one(a, vector):
        raise Unsupported("a single vector uses the supplied lower factor's fixed pattern")
    order, lower = _cholesky_storage(a)
    analysis, touched = _update_layout(a, vector)
    n = lower.shape[0]
    if isinstance(vector, StaticSparse):
        rows, cols = _pattern(vector)
        size = vector.shape[1]
        dtype = inexact(lower.values, vector.values, alpha)
        w = k.astype(stored_values(vector, dtype=dtype), dtype=dtype)
        slots = tuple(i * size + j for i, j in zip(rows, cols, strict=True))
        w = k.reshape(k.scatter_add(w, _indices(slots, w), n=n * size), shape=(n, size))
    else:
        dtype = inexact(lower.values, vector, alpha)
        w = k.reshape(
            k.astype(vector, dtype=dtype),
            shape=(n, vector.shape[1] if len(vector.shape) == 2 else 1),
        )
    w = k.gather(w, _indices(order, w))
    values = k.astype(lower.values, dtype=dtype)
    padded = k.concatenate((values, k.zeros((1,), dtype=dtype, like=values)))
    old_slots = {(i, j): p for p, (i, j) in enumerate(zip(lower.rows, lower.cols, strict=True))}
    if any((j, j) not in old_slots for j in range(n)):
        raise Unsupported("a Cholesky update needs a stored diagonal in every column")
    slots = tuple(
        old_slots.get((i, j), len(old_slots)) for i, j in zip(analysis.rows, analysis.cols)
    )
    initial = k.gather(padded, _indices(slots, values))
    ptr = analysis.column_ptr
    diagonal_values = k.gather(initial, _indices(ptr[:-1], initial))
    valid_input = k.all(k.isfinite(values)) & k.all(
        (k.real(diagonal_values) > 0) & k.eq(k.imag(diagonal_values), 0)
    )
    alpha = k.add(k.real(k.zeros((), dtype=dtype, like=values)), alpha)
    result, valid = _sparse_update(
        initial,
        w,
        alpha,
        _indices(analysis.rows, values),
        _indices(ptr, values),
        _indices(touched, values),
        entries=sum(ptr[j + 1] - ptr[j] for j in touched),
    )
    return guard(result, require(valid_input & valid))
