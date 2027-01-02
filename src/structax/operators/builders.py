"""Construct linear maps in normal form."""

from __future__ import annotations

from cmath import isfinite
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import reduce
from itertools import pairwise
from operator import add, index
from typing import Any

import numpy as np

from .. import kernels
from ..backends import arithmetic_dtype, array_dtype, backend_of, canonical_dtype
from ..backends.accuracy import spectral_gap
from ..fields import ShapeOnlyArray, is_subnormal, literal_zero, map_leaves
from ..kernels.callbacks import ActionCallback, OperatorFactory
from ..properties import (
    Property,
    assume,
    hermitian,
    invertible,
    normal,
    positive_definite,
    positive_semidefinite,
    require_operator,
    symmetric,
    unitary,
    validate_builder,
)
from .base import Entrywise, Operator, as_tensor_network, same
from .expressions import (
    Block,
    BlockDiagonal,
    Inverse,
    Kronecker,
    MappedDirectSum,
    NullSpace,
    Product,
    Pseudoinverse,
    SingularValueFunction,
    Sum,
    _factors,
    operators_in,
)
from .helpers import (
    Array,
    DType,
    _aligned,
    _bijective_indices,
    _index_array,
    _inexact_kind,
    _same_dtype,
    _square,
    array_input,
    exact_weight,
    multiply_weight,
    promote_dtypes,
    spectral_rank,
    static_size,
)
from .leaves import (
    DCT,
    DFT,
    DST,
    Banded,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Linear,
    Orthonormal,
    Permutation,
    ReflectiveTridiagonal,
    Selection,
    Sparse,
    SymplecticForm,
    Toeplitz,
    Triangular,
    Zero,
)


def dense(matrix: Array, *properties: Property) -> Operator:
    """A stored matrix.

    Args:
        matrix: A two-dimensional array of shape ``(m, n)``.
        *properties: Promises about the matrix, such as `stx.positive_definite`.

    Returns:
        An m × n operator that holds `matrix` as given.

    Examples:
        >>> A = stx.dense(np.array([[4.0, 2.0], [2.0, 2.0]]), stx.positive_definite)
        >>> print(stx.compute(stx.solve(A, np.array([6.0, 4.0]))))
        [1. 1.]
    """
    matrix = array_input(matrix, 2)
    return assume(Dense(matrix), *properties)


def diag(values: Array, *properties: Property) -> Operator:
    """The diagonal matrix with these entries.

    Every query costs O(n): solves divide, `logdet` sums logs, and `inv` and the
    matrix functions act entrywise.

    Args:
        values: A one-dimensional array of length ``n``.
        *properties: Promises about the matrix, such as `stx.positive_definite` when
            every entry is positive.

    Returns:
        The n × n operator diag(values).

    Examples:
        >>> D = stx.diag(np.array([1.0, 2.0, 4.0]), stx.positive_definite)
        >>> print(stx.compute(stx.diagonal(stx.inv(D))))
        [1.   0.5  0.25]
        >>> print(round(float(stx.compute(stx.logdet(D))), 4))
        2.0794
    """
    if isinstance(values, Operator):
        graph = as_tensor_network(values)
        if len(graph.signature.axes) != 1:
            raise ValueError("diagonal entries need a one-dimensional tensor")
        return assume(graph._recut((0,), ()).expose_as_input(), *properties)
    return assume(Diagonal(array_input(values, 1)), *properties)


def identity(n: int, *, dtype: DType = None) -> Operator:
    """The identity on 𝔽ⁿ.

    Args:
        n: The static order.
        dtype: The entry dtype, or ``"real"`` or ``"complex"`` to fix only the field.
            With the default, the identity takes its dtype from the operators and
            vectors it meets.
    """
    size = static_size(n, "identity order")
    if dtype is not None and not (isinstance(dtype, str) and dtype in ("real", "complex")):
        dtype = arithmetic_dtype(dtype)
    return Identity(n if isinstance(n, kernels.Poly) else size, dtype)


def identity_like(a: Operator, *, dtype: DType = None) -> Operator:
    """The identity of the same order and dtype as a square operator."""
    require_operator("identity_like", a)
    if not _square(a):
        raise ValueError(f"identity_like needs a square operator, got {a.shape}")
    return identity(a.shape[0], dtype=a.dtype if dtype is None else dtype)


def triangular(matrix: Array, *, lower: bool = True, unit: bool = False) -> Operator:
    """The lower or upper triangle of `matrix`, as a triangular operator.

    Args:
        matrix: A square array. Entries outside the chosen triangle are ignored.
        lower: Keep the lower triangle if true, the upper triangle otherwise.
        unit: Treat the diagonal as ones, ignoring the stored diagonal.

    Examples:
        The entry above the diagonal is ignored:

        >>> L = stx.triangular(np.array([[2.0, 9.0], [1.0, 1.0]]))
        >>> print(stx.compute(stx.solve(L, np.array([2.0, 3.0]))))
        [1. 2.]
        >>> U = stx.triangular(np.array([[5.0, 1.0], [9.0, 5.0]]), lower=False, unit=True)
        >>> print(stx.compute(U @ np.ones(2)))
        [2. 1.]
    """
    matrix = array_input(matrix, 2)
    if int(matrix.shape[0]) != int(matrix.shape[1]):
        raise ValueError("a triangular matrix must be square")
    return Triangular(matrix, lower, unit)


def orthonormal(matrix: Array) -> Operator:
    """A matrix whose columns you promise are orthonormal.

    Args:
        matrix: An m × k array with m ≥ k and Qᴴ Q = I. The promise is not checked
            when the operator is built.

    Examples:
        A solve with a square orthonormal matrix is the application of its adjoint:

        >>> Q = stx.orthonormal(np.array([[0.0, -1.0], [1.0, 0.0]]))
        >>> b = np.array([1.0, 2.0])
        >>> print(stx.compute(stx.solve(Q, b)), stx.compute(Q.H @ b))
        [ 2. -1.] [ 2. -1.]
    """
    matrix = array_input(matrix, 2)
    if int(matrix.shape[0]) < int(matrix.shape[1]):
        raise ValueError("orthonormal columns require rows >= columns")
    return Orthonormal(matrix)


def permutation(indices: Array) -> Operator:
    """The permutation `x ↦ x[indices]`, with each index occurring once.

    Planned actions and signed determinants report VIOLATED for invalid indices.
    """
    indices = _index_array(indices, "permutation indices")
    return Permutation(indices)


def permutation_from_bijection(indices: Array) -> Permutation:
    """Wrap indices constructed as a bijection by a kernel."""
    return Permutation(indices, properties=frozenset({_bijective_indices}))


def selection(
    indices: Array | slice | range, n: int, *, distinct: bool = False, like: Array | None = None
) -> Operator:
    """The selection `x ↦ x[indices]` of entries of a vector of length `n`.

    For k indices this is a k × n operator, and `selection(i, n).H @ y` adds y back
    into those entries. Repeated indices are allowed unless `distinct` is set. An
    index outside [0, n) makes the answer `VIOLATED`. NumPy indices retain their
    bounds when transferred to JAX; enable `jax_enable_x64` for coordinates and
    dimensions that require 64-bit indexing.

    Args:
        indices: A one-dimensional integer array, or a static ``slice`` or ``range``
            with a positive step. A slice or range records the spacing, so a
            principal submatrix of a structured operator can keep its structure,
            without inspecting array values; it also implies `distinct`. Every
            second row and column of a Toeplitz matrix is again Toeplitz.
        n: The static length of the input vector.
        distinct: Promise pairwise distinct indices. Duplicates report `VIOLATED`.
        like: Optional reference array for index placement. Host coordinates retain
            their original bounds when an execution backend uses narrower indices.

    Raises:
        ValueError: If a slice or range has a step below 1, or a range leaves
            [0, n].

    Examples:
        >>> T = stx.toeplitz(np.array([2.0, 1.0, 0.5, 0.25]))
        >>> R = stx.selection(slice(None, None, 2), 4)
        >>> print(stx.compute(stx.linalg.dense_entries(R @ T @ R.H)))
        [[2.  0.5]
         [0.5 2. ]]
    """
    n = static_size(n, "selection size n")
    interval = None
    if isinstance(indices, (slice, range)):
        if isinstance(indices, slice):
            start, stop, step = indices.indices(n)
        else:
            start, stop, step = indices.start, indices.stop, indices.step
        if step < 1:
            raise ValueError("static selection requires a slice or range with a positive step")
        stop = max(start, stop)
        if not 0 <= start <= stop <= n:
            raise ValueError("static selection interval must lie in [0, n]")
        length = len(range(start, stop, step))
        # One spelling per index set, so equal selections share a plan.
        stop = start + step * (length - 1) + 1 if length else start
        interval = (start, stop) if step == 1 or length < 2 else (start, stop, step)
        offsets = kernels.arange(n=length) if like is None else kernels.arange(like, n=length)
        indices = (offsets if step == 1 else offsets * step) + start
        distinct = True
    else:
        indices = _index_array(indices, "selection indices")
        if like is not None:
            indices = backend_of(like).place_indices(indices, like=like)
    if n == 0 and int(indices.shape[0]) != 0:
        raise ValueError("a selection from zero entries requires empty indices")
    return Selection(indices, n, distinct=distinct, interval=interval)


def sparse(
    values: Array, rows: Array, cols: Array, shape: tuple[int, int], *properties: Property
) -> Operator:
    """The m × n matrix with `values[k]` at `(rows[k], cols[k])`.

    Entries at the same coordinates add. A coordinate outside the shape makes the
    answer `VIOLATED`. As for `selection`, enable `jax_enable_x64` for coordinates
    beyond the range of 32 bits. For a pattern known when the plan is built, which
    allows a fill-reducing ordering and sparse Cholesky, use `stx.sparsity.static_sparse`.

    Args:
        values: A one-dimensional array of entries.
        rows: Row indices, of the same length as `values`.
        cols: Column indices, of the same length as `values`.
        shape: The static pair ``(m, n)``.
        *properties: Promises about the matrix, such as `stx.hermitian`.

    Examples:
        >>> values = np.array([4.0, 1.0, 1.0, 3.0])
        >>> S = stx.sparse(values, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), (2, 2))
        >>> print(stx.compute(S @ np.ones(2)))
        [5. 4.]
    """
    if not isinstance(shape, (tuple, list)):
        raise TypeError("sparse shape must be a pair of static nonnegative integers")
    if len(shape) != 2:
        raise ValueError("sparse shape must have two dimensions")
    size = tuple(static_size(n, "sparse dimension") for n in shape)
    values = array_input(values, 1)
    rows = _index_array(rows, "sparse rows")
    cols = _index_array(cols, "sparse columns")
    if values.shape != rows.shape or values.shape != cols.shape:
        raise ValueError("sparse values, rows and columns must have equal lengths")
    if 0 in size and values.shape[0] != 0:
        raise ValueError("a sparse matrix with a zero dimension requires empty coordinates")
    return assume(Sparse(values, rows, cols, size), *properties)


def linear(
    function: ActionCallback,
    shape: tuple[int, int],
    dtype: DType,
    *properties: Property,
    adjoint: ActionCallback | None = None,
    inputs: Sequence[Array] = (),
) -> Operator:
    """A map known only by its action, called as `function(x, *inputs)`.

    Without `adjoint`, the adjoint action comes from the backend's reverse-mode
    derivative of `function`.

    Args:
        function: The action ``x ↦ A x``, called as ``function(x, *inputs)`` on a
            vector of length n or an n × k block.
        shape: The static pair ``(m, n)``.
        dtype: The entry dtype of A.
        *properties: Promises about the map, such as `stx.positive_definite`.
        adjoint: The action ``y ↦ Aᴴ y``, called as ``adjoint(y, *inputs)``.
        inputs: Arrays the action depends on. Passing them here, rather than closing
            over them, lets derivatives and transformations reach them.

    No gradient reaches a PyTorch tensor that an action closes over. If one is being
    recorded and the action's output depends on it, computing with the operator raises
    `ValueError`. Pass the tensor in ``inputs`` or freeze it with `stx.stop_gradient`.
    """
    if len(shape) != 2:
        raise ValueError("linear requires a pair of nonnegative dimensions")
    size = tuple(static_size(n, "linear dimension") for n in shape)
    if not callable(function) or adjoint is not None and not callable(adjoint):
        raise TypeError("linear requires callable actions")
    return assume(
        Linear(tuple(inputs), function, size, arithmetic_dtype(dtype), adjoint), *properties
    )


def _product_on_support(factors):
    if len(factors) == 1:
        return factors[0]
    if any(isinstance(part, Entrywise) for part in factors):
        # A kernel need only be defined on the support of these selections.
        kept = []
        for part in factors:
            if isinstance(part, Entrywise):
                while (
                    kept
                    and kept[-1].axis_support is not None
                    and kept[-1].orientation in ("plain", "conjugate")
                ):
                    part = part._on_support(kept.pop())
            elif (
                part.axis_support is not None
                and part.orientation in ("transpose", "adjoint")
                and kept
                and isinstance(kept[-1], Entrywise)
            ):
                part = kept.pop()._on_support(part)
            kept.append(part)
        factors = tuple(kept)
        if len(factors) == 1:
            return factors[0]
    return Product(factors)


def multi_dot(operators: Sequence[Operator]) -> Operator:
    """The matrix product of the factors, in order. ``a @ b`` is ``multi_dot((a, b))``.

    Raises:
        ValueError: If adjacent factors have incompatible shapes.
    """
    factors = tuple(operators)
    if not factors:
        raise ValueError("multi_dot needs at least one factor")
    for factor in factors:
        require_operator("multi_dot", factor)
    for left, right in pairwise(factors):
        if int(left.shape[1]) != int(right.shape[0]):
            raise ValueError(f"incompatible product {left.shape} and {right.shape}")
    factors = tuple(part for factor in factors for part in _factors(factor))
    if len(factors) == 1:
        return factors[0]
    if not any(part.intrinsic_isometry or part.basis_matrix is not None for part in factors):
        return _product_on_support(factors)
    suffix = [None]
    for part in reversed(factors):
        suffix.append(promote_dtypes(part.dtype, suffix[-1]))
    dtype = suffix.pop()
    retained_dtype = None
    remaining = []
    for part in factors:
        rest_dtype = suffix.pop()
        # An index map stores its unit coefficients' dtype as metadata.
        if part.index_storage is not None and remaining:
            previous = remaining[-1]
            if isinstance(previous, Identity) and not previous.properties:
                remaining.pop()
                part = replace(part, scalar_type=promote_dtypes(previous.dtype, part.dtype))
        if isinstance(part, Identity) and not part.properties:
            if remaining and remaining[-1].index_storage is not None:
                previous = remaining[-1]
                remaining[-1] = replace(
                    previous, scalar_type=promote_dtypes(previous.dtype, part.dtype)
                )
                retained_dtype = promote_dtypes(retained_dtype, part.dtype)
                continue
            if _same_dtype(promote_dtypes(retained_dtype, rest_dtype), dtype):
                continue
        retained_dtype = promote_dtypes(retained_dtype, part.dtype)
        if remaining and part.intrinsic_isometry and not isinstance(part, Identity):
            preceding = remaining[-1]
            if same(preceding, part.H):
                remaining.pop()
                continue
        remaining.append(part)
    if not remaining:
        return identity(factors[0].shape[0], dtype=dtype)
    if not _same_dtype(promote_dtypes(*(p.dtype for p in remaining)), dtype):
        remaining.insert(0, identity(factors[0].shape[0], dtype=dtype))
    return _product_on_support(tuple(remaining))


def kron(*factors: Operator) -> Operator:
    """The Kronecker product A₁ ⊗ A₂ ⊗ ⋯, acting on row-major flattened arrays.

    `solve`, `logdet` and `diagonal(inv(·))` cost what they cost on the factors, never
    the (mn)³ of the full m n × m n matrix: a solve factors each Aᵢ once, and the log
    determinant combines the factors' log determinants.

    For stored matrices a and b, `stx.compute(kron(dense(a), dense(b)) @ X.ravel())`
    is `(a @ X @ b.T).ravel()`. The factors may have any shapes; nested Kronecker
    products are flattened.

    Examples:
        >>> a, b = np.diag([1.0, 2.0]), np.array([[2.0, 1.0], [1.0, 2.0]])
        >>> K = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
        >>> X = np.arange(4.0).reshape(2, 2)
        >>> print(stx.compute(K @ X.ravel()), (a @ X @ b.T).ravel())
        [ 1.  2. 14. 16.] [ 1.  2. 14. 16.]
        >>> print(round(float(stx.compute(stx.logdet(K))), 4))
        3.5835
    """
    if not factors:
        raise ValueError("kron needs at least one factor")
    for factor in factors:
        require_operator("kron", factor)
    parts = tuple(
        part
        for factor in factors
        for part in (
            factor.factors if isinstance(factor, Kronecker) and not factor.properties else (factor,)
        )
    )
    if len(parts) == 1:
        return parts[0]
    result = Kronecker(parts)
    if any(part.erased_source is not None for part in parts):
        # Stored entries can be nonfinite, and functions can fail on their
        # operands. Only implicit coefficients need no numerical action.
        if all((part.guarded_source or part).implicit_coefficients for part in parts):
            return _checked_zero(result, result.dtype)
    return result


def kron_sum(*operators: Operator) -> Operator:
    """The Kronecker sum A ⊕ B = A ⊗ I + I ⊗ B, and its extension to more terms.

    Each square operator acts on its own axis of a row-major tensor, in order. A
    Sylvester or Lyapunov equation is a solve with ``kron_sum(A, B)``.

    Raises:
        ValueError: If fewer than two operators are given, or one is not square.

    Examples:
        The solve of ``A X + X Bᵀ = C`` for a 2 × 2 matrix ``X``, in row-major order:

        >>> A, B = stx.diag(np.array([1.0, 2.0])), stx.diag(np.array([1.0, 3.0]))
        >>> X = stx.compute(stx.solve(stx.kron_sum(A, B), np.ones(4)))
        >>> print(np.asarray(X).reshape(2, 2).round(4))
        [[0.5    0.25  ]
         [0.3333 0.2   ]]
    """
    for a in operators:
        require_operator("kron_sum", a)
    if len(operators) < 2:
        raise ValueError("kron_sum needs at least two operators")
    if not all(_square(a) for a in operators):
        raise ValueError("kron_sum needs square operators")
    units = tuple(identity(a.shape[0], dtype=a.dtype) for a in operators)
    return reduce(add, (kron(*units[:i], a, *units[i + 1 :]) for i, a in enumerate(operators)))


def block(rows: Sequence[Sequence[Operator | None]]) -> Operator:
    """A block matrix from rows of blocks.

    Args:
        rows: A rectangular grid of operators. `None` is a zero block; each block row
            and block column needs at least one operator to fix its size.

    Raises:
        ValueError: If the grid is ragged or the block sizes disagree.

    Examples:
        >>> A, B = stx.diag(np.array([2.0, 2.0])), stx.dense(np.ones((2, 1)))
        >>> M = stx.block([[A, B], [None, stx.diag(np.ones(1))]])
        >>> print(M.shape, stx.compute(stx.solve(M, np.array([3.0, 3.0, 1.0]))))
        (3, 3) [1. 1. 1.]
    """
    rows = tuple(tuple(row) for row in rows)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("block requires a nonempty rectangular grid")
    for row in rows:
        for part in row:
            if part is not None:
                require_operator("block", part)

    def extent(parts, axis):
        sizes = [part.shape[axis] for part in parts if part is not None]
        if not sizes or any(int(size) != int(sizes[0]) for size in sizes):
            raise ValueError("block sizes in a row or column must be defined and consistent")
        return sizes[0]

    heights = tuple(extent(row, 0) for row in rows)
    widths = tuple(extent(column, 1) for column in zip(*rows, strict=True))
    dtype = promote_dtypes(*(part.dtype for row in rows for part in row if part is not None))
    return Block(
        tuple(
            tuple(
                part if part is not None else Zero((heights[i], widths[j]), dtype)
                for j, part in enumerate(row)
            )
            for i, row in enumerate(rows)
        )
    )


def block_diag(*blocks: Operator) -> Operator:
    """The block-diagonal matrix with these blocks, which need not be square.

    Examples:
        >>> upper = stx.dense(np.array([[1.0, 1.0], [0.0, 1.0]]))
        >>> M = stx.block_diag(stx.diag(np.array([2.0])), upper)
        >>> print(stx.compute(stx.solve(M, np.array([2.0, 2.0, 1.0]))))
        [1. 1. 1.]
    """
    if not blocks:
        raise ValueError("block_diag needs at least one block")
    for part in blocks:
        require_operator("block_diag", part)
    parts = tuple(
        part
        for block in blocks
        for part in (
            block.blocks if isinstance(block, BlockDiagonal) and not block.properties else (block,)
        )
    )
    return parts[0] if len(parts) == 1 else BlockDiagonal(parts)


def multiply(a: Operator, b: Operator) -> Operator:
    """The entrywise (Hadamard) product A ∘ B of two operators of one shape."""
    require_operator("multiply", a)
    require_operator("multiply", b)
    if not _aligned(a.shape, b.shape):
        raise ValueError("entrywise multiplication requires equal shapes")
    if a.entry_support is not None and isinstance(b, Entrywise):
        return b._on_support(a)
    if b.entry_support is not None and isinstance(a, Entrywise):
        return a._on_support(b)
    if (
        isinstance(a, Kronecker)
        and isinstance(b, Kronecker)
        and len(a.factors) == len(b.factors)
        and all(_aligned(x.shape, y.shape) for x, y in zip(a.factors, b.factors))
    ):
        result = kron(*(multiply(x, y) for x, y in zip(a.factors, b.factors)))
        kept = (
            a.properties
            & b.properties
            & {hermitian, symmetric, positive_definite, positive_semidefinite}
        )
        return assume(result, *kept)
    if (
        isinstance(a, BlockDiagonal)
        and isinstance(b, BlockDiagonal)
        and len(a.blocks) == len(b.blocks)
        and all(_aligned(x.shape, y.shape) for x, y in zip(a.blocks, b.blocks))
    ):
        result = block_diag(*(multiply(x, y) for x, y in zip(a.blocks, b.blocks)))
        kept = (
            a.properties
            & b.properties
            & {hermitian, symmetric, positive_definite, positive_semidefinite}
        )
        return assume(result, *kept)
    left, right = as_tensor_network(a), as_tensor_network(b)
    if left.signature != right.signature:
        left = left.reshape(a.shape)._recut((0,), (1,))
        right = right.reshape(b.shape)._recut((0,), (1,))
    return left.multiply(right)


def circulant(column: Array, *properties: Property) -> Operator:
    """The circulant matrix with this first column, diagonalized by `dft`.

    Args:
        column: A nonempty one-dimensional array c, so that entry (i, j) is
            c[(i − j) mod n].
        *properties: Promises about the matrix.

    Examples:
        >>> C = stx.circulant(np.array([3.0, 1.0, 0.0, 0.0]))
        >>> print(stx.compute(C @ np.array([1.0, 0.0, 0.0, 0.0])))
        [3. 1. 0. 0.]
        >>> print(np.round(stx.compute(stx.solve(C, np.ones(4))), 4))
        [0.25 0.25 0.25 0.25]
    """
    column = array_input(column, 1)
    if not int(column.shape[0]):
        raise ValueError("a circulant needs a nonempty column")
    return assume(Circulant(column), *properties)


def toeplitz(
    column: Array, *properties: Property, row: Array | None = None, n: int | None = None
) -> Operator:
    """The Toeplitz matrix with this first column, and this first row when given.

    Stores O(n) entries and applies in O(n log n) by circulant embedding. A positive
    definite Toeplitz matrix is solved and its log determinant found by a superfast
    factorization in O(n log² n); any other invertible one by an O(n²) pivoted
    Cauchy-like (GKO) LU.

    Without `row`, the entries above the diagonal are the conjugates of those below
    and the diagonal is `column[0]`, so the matrix is Hermitian when that entry is
    real.

    Args:
        column: The first column, with between one and n entries.
        *properties: Promises about the matrix.
        row: The first row, with between one and n entries. Its first entry is
            ignored.
        n: The order. Entries beyond those given are zero. Defaults to the length
            of `column`.

    Examples:
        The symmetric second-difference matrix tridiag(−1, 2, −1):

        >>> T = stx.toeplitz(np.array([2.0, -1.0, 0.0]), stx.positive_definite)
        >>> print(stx.compute(T @ np.ones(3)))
        [1. 0. 1.]
        >>> print(np.round(stx.compute(stx.solve(T, np.array([1.0, 0.0, 1.0]))), 4))
        [1. 1. 1.]
    """
    column = array_input(column, 1)
    row = None if row is None else array_input(row, 1)
    n = column.shape[0] if n is None else n
    if (
        not 0 < int(column.shape[0]) <= index(n)
        or row is not None
        and not 0 < int(row.shape[0]) <= int(n)
    ):
        raise ValueError("Toeplitz row and column must have between one and n stored entries")
    return assume(Toeplitz(column, row, n), *properties)


def hankel(column: Array, *properties: Property, row: Array | None = None) -> Operator:
    """Hankel matrix with the given first column and last row.

    The first row entry is ignored; omitted trailing entries are zero.
    """
    column = array_input(column, 1)
    n = int(column.shape[0])
    if not n:
        raise ValueError("a Hankel matrix needs a nonempty column")
    row = (
        kernels.zeros((n,), dtype=column.dtype, like=column) if row is None else array_input(row, 1)
    )
    width = int(row.shape[0])
    if not width:
        raise ValueError("a Hankel matrix needs a nonempty row")
    size = max(n, width)
    reversal = permutation(kernels.flip(kernels.arange(column, n=n)))
    result = toeplitz(kernels.flip(column), row=row, n=size)
    if n < size:
        result = selection(kernels.arange(column, n=n), size) @ result
    result = reversal @ result
    if width < size:
        result = result @ selection(kernels.arange(row, n=width), size).T
    return assume(result, *properties)


def tridiagonal_toeplitz(
    n: int, *properties: Property, diagonal: float | Array = 2.0, off_diagonal: float | Array = -1.0
) -> Operator:
    """A symmetric tridiagonal Toeplitz matrix with real scalar coefficients.

    The defaults give the second-difference matrix with Dirichlet boundaries,
    diagonalized by `dst`.

    Args:
        n: The static order.
        diagonal: The real diagonal entry.
        off_diagonal: The real entry on the first sub- and superdiagonal.
        *properties: Promises about the matrix.
    """
    validate_builder(properties, n=n, diagonal=diagonal, off_diagonal=off_diagonal)
    n = index(n)
    if n < 1:
        raise ValueError("a tridiagonal Toeplitz matrix needs positive order")
    coefficients = (diagonal, off_diagonal)
    arrays = tuple(array_input(value, 0) for value in coefficients)
    native = tuple(value for value in coefficients if hasattr(value, "shape"))
    backend = backend_of(*native)
    # NumPy literals follow JAX's width restriction only on the JAX backend.
    dtypes = tuple(arithmetic_dtype(backend.literal_source(value)) for value in arrays)
    if any(dtype.kind == "c" for dtype in dtypes):
        raise ValueError("a symmetric tridiagonal Toeplitz matrix needs real coefficients")
    like = native[0] if native else None
    entries = tuple(
        array
        if hasattr(value, "shape")
        else kernels.mul(kernels.ones((), dtype=promote_dtypes(*dtypes), like=like), value)
        for value, array in zip(coefficients, arrays, strict=True)
    )
    column = kernels.concatenate(tuple(value[None] for value in entries))
    return toeplitz(column[:n], *properties, n=n)


def banded(bands: Sequence[Array], offsets: Sequence[int], *properties: Property) -> Operator:
    """The square banded matrix with `bands[i]` on the diagonal at `offsets[i]`.

    Args:
        bands: One-dimensional arrays. The band at offset k of an n × n matrix has
            n − |k| entries.
        offsets: Distinct diagonal offsets, positive above the main diagonal.
        *properties: Promises about the matrix.

    Examples:
        The symmetric tridiagonal matrix tridiag(−1, 2, −1):

        >>> bands = (2 * np.ones(4), -np.ones(3), -np.ones(3))
        >>> T = stx.banded(bands, (0, -1, 1), stx.positive_definite)
        >>> print(np.round(stx.compute(stx.solve(T, np.array([1.0, 0.0, 0.0, 1.0]))), 4))
        [1. 1. 1. 1.]
    """
    bands = tuple(array_input(band, 1) for band in bands)
    # Plain integers first. A subclass of int can make equal offsets look distinct.
    offsets = tuple(index(offset) for offset in offsets)
    if not bands or len(bands) != len(offsets) or len(set(offsets)) != len(offsets):
        raise ValueError("banded needs one nonempty band per distinct offset")
    orders = {int(band.shape[0]) + abs(offset) for band, offset in zip(bands, offsets, strict=True)}
    if len(orders) != 1 or any(int(band.shape[0]) == 0 for band in bands):
        raise ValueError("band lengths must equal the common order minus the absolute offset")
    return assume(Banded(bands, offsets), *properties)


def dft(n: int) -> Operator:
    """The unitary discrete DFT transform on 𝔽ⁿ."""
    if index(n) <= 0:
        raise ValueError("a DFT transform needs positive order")
    return DFT(n)


def dst(n: int) -> Operator:
    """The orthogonal discrete sine transform (DST-I) on ℝⁿ."""
    if index(n) <= 0:
        raise ValueError("a sine transform needs positive order")
    return DST(n)


def mapped_direct_sum(function: OperatorFactory[Operator], *arrays: Array) -> Operator:
    """The direct sum of `function(a₀[i], a₁[i], …)` for every i, where every array has
    the same leading axis. `function` is called once, to learn the structure of a block;
    the arrays are stored whole. `function` may only arrange the slices into an operator:
    every array of the block must be one of the slices it was given, unchanged.

    Examples:
        Two 2 × 2 blocks from a stack of shape ``(2, 2, 2)``:

        >>> blocks = np.array([4.0 * np.eye(2), 16.0 * np.eye(2)])
        >>> M = stx.structures.mapped_direct_sum(
        ...     lambda b: stx.dense(b, stx.positive_definite), blocks
        ... )
        >>> print(M.shape, stx.compute(stx.solve(M, np.ones(4))))
        (4, 4) [0.25   0.25   0.0625 0.0625]
    """
    if not arrays or any(not a.shape for a in arrays):
        raise ValueError("mapped_direct_sum needs at least one array with a leading axis")
    count = arrays[0].shape[0]
    if not int(count) or any(a.shape[0] != count for a in arrays):
        raise ValueError("mapped_direct_sum arrays must have the same nonempty leading axis")
    slices = tuple(ShapeOnlyArray(tuple(a.shape[1:]), canonical_dtype(a)) for a in arrays)
    operand = function(*slices)
    require_operator("mapped_direct_sum", operand)
    by_slice = dict(zip(map(id, slices), arrays, strict=True))

    def batched(path, value):
        if id(value) not in by_slice:
            raise ValueError(f"mapped_direct_sum block{path} must be an unchanged input slice")
        return by_slice[id(value)]

    return MappedDirectSum(map_leaves(operand, batched), count)


def _literal_reciprocal(weight: Any) -> Any:
    """`1 / weight` for a literal, rounded, or `None` where the weight or the reciprocal is
    zero or not finite, or the weight is subnormal. An array has no literal reciprocal."""
    if type(weight) not in (int, float, complex) or is_subnormal(weight):
        return None
    try:
        reciprocal = 1 / weight
        usable = isfinite(weight) and isfinite(reciprocal) and not literal_zero(reciprocal)
    except (OverflowError, ZeroDivisionError):
        return None
    return reciprocal if usable else None


def _exact_reciprocal(weight: Any, part: Operator) -> Any:
    """The reciprocal of a literal where it is exact and no thread can flush it to zero."""
    reciprocal = _literal_reciprocal(weight)
    if reciprocal is None or is_subnormal(reciprocal):
        return None
    product = multiply_weight(exact_weight(weight), exact_weight(reciprocal))
    return reciprocal if product == (1, 0) else None


def _checked_reciprocal(weight: Any, part: Operator) -> Any:
    """The rounded reciprocal of a literal, unless the inverse of `part` cancels an inverse.

    (w A⁻¹)⁻¹ = w⁻¹ A needs an invertible A, which only the solve with A checks.
    An array weight also has to be checked, by the rules that divide by it.
    """
    reciprocal = _literal_reciprocal(weight)
    if reciprocal is None:
        return None
    kept = set(map(id, operators_in(inv(part))))
    cancels = any(a.requires_domain_check and id(a) not in kept for a in operators_in(part))
    return None if cancels else reciprocal


def _coefficient_reciprocal(weight: Any, part: Operator) -> Any:
    """Any reciprocal that uncovers the coefficient of an inverse written apart."""
    if type(weight) not in (int, float, complex) and isinstance(part, Inverse):
        return 1 / weight
    return _literal_reciprocal(weight)


def inv(a: Operator) -> Operator:
    """The inverse, as a map. Nothing is computed until a query asks.

    `inv` distributes over products, Kronecker products and block-diagonal
    matrices, and returns the adjoint of a unitary operator. It moves a weight out of
    the inverse only when its reciprocal is exact, as in ``inv(2 * A) = 0.5 * inv(A)``.
    ``inv(3 * A)`` keeps the 3, so `certify` checks an answer against that problem and
    not against a rounded 1/3.

    Raises:
        ValueError: If `a` is not square.

    Examples:
        >>> K_inv = stx.inv(stx.diag(np.array([2.0, 4.0]), stx.positive_definite))
        >>> print(stx.compute(K_inv @ np.ones(2)), stx.compute(stx.trace(K_inv)))
        [0.5  0.25] 0.75
    """
    return _inverse(a, _exact_reciprocal)


def computed_inverse(a: Operator) -> Operator:
    """`inv` for a step of a computation, which may round the reciprocal of a literal.

    It drops no check: an array weight and a weighted inverse stay under the inverse. A
    query must keep the problem as the user wrote it, so build queries with `inv`.
    """
    return _inverse(a, _checked_reciprocal)


def _inverse(a: Operator, reciprocal_of: Callable[[Any, Operator], Any]) -> Operator:
    require_operator("inv", a)
    if not _square(a):
        raise ValueError(f"inverse requires a square operator, got {a.shape}")
    if (inverse := a.known_inverse()) is not None:
        return inverse
    if isinstance(a, Identity):
        return a
    if isinstance(a, Inverse):
        result = a.operand
    elif unitary in a.properties or a.intrinsic_unitary:
        return a.H
    elif isinstance(a, Kronecker) and all(map(_square, a.factors)):
        result = kron(*(_inverse(factor, reciprocal_of) for factor in a.factors))
    elif isinstance(a, BlockDiagonal) and all(map(_square, a.blocks)):
        result = block_diag(*(_inverse(part, reciprocal_of) for part in a.blocks))
    elif isinstance(a, Product) and all(map(_square, a.factors)):
        result = multi_dot((_inverse(factor, reciprocal_of) for factor in reversed(a.factors)))
    elif isinstance(a, MappedDirectSum) and not a.properties:
        operand = a.block
        return replace(
            a,
            block=operand.operand
            if isinstance(operand, Inverse) and not operand.properties
            else Inverse(operand),
        )
    elif isinstance(a, Sum) and not a.properties and len(a.terms) == 1:
        weight = a.weights[0]
        if literal_zero(weight):
            if int(a.shape[0]) == 0:
                return a
            raise ValueError("Cannot invert an operator multiplied by zero")
        if (reciprocal := reciprocal_of(weight, a.terms[0])) is not None:
            return Sum((reciprocal,), (_inverse(a.terms[0], reciprocal_of),))
        return Inverse(a)
    else:
        return Inverse(a)
    kept = a.properties.intersection(
        (
            hermitian,
            symmetric,
            normal,
            invertible,
            unitary,
            positive_semidefinite,
            positive_definite,
        )
    )
    return assume(result, *kept) if kept else result


def _checked_zero(source, dtype):
    """The zero map of this shape, with any checks of the operator it replaces."""
    return source._syntax.canonical_sum((0,), (source,), shape=source.shape, dtype=dtype)


def pinv(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The Moore–Penrose pseudoinverse as a map.

    With neither `rtol` nor `rank`, only resolved nonzero singular values and exact
    zeros are accepted.

    Args:
        a: Any operator.
        rtol: Discard singular values below ``rtol · σ_max``. If any singular value
            is within ``8 * max(m, n) * eps * σ_max`` of the cutoff, the result is
            `UNRESOLVED` and its value and derivatives are NaN. Here ``eps`` is
            machine epsilon in the singular values' precision.
        rank: Promise the exact rank, so that zero singular modes can be identified
            to working precision. Exclusive with `rtol`.
    """
    require_operator("pinv", a)
    rank = spectral_rank(a, rtol, rank)
    if rank is None and not a.properties:
        if isinstance(a, Zero) and rtol is None:
            return a.T
        if min(map(int, a.shape)) == 0:
            return Zero(a.shape[::-1], a.dtype)
        if isinstance(a, Identity) or a.basis_storage is not None:
            if rtol is None:
                return a.H
            # A weak identity can still be bound in single precision.
            dtype = _inexact_kind(a.dtype)
            precision = np.finfo(dtype if isinstance(dtype, np.dtype) else np.float32)
            gap = spectral_gap(max(a.shape, key=int), precision)
            if rtol < 1 - gap:
                return a.H
            if rtol > 1 + gap:
                return _checked_zero(a.H, dtype)
        if rtol is None and isinstance(a, Pseudoinverse) and a.rtol is None and a.rank is None:
            return a.operand
    if (
        rank is None
        and rtol is None
        and _square(a)
        and (a.properties.intersection((unitary, invertible, positive_definite)))
    ):
        return inv(a)
    if isinstance(a, Sum) and not a.properties and len(a.terms) == 1:
        (weight,) = a.weights
        if type(weight) in (int, float, complex) and weight and np.isfinite(weight):
            scale = 1 / weight
            if scale and np.isfinite(scale):
                return scale * pinv(a.terms[0], rtol=rtol, rank=rank)
    return Pseudoinverse(a, rtol=rtol, rank=rank)


def null_space(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The orthogonal projector onto the kernel of `a`, on its input space.

    Args:
        a: Any operator.
        rtol: Include right singular directions below ``rtol · σ_max`` in the kernel.
            If any singular value is within ``8 * max(m, n) * eps * σ_max`` of the
            cutoff, the result is `UNRESOLVED` and its value and derivatives are NaN.
            Here ``eps`` is machine epsilon in the singular values' precision.
        rank: Promise the exact rank of `a`. Exclusive with `rtol`.
    """
    require_operator("null_space", a)
    rank = spectral_rank(a, rtol, rank)
    if rtol is not None:
        if not min(map(int, a.shape)) and not a.properties:
            return identity(a.shape[1], dtype=_inexact_kind(a.dtype))
        return NullSpace(a, rtol=rtol)
    if a.intrinsic_unitary and rank in (None, a.shape[1]) and not a.stored_statuses:
        n = a.shape[1]
        dtype = _inexact_kind(a.dtype)
        return Zero((n, n), dtype)
    if not a.properties:
        n = a.shape[1]
        dtype = _inexact_kind(a.dtype)
        if (rank is None or rank == 0) and (isinstance(a, Zero) or not min(map(int, a.shape))):
            return identity(n, dtype=dtype) + _checked_zero(a.H @ a, dtype)
        if a.index_storage is not None and a.basis_storage is not None and rank in (None, n):
            return _checked_zero(a.H @ a, dtype)
    return NullSpace(a, rtol=rtol, rank=rank)


def orth_complement(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The orthogonal projector onto the complement of the range of `a`.

    This is ``null_space(a.H, rtol=rtol, rank=rank)``, on the output space of `a`.
    """
    require_operator("orth_complement", a)
    return null_space(a.H, rtol=rtol, rank=rank)


def inverse_operand(operator):
    """The coefficient K when this operator is K⁻¹ written apart, as `inv` distributes
    it over products, Kronecker products and direct sums; None when it is not a pure
    inverse."""
    parts = tuple(operators_in(operator))
    if not any(isinstance(part, Inverse) for part in parts) or not _square(operator):
        return None
    # A cancelled inverse remains in the expression to check its domain.
    if any(
        isinstance(part, Sum) and len(part.terms) == 1 and literal_zero(part.weights[0])
        for part in parts
    ):
        return None
    candidate = _inverse(operator, _coefficient_reciprocal)
    if not any(isinstance(part, Inverse) for part in operators_in(candidate)):
        return candidate
    return None


def coefficient(a):
    """The operator K that a named solve of `a` = K⁻¹ runs on: the operand of an explicit
    inverse, with the promises every inverse keeps, whatever it contains; else the whole
    coefficient of an inverse written apart; None when `a` is no inverse at all."""
    return inv(a) if isinstance(a, Inverse) else inverse_operand(a)


def low_rank(u: Array | Operator, v: Array | Operator | None = None) -> Operator:
    """The low-rank product U Vᴴ, or U Uᴴ when V is omitted.

    Added to an operator with fast solves, such as `diag(d) + low_rank(U)`, it gives
    solves, `logdet` and `diagonal(inv(·))` at O(n k²) through the Woodbury identity
    and the matrix determinant lemma, sharing one k × k Cholesky factor. The n × n
    matrix is never formed.

    Args:
        u: An m × k array or operator.
        v: An n × k array or operator. Defaults to `u`, which gives a Hermitian positive
            semidefinite term.

    Examples:
        >>> K = stx.diag(np.ones(3), stx.positive_definite) + stx.low_rank(np.ones((3, 1)))
        >>> x, logdet = stx.compute((stx.solve(K, np.ones(3)), stx.logdet(K)))
        >>> print(x, round(float(logdet), 4))
        [0.25 0.25 0.25] 1.3863
    """
    left = u if isinstance(u, Operator) else dense(u)
    right = left if v is None else (v if isinstance(v, Operator) else dense(v))
    return left @ right.H


def dct(n: int) -> DCT:
    """The orthogonal DCT-II on ℝⁿ, with rows ordered from constant to highest frequency.

    It diagonalizes `reflective_tridiagonal`, the stencil with Neumann boundaries.
    """
    n = index(n)
    if n < 1:
        raise ValueError("a cosine transform needs positive order")
    return DCT(n)


def reflective_tridiagonal(
    n: int, *properties: Property, diagonal: Any = 2.0, off_diagonal: Any = -1.0
) -> ReflectiveTridiagonal:
    """The symmetric tridiagonal stencil with ghost values x₋₁ = x₀ and xₙ = xₙ₋₁.

    The defaults give the second-difference matrix with Neumann boundaries,
    diagonalized by `dct`.

    Args:
        n: The static order.
        diagonal: The real diagonal coefficient.
        off_diagonal: The real coefficient on the neighbours.
        *properties: Promises about the matrix.
    """
    validate_builder(properties, n=n, diagonal=diagonal, off_diagonal=off_diagonal)
    n = index(n)
    if n < 1:
        raise ValueError("a reflective stencil needs positive order")
    diagonal, off_diagonal = array_input(diagonal, 0), array_input(off_diagonal, 0)
    if any(array_dtype(v).kind == "c" for v in (diagonal, off_diagonal)):
        raise ValueError("the symmetric reflective stencil needs real coefficients")
    return assume(ReflectiveTridiagonal(diagonal, off_diagonal, n), *properties)


def symplectic_form(m: int, *, dtype: DType = None) -> Operator:
    """The canonical symplectic form J = [[0, I], [−I, 0]] of order 2m.

    J maps (q, p) to (p, −q). It is real, orthogonal and skew-symmetric, with
    J² = −I. A matrix S is symplectic when Sᵀ J S = J; see `stx.properties.symplectic`.

    Args:
        m: The static half-order.
        dtype: A signed real dtype. By default J takes its dtype from what it meets.
    """
    size = static_size(m, "symplectic form half-order")
    if dtype not in (None, "real"):
        dtype = arithmetic_dtype(dtype)
        if dtype.kind not in "fi":
            raise ValueError("symplectic form dtype must be signed and real")
    return SymplecticForm(size, dtype, properties=frozenset((unitary,)))


def polar(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The polar factor Uᵣ Vᵣᴴ of a, from its thin SVD restricted to r singular pairs.

    For a of full rank, A = (U Vᴴ)(V Σ Vᴴ) is the polar decomposition, and U Vᴴ is
    the nearest matrix with orthonormal columns (or rows) in the Frobenius norm. By
    default the input must have full rank; a rank-deficient input is `UNRESOLVED`
    unless `rank` or `rtol` selects the retained subspace.

    Args:
        a: Any operator, square or rectangular.
        rtol: Retain singular values above ``rtol · σ_max``.
        rank: Promise the exact rank r. Exclusive with `rtol`.

    Returns:
        A lazy operator of the shape of `a`. Use `singular_value_function` for
        U diag(f(s)) Vᴴ with other scalar maps.
    """
    require_operator("polar", a)
    return SingularValueFunction(a, rank=spectral_rank(a, rtol, rank), rtol=rtol)
