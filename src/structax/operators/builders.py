"""Construct linear maps in normal form."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import reduce
from itertools import pairwise
from operator import add, index
from typing import Any

import numpy as np

from .. import kernels
from ..backends import arithmetic_dtype, backend_of, canonical_dtype
from ..fields import ShapeOnlyArray, map_leaves
from ..properties import (
    Property,
    assume,
    hermitian,
    invertible,
    normal,
    positive_definite,
    positive_semidefinite,
    symmetric,
    unitary,
)
from .base import Entrywise, Operator, same, tensor_view
from .expressions import (
    Block,
    BlockDiagonal,
    Hadamard,
    Inverse,
    Kronecker,
    MatrixFunction,
    NullSpace,
    Product,
    Pseudoinverse,
    SingularValueMap,
    Stack,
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
    promote_dtypes,
    spectral_rank,
    static_size,
)
from .leaves import (
    AxisPermutation,
    Banded,
    Circulant,
    Cosine,
    Dense,
    Diagonal,
    Fourier,
    Identity,
    Linear,
    Orthonormal,
    Permutation,
    ReflectiveTridiagonal,
    Selection,
    Sine,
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
    """
    matrix = array_input(matrix, 2)
    return assume(Dense(matrix), *properties)


def diag(values: Array, *properties: Property) -> Operator:
    """The diagonal matrix with these entries.

    Args:
        values: A one-dimensional array of length ``n``.
        *properties: Promises about the matrix, such as `stx.positive_definite` when
            every entry is positive.

    Returns:
        The n × n operator diag(values).
    """
    if isinstance(values, Operator):
        graph = tensor_view(values)
        if len(graph.signature.axes) != 1:
            raise ValueError("diagonal entries need a one-dimensional tensor")
        return assume(graph.repartition((0,), ()).batch_diagonal(), *properties)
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
    if not isinstance(a, Operator):
        raise TypeError("identity_like expects an operator")
    if not _square(a):
        raise ValueError(f"identity_like needs a square operator, got {a.shape}")
    return identity(a.shape[0], dtype=a.dtype if dtype is None else dtype)


def triangular(matrix: Array, *, lower: bool = True, unit: bool = False) -> Operator:
    """The lower or upper triangle of `matrix`, as a triangular operator.

    Args:
        matrix: A square array. Entries outside the chosen triangle are ignored.
        lower: Keep the lower triangle if true, the upper triangle otherwise.
        unit: Treat the diagonal as ones, ignoring the stored diagonal.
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


def axis_permutation(shape: Sequence[int], axes: Sequence[int]) -> Operator:
    """Permute tensor axes after reshaping a vector to ``shape`` in row-major order.

    The result is a square orthogonal operator of order ``prod(shape)``. Applying
    it uses only reshape and transpose, including for multiple right-hand sides.
    For example, ``axis_permutation((4, 4), (1, 0))`` is the commutation matrix.

    Args:
        shape: The static tensor shape of the input vector.
        axes: Every axis of `shape` exactly once, in the output order, as for
            ``transpose``. Negative axes count from the end.

    Returns:
        The operator taking ``x`` to ``x.reshape(shape).transpose(axes).ravel()``.

    Raises:
        ValueError: If `axes` is not a permutation of the tensor axes.
    """
    shape = tuple(static_size(d, "tensor dimension") for d in shape)
    axes = tuple(index(axis) for axis in axes)
    rank = len(shape)
    if len(axes) != rank or any(axis < -rank or axis >= rank for axis in axes):
        raise ValueError("axes must be a permutation of the tensor axes")
    axes = tuple(axis % rank for axis in axes)
    if len(set(axes)) != rank:
        raise ValueError("axes must be a permutation of the tensor axes")
    return AxisPermutation(shape, axes)


def permutation_from_bijection(indices: Array) -> Permutation:
    """Wrap indices constructed as a bijection by a kernel."""
    return Permutation(indices, properties=frozenset({_bijective_indices}))


def select(indices: Array | slice | range, n: int, *, distinct: bool = False) -> Operator:
    """The selection `x ↦ x[indices]` of entries of a vector of length `n`.

    For k indices this is a k × n operator, and `select(i, n).H @ y` adds y back
    into those entries. Repeated indices are allowed unless `distinct` is set. An
    index outside [0, n) makes the answer `VIOLATED`. NumPy indices retain their
    bounds when transferred to JAX; enable `jax_enable_x64` for coordinates and
    dimensions that require 64-bit indexing.

    Args:
        indices: A one-dimensional integer array, or a static ``slice(start, stop)``
            or ``range(start, stop)`` with step 1. A slice or range records
            contiguity, so a principal submatrix of a structured operator can keep
            its structure, without inspecting array values; it also implies
            `distinct`.
        n: The static length of the input vector.
        distinct: Promise pairwise distinct indices. Duplicates report `VIOLATED`.

    Raises:
        ValueError: If a slice or range has a step other than 1, or a range leaves
            [0, n].
    """
    n = static_size(n, "selection size n")
    interval = None
    if isinstance(indices, (slice, range)):
        if isinstance(indices, slice):
            start, stop, step = indices.indices(n)
        else:
            start, stop, step = indices.start, indices.stop, indices.step
        if step != 1:
            raise ValueError("static selection requires a contiguous slice or range with step 1")
        stop = max(start, stop)
        if not 0 <= start <= stop <= n:
            raise ValueError("static selection interval must lie in [0, n]")
        interval = start, stop
        indices = kernels.arange(n=stop - start) + start
        distinct = True
    indices = _index_array(indices, "selection indices")
    if n == 0 and int(indices.shape[0]) != 0:
        raise ValueError("a selection from zero entries requires empty indices")
    return Selection(indices, n, distinct=distinct, interval=interval)


def sparse(
    values: Array, rows: Array, cols: Array, shape: tuple[int, int], *properties: Property
) -> Operator:
    """The m × n matrix with `values[k]` at `(rows[k], cols[k])`.

    Entries at the same coordinates add. A coordinate outside the shape makes the
    answer `VIOLATED`. As for `select`, enable `jax_enable_x64` for coordinates
    beyond the range of 32 bits. For a pattern known when the plan is built, which
    allows a fill-reducing ordering and sparse Cholesky, use `static_sparse`.

    Args:
        values: A one-dimensional array of entries.
        rows: Row indices, of the same length as `values`.
        cols: Column indices, of the same length as `values`.
        shape: The static pair ``(m, n)``.
        *properties: Promises about the matrix, such as `stx.hermitian`.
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
    function: Callable[..., Array],
    shape: tuple[int, int],
    dtype: DType,
    *properties: Property,
    adjoint: Callable[..., Array] | None = None,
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
                    and isinstance(kept[-1], Selection)
                    and kept[-1].orientation in ("plain", "conjugate")
                ):
                    part = part._on_support(kept.pop())
            elif (
                isinstance(part, Selection)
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


def product(*factors: Operator) -> Operator:
    """The matrix product of the factors, in order. ``a @ b`` is ``product(a, b)``.

    Raises:
        ValueError: If adjacent factors have incompatible shapes.
    """
    if not factors:
        raise ValueError("product needs at least one factor")
    if not all(isinstance(factor, Operator) for factor in factors):
        raise TypeError("product needs operator factors")
    for left, right in pairwise(factors):
        if int(left.shape[1]) != int(right.shape[0]):
            raise ValueError(f"incompatible product {left.shape} and {right.shape}")
    factors = tuple(part for factor in factors for part in _factors(factor))
    if len(factors) == 1:
        return factors[0]
    if not any(
        isinstance(part, (Identity, Orthonormal, Fourier, Sine, AxisPermutation))
        for part in factors
    ):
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
        if isinstance(part, (Selection, Permutation, AxisPermutation)) and remaining:
            previous = remaining[-1]
            if isinstance(previous, Identity) and not previous.properties:
                remaining.pop()
                part = replace(part, scalar_type=promote_dtypes(previous.dtype, part.dtype))
        if isinstance(part, Identity) and not part.properties:
            if remaining and isinstance(remaining[-1], (Selection, Permutation, AxisPermutation)):
                previous = remaining[-1]
                remaining[-1] = replace(
                    previous, scalar_type=promote_dtypes(previous.dtype, part.dtype)
                )
                retained_dtype = promote_dtypes(retained_dtype, part.dtype)
                continue
            if _same_dtype(promote_dtypes(retained_dtype, rest_dtype), dtype):
                continue
        retained_dtype = promote_dtypes(retained_dtype, part.dtype)
        if remaining and isinstance(part, (Orthonormal, Fourier, Sine, AxisPermutation)):
            preceding = remaining[-1]
            if same(preceding, part.H) and (
                _square(part) or part.orientation in ("plain", "conjugate")
            ):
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

    For stored matrices a and b, `kron(dense(a), dense(b)).matvec(X.ravel())` equals
    `(a @ X @ b.T).ravel()`. The factors may have any shapes; nested Kronecker
    products are flattened.
    """
    if not factors:
        raise ValueError("kron needs at least one factor")
    parts = tuple(
        part
        for factor in factors
        for part in (
            factor.factors if isinstance(factor, Kronecker) and not factor.properties else (factor,)
        )
    )
    return parts[0] if len(parts) == 1 else Kronecker(parts)


def kron_sum(*operators: Operator) -> Operator:
    """The Kronecker sum A ⊕ B = A ⊗ I + I ⊗ B, and its extension to more terms.

    Each square operator acts on its own axis of a row-major tensor, in order. A
    Sylvester or Lyapunov equation is a solve with ``kron_sum(A, B)``.

    Raises:
        ValueError: If fewer than two operators are given, or one is not square.
    """
    if len(operators) < 2:
        raise ValueError("kron_sum needs at least two operators")
    if not all(isinstance(a, Operator) for a in operators):
        raise TypeError("kron_sum needs operator arguments")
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
    """
    rows = tuple(tuple(row) for row in rows)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("block requires a nonempty rectangular grid")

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
    """The block-diagonal matrix with these blocks, which need not be square."""
    if not blocks:
        raise ValueError("block_diag needs at least one block")
    parts = tuple(
        part
        for block in blocks
        for part in (
            block.blocks if isinstance(block, BlockDiagonal) and not block.properties else (block,)
        )
    )
    return parts[0] if len(parts) == 1 else BlockDiagonal(parts)


def hadamard(a: Operator, b: Operator) -> Operator:
    """The entrywise (Hadamard) product A ∘ B of two operators of one shape."""
    if not _aligned(a.shape, b.shape):
        raise ValueError("entrywise multiplication requires equal shapes")
    if isinstance(a, Sparse) and isinstance(b, Entrywise):
        return b._on_support(a)
    if isinstance(b, Sparse) and isinstance(a, Entrywise):
        return a._on_support(b)
    if (
        isinstance(a, Kronecker)
        and isinstance(b, Kronecker)
        and len(a.factors) == len(b.factors)
        and all(_aligned(x.shape, y.shape) for x, y in zip(a.factors, b.factors))
    ):
        result = kron(*(hadamard(x, y) for x, y in zip(a.factors, b.factors)))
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
        result = block_diag(*(hadamard(x, y) for x, y in zip(a.blocks, b.blocks)))
        kept = (
            a.properties
            & b.properties
            & {hermitian, symmetric, positive_definite, positive_semidefinite}
        )
        return assume(result, *kept)
    return Hadamard(a, b)


def circulant(column: Array, *properties: Property) -> Operator:
    """The circulant matrix with this first column, diagonalized by `fourier`.

    Args:
        column: A nonempty one-dimensional array c, so that entry (i, j) is
            c[(i − j) mod n].
        *properties: Promises about the matrix.
    """
    column = array_input(column, 1)
    if not int(column.shape[0]):
        raise ValueError("a circulant needs a nonempty column")
    return assume(Circulant(column), *properties)


def toeplitz(
    column: Array, *properties: Property, row: Array | None = None, n: int | None = None
) -> Operator:
    """The Toeplitz matrix with this first column, and this first row when given.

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
        result = select(kernels.arange(column, n=n), size) @ result
    result = reversal @ result
    if width < size:
        result = result @ select(kernels.arange(row, n=width), size).T
    return assume(result, *properties)


def tridiagonal_toeplitz(
    n: int, diagonal=2.0, off_diagonal=-1.0, *properties: Property
) -> Operator:
    """A symmetric tridiagonal Toeplitz matrix with real scalar coefficients.

    The defaults give the second-difference matrix with Dirichlet boundaries,
    diagonalized by `sine`.

    Args:
        n: The static order.
        diagonal: The real diagonal entry.
        off_diagonal: The real entry on the first sub- and superdiagonal.
        *properties: Promises about the matrix.
    """
    n = index(n)
    if n < 1:
        raise ValueError("a tridiagonal Toeplitz matrix needs positive order")
    coefficients = (diagonal, off_diagonal)
    arrays = tuple(array_input(value, 0) for value in coefficients)
    native = tuple(value for value in coefficients if hasattr(value, "shape"))
    backend = backend_of(*native)
    # NumPy literals follow JAX's width restriction only on the JAX backend.
    dtypes = tuple(
        arithmetic_dtype(value if backend.name == "jax" else value.dtype) for value in arrays
    )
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
    """
    bands = tuple(array_input(band, 1) for band in bands)
    offsets = tuple(offsets)
    if not bands or len(bands) != len(offsets) or len(set(offsets)) != len(offsets):
        raise ValueError("banded needs one nonempty band per distinct offset")
    offsets = tuple(index(offset) for offset in offsets)
    orders = {int(band.shape[0]) + abs(offset) for band, offset in zip(bands, offsets, strict=True)}
    if len(orders) != 1 or any(int(band.shape[0]) == 0 for band in bands):
        raise ValueError("band lengths must equal the common order minus the absolute offset")
    return assume(Banded(bands, offsets), *properties)


def fourier(n: int) -> Operator:
    """The unitary discrete Fourier transform on 𝔽ⁿ."""
    if index(n) <= 0:
        raise ValueError("a Fourier transform needs positive order")
    return Fourier(n)


def sine(n: int) -> Operator:
    """The orthogonal discrete sine transform (DST-I) on ℝⁿ."""
    if index(n) <= 0:
        raise ValueError("a sine transform needs positive order")
    return Sine(n)


def direct_sum(function: Callable[..., Operator], *arrays: Array) -> Operator:
    """The direct sum of `function(a₀[i], a₁[i], …)` for every i, where every array has
    the same leading axis. `function` is called once, to learn the structure of a block;
    the arrays are stored whole. `function` may only arrange the slices into an operator:
    every array of the block must be one of the slices it was given, unchanged."""
    if not arrays or any(not a.shape for a in arrays):
        raise ValueError("direct_sum needs at least one array with a leading axis")
    count = arrays[0].shape[0]
    if not int(count) or any(a.shape[0] != count for a in arrays):
        raise ValueError("direct_sum arrays must have the same nonempty leading axis")
    slices = tuple(ShapeOnlyArray(tuple(a.shape[1:]), canonical_dtype(a)) for a in arrays)
    operand = function(*slices)
    if not isinstance(operand, Operator):
        raise TypeError("direct_sum function must return an operator")
    by_slice = dict(zip(map(id, slices), arrays, strict=True))

    def batched(path, value):
        if id(value) not in by_slice:
            raise ValueError(f"direct_sum block{path} must be an unchanged input slice")
        return by_slice[id(value)]

    return Stack(map_leaves(operand, batched), count)


def sqrt(a: Operator) -> Operator:
    """The principal square root of a square operator with nonnegative real eigenvalues.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    return MatrixFunction("sqrt")(a)


def exp(a: Operator) -> Operator:
    """The exponential of a square operator.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    return MatrixFunction("exp")(a)


def log(a: Operator) -> Operator:
    """The principal logarithm of a square operator with positive real eigenvalues.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    return MatrixFunction("log")(a)


def power(a: Operator, p: float) -> Operator:
    """`aᵖ` for a square operator.

    Any integer `p` is allowed, excluding zero eigenvalues when `p < 0`. A
    non-integer `p` needs nonnegative real eigenvalues, and positive real eigenvalues
    when `p < 0`.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    return MatrixFunction("power", p)(a)


def inv(a: Operator) -> Operator:
    """The inverse, as a map. Nothing is computed until a query asks.

    `inv` distributes over products, Kronecker products and block-diagonal
    matrices, and returns the adjoint of a unitary operator.

    Raises:
        ValueError: If `a` is not square.
    """
    if not _square(a):
        raise ValueError(f"inverse requires a square operator, got {a.shape}")
    if (inverse := a.explicit_inverse()) is not None:
        return inverse
    if isinstance(a, Identity):
        return a
    if isinstance(a, Inverse):
        result = a.operand
    elif unitary in a.properties or isinstance(
        a, (AxisPermutation, Permutation, Orthonormal, Fourier, Sine)
    ):
        return a.H
    elif isinstance(a, Kronecker) and all(map(_square, a.factors)):
        result = kron(*(inv(factor) for factor in a.factors))
    elif isinstance(a, BlockDiagonal) and all(map(_square, a.blocks)):
        result = block_diag(*(inv(part) for part in a.blocks))
    elif isinstance(a, Product) and all(map(_square, a.factors)):
        result = product(*(inv(factor) for factor in reversed(a.factors)))
    elif isinstance(a, Stack) and not a.properties:
        operand = a.operand
        return replace(
            a,
            operand=operand.operand
            if isinstance(operand, Inverse) and not operand.properties
            else Inverse(operand),
        )
    elif isinstance(a, Sum) and not a.properties and len(a.terms) == 1:
        weight = a.weights[0]
        if type(weight) in (int, float, complex) and weight == 0:
            if int(a.shape[0]) == 0:
                return a
            raise ValueError("Cannot invert an operator multiplied by zero")
        if isinstance(a.terms[0], Inverse) or (
            type(weight) in (int, float, complex)
            and np.isfinite(weight)
            and weight != 0
            and np.isfinite(1 / weight)
        ):
            return Sum((1 / weight,), (inv(a.terms[0]),))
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


def pinv(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The Moore–Penrose pseudoinverse as a map.

    With neither `rtol` nor `rank`, only resolved nonzero singular values and exact
    zeros are accepted.

    Args:
        a: Any operator.
        rtol: Discard singular values at or below ``rtol · σ_max``, as in `lstsq`.
        rank: Promise the exact rank, so that zero singular modes can be identified
            to working precision. Exclusive with `rtol`.
    """
    rank = spectral_rank(a, rtol, rank)
    if rank is None and not a.properties:
        if isinstance(a, Zero):
            return a.T
        if min(map(int, a.shape)) == 0:
            return Zero(a.shape[::-1], a.dtype)
        if isinstance(a, (Identity, Orthonormal, Permutation, Fourier, Sine)):
            if rtol is None or rtol < 1:
                return a.H
            return Zero(a.shape[::-1], _inexact_kind(a.dtype))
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
        rtol: Include right singular directions with singular values at or below
            ``rtol · σ_max`` in the kernel.
        rank: Promise the exact rank of `a`. Exclusive with `rtol`.
    """
    rank = spectral_rank(a, rtol, rank)
    if not a.properties:
        n = a.shape[1]
        dtype = _inexact_kind(a.dtype)
        if (rank is None or rank == 0) and (isinstance(a, Zero) or not min(map(int, a.shape))):
            return identity(n, dtype=dtype)
        if isinstance(a, (Identity, Permutation, Fourier, Sine)) and rank in (None, n):
            return (
                identity(n, dtype=dtype) if rtol is not None and rtol >= 1 else Zero((n, n), dtype)
            )
    return NullSpace(a, rtol=rtol, rank=rank)


def orth_complement(a: Operator, *, rtol: float | None = None, rank: int | None = None) -> Operator:
    """The orthogonal projector onto the complement of the range of `a`.

    This is ``null_space(a.H, rtol=rtol, rank=rank)``, on the output space of `a`.
    """
    return null_space(a.H, rtol=rtol, rank=rank)


def inverse_operand(operator):
    """The coefficient K when this operator is K⁻¹ written apart, as `inv` distributes
    it over products, Kronecker products and direct sums; None when it is not a pure
    inverse."""
    if any(isinstance(a, Inverse) for a in operators_in(operator)) and _square(operator):
        a = inv(operator)
        if not any(isinstance(part, Inverse) for part in operators_in(a)):
            return a
    return None


def coefficient(a):
    """The operator K that a named solve of `a` = K⁻¹ runs on: the operand of an explicit
    inverse, with the promises every inverse keeps, whatever it contains; else the whole
    coefficient of an inverse written apart; None when `a` is no inverse at all."""
    return inv(a) if isinstance(a, Inverse) else inverse_operand(a)


def low_rank(u: Array, v: Array | None = None) -> Operator:
    """`U Vᴴ`, or `U Uᴴ` without `v`: `dense(u) @ dense(v).H`.

    Args:
        u: An m × k array.
        v: An n × k array. Defaults to `u`, which gives a Hermitian positive
            semidefinite term.
    """
    left = dense(u)
    right = left if v is None else dense(v)
    return left @ right.H


def cosine(n: int) -> Cosine:
    """The orthogonal DCT-II on ℝⁿ, with rows ordered from constant to highest frequency.

    It diagonalizes `reflective_tridiagonal`, the stencil with Neumann boundaries.
    """
    n = index(n)
    if n < 1:
        raise ValueError("a cosine transform needs positive order")
    return Cosine(n)


def reflective_tridiagonal(
    n: int, diagonal: Any = 2.0, off_diagonal: Any = -1.0, *properties: Property
) -> ReflectiveTridiagonal:
    """The symmetric tridiagonal stencil with ghost values x₋₁ = x₀ and xₙ = xₙ₋₁.

    The defaults give the second-difference matrix with Neumann boundaries,
    diagonalized by `cosine`.

    Args:
        n: The static order.
        diagonal: The real diagonal coefficient.
        off_diagonal: The real coefficient on the neighbours.
        *properties: Promises about the matrix.
    """
    n = index(n)
    if n < 1:
        raise ValueError("a reflective stencil needs positive order")
    diagonal, off_diagonal = array_input(diagonal, 0), array_input(off_diagonal, 0)
    if any(canonical_dtype(v).kind == "c" for v in (diagonal, off_diagonal)):
        raise ValueError("the symmetric reflective stencil needs real coefficients")
    return assume(ReflectiveTridiagonal(diagonal, off_diagonal, n), *properties)


def symplectic_form(m: int, *, dtype: DType = None) -> Operator:
    """The canonical symplectic form J = [[0, I], [−I, 0]] of order 2m.

    J maps (q, p) to (p, −q). It is real, orthogonal and skew-symmetric, with
    J² = −I. A matrix S is symplectic when Sᵀ J S = J; see `stx.symplectic`.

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
    return SingularValueMap(a, rank=spectral_rank(a, rtol, rank), rtol=rtol)
