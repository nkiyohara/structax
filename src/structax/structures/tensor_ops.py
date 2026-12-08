"""Subsystem traces and factored unfoldings on row-major tensor grids."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from math import prod
from operator import add, mul
from typing import ClassVar

from .. import kernels
from ..backends import (
    backend_of,
    canonical_dtype,
    register_kinds,
    storage_backend,
    working_dtype,
)
from ..errors import Unsupported
from ..fields import static
from ..ir import ask, check, guard, hold
from ..operators import (
    Array,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Kronecker,
    Leaf,
    Operator,
    Product,
    Sum,
    Zero,
    axis_permutation,
    block_diag,
    dense,
    diag,
    identity,
    kron,
    orthonormal,
    product,
    same,
    select,
)
from ..operators.helpers import action_input, array_input, promote_dtypes, static_size
from ..operators.khatri_rao import khatri_rao
from ..properties import (
    assume,
    hermitian,
    implied,
    isometry,
    positive_definite,
    positive_semidefinite,
)
from ..queries import (
    Apply,
    Diag,
    Norm,
    SVDvals,
    Trace,
    action_dtype,
    apply,
    norm,
    working_precision,
)
from ..rules import Pullback, core_rules, derivative, infer, properties_of, reduction, tangent
from ..rules.derivatives import svdvals_pullback
from ..rules.differentials import singular_value_separation
from ..rules.norms import norm_pullback, norm_tangent
from ..rules.tangents import svdvals_tangent
from .tensor_train import TensorTrain

_TRACE_PROPERTIES = frozenset((hermitian, positive_semidefinite, positive_definite))


def _modes(axes, rank, name):
    axes = axes if isinstance(axes, tuple) else (axes,)
    normalized = []
    for axis in axes:
        try:
            axis = static_size(axis, name)
        except ValueError:
            axis += rank
        if not 0 <= axis < rank or axis in normalized:
            raise ValueError(f"{name} must name distinct modes of a rank-{rank} tensor")
        normalized.append(axis)
    return tuple(normalized)


def _complement(axes, rank):
    return tuple(axis for axis in range(rank) if axis not in axes)


def _at_modes(items, axes):
    return tuple(items[axis] for axis in axes)


def _cast(x, dtype):
    return x if canonical_dtype(x) == dtype else kernels.astype(x, dtype=dtype)


def _offsets(like, shape, axes):
    """Flat offsets from independently varying only the named tensor coordinates."""
    widths = _at_modes(shape, axes)
    index = kernels.arange(like, n=prod(widths))
    return sum(
        (
            coord * prod(shape[axis + 1 :])
            for axis, coord in zip(axes, kernels.grid_coordinates(index, widths), strict=True)
        ),
        index * 0,
    )


def _trace_dense(matrix, shape, axes, keep):
    """Gather just the matching pairs of traced coordinates from stored entries."""
    size = prod(shape)
    if not keep:
        return kernels.reshape(kernels.sum(kernels.diagonal(matrix)), shape=(1, 1))
    retained = _offsets(matrix, shape, keep)
    removed = _offsets(matrix, shape, axes)
    indices = retained[:, None] * size + retained[None, :]
    indices = indices[:, :, None] + (size + 1) * removed
    entries = kernels.gather(kernels.reshape(matrix, shape=(size * size,)), indices)
    return kernels.sum(entries, axis=2)


def _dense_partial(a, shape, axes, keep):
    # Structax.TensorOps.partialTrace_adjoint
    permutation = axis_permutation(shape, keep + axes).H
    count = prod(_at_modes(shape, axes))
    out = prod(_at_modes(shape, keep))

    def value(matrix):
        return _trace_dense(matrix, shape, axes, keep)

    def jvp(args, tangents, result):
        (direction,) = tangents
        return (
            kernels.zeros(result.shape, dtype=result.dtype, like=result)
            if direction is None
            else value(direction)
        )

    def vjp(args, result, cotangent):
        if cotangent is None:
            return (None,)
        index = kernels.arange(cotangent, n=count)
        diagonal = kernels.eq(index[:, None], index)
        grouped = kernels.where(diagonal[None, :, None, :], cotangent[:, None, :, None], 0)
        grouped = kernels.reshape(grouped, shape=(out * count, out * count))
        restored = permutation.matvec(grouped)
        return (kernels.transpose(permutation.matvec(kernels.transpose(restored))),)

    with storage_backend(a.matrix):
        matrix = backend_of(a.matrix).implicit(value, jvp=jvp, vjp=vjp)(a.matrix)
    return a.in_orientation(dense(matrix))


def _trace_train(a, axes):
    """Contract one physical diagonal at a time and absorb its bond transfer."""
    cores = []
    transfer = None
    for axis, core in enumerate(a.cores):
        left, size, _, right = map(int, core.shape)
        core = _cast(a.oriented(core), a.dtype)
        if axis in axes:
            bond = kernels.arange(core, n=left) * (size * size)
            offset = kernels.arange(core, n=size) * (size + 1)
            diagonal = kernels.gather(
                kernels.reshape(core, shape=(left * size * size, right)), bond[:, None] + offset
            )
            step = kernels.sum(diagonal, axis=1)
            transfer = step if transfer is None else kernels.matmul(transfer, step)
        else:
            if transfer is not None:
                joined = kernels.matmul(
                    transfer, kernels.reshape(core, shape=(left, size * size * right))
                )
                core = kernels.reshape(joined, shape=(transfer.shape[0], size, size, right))
                transfer = None
            cores.append(core)
    if not cores:
        return dense(transfer)
    if transfer is not None:
        left, rows, cols, rank = cores[-1].shape
        joined = kernels.matmul(
            kernels.reshape(cores[-1], shape=(left * rows * cols, rank)), transfer
        )
        cores[-1] = kernels.reshape(joined, shape=(left, rows, cols, 1))
    return TensorTrain(tuple(cores))


def _trace_kron(a, shape, axes, keep):
    # Structax.TensorOps.partialTrace_kronecker
    kept = [a.factors[i] for i in keep]
    scalars = []
    for axis in axes:
        part = a.factors[axis]
        if isinstance(part, Identity):
            scalars.append(shape[axis])
        else:
            local = partial_trace(part, shape=(shape[axis],), axes=0)
            if isinstance(local, Dense):
                scalars.append(local.oriented(local.matrix)[0, 0])
            else:
                kept.append(local)
    result = kron(*kept) if kept else identity(1, dtype=a.dtype)
    if result.dtype != a.dtype:
        result = identity(result.shape[0], dtype=a.dtype) @ result
    return result * reduce(mul, scalars) if scalars else result


def _trace_blocks(a, shape, axes):
    """A direct sum aligned with intervals of the leading subsystem."""
    stride = prod(shape[1:])
    if any(m != n or m % stride for m, n in (part.shape for part in a.blocks)):
        return None
    parts = tuple(
        partial_trace(part, shape=(part.shape[0] // stride, *shape[1:]), axes=axes)
        for part in a.blocks
    )
    return reduce(add, parts) if 0 in axes else block_diag(*parts)


def _trace_by_projections(a, shape, axes, keep):
    """Sum the diagonal blocks as operator sandwiches, with one stored index per slice."""
    count, out = prod(_at_modes(shape, axes)), prod(_at_modes(shape, keep))
    order = axis_permutation(shape, axes + keep)
    unit = identity(out, dtype=a.dtype)
    slices = (kron(select(slice(i, i + 1), count), unit) @ order for i in range(count))
    return reduce(add, (projection @ a @ projection.H for projection in slices))


def partial_trace(A: Operator, *, shape: tuple[int, ...], axes: int | tuple[int, ...]) -> Operator:
    """Trace out square subsystems in a row-major tensor decomposition of A.

    Negative axes count from the end. Retained subsystems are ordered by increasing
    mode index. Tracing all modes gives a 1 × 1 operator, and tracing no modes
    returns A. The adjoint of the contraction inserts an identity on the traced
    grid and restores the original axis order.
    """
    if not isinstance(A, Operator):
        raise TypeError("partial_trace expects an operator")
    shape = tuple(static_size(n, "subsystem size") for n in shape)
    size = prod(shape)
    if A.shape != (size, size):
        raise ValueError(f"subsystem shape {shape} requires an operator of shape {(size, size)}")
    axes = tuple(sorted(_modes(axes, len(shape), "axes")))
    if not axes or all(shape[i] == 1 for i in axes):
        return A

    keep = _complement(axes, len(shape))
    out = prod(_at_modes(shape, keep))
    if not size or isinstance(A, Zero):
        result = Zero((out, out), A.dtype)
    elif isinstance(A, Identity):
        result = identity(out, dtype=A.dtype) * prod(_at_modes(shape, axes))
    elif isinstance(A, Sum):
        # Structax.TensorOps.partialTrace_add and partialTrace_smul
        result = Sum(
            A.weights, tuple(partial_trace(part, shape=shape, axes=axes) for part in A.terms)
        )
    elif isinstance(A, Kronecker) and tuple(p.shape for p in A.factors) == tuple(
        (n, n) for n in shape
    ):
        result = _trace_kron(A, shape, axes, keep)
    elif isinstance(A, TensorTrain) and tuple(c.shape[1:3] for c in A.cores) == tuple(
        (n, n) for n in shape
    ):
        with storage_backend(A.cores[0]):
            result = _trace_train(A, axes)
    elif isinstance(A, Dense):
        result = _dense_partial(A, shape, axes, keep)
    elif isinstance(A, Diagonal):
        with storage_backend(A.values):
            values = A.checked_values()
            if A.orientation in ("adjoint", "conjugate"):
                values = kernels.conj(values)
            grid = kernels.reshape(values, shape=shape)
            result = diag(kernels.reshape(kernels.sum(grid, axis=axes), shape=(out,)))
    else:
        result = _trace_blocks(A, shape, axes) if isinstance(A, BlockDiagonal) else None
        if result is None:
            result = _trace_by_projections(A, shape, axes, keep)

    preserved = infer(A, core_rules) & _TRACE_PROPERTIES
    if any(shape[i] == 0 for i in axes):
        preserved -= {positive_definite}
    return assume(result, *preserved)


def _cp_side(factors, x, rank, *, project):
    """Project onto, or expand from, rank coordinates with the given mode factors."""
    if not factors:
        if project:
            return kernels.broadcast_to(x, shape=(rank, *x.shape[1:]))
        return kernels.reshape(kernels.sum(x, axis=0), shape=(1, *x.shape[1:]))
    if len(factors) == 1:
        (factor,) = factors
        return kernels.matmul(kernels.transpose(factor) if project else factor, x)
    # Project the largest mode first and expand it last. The intermediate rank
    # grid excludes that mode, and the final matmul emits only the output.
    dims = tuple(int(factor.shape[0]) for factor in factors)
    largest = max(range(len(dims)), key=dims.__getitem__)
    order = (largest, *_complement((largest,), len(dims)))
    permutation = axis_permutation(dims, order)
    first, *tail = (factors[i] for i in order)
    if len(factors) == 2:
        side = khatri_rao(kernels.transpose(first), kernels.transpose(tail[0]))
        if project:
            return side.matvec(permutation.matvec(x))
        return permutation.H.matvec(side.T.matvec(x))
    width = prod(x.shape[1:])
    if project:
        grid = kernels.reshape(
            permutation.matvec(x), shape=(dims[largest], prod(dims) // dims[largest] * width)
        )
        grid = kernels.matmul(kernels.transpose(first), grid)
        tail_sizes = _at_modes(dims, order[1:])
        for i, (factor, n) in enumerate(zip(tail, tail_sizes, strict=True)):
            grid = kernels.reshape(grid, shape=(rank, n, prod(tail_sizes[i + 1 :]) * width))
            grid = kernels.sum(grid * kernels.transpose(factor)[:, :, None], axis=1)
        return kernels.reshape(grid, shape=(rank, *x.shape[1:]))

    grid = kernels.reshape(x, shape=(rank, width))
    for factor in reversed(tail):
        grid = kernels.transpose(factor)[:, :, None] * grid[:, None, :]
        grid = kernels.reshape(grid, shape=(rank, prod(grid.shape[1:])))
    output = kernels.reshape(kernels.matmul(first, grid), shape=(prod(dims), *x.shape[1:]))
    return permutation.H.matvec(output)


@dataclass(frozen=True, repr=False, eq=False)
class _CPUnfold(Leaf):
    row_factors: tuple[Array, ...]
    column_factors: tuple[Array, ...]
    weights: Array | None
    rank: int = static()

    @property
    def shape(self):
        return self._size(
            tuple(
                prod(factor.shape[0] for factor in factors)
                for factors in (self.row_factors, self.column_factors)
            )
        )

    @property
    def dtype(self):
        arrays = self.row_factors + self.column_factors
        if self.weights is not None:
            arrays += (self.weights,)
        return promote_dtypes(*(canonical_dtype(x) for x in arrays))

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        factors = self.row_factors + self.column_factors
        if not self.rank:
            return kernels.real(kernels.constant(value=0, dtype=dtype))
        scales = None
        for factor in factors:
            arr = kernels.astype(factor, dtype=dtype)
            col_norms = kernels.sqrt(kernels.sum(kernels.real(kernels.conj(arr) * arr), axis=0))
            scales = col_norms if scales is None else scales * col_norms
        if self.weights is not None:
            scales = scales * kernels.abs(kernels.astype(self.weights, dtype=dtype))
        return kernels.sum(scales)

    def _oriented_factors(self):
        left, right = self.row_factors, self.column_factors
        if self.orientation in ("transpose", "adjoint"):
            left, right = right, left
        return left, right

    def _entries(self, x, dtype):
        x = _cast(x, dtype)
        return kernels.conj(x) if self.orientation in ("adjoint", "conjugate") else x

    def matvec(self, x):
        x = action_input(self, x)
        dtype = canonical_dtype(x)
        if not self.rank or 0 in self.shape or 0 in x.shape[1:]:
            return kernels.zeros((self.shape[0], *x.shape[1:]), dtype=dtype, like=x)
        left, right = self._oriented_factors()
        coordinates = _cp_side(
            tuple(self._entries(f, dtype) for f in right), x, self.rank, project=True
        )
        if self.weights is not None:
            w = self._entries(self.weights, dtype)
            coordinates = coordinates * (w if x.ndim == 1 else w[:, None])
        return _cp_side(
            tuple(self._entries(f, dtype) for f in left), coordinates, self.rank, project=False
        )


def cp_unfold(
    factors: Sequence[Array], weights: Array | None = None, *, rows: int | tuple[int, ...]
) -> Operator:
    """Unfold a CP tensor with factors of shape (mode_size, rank).

    Row modes follow the order given in rows. Column modes follow increasing
    mode index. Both groups are flattened in row-major order, with empty groups
    of size one. Each entry is the sum over rank of the product of the corresponding
    factor entries times its weight. The factors enter with no conjugation.
    The adjoint swaps the mode groups and conjugates the factors and weights.
    Extend the planner with this module's rules for rank-space Gram reductions.

    The factored action is justified by Structax.TensorOps.cp_unfold.
    """
    factors = tuple(array_input(f, 2) for f in factors)
    if not factors:
        raise ValueError("cp_unfold needs at least one factor")
    rank = static_size(factors[0].shape[1], "CP rank")
    if any(f.shape[1] != rank for f in factors):
        raise ValueError("CP factors must have the same column count")
    if weights is not None:
        weights = array_input(weights, 1)
        if weights.shape != (rank,):
            raise ValueError("CP weights must have one entry per factor column")
    rows = _modes(rows, len(factors), "rows")
    return _CPUnfold(
        _at_modes(factors, rows), _at_modes(factors, _complement(rows, len(factors))), weights, rank
    )


@dataclass(frozen=True, repr=False, eq=False)
class _TuckerCore(Dense):
    """The stored middle factor of a Tucker unfolding."""

    serializable: ClassVar[bool] = False


def _tucker_factor(factor):
    if isinstance(factor, Dense) and isometry in implied(factor.properties):
        # A stored orthonormal basis retains its column promise across T then H.
        with storage_backend(factor.matrix):
            return assume(orthonormal(factor.oriented(factor.matrix)), *factor.properties)
    return factor if isinstance(factor, Operator) else dense(factor)


def tucker_unfold(
    core: Array, factors: Sequence[Array | Operator], *, rows: int | tuple[int, ...]
) -> Operator:
    """Unfold a Tucker tensor with factors of shape (mode_size, core_size).

    Row modes follow rows in the given order, and column modes follow increasing
    mode index. Flattening is row-major. The matrix is L @ G @ C.T, where G
    is the unfolded core and L and C apply the mode factors by successive
    contractions. No conjugation appears in the tensor entries. The adjoint gives
    the conjugate-transposed action. Factors may also be operators, for example
    orthonormal(U) to declare an isometry. Extend the planner with this module's
    rules for isometric Gram, singular-value and norm reductions.

    The mode-product identity is Structax.TensorOps.tucker_mode_product.
    """
    factors = tuple(_tucker_factor(f) for f in factors)
    core = array_input(core, len(factors))
    if any(f.shape[1] != n for f, n in zip(factors, core.shape, strict=True)):
        raise ValueError("Tucker factor column counts must match the core mode sizes")
    rows = _modes(rows, len(factors), "rows")
    cols = _complement(rows, len(factors))
    order = rows + cols
    with storage_backend(core):
        if order != tuple(range(core.ndim)):
            core = kernels.moveaxis(core, source=order, destination=tuple(range(core.ndim)))
        core = kernels.reshape(
            core, shape=(prod(core.shape[: len(rows)]), prod(core.shape[len(rows) :]))
        )
    parts = [kron(*_at_modes(factors, rows))] if rows else []
    parts.append(_TuckerCore(core))
    if cols:
        parts.append(kron(*_at_modes(factors, cols)).T)
    return product(*parts)


def _adjoint(x):
    return kernels.conj(kernels.transpose(x))


def _cp_gram(factors, rank, dtype):
    if not factors:
        return kernels.ones((rank, rank), dtype=dtype)
    arrays = (_cast(f, dtype) for f in factors)
    return reduce(mul, (kernels.matmul(_adjoint(f), f) for f in arrays))


def _cp_norm_squared(a, dtype):
    left = _cp_gram(a.row_factors, a.rank, dtype)
    right = _cp_gram(a.column_factors, a.rank, dtype)
    gram = left * right
    if a.weights is not None:
        weights = _cast(a.weights, dtype)
        gram = kernels.conj(weights)[:, None] * gram * weights[None, :]
    return kernels.real(kernels.sum(gram))


def _cp_normal_factor(a):
    if len(a.factors) == 2:
        left, right = a.factors
        if isinstance(right, _CPUnfold) and same(left, right.H):
            return right
    return None


@reduction(
    Apply,
    where=lambda a: _cp_normal_factor(a) is not None,
    batchable=True,
    proof="Structax.TensorOps.cp_gram",
)
def apply_cp_normal(a: Product, vector: Array) -> Array:
    """Apply a CP normal operator through the row-side rank-by-rank Gram matrix."""
    b = _cp_normal_factor(a)
    vector = action_input(b, vector)
    dtype = canonical_dtype(vector)
    if not b.rank or 0 in b.shape or 0 in vector.shape[1:]:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)

    left, right = b._oriented_factors()
    right = tuple(b._entries(f, dtype) for f in right)
    projected = _cp_side(right, vector, b.rank, project=True)
    gram = _cp_gram(left, b.rank, dtype)
    if b.orientation in ("adjoint", "conjugate"):
        gram = kernels.conj(gram)
    if b.weights is not None:
        weights = b._entries(b.weights, dtype)
        gram = kernels.conj(weights)[:, None] * gram * weights[None, :]
    coordinates = kernels.matmul(gram, projected)
    return _cp_side(tuple(kernels.conj(f) for f in right), coordinates, b.rank, project=False)


@reduction(
    Trace, where=lambda a: _cp_normal_factor(a) is not None, proof="Structax.TensorOps.cp_gram"
)
def trace_cp_normal(a: Product) -> Array:
    """The trace of a CP normal operator is the Frobenius norm squared."""
    return _cast(_cp_norm_squared(_cp_normal_factor(a), a.dtype), a.dtype)


@reduction(
    Norm,
    proof="Structax.TensorOps.cp_gram",
)
def cp_frobenius_norm(a: _CPUnfold, ord: str | int) -> Array:
    """Compute the CP Frobenius norm from the Hadamard product of the mode Grams."""
    if ord != "fro":
        raise Unsupported("CP Gram contractions give the Frobenius norm")
    squared = _cp_norm_squared(a, working_precision(a))
    return kernels.sqrt(kernels.maximum(squared, 0))


def _cp_norm_variation(a, value):
    denominator = kernels.where(value > 0, 2 * value, 1)
    return _cp_norm_squared(a, working_precision(a)) / denominator


@derivative(
    Norm,
    producers=(cp_frobenius_norm,),
    specializes=norm_pullback,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def cp_norm_pullback(query: Norm, value: Array, cotangent: Array) -> Pullback:
    """Differentiate the rank-space sum for the squared Frobenius norm."""
    valid = check(value > 0)
    return Pullback({}, lambda a: guard(cotangent * _cp_norm_variation(a, value), valid))


@tangent(
    Norm,
    producers=(cp_frobenius_norm,),
    specializes=norm_tangent,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def cp_norm_tangent(query: Norm, value: Array, d) -> Array:
    """Differentiate the CP Frobenius norm without projecting ambient columns."""
    valid = check(value > 0)
    return guard(d(lambda q: _cp_norm_variation(q.operator, value)), valid)


def _isometric(a):
    if isinstance(a, Kronecker):
        return all(_isometric(part) for part in a.factors)
    return isometry in properties_of(a)


def _tucker_parts(a):
    if isinstance(a, Product):
        for i, core in enumerate(a.factors):
            if isinstance(core, _TuckerCore):
                left = product(*a.factors[:i]) if i else identity(core.shape[0])
                right = (
                    product(*a.factors[i + 1 :]).H
                    if i + 1 < len(a.factors)
                    else identity(core.shape[1])
                )
                if all(isinstance(p, Identity) or _isometric(p) for p in (left, right)):
                    return left, core, right
    return None


@reduction(
    Norm,
    where=lambda a: _tucker_parts(a) is not None,
    proof="Structax.TensorOps.tucker_isometric_frobenius",
)
def tucker_frobenius_norm(a: Product, ord: str | int) -> Array:
    """Isometric Tucker factors preserve the Frobenius norm of the unfolded core."""
    if ord != "fro":
        raise Unsupported("the core Frobenius reduction requires ord='fro'")
    _, core, _ = _tucker_parts(a)
    core = replace(core, matrix=_cast(core.matrix, working_precision(a)))
    return ask(norm(core))


@reduction(
    SVDvals,
    where=lambda a: _tucker_parts(a) is not None,
    proof="Structax.TensorOps.tucker_isometric_restriction",
)
def tucker_singular_values(a: Product, k: int | None) -> Array:
    """Read the singular values from the unfolded core and pad to the ambient size."""
    _, core, _ = _tucker_parts(a)
    entries = _cast(core.oriented(core.matrix), working_precision(a))
    left, values, right_h = kernels.svd(entries)
    values = guard(values, check(kernels.all(kernels.isfinite(values))))
    hold("left", left)
    hold("values", values)
    hold("right", _adjoint(right_h))
    return _tucker_spectrum(values, k or min(map(int, a.shape)))


def _tucker_spectrum(values, count):
    missing = count - int(values.shape[0])
    return kernels.pad(values, after=missing) if missing > 0 else values[:count]


def _tucker_projected(a, fixed, held, count):
    left, _, right = _tucker_parts(fixed)
    left = left @ dense(held["left"][:, :count])
    right = right @ dense(held["right"][:, :count])
    return kernels.real(ask(Diag(operator=left.H @ a @ right)))


@derivative(
    SVDvals,
    producers=(tucker_singular_values,),
    specializes=svdvals_pullback,
    proof="Structax.Derivatives.svals",
)
def tucker_singular_values_pullback(
    query: SVDvals, value: Array, cotangent: Array, *, held
) -> Pullback:
    """Pair the cotangent with the variation projected onto the held singular directions."""
    values = held["values"]
    count = min(int(values.shape[0]), int(cotangent.shape[0]))
    weights = cotangent[:count]
    inactive = kernels.eq(_tucker_spectrum(weights, int(values.shape[0])), 0)
    valid = singular_value_separation(values, inactive, max(map(int, query.operator.shape)))

    def scalar(a):
        if not count:
            return kernels.zeros((), dtype=value.dtype, like=value)
        return guard(
            kernels.sum(weights * _tucker_projected(a, query.operator, held, count)), valid
        )

    return Pullback({}, scalar)


@tangent(
    SVDvals,
    producers=(tucker_singular_values,),
    specializes=svdvals_tangent,
    proof="Structax.Derivatives.svals",
)
def tucker_singular_values_tangent(query: SVDvals, value: Array, d, *, held) -> Array:
    """Project the tangent onto the held singular directions and pad structural zeros."""
    values = held["values"]
    count = min(int(values.shape[0]), int(value.shape[0]))
    if not count:
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    inactive = kernels.arange(values, n=values.shape[0]) >= count
    valid = singular_value_separation(values, inactive, max(map(int, query.operator.shape)))
    projected = d(lambda q: _tucker_projected(q.operator, query.operator, held, count))
    return guard(_tucker_spectrum(projected, int(value.shape[0])), valid)


def _tucker_normal_parts(a):
    for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
        if i and i + 2 < len(a.factors) and isinstance(a.factors[i + 2], _TuckerCore):
            if same(left, right.H) and _isometric(right):
                return a.factors[:i] + a.factors[i + 2 :]
    return None


@reduction(
    Apply,
    where=lambda a: _tucker_normal_parts(a) is not None,
    batchable=True,
    proof="Structax.TensorOps.tucker_isometric_gram",
)
def apply_tucker_normal(a: Product, vector: Array) -> Array:
    """Cancel the adjacent isometric basis pair in a Tucker normal action."""
    vector = _cast(vector, action_dtype(a, vector))
    return ask(apply(product(*_tucker_normal_parts(a)), vector), columns=True)


rules = (
    apply_cp_normal,
    trace_cp_normal,
    cp_frobenius_norm,
    cp_norm_pullback,
    cp_norm_tangent,
    tucker_frobenius_norm,
    tucker_singular_values,
    tucker_singular_values_pullback,
    tucker_singular_values_tangent,
    apply_tucker_normal,
)

register_kinds()
