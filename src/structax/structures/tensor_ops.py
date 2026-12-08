"""Subsystem traces and factored unfoldings on row-major tensor grids."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from math import prod
from operator import add, mul
from typing import ClassVar

from .. import kernels
from ..backends import (
    canonical_dtype,
    register_kinds,
    working_dtype,
)
from ..checks import tolerance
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
from ..operators.rowwise_kron import rowwise_kron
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
    trace,
    working_precision,
)
from ..rules import (
    Pullback,
    core_rules,
    derivative,
    infer,
    properties_of,
    reduction,
    rewrite,
    tangent,
)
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
            kept.append(partial_trace(part, shape=(shape[axis],), axes=0))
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


@dataclass(frozen=True, repr=False, eq=False)
class PartialTrace(Leaf):
    """A subsystem contraction over the stored entries or tensor-train cores.

    Built by `partial_trace` for dense, diagonal and tensor-train operands.
    """

    operand: Operator
    tensor_shape: tuple[int, ...] = static()
    axes: tuple[int, ...] = static()
    serializable: ClassVar[bool] = True

    @property
    def shape(self):
        keep = _complement(self.axes, len(self.tensor_shape))
        return (prod(_at_modes(self.tensor_shape, keep)),) * 2

    @property
    def dtype(self):
        return self.operand.dtype

    def contracted(self):
        a = self.in_orientation(self.operand)
        if isinstance(a, TensorTrain):
            return _trace_train(a, self.axes)
        if isinstance(a, Diagonal):
            values = a.checked_values()
            if a.orientation in ("adjoint", "conjugate"):
                values = kernels.conj(values)
            grid = kernels.reshape(values, shape=self.tensor_shape)
            return diag(kernels.reshape(kernels.sum(grid, axis=self.axes), shape=self.shape[:1]))
        keep = _complement(self.axes, len(self.tensor_shape))
        matrix = _trace_dense(a.matrix, self.tensor_shape, self.axes, keep)
        return a.in_orientation(dense(matrix))

    def matvec(self, x):
        return self.contracted().matvec(x)

    def norm_bound(self):
        return prod(_at_modes(self.tensor_shape, self.axes)) * self.operand.norm_bound()


@rewrite(proof="Structax.TensorOps.partialTrace_eq_sum")
def contract_partial_trace(a: PartialTrace):
    """Expose the contracted dense, diagonal, or tensor-train form to other queries."""
    yield assume(a.contracted(), *a.properties)


@reduction(Trace, proof="Structax.TensorOps.partialTrace_adjoint")
def trace_partial_trace(a: PartialTrace) -> Array:
    """Tracing the retained coordinates completes the trace of the original operator."""
    return ask(trace(a.in_orientation(a.operand)))


def partial_trace(a: Operator, *, shape: tuple[int, ...], axes: int | tuple[int, ...]) -> Operator:
    """The partial trace of a over some subsystems of a row-major tensor product space.

    With ``shape = (n₁, …, n_d)``, `a` acts on 𝔽^(n₁⋯n_d), and the result sums the
    diagonal over the traced modes. For a Kronecker product,
    ``partial_trace(kron(A, B), shape=(m, n), axes=1)`` is ``trace(B) · A``. Sums,
    Kronecker products, block-diagonal, dense, diagonal and tensor-train operators
    are traced in their own structure. The adjoint of the contraction inserts an
    identity on the traced modes and restores the original axis order.

    Args:
        a: A square operator of order ``prod(shape)``.
        shape: The static subsystem sizes.
        axes: The modes to trace out. Negative axes count from the end.

    Returns:
        A square operator on the retained modes, in increasing mode order. Tracing
        all modes gives a 1 × 1 operator, and tracing no modes returns `a`.

    Raises:
        ValueError: If `a` does not have shape ``(prod(shape), prod(shape))``.
    """
    if not isinstance(a, Operator):
        raise TypeError("partial_trace expects an operator")
    shape = tuple(static_size(n, "subsystem size") for n in shape)
    size = prod(shape)
    if a.shape != (size, size):
        raise ValueError(f"subsystem shape {shape} requires an operator of shape {(size, size)}")
    axes = tuple(sorted(_modes(axes, len(shape), "axes")))
    if not axes or all(shape[i] == 1 for i in axes):
        return a

    keep = _complement(axes, len(shape))
    out = prod(_at_modes(shape, keep))
    if not size or isinstance(a, Zero):
        result = Zero((out, out), a.dtype)
    elif isinstance(a, Identity):
        result = identity(out, dtype=a.dtype) * prod(_at_modes(shape, axes))
    elif isinstance(a, Sum):
        # Structax.TensorOps.partialTrace_add and partialTrace_smul
        result = Sum(
            a.weights, tuple(partial_trace(part, shape=shape, axes=axes) for part in a.terms)
        )
    elif isinstance(a, Kronecker) and tuple(p.shape for p in a.factors) == tuple(
        (n, n) for n in shape
    ):
        result = _trace_kron(a, shape, axes, keep)
    elif isinstance(a, TensorTrain) and tuple(c.shape[1:3] for c in a.cores) == tuple(
        (n, n) for n in shape
    ):
        result = PartialTrace(a, shape, axes)
    elif isinstance(a, (Dense, Diagonal)):
        result = PartialTrace(a, shape, axes)
    else:
        result = _trace_blocks(a, shape, axes) if isinstance(a, BlockDiagonal) else None
        if result is None:
            result = _trace_by_projections(a, shape, axes, keep)

    preserved = infer(a, core_rules) & _TRACE_PROPERTIES
    if any(shape[i] == 0 for i in axes):
        preserved -= {positive_definite}
    return assume(result, *preserved)


def _leading_modes(tensor, modes):
    """Move the named modes to the front, leaving all other axes in order."""
    axes = list(range(len(tensor.shape)))
    for dst, axis in enumerate(modes):
        src = axes.index(axis)
        if src != dst:
            tensor = kernels.moveaxis(tensor, source=src, destination=dst)
            axes.insert(dst, axes.pop(src))
    return tensor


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

    def permute(value, *, reverse=False):
        shape = _at_modes(dims, order) if reverse else dims
        grid = kernels.reshape(value, shape=(*shape, *value.shape[1:]))
        source, destination = (0, largest) if reverse else (largest, 0)
        moved = kernels.moveaxis(grid, source=source, destination=destination)
        return kernels.reshape(moved, shape=value.shape)

    first, *tail = (factors[i] for i in order)
    if len(factors) == 2:
        side = rowwise_kron(kernels.transpose(first), kernels.transpose(tail[0]))
        if project:
            return side.matvec(permute(x))
        return permute(side.T.matvec(x), reverse=True)
    width = prod(x.shape[1:])
    if project:
        grid = kernels.reshape(
            permute(x), shape=(dims[largest], prod(dims) // dims[largest] * width)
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
    return permute(output, reverse=True)


@dataclass(frozen=True, repr=False, eq=False)
class CPUnfold(Leaf):
    """A CP unfolding stored as its two ordered groups of mode factors.

    Built by `cp_unfold`. Actions pass through rank space, so the unfolded tensor
    is never formed.
    """

    serializable: ClassVar[bool] = True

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
    factors: Sequence[Array], weights: Array | None = None, *, row_modes: int | tuple[int, ...]
) -> Operator:
    """A matrix unfolding of a CP (canonical polyadic) tensor, kept in factored form.

    The tensor has entries T[i₁, …, i_d] = Σᵣ wᵣ F₁[i₁, r] ⋯ F_d[i_d, r], with no
    conjugation. Row modes follow the order given in `row_modes`; column modes
    follow increasing mode index. Both groups are flattened in row-major order, and
    an empty group has size one. The adjoint swaps the mode groups and conjugates
    the factors and weights. Norms and normal traces contract the mode Gram
    matrices in rank space. The factored action is justified by
    `Structax.TensorOps.cp_unfold`.

    Args:
        factors: One array of shape ``(mode_size, rank)`` per mode, with a common
            rank.
        weights: Optional weights w of shape ``(rank,)``. Defaults to ones.
        row_modes: Keyword-only. The mode or modes that index the rows.

    Returns:
        An operator with ``prod(mode sizes of row_modes)`` rows.

    Raises:
        ValueError: If the factors' ranks differ or `weights` has the wrong length.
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
    rows = _modes(row_modes, len(factors), "row_modes")
    return CPUnfold(
        _at_modes(factors, rows), _at_modes(factors, _complement(rows, len(factors))), weights, rank
    )


@dataclass(frozen=True, repr=False, eq=False)
class TuckerCore(Leaf):
    """A stored Tucker core and its row-major unfolding order.

    The middle factor G of the product L G Cᵀ that `tucker_unfold` returns.
    """

    core: Array
    row_modes: tuple[int, ...] = static()
    serializable: ClassVar[bool] = True

    @property
    def shape(self):
        cols = _complement(self.row_modes, len(self.core.shape))
        return self._size(
            tuple(prod(_at_modes(self.core.shape, modes)) for modes in (self.row_modes, cols))
        )

    @property
    def dtype(self):
        return canonical_dtype(self.core)

    def entries(self):
        core = _leading_modes(self.core, self.row_modes)
        return self.oriented(kernels.reshape(core, shape=self._size(self.shape)))

    def matvec(self, x):
        return kernels.matmul(self.entries(), x)

    def norm_bound(self):
        return dense(self.entries()).norm_bound()


@rewrite(proof="Structax.TensorOps.tucker_mode_product")
def unfold_tucker_core(a: TuckerCore):
    """Expose the permuted core as stored entries, including for an identity basis."""
    yield dense(a.entries(), *a.properties)


def _tucker_factor(factor):
    if isinstance(factor, Dense) and isometry in implied(factor.properties):
        # A stored orthonormal basis retains its column promise across T then H.
        if factor.orientation in ("plain", "conjugate"):
            basis = replace(orthonormal(factor.matrix), orientation=factor.orientation)
            return assume(basis, *factor.properties)
        # A transposed rectangular array can promise orthonormal rows in storage.
        # Its stored orientation already carries the caller's isometry promise.
    return factor if isinstance(factor, Operator) else dense(factor)


def tucker_unfold(
    core: Array, factors: Sequence[Array | Operator], *, row_modes: int | tuple[int, ...]
) -> Operator:
    """A matrix unfolding of a Tucker tensor G ×₁ U₁ ⋯ ×_d U_d, kept in factored form.

    Row modes follow `row_modes` in the given order, and column modes follow
    increasing mode index. Flattening is row-major. The matrix is L G Cᵀ, where G
    is the unfolded core (a `TuckerCore` operator) and L and C are Kronecker
    products of the row and column factors. No conjugation appears in the tensor
    entries. Isometric factors preserve the core's singular values and Frobenius
    norm. The mode-product identity is `Structax.TensorOps.tucker_mode_product`.

    Args:
        core: An array with one axis per mode.
        factors: One factor per mode, of shape ``(mode_size, core_size)``, as an
            array or an operator; pass ``stx.orthonormal(U)`` to promise an
            isometry.
        row_modes: Keyword-only. The mode or modes that index the rows.

    Returns:
        The product operator L G Cᵀ.

    Raises:
        ValueError: If a factor's column count differs from its core mode size.
    """
    factors = tuple(_tucker_factor(f) for f in factors)
    core = array_input(core, len(factors))
    if any(f.shape[1] != n for f, n in zip(factors, core.shape, strict=True)):
        raise ValueError("Tucker factor column counts must match the core mode sizes")
    rows = _modes(row_modes, len(factors), "row_modes")
    cols = _complement(rows, len(factors))
    parts = [kron(*_at_modes(factors, rows))] if rows else []
    parts.append(TuckerCore(core, rows))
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
    factors = a.row_factors + a.column_factors
    if not a.rank or 0 in a.shape:
        return kernels.real(kernels.zeros((), dtype=dtype, like=factors[0]))
    if len(factors) == 1:
        # Combining the columns before squaring avoids forming a Gram matrix.
        columns = _cast(factors[0], dtype)
        if a.weights is not None:
            columns = columns * _cast(a.weights, dtype)
        entries = kernels.sum(columns, axis=1)
        squared = kernels.sum(kernels.real(kernels.conj(entries) * entries))
        scale = kernels.max(kernels.sum(kernels.abs(columns), axis=1))
        resolved = kernels.max(kernels.abs(entries)) > tolerance(a.rank, dtype) * scale
        return guard(squared, check(kernels.where(kernels.eq(scale, 0), True, resolved)))
    left = _cp_gram(a.row_factors, a.rank, dtype)
    right = _cp_gram(a.column_factors, a.rank, dtype)
    gram = left * right
    if a.weights is not None:
        weights = _cast(a.weights, dtype)
        gram = kernels.conj(weights)[:, None] * gram * weights[None, :]
    squared = kernels.real(kernels.sum(gram))
    magnitude = kernels.sum(kernels.abs(gram))
    terms = int(a.rank) ** 2 + sum(int(f.shape[0]) for f in factors)
    resolved = kernels.where(
        kernels.eq(magnitude, 0), True, squared > tolerance(terms, dtype) * magnitude
    )
    return guard(squared, check(resolved & kernels.isfinite(magnitude)))


def _cp_normal_factor(a):
    if len(a.factors) == 2:
        left, right = a.factors
        if isinstance(right, CPUnfold) and same(left, right.H):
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
    return _cast(_cp_norm_squared(_cp_normal_factor(a), working_precision(a)), a.dtype)


@reduction(
    Norm,
    proof="Structax.TensorOps.cp_gram",
)
def cp_frobenius_norm(a: CPUnfold, ord: str | int) -> Array:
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
            if isinstance(core, TuckerCore):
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
    return ask(norm(dense(_cast(core.entries(), working_precision(a)))))


@reduction(
    SVDvals,
    where=lambda a: _tucker_parts(a) is not None,
    proof="Structax.TensorOps.tucker_isometric_restriction",
)
def tucker_singular_values(a: Product, k: int | None) -> Array:
    """Read the singular values from the unfolded core and pad to the ambient size."""
    _, core, _ = _tucker_parts(a)
    entries = _cast(core.entries(), working_precision(a))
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
        if i and i + 2 < len(a.factors) and isinstance(a.factors[i + 2], TuckerCore):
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
    contract_partial_trace,
    trace_partial_trace,
    unfold_tucker_core,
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
