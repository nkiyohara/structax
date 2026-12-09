"""Subsystem traces and factored unfoldings on row-major tensor grids."""

from collections.abc import Sequence
from dataclasses import replace
from functools import reduce
from math import prod
from operator import add, mul

from .. import kernels
from ..algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from ..algebra.builders import axis_permutation
from ..backends import (
    canonical_dtype,
    register_kinds,
)
from ..errors import Unsupported
from ..ir import ask, guard, hold, require
from ..operators import (
    Array,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Kronecker,
    Operator,
    Sum,
    Zero,
    block_diag,
    dense,
    diag,
    identity,
    kron,
    multi_dot,
    orthonormal,
    selection,
)
from ..operators.helpers import array_input, static_size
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
    DiagonalEntries,
    Norm,
    SingularValues,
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
from ..rules.tangents import svdvals_tangent
from .tensor_trains import TensorTrain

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
    slices = (kron(selection(slice(i, i + 1), count), unit) @ order for i in range(count))
    return reduce(add, (projection @ a @ projection.H for projection in slices))


@rewrite(
    where=lambda a: a.traced_generator is not None, proof="Structax.TensorOps.partialTrace_eq_sum"
)
def contract_partial_trace(a: TensorNetwork):
    """Contract subsystem indices directly in the stored matrix or train cores."""
    operand, shape, axes = a.traced_generator
    if isinstance(operand, TensorTrain):
        result = _trace_train(operand, axes)
    elif isinstance(operand, Diagonal):
        values = operand.checked_values()
        if operand.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        result = diag(
            kernels.reshape(
                kernels.sum(kernels.reshape(values, shape=shape), axis=axes), shape=a.shape[:1]
            )
        )
    elif isinstance(operand, Dense):
        matrix = _trace_dense(operand.matrix, shape, axes, _complement(axes, len(shape)))
        result = operand.in_orientation(dense(matrix))
    else:
        return
    yield assume(result, *a.properties)


@reduction(
    Trace,
    where=lambda a: a.traced_generator is not None,
    proof="Structax.TensorOps.partialTrace_trace",
)
def trace_partial_trace(a: TensorNetwork) -> Array:
    """Tracing the retained coordinates completes the original trace."""
    return ask(trace(a.traced_generator[0]))


def partial_trace(
    a: Operator, axes: int | tuple[int, ...], *, shape: tuple[int, ...] | None = None
) -> Operator:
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
    if shape is None:
        if isinstance(a, TensorNetwork):
            return a.partial_trace(axes)
        shape = (
            tuple(part.shape[0] for part in a.factors)
            if isinstance(a, Kronecker)
            else (a.shape[0],)
        )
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
    elif isinstance(a, TensorNetwork) and a.inputs.shape == a.outputs.shape == shape:
        result = a.partial_trace(axes)
    elif isinstance(a, TensorTrain) and tuple(c.shape[1:3] for c in a.cores) == tuple(
        (n, n) for n in shape
    ):
        space = TensorSpace(tuple(map(Axis, shape)))
        result = TensorNetwork.from_array(a, Signature(outputs=space, inputs=space)).partial_trace(
            axes
        )
    elif isinstance(a, (Dense, Diagonal)):
        space = TensorSpace(tuple(map(Axis, shape)))
        result = TensorNetwork.from_array(a, Signature(outputs=space, inputs=space)).partial_trace(
            axes
        )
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


def cp_unfold(
    factors: Sequence[Array],
    weights: Array | None = None,
    mode: int = 0,
    *,
    row_modes: int | tuple[int, ...] | None = None,
) -> TensorNetwork:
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
        mode: The row mode, defaulting to the first mode.
        row_modes: An ordered group of row modes, overriding `mode`.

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
    rows = _modes(mode if row_modes is None else row_modes, len(factors), "row_modes")
    rank_axis = Axis(rank)
    modes = tuple(Axis(f.shape[0]) for f in factors)
    wires = (*map(Wire, modes), Wire(rank_axis, weights))
    generators = tuple(
        TensorNode(
            f,
            Signature(inputs=TensorSpace((rank_axis,)), outputs=TensorSpace((axis,))),
            (i, len(modes)),
        )
        for i, (f, axis) in enumerate(zip(factors, modes, strict=True))
    )
    return TensorNetwork(generators, wires, rows, _complement(rows, len(modes)))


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
) -> TensorNetwork:
    """A matrix unfolding of a Tucker tensor G ×₁ U₁ ⋯ ×_d U_d, kept in factored form.

    Row modes follow `row_modes` in the given order, and column modes follow
    increasing mode index. Flattening is row-major. The matrix is L G Cᵀ, where G
    is the unfolded core and L and C are Kronecker
    products of the row and column factors. No conjugation appears in the tensor
    entries. Isometric factors preserve the core's singular values and Frobenius
    norm. The mode-product identity is `Structax.TensorOps.tucker_mode_product`.

    Args:
        core: An array with one axis per mode.
        factors: One factor per mode, of shape ``(mode_size, core_size)``, as an
            array or an operator; pass ``stx.orthonormal(U)`` to promise an
            isometry.
        mode: The row mode, defaulting to the first mode.
        row_modes: An ordered group of row modes, overriding `mode`.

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
    inner = tuple(map(Axis, core.shape))
    outer = tuple(Axis(f.shape[0]) for f in factors)
    rank = len(inner)
    nodes = [TensorNode(core, Signature(outputs=TensorSpace(inner)), tuple(range(rank)))]
    for i, factor in enumerate(factors):
        sig = Signature(outputs=TensorSpace((outer[i],)), inputs=TensorSpace((inner[i],)))
        nodes.append(TensorNode(factor, sig, (rank + i, i)))
    return TensorNetwork(
        tuple(nodes),
        tuple(map(Wire, inner + outer)),
        tuple(rank + i for i in rows),
        tuple(rank + i for i in cols),
    )


def _adjoint(x):
    return kernels.conj(kernels.transpose(x))


@reduction(
    Apply,
    where=lambda a: a.star_incidence() is not None or a.as_axis_permutation() is not None,
    batchable=True,
    proof="Structax.TensorOps.spider_action",
)
def apply_spider_map(a: TensorNetwork, vector: Array) -> Array:
    """Apply a permutation or a single-wire map directly to batched inputs."""
    return a.matvec(vector)


def _isometric(a):
    if isinstance(a, Kronecker):
        return all(_isometric(part) for part in a.factors)
    return isometry in properties_of(a)


def _tucker_parts(a):
    core, rows, cols = a.tucker_modes

    def basis(modes):
        parts = [op if op is not None else identity(core.value.shape[i]) for i, op in modes]
        return kron(*parts) if parts else identity(1)

    values = _leading_modes(core.value, tuple(i for i, _ in (*rows, *cols)))
    if core.conjugated:
        values = kernels.conj(values)
    shape = tuple(prod(core.value.shape[i] for i, _ in modes) for modes in (rows, cols))
    return basis(rows), dense(kernels.reshape(values, shape=shape)), basis(cols).conj()


def _isometric_tucker(a):
    if a.tucker_modes is None:
        return False
    _, rows, cols = a.tucker_modes
    return all(op is None or _isometric(op) for _, op in (*rows, *cols))


@rewrite(where=lambda a: a.tucker_modes is not None, proof="Structax.TensorOps.tucker_mode_product")
def unfold_tucker_modes(a: TensorNetwork):
    """Apply the row and column bases to the stored core in its requested unfolding."""
    left, core, right = _tucker_parts(a)
    yield assume(
        multi_dot((left, core, right.H)),
        *a.properties,
    )


@reduction(
    Norm,
    where=_isometric_tucker,
    proof="Structax.TensorOps.tucker_isometric_frobenius",
)
def tucker_frobenius_norm(a: TensorNetwork, ord: str | int) -> Array:
    """Isometric Tucker factors preserve the Frobenius norm of the unfolded core."""
    if ord != "fro":
        raise Unsupported("the core Frobenius reduction requires ord='fro'")
    _, core, _ = _tucker_parts(a)
    return ask(norm(dense(_cast(core.matrix, working_precision(a)))))


@reduction(
    SingularValues,
    where=_isometric_tucker,
    proof="Structax.TensorOps.tucker_isometric_restriction",
)
def tucker_singular_values(a: TensorNetwork, k: int | None) -> Array:
    """Read the singular values from the unfolded core and pad to the ambient size."""
    _, core, _ = _tucker_parts(a)
    entries = _cast(core.matrix, working_precision(a))
    left, values, right_h = kernels.svd(entries)
    values = guard(values, require(kernels.all(kernels.isfinite(values))))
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
    return kernels.real(ask(DiagonalEntries(operator=left.H @ a @ right)))


@derivative(
    SingularValues,
    producers=(tucker_singular_values,),
    specializes=svdvals_pullback,
    proof="Structax.Derivatives.svals",
)
def tucker_singular_values_pullback(
    query: SingularValues, value: Array, cotangent: Array, *, held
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
    SingularValues,
    producers=(tucker_singular_values,),
    specializes=svdvals_tangent,
    proof="Structax.Derivatives.svals",
)
def tucker_singular_values_tangent(query: SingularValues, value: Array, d, *, held) -> Array:
    """Project the tangent onto the held singular directions and pad structural zeros."""
    values = held["values"]
    count = min(int(values.shape[0]), int(value.shape[0]))
    if not count:
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    inactive = kernels.arange(values, n=values.shape[0]) >= count
    valid = singular_value_separation(values, inactive, max(map(int, query.operator.shape)))
    projected = d(lambda q: _tucker_projected(q.operator, query.operator, held, count))
    return guard(_tucker_spectrum(projected, int(value.shape[0])), valid)


@reduction(
    Apply,
    where=lambda a: a.tucker_gram_factor() is not None,
    batchable=True,
    proof="Structax.TensorOps.tucker_isometric_gram",
)
def apply_tucker_normal(a: TensorNetwork, vector: Array) -> Array:
    """Apply the reduced core and its adjoint after cancellation of isometric bases."""
    left, core, right = _tucker_parts(a.tucker_gram_factor())
    factor = multi_dot((left, core, right.H))
    vector = _cast(vector, action_dtype(a, vector))
    return ask(apply(factor.H, ask(apply(factor, vector), columns=True)), columns=True)


rules = (
    apply_tucker_normal,
    apply_spider_map,
    contract_partial_trace,
    trace_partial_trace,
    unfold_tucker_modes,
    tucker_frobenius_norm,
    tucker_singular_values,
    tucker_singular_values_pullback,
    tucker_singular_values_tangent,
)

register_kinds()
