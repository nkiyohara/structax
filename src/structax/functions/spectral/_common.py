"""Shared spectral basis operations, phase conventions, and accuracy checks."""

from dataclasses import replace
from functools import reduce
from operator import add, and_

import numpy as np

from ... import checks, kernels
from ...backends import backend_of, canonical_dtype
from ...backends.operations import Operations
from ...calculus.matrix import matrix_array as matrix_array
from ...ir import ask
from ...kernels.control import branch, set_at, while_loop
from ...operators import (
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Kronecker,
    Linear,
    Operator,
    Product,
    Sum,
    block_diag,
    dense,
    diag,
    identity,
    kron,
    multi_dot,
    operators_in,
)
from ...operators.helpers import weight_value
from ...properties import Property
from ...queries import apply

_GOLUB = "Golub & Van Loan, Matrix Computations, 4th ed."


_KRYLOV_SCHUR = "G. W. Stewart, SIAM J. Matrix Anal. Appl. 23 (2001), pp. 601–614"


def _adjoint(a):
    return a.conj().T


def _action(a, vectors):
    return ask(apply(a, vectors))


def _columns(a, order):
    return kernels.gather(a.T, order).T


def _nonzero(x):
    return kernels.where(kernels.eq(x, 0), 1, x)


def _finite(*arrays):
    return reduce(and_, (kernels.all(kernels.isfinite(array)) for array in arrays))


def _real_fourier_columns(vectors):
    n = vectors.shape[1]
    frequency = kernels.arange(vectors, n=n)
    edge = kernels.where(kernels.eq(frequency, 0), True, kernels.eq(2 * frequency, int(n)))
    real = kernels.where(2 * frequency > int(n), vectors.imag, vectors.real)
    root_two = kernels.sqrt(kernels.constant(value=2, dtype=real.dtype))
    return real * kernels.where(edge, 1, root_two)


def _orthonormal(vectors):
    if not int(vectors.shape[1]):
        return _finite(vectors)
    gram = _adjoint(vectors) @ vectors
    error = gram - kernels.eye(n=gram.shape[0], dtype=gram.dtype)
    return kernels.all(
        kernels.abs(error) <= checks.orthogonality_tolerance(vectors.shape[0], vectors.dtype)
    )


# Multistage spectral decompositions allow 32 n ε for accumulated
# projection and reconstruction error in the larger ambient dimension.
def _structure_tolerance(a, dtype):
    return checks.structure_tolerance(max(a.shape, key=int), dtype, c=32)


def _orthogonality_tolerance(a, dtype):
    return checks.orthogonality_tolerance(max(a.shape, key=int), dtype, c=32)


def _relation_tolerance(a, dtype):
    return checks.relation_tolerance(max(a.shape, key=int), dtype, c=32)


def _accurate(a, images, vectors, targets, rtol):
    if not int(vectors.shape[1]):
        return _finite(images)
    error = checks.backward_error(images, vectors, targets, a.norm_bound())
    return kernels.all(error <= rtol)


def _phase_pivot(vectors):
    # The first entry at least half as large as the largest fixes a stable phase.
    # This avoids switching pivots whenever two large entries exchange order.
    magnitude = kernels.abs(vectors)
    threshold = kernels.max(magnitude, axis=0) / 2
    n = vectors.shape[0]
    rows = kernels.arange(vectors, n=n)[:, None]
    first = -kernels.max(kernels.where(magnitude >= threshold, -rows, -int(n)), axis=0)
    pivot = kernels.eq(rows, first)
    return pivot, magnitude, threshold


def _at_pivot(vectors, pivot):
    return kernels.sum(kernels.where(pivot, vectors, 0), axis=0)


def _phase(vectors):
    if not int(vectors.shape[1]):
        return kernels.ones((0,), dtype=vectors.dtype, like=vectors)
    pivot, _, _ = _phase_pivot(vectors)
    entries = _at_pivot(vectors, pivot)
    return entries.conj() / _nonzero(kernels.abs(entries))


def _algebraic_order(values, count, which):
    order = kernels.argsort(values)
    if count is None:
        return order
    return (kernels.flip(order) if which == "largest" else order)[:count]


def _weight_magnitudes(a, dtype):
    return (kernels.abs(weight_value(weight, dtype)) for weight in a.weights)


def _magnitude_operator(a, dtype):
    """The operator with the entries |Aᵢⱼ| of a stored operator, or None."""
    if isinstance(a, Dense):
        return dense(kernels.abs(a.in_orientation(a.matrix)))
    if isinstance(a, Identity):
        return identity(a.shape[0], dtype=dtype)
    if isinstance(a, Diagonal):
        return diag(kernels.abs(a.values))
    for kind, parts, combine in (
        (Product, "factors", multi_dot),
        (Kronecker, "factors", lambda factors: kron(*factors)),
        (BlockDiagonal, "blocks", lambda blocks: block_diag(*blocks)),
    ):
        if isinstance(a, kind):
            magnitudes = [_magnitude_operator(part, dtype) for part in getattr(a, parts)]
            return None if any(part is None for part in magnitudes) else combine(magnitudes)
    return None


def _probe(n, dtype):
    """Irregular real entries of magnitude one to two, whose images estimate row norms."""
    index = kernels.astype(kernels.arange(n=n), dtype=dtype)
    wave = kernels.exp(1j * index * index).real
    return kernels.where(wave < 0, wave - 1, wave + 1)


def _action_magnitude(a, vectors, size):
    """Bound the terms summed in A V entrywise, where |V| ≤ size.

    Rounding in A V is a small multiple of |A| |V|. Terms of a sum are bounded before
    they cancel. An operator without stored entries is measured by its actions.
    """
    if isinstance(a, Factored):
        return _action_magnitude(a.operator, vectors, size)
    if isinstance(a, Sum):
        terms = (_action_magnitude(term, vectors, size) for term in a.terms)
        weights = _weight_magnitudes(a, size.dtype)
        return reduce(add, (weight * term for weight, term in zip(weights, terms, strict=True)))
    magnitude = _magnitude_operator(a, size.dtype)
    if magnitude is not None:
        return _action(magnitude, size)
    if isinstance(a, Product):
        for part in reversed(a.factors):
            vectors, size = _action(part, vectors), _action_magnitude(part, vectors, size)
        return size
    rows = kernels.abs(_action(a, _probe(a.shape[1], size.dtype)))
    return kernels.abs(_action(a, vectors)) + rows[:, None] * kernels.max(size, axis=0)


def _without_promises(a):
    """The same entries with no declared symmetry, so that Aᴴ is not replaced by A."""
    if isinstance(a, Factored):
        return _without_promises(a.operator)
    changes = {}
    for name in ("terms", "factors", "blocks"):
        if isinstance(a, (Sum, Product, Kronecker, BlockDiagonal)) and hasattr(a, name):
            changes[name] = tuple(map(_without_promises, getattr(a, name)))
    return replace(a, properties=frozenset(), **changes)


def _has_adjoint(a):
    """Whether every map inside A that is known by its action also names its adjoint."""
    return not any(isinstance(p, Linear) and p.adjoint is None for p in operators_in(a))


def _symmetric_action(a: Operator, vectors):
    """Whether A V = Aᴴ V in every entry, up to rounding in that entry.

    A scale for the whole matrix would let one large eigenvalue hide a skew part. A map
    without an adjoint action is tested on Vᴴ (A z) = (A V)ᴴ z for one fixed vector z,
    which can refute symmetry and cannot establish it.
    """
    a = _without_promises(a)
    tolerance = _relation_tolerance(a, vectors.dtype)
    # The bound sums n terms, and near the largest finite number it could overflow.
    vectors = vectors * 2.0 ** -int(a.shape[0]).bit_length()
    size = kernels.abs(vectors)
    image = _action(a, vectors)
    if not _has_adjoint(a):
        probe = _probe(a.shape[0], size.dtype)
        probed = _action(a, probe)
        error = kernels.abs(_adjoint(vectors) @ probed - _adjoint(image) @ probe)
        bound = size.T @ kernels.abs(probed) + kernels.abs(image).T @ kernels.abs(probe)
        return kernels.all(error <= tolerance * bound)
    error = kernels.component_abs(image - _action(a.H, vectors))
    bound = kernels.maximum(
        _action_magnitude(a, vectors, size), _action_magnitude(a.H, vectors, size)
    )
    return kernels.all(error <= tolerance * bound)


def _stored_entries(a, dtype):
    """The entries of a stored sum and the magnitudes of their terms, or None."""
    if isinstance(a, Dense):
        entries = kernels.astype(a.in_orientation(a.matrix), dtype=dtype)
        return entries, kernels.component_abs(entries)
    if isinstance(a, (Diagonal, Identity)):
        entries = matrix_array(a, dtype)
        return entries, kernels.component_abs(entries)
    if not isinstance(a, Sum):
        return None
    terms = [_stored_entries(term, dtype) for term in a.terms]
    if any(term is None for term in terms):
        return None
    weights = [weight_value(weight, dtype) for weight in a.weights]
    entries = [weight * term[0] for weight, term in zip(weights, terms, strict=True)]
    sizes = [kernels.abs(weight) * term[1] for weight, term in zip(weights, terms, strict=True)]
    return reduce(add, entries), reduce(add, sizes)


def _hermitian_entries(entries, size):
    """`checks.hermitian_pairs` for entries computed from terms of the given magnitude."""
    roots = kernels.sqrt(kernels.diagonal(size))
    scale = kernels.maximum(kernels.maximum(size, size.T), roots[:, None] * roots[None, :])
    error = kernels.component_abs(entries - _adjoint(entries))
    return kernels.all(error <= checks.structure_tolerance(entries.shape[0], entries.dtype) * scale)


def _scale_before_cancellation(a):
    """A bound on the summed terms of a composite operator, or zero where none is known.

    The eigenvalues of A ⊗ I + I ⊗ B, for instance, have the rounding error of the axis
    eigenvalues, which can be far larger than their sums.
    """
    if isinstance(a, Factored):
        return _scale_before_cancellation(a.operator)
    if isinstance(a, Sum):
        bounds = [_scale_before_cancellation(term) for term in a.terms]
        weights = _weight_magnitudes(a, "real")
        return reduce(add, (weight * bound for weight, bound in zip(weights, bounds, strict=True)))
    bound = a.norm_bound()
    return 0 if bound is None else bound


def _float_info(x):
    """The limits of the real numbers in a symbolic or a native array."""
    return np.finfo(np.dtype(canonical_dtype(x)))


def _powers_of_two(exponent, dtype):
    """Representable factors 2^eᵢ whose exponents sum to the given integers.

    The factors of one entry are all at least one or all at most one. A product that
    applies them in turn stays between its first and last value, and so does its
    transpose. Four factors span the range of any product of three stored numbers.
    """
    one, limit = kernels.constant(exponent, value=1, dtype=dtype), int(np.finfo(dtype).maxexp) - 2
    for _ in range(4):
        step = kernels.maximum(-kernels.maximum(-exponent, -limit), -limit)
        yield kernels.ldexp(one, step)
        exponent = exponent - step


def _rescaled(x, exponent):
    """x 2^exponent entrywise, which is linear in x and exact in the normal range."""
    for factor in _powers_of_two(exponent, _float_info(x).dtype):
        x = x * factor
    return x


def _binary_exponent(x):
    """The exponent of the largest finite component of x, or 0 for zero."""
    if 0 in x.shape:
        return kernels.zeros((), dtype="index")
    size = kernels.component_abs(x)
    return kernels.frexp(kernels.max(kernels.where(kernels.isfinite(size), size, 0)))[1]


def _entry_exponents(x):
    """The binary exponent of each finite entry, or 0 for a zero or nonfinite entry."""
    size = kernels.component_abs(x)
    return kernels.frexp(kernels.where(kernels.isfinite(size), size, 0))[1]


def _components(x):
    """The real arrays with x = Σ phase · component."""
    if np.dtype(canonical_dtype(x)).kind != "c":
        return ((1, x),)
    return (1, kernels.real(x)), (1j, kernels.imag(x))


def _scaled(x, exponent=0):
    """X 2^exponent as (phase, M, E) for each component, where Σ phase M 2^E has ½ ≤ |M| < 1.

    The scale belongs to one real number. A scale shared by the entries of a column, or by
    the real and imaginary parts of an entry, would let a large value remove a small one.
    """
    parts = []
    for phase, part in _components(x):
        power = _entry_exponents(part)
        unit = _rescaled(part, -power)
        parts.append((phase, unit, kernels.where(kernels.eq(part, 0), 0, power + exponent)))
    return tuple(parts)


def _scaled_image(action, x):
    """The scaled components of an image L X, where no entry of the matrix L exceeds one.

    Only components within a factor 4 n of overflow are divided, by a constant, and they
    are mapped apart from the others. No entry leaves the normal range.
    """
    margin = int(x.shape[0]).bit_length() + 1
    limit, shrink = int(_float_info(x).maxexp) - margin, 2.0**-margin
    low = high = 0
    for phase, part in _components(x):
        large = _entry_exponents(part) > limit
        low = low + phase * kernels.where(large, 0, part)
        high = high + phase * kernels.where(large, part * shrink, 0)
    parts = []
    pairs = zip(_components(action(low)), _components(action(high)), strict=True)
    for (phase, small), (_, part) in pairs:
        above = kernels.abs(part) >= 1
        # Only the values that are kept are rescaled, so that no unused one overflows.
        grown = kernels.where(above, part, 0) + kernels.where(above, 0, part) / shrink
        value = grown + kernels.where(above, small * shrink, small)
        ((_, unit, power),) = _scaled(value, kernels.where(above, margin, 0))
        parts.append((phase, unit, power))
    return tuple(parts)


def _products(k, scaled, exponent=0, weights=None):
    """The terms K W X 2^exponent entrywise, for the scaled components of X.

    K may be a variation, whose size is unknown when a program is transposed. It meets the
    product of all the other factors, as a mantissa and powers of two that are either all at
    least one or all at most one. No intermediate value then lies outside the interval
    between K and the term, and the same holds for the transpose.
    """
    total = None
    for phase, unit, power in scaled:
        if weights is not None:
            ((_, first, own),) = _scaled(weights)
            unit, power = unit * first, power + own
        ((_, unit, power),) = _scaled(unit, power + exponent)
        above = power > 0
        unit, power = kernels.where(above, 2 * unit, unit), kernels.where(above, power - 1, power)
        terms = _rescaled((k if phase == 1 else phase * k) * unit, power)
        total = terms if total is None else total + terms
    return total


# A product of at most the first number of terms is always a sum of separate terms. A larger
# one is a native function, which holds at most the second number of terms at a time.
_SEPARATE_TERMS, _LOOP_TERMS = 2**14, 2**20


def _weighted_product(k, scaled, exponent=0, weights=None, *, copies=1):
    """(K ∘ W) (X ∘ 2^E) for the scaled components of X, where K may be a variation.

    `copies` counts the products whose terms a derivative would retain at once.
    """
    rows, n = map(int, k.shape)
    columns = int(scaled[0][1].shape[1])
    if copies * rows * n * columns <= _SEPARATE_TERMS:
        weights = None if weights is None else weights[:, :, None]
        parts = tuple((phase, unit[None], power[None]) for phase, unit, power in scaled)
        return kernels.sum(_products(k[:, :, None], parts, exponent, weights), axis=1)
    real = np.finfo(np.result_type(k.dtype, scaled[0][1].dtype)).dtype
    weights = kernels.ones((1, 1), dtype=real) if weights is None else weights
    weights = kernels.broadcast_to(kernels.astype(weights, dtype=real), shape=(rows, n))
    total = 0
    for phase, unit, power in scaled:
        for turn, part in _components(k):
            # `call` prices an action by its output rows and the shape of its first argument.
            product = kernels.call(
                _scaled_matmul,
                kernels.astype(unit, dtype=real),
                kernels.astype(part, dtype=real),
                power + exponent,
                weights,
                shape=(rows, columns),
                dtype=real,
            )
            total = total + (product if phase * turn == 1 else phase * turn * product)
    return total


def _split(ops, x):
    """The mantissa and the exponent of each entry, and the range of the exponents."""
    unit, power = ops.frexp(x)
    finite, zero = ops.isfinite(x), ops.eq(x, 0)
    unit, power = ops.where(finite, unit, x), ops.where(finite & ~zero, power, 0)
    least = -ops.max(ops.where(zero, -(2**20), -power))
    return unit, power, (least, ops.max(ops.where(zero, -(2**20), power)))


def _shifted(ops, x, exponent):
    """x 2^exponent for |x| ≤ 1 in two steps, whose powers of two are representable."""
    limit = 2 * int(np.finfo(np.dtype(canonical_dtype(x))).maxexp) - 4
    exponent = ops.maximum(-ops.maximum(-exponent, -limit), -limit)
    first = exponent // 2
    return ops.ldexp(ops.ldexp(x, first), exponent - first)


def _matmul_terms(ops, k, x, exponent, weights, *, adjoint):
    """Σⱼ kᵢⱼ wᵢⱼ xⱼₘ 2^eⱼₘ, or Σₘ kᵢₘ wᵢⱼ xⱼₘ 2^eⱼₘ for the adjoint, for real arrays.

    Here the size of K can be read. If no partial product can leave the normal range, the
    answer is one matrix product. Otherwise a loop multiplies the mantissas of each term
    and applies the sum of its exponents once, for a few columns of X at a time.
    """
    n, columns = map(int, x.shape)
    rows, dtype = int(k.shape[0]), canonical_dtype(x)
    info = np.finfo(np.dtype(dtype))
    (k_unit, k_power, k_range), (w_unit, w_power, w_range) = _split(ops, k), _split(ops, weights)
    x_unit, x_power, _ = _split(ops, x)
    x_power = ops.where(ops.eq(x, 0), 0, x_power + exponent)
    zero = ops.where(ops.eq(x, 0), 2**20, 0)
    x_range = -ops.max(-x_power - zero), ops.max(x_power - zero)
    lower = int(info.minexp) + int(info.nmant) + 8
    upper = int(info.maxexp) - max(rows, n, columns).bit_length() - 2
    safe = ops.all(ops.isfinite(k)) & ops.all(ops.isfinite(x)) & ops.all(ops.isfinite(weights))
    for ranges in ((x_range,), (k_range, w_range), (k_range, x_range), (k_range, x_range, w_range)):
        safe = safe & (sum(low for low, _ in ranges) >= lower)
        safe = safe & (sum(high for _, high in ranges) <= upper)

    def product():
        factor = ops.ldexp(x_unit, x_power)
        if adjoint:
            return ops.matmul(k, ops.transpose(factor)) * weights
        return ops.matmul(k * weights, factor)

    def zeros():
        return ops.zeros((rows, n if adjoint else columns), dtype=dtype, like=k)

    width = min(max(_LOOP_TERMS // (rows * n), 1), columns)
    count, offsets = -(-columns // width), ops.arange(x_power, n=width)

    def step(state):
        i, total = state
        order = i * width + offsets
        inside = order < columns
        order = ops.where(inside, order, columns - 1)

        def some(a):
            return ops.transpose(ops.gather(ops.transpose(a), order))

        unit, power = some(x_unit)[None] * w_unit[:, :, None], some(x_power)[None]
        power = power + w_power[:, :, None]
        if adjoint:
            unit, power = unit * some(k_unit)[:, None], power + some(k_power)[:, None]
            terms = ops.where(inside, _shifted(ops, unit, power), 0)
            return i + 1, total + ops.sum(terms, axis=2)
        terms = _shifted(ops, unit * k_unit[:, :, None], power + k_power[:, :, None])
        return i + 1, set_at(total, (slice(None), order), ops.sum(terms, axis=1))

    first = offsets[0] * 0
    if count == 1:
        return branch(safe, product, lambda: step((first, zeros()))[1])
    state = ops.where(safe, first + count, first), branch(safe, product, zeros)
    return while_loop(lambda state: state[0] < count, step, state)[1]


def _scaled_matmul(x, k, exponent, weights):
    """(K ∘ W) (X ∘ 2^E) for native real arrays, with a separate scale for each term.

    A matrix product cannot scale each term, and a program that is transposed cannot read
    the size of K. The derivative in K is therefore this function at the direction, and its
    transpose reads the cotangent itself. X, E and W are held. Their derivative is NaN.
    """
    backend = backend_of(k)
    ops = Operations(backend.kernels)

    def value(k, x, exponent, weights):
        return _matmul_terms(ops, k, x, exponent, weights, adjoint=False)

    def tangent(args, directions, result):
        direction, dx, _, dw = directions
        held = ops.all(ops.eq(dx, 0)) & ops.all(ops.eq(dw, 0))
        return ops.where(held, value(direction, *args[1:]), float("nan"))

    def pullback(args, result, cotangent):
        _, x, exponent, weights = args
        change = _matmul_terms(ops, cotangent, x, exponent, weights, adjoint=True)
        return change, x * float("nan"), None, weights * float("nan")

    return backend.implicit(value, jvp=tangent, vjp=pullback)(k, x, exponent, weights)


_positive_metric = Property("positive_metric")
