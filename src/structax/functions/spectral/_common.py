"""Shared spectral basis operations, phase conventions, and accuracy checks."""

from dataclasses import replace
from functools import partial, reduce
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


def _mantissa(ops, x):
    """The mantissa and the exponent of each entry. A nonfinite entry has the exponent 0."""
    (unit, power), finite = ops.frexp(x), ops.isfinite(x)
    return ops.where(finite, unit, x), ops.where(finite, power, 0)


def _scaled(x, exponent=0):
    """X 2^exponent as (phase, M, E) for each component, where Σ phase M 2^E has ½ ≤ |M| < 1.

    The scale belongs to one real number. A scale shared by the entries of a column, or by
    the real and imaginary parts of an entry, would let a large value remove a small one.
    """
    parts = []
    for phase, part in _components(x):
        unit, power = _mantissa(kernels, part)
        parts.append((phase, unit, kernels.where(kernels.eq(part, 0), 0, power + exponent)))
    return tuple(parts)


# An exponent below that of every product of stored numbers stands for a zero entry.
_ABSENT = -(2**20)

# A product with an orthogonal matrix adds entries of different scales, and an entry times
# 1/√2 can leave the normal range although the final answer lies inside it. A value
# therefore passes such a product as a pair on a leading axis of length two. With
# H = `_half_range`, the pair (S, L) stands for S 2^-H + L 2^H, where S holds the entries
# below one and L the others. Both have room for the product and its rounding.


def _half_range(x):
    return int(_float_info(x).maxexp) // 2


def _pair(first, second):
    return kernels.concatenate((first[None], second[None]), axis=0)


def _on_pair(action, pair):
    """One application of a linear map to both blocks of a pair."""
    columns = int(pair.shape[2])
    image = action(kernels.concatenate((pair[0], pair[1]), axis=1))
    return _pair(image[:, :columns], image[:, columns:])


def _pair_adjoint(pair):
    return _pair(_adjoint(pair[0]), _adjoint(pair[1]))


def _margin(n):
    """Bits that keep a sum of n products of two complex numbers from overflow."""
    return int(4 * n).bit_length()


def _headroom(a, dtype):
    """The exponent h of `_at_two_scales` for an orthonormal X, from the size of A alone.

    A variation of a stored matrix is applied without A, and h is `_half_range`. A composite
    A also multiplies X by its own factors. They may overflow at that scale, which loses the
    product or puts 0 ∞ into its transpose. The scale then leaves room for |A| |X|, where no
    terms cancel. With |A| 2^h near the largest number, a product that h does not resolve is
    close to the least normal number or below it once a gap as large as A divides it.
    """
    while isinstance(a, Factored):
        a = a.operator
    half = kernels.constant(value=int(np.finfo(dtype).maxexp) // 2, dtype="index")
    if isinstance(a, Dense):
        return half
    n = int(a.shape[1])
    ones = kernels.ones((n, 1), dtype=np.finfo(dtype).dtype)

    def size(exponent):
        x = _rescaled(ones, exponent)
        return _action_magnitude(a, x, x)

    down = _margin(n)
    room = int(np.finfo(dtype).maxexp) - 2 * down - _binary_exponent(size(half * 0 - down))
    exponent = kernels.maximum(-kernels.maximum(-room, -half), 0)
    return kernels.where(_finite(size(exponent)), exponent, 0)


def _at_two_scales(x, exponent):
    """The columns of X 2^h and of X 2^-m side by side, for an image under dA.

    The size of dA is unknown where dA meets X. The first image resolves the products of
    small entries, and the second, with m = `_margin`, is finite wherever the first is not.
    """
    down = 2.0 ** -_margin(x.shape[0])
    return kernels.concatenate((_rescaled(x, exponent), x * down), axis=1)


def _split_pair(ops, unit, power):
    """The pair (S, L) of M 2^E."""
    half, small = _half_range(unit), power <= 0
    first = ops.ldexp(ops.where(small, unit, 0), power + half)
    second = ops.ldexp(ops.where(small, 0, unit), power - half)
    return ops.concatenate((first[None], second[None]), axis=0)


def _joined_pair(ops, pair):
    """The mantissas and exponents of S 2^-H + L 2^H."""
    half = _half_range(pair)
    (small, low), (large, high) = _mantissa(ops, pair[0]), _mantissa(ops, pair[1])
    low = ops.where(ops.eq(small, 0), _ABSENT, low - half)
    high = ops.where(ops.eq(large, 0), _ABSENT, high + half)
    top = ops.maximum(low, high)
    unit, own = _mantissa(ops, ops.ldexp(small, low - top) + ops.ldexp(large, high - top))
    return unit, ops.where(ops.eq(unit, 0), 0, own + top)


def _enter(ops, images, exponent):
    """The pair of Y from the images (Y 2^h, Y 2^-m). The first is used unless it overflows."""
    exact = ops.isfinite(images[0])
    unit, power = _mantissa(ops, ops.where(exact, images[0], images[1]))
    power = power + ops.where(exact, -exponent, _margin(images.shape[1]))
    return _split_pair(ops, unit, ops.where(ops.eq(unit, 0), 0, power))


def _enter_transpose(ops, pair, exponent):
    """(X₁, X₂) with X₁ 2^h + X₂ 2^-m = X. Only entries near overflow belong to the first."""
    (unit, power), margin = _joined_pair(ops, pair), _margin(pair.shape[1])
    large = power > int(_float_info(pair).maxexp) - margin
    first = ops.ldexp(ops.where(large, unit, 0), power - exponent)
    second = ops.ldexp(ops.where(large, 0, unit), power + margin)
    return ops.concatenate((first[None], second[None]), axis=0)


def _leave(ops, pair):
    return ops.ldexp(*_joined_pair(ops, pair))


def _leave_transpose(ops, x):
    return _split_pair(ops, *_mantissa(ops, x))


def _linear(forward, transpose, x, *held):
    """A native linear function of x, whose transpose is written out.

    Both can read the size of their argument, which a program that is transposed cannot.
    A cotangent also travels as a pair (S, L), so `_enter`, `_leave` and the product below
    have transposes between representations of the same numbers. They are adjoint as maps of
    these numbers and not as maps of the blocks. The held arguments have the derivative NaN.
    """
    backend = backend_of(x)
    ops = Operations(backend.kernels)

    def tangent(args, directions, result):
        change = forward(ops, directions[0], *args[1:])
        for y, dy in zip(args[1:], directions[1:], strict=True):
            if dy is not None and np.dtype(canonical_dtype(y)).kind == "f":
                change = ops.where(ops.all(ops.eq(dy, 0)), change, float("nan"))
        return change

    def pullback(args, result, cotangent):
        rest = (
            None if np.dtype(canonical_dtype(y)).kind in "iu" else y * float("nan")
            for y in args[1:]
        )
        return (transpose(ops, cotangent, *args[1:]), *rest)

    return backend.implicit(partial(forward, ops), jvp=tangent, vjp=pullback)(x, *held)


def _native_enter(images, exponent):
    return _linear(_enter, _enter_transpose, images, exponent)


def _native_leave(pair):
    return _linear(_leave, _leave_transpose, pair)


def _by_component(function, x):
    """The results of a real function of one argument, for the components of x side by side."""
    parts = _components(x)
    result = function(kernels.concatenate([part for _, part in parts], axis=-1))
    return _recombined(result, [phase for phase, _ in parts])


def _recombined(x, phases):
    """Σ phase X over blocks of columns."""
    columns, total = int(x.shape[-1]) // len(phases), None
    for i, phase in enumerate(phases):
        part = x[..., i * columns : (i + 1) * columns]
        part = part if phase == 1 else phase * part
        total = part if total is None else total + part
    return total


def _entered(images, exponent):
    """The pair of Y, for the image of `_at_two_scales` under a linear map to Y."""
    columns = int(images.shape[1]) // 2
    images = _pair(images[:, :columns], images[:, columns:])

    def enter(x):
        return kernels.call(_native_enter, x, exponent, shape=x.shape, dtype=x.dtype)

    return _by_component(enter, images)


def _entry_weights(pair, exponent):
    """The columns X₁ and X₂ side by side with ⟨X, Y⟩ = ⟨[X₁, X₂], [Y 2^h, Y 2^-m]⟩."""
    weights = _by_component(lambda x: _enter_transpose(kernels, x, exponent), pair)
    return kernels.concatenate((weights[0], weights[1]), axis=1)


def _ordinary(pair):
    """The ordinary array S 2^-H + L 2^H."""

    def leave(x):
        return kernels.call(_native_leave, x, shape=x.shape[1:], dtype=x.dtype)

    return _by_component(leave, pair)


def _as_pair(scaled):
    """The pair of Σ phase M 2^E."""
    phases, *parts = zip(*scaled, strict=True)
    unit, power = (kernels.concatenate(part, axis=1) for part in parts)
    return _recombined(_split_pair(kernels, unit, power), phases)


def _scaled_pair(pair):
    """The scaled components of the number that a pair stands for."""
    parts = _components(pair)
    columns = int(pair.shape[2])
    joined = _joined_pair(kernels, kernels.concatenate([part for _, part in parts], axis=2))
    return tuple(
        (phase, *(part[:, i * columns : (i + 1) * columns] for part in joined))
        for i, (phase, _) in enumerate(parts)
    )


def _scaled_image(action, scaled):
    """The scaled components of an image L X, where no entry of the matrix L exceeds one."""
    return _scaled_pair(_on_pair(action, _as_pair(scaled)))


def _products(k, scaled, exponent=0):
    """The terms K X 2^exponent entrywise, for the scaled components of X."""
    total = None
    for phase, unit, power in scaled:
        terms = _rescaled((k if phase == 1 else phase * k) * unit, power + exponent)
        total = terms if total is None else total + terms
    return total


# A product of at most the first number of terms always scales them one by one. A larger
# one holds at most the second number of terms at a time.
_SEPARATE_TERMS, _LOOP_TERMS = 2**14, 2**20


def _weighted_product(k, scaled, exponent=0, weights=None):
    """The pair of (K ∘ W) (X ∘ 2^E), for the pair of K and the scaled components of X."""
    (rows, n), columns = map(int, k.shape[1:]), int(scaled[0][1].shape[1])
    parts, real = _components(k), _float_info(k).dtype
    phases, *factors = zip(*scaled, strict=True)
    if not rows * n * columns:
        empty = kernels.zeros((2, rows, columns * len(phases)), dtype=real)
        return _recombined(empty, phases) * kernels.ones((), dtype=k.dtype)
    weights = kernels.ones((1, 1), dtype=real) if weights is None else weights
    weights = kernels.broadcast_to(kernels.astype(weights, dtype=real), shape=(rows, n))
    unit = kernels.concatenate(factors[0], axis=1)
    power = kernels.concatenate([power + exponent for power in factors[1]], axis=1)
    # One call multiplies each component of K by each component of X. `call` prices an
    # action by its output rows and the shape of its first argument.
    product = kernels.call(
        _native_product,
        kernels.astype(unit, dtype=real),
        kernels.concatenate([part for _, part in parts], axis=1),
        power,
        kernels.concatenate((weights,) * len(parts), axis=0),
        shape=(2, rows * len(parts), columns * len(phases)),
        dtype=real,
    )
    total = None
    for i, (turn, _) in enumerate(parts):
        part = _recombined(product[:, i * rows : (i + 1) * rows], phases)
        part = part if turn == 1 else turn * part
        total = part if total is None else total + part
    return total


def _native_product(x, k, exponent, weights):
    return _linear(
        partial(_matmul_terms, adjoint=False),
        partial(_matmul_terms, adjoint=True),
        k,
        x,
        exponent,
        weights,
    )


def _exponent_range(ops, unit, power):
    """The least and the largest exponent of the nonzero entries."""
    zero = ops.eq(unit, 0)
    return -ops.max(ops.where(zero, _ABSENT, -power)), ops.max(ops.where(zero, _ABSENT, power))


def _matmul_terms(ops, k, x, exponent, weights, *, adjoint):
    """The pair of Σⱼ kᵢⱼ wᵢⱼ xⱼₘ 2^eⱼₘ, or of Σₘ kᵢₘ wᵢⱼ xⱼₘ 2^eⱼₘ for the adjoint.

    K is a pair of real arrays. Its size can be read here. If no partial product can leave
    the normal range, the answer is one matrix product. Otherwise the mantissas of each term
    are multiplied and the sum of its exponents is applied once, for a few columns of X at
    a time.
    """
    (k_unit, k_power), (w_unit, w_power) = _joined_pair(ops, k), _mantissa(ops, weights)
    x_unit, x_power = _mantissa(ops, x)
    x_power = ops.where(ops.eq(x, 0), 0, x_power + exponent)
    (n, columns), rows, half = map(int, x.shape), int(k.shape[1]), _half_range(x)
    shape = rows, n if adjoint else columns
    width = min(max(_LOOP_TERMS // max(rows * n, 1), 1), columns)
    count, offsets = -(-columns // width), ops.arange(x_power, n=width)

    def step(state):
        i, above, below = state
        order = i * width + offsets
        inside = order < columns
        order = ops.where(inside, order, columns - 1)

        def some(a):
            return ops.transpose(ops.gather(ops.transpose(a), order))

        unit, power = some(x_unit)[None] * w_unit[:, :, None], some(x_power)[None]
        power = power + w_power[:, :, None]
        if adjoint:
            unit, power = unit * some(k_unit)[:, None], power + some(k_power)[:, None]
            unit = ops.where(inside, unit, 0)
        else:
            unit, power = unit * k_unit[:, :, None], power + k_power[:, :, None]
        # A sum is taken at both scales, and the first is used unless it is large.
        sums = (
            ops.sum(ops.ldexp(unit, power + shift), axis=2 if adjoint else 1)
            for shift in (half, -half)
        )
        if adjoint:
            return i + 1, *(total + part for total, part in zip((above, below), sums))
        index = slice(None), order
        return i + 1, *(set_at(old, index, new) for old, new in zip((above, below), sums))

    def selected(sums):
        above, below = sums
        small = ops.abs(above) < 2.0**half
        parts = ops.where(small, above, 0), ops.where(small, 0, below)
        return ops.concatenate((parts[0][None], parts[1][None]), axis=0)

    def zeros():
        return ops.zeros(shape, dtype=canonical_dtype(x), like=k)

    def separate():
        return step((offsets[0] * 0, zeros(), zeros()))[1:]

    if rows * n * columns <= _SEPARATE_TERMS:
        return selected(separate())
    info = _float_info(x)
    lower = int(info.minexp) + int(info.nmant) + 8
    upper = int(info.maxexp) - max(rows, n, columns).bit_length() - 2
    safe = ops.all(ops.isfinite(k)) & ops.all(ops.isfinite(x)) & ops.all(ops.isfinite(weights))
    k_range, w_range, x_range = (
        _exponent_range(ops, *part)
        for part in ((k_unit, k_power), (w_unit, w_power), (x_unit, x_power))
    )
    for ranges in (
        (k_range,),
        (x_range,),
        (k_range, w_range),
        (k_range, x_range),
        (k_range, x_range, w_range),
    ):
        safe = safe & (sum(low for low, _ in ranges) >= lower)
        safe = safe & (sum(high for _, high in ranges) <= upper)

    def product():
        matrix, factor = ops.ldexp(k_unit, k_power), ops.ldexp(x_unit, x_power)
        if adjoint:
            value = ops.matmul(matrix, ops.transpose(factor)) * weights
        else:
            value = ops.matmul(matrix * weights, factor)
        # Only values below one are used at the first scale.
        small = ops.abs(value) < 1
        return ops.where(small, value, 1) * 2.0**half, value * 2.0**-half

    if count == 1:
        return selected(branch(safe, product, separate))
    first = offsets[0] * 0
    sums = branch(safe, product, lambda: (zeros(), zeros()))
    state = ops.where(safe, first + count, first), *sums
    return selected(while_loop(lambda state: state[0] < count, step, state)[1:])


_positive_metric = Property("positive_metric")
