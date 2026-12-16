"""Shared spectral basis operations, phase conventions, and accuracy checks."""

from dataclasses import replace
from functools import reduce
from operator import add, and_

import numpy as np

from ... import checks, kernels
from ...calculus.matrix import matrix_array as matrix_array
from ...ir import ask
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


def _powers_of_two(exponent, dtype):
    """Representable factors 2^eᵢ whose exponents sum to the given integers.

    The factors of one entry are all at least one or all at most one. A product that
    applies them in turn stays between its first and last value, and so does its
    transpose. Four factors span the range of any product of three stored numbers.
    """
    one, limit = kernels.constant(value=1, dtype=dtype), int(np.finfo(dtype).maxexp) - 2
    for _ in range(4):
        step = kernels.maximum(-kernels.maximum(-exponent, -limit), -limit)
        yield kernels.ldexp(one, step)
        exponent = exponent - step


def _rescaled(x, exponent):
    """x 2^exponent entrywise, which is linear in x and exact in the normal range."""
    for factor in _powers_of_two(exponent, np.finfo(x.dtype).dtype):
        x = x * factor
    return x


def _binary_exponent(x, axis=None):
    """The exponent of the largest finite component of x along an axis, or 0 for zero."""
    if 0 in x.shape:
        return kernels.zeros(() if axis is None else x.shape[1:], dtype="index")
    size = kernels.component_abs(x)
    size = kernels.where(kernels.isfinite(size), size, 0)
    return kernels.frexp(kernels.max(size, axis=axis))[1]


def _unit_columns(x):
    """The columns of x with entries of order one, and their binary exponents.

    A zero column takes the largest exponent, so that it never sets the common scale.
    """
    if 0 in x.shape:
        return x, _binary_exponent(x, axis=0)
    largest = _binary_exponent(x)
    zero = kernels.eq(kernels.max(kernels.component_abs(x), axis=0), 0)
    exponent = kernels.where(zero, largest, _binary_exponent(x, axis=0))
    return _rescaled(x, -exponent), exponent


def _weighted_entries(k, weights, exponent):
    """(K ∘ W) 2^exponent, applying the exact combined exponent of each entry at once."""
    _, power = kernels.frexp(weights)
    # The mantissa of `frexp` would drop the derivative of the weights.
    return _rescaled(k * _rescaled(weights, -power), power + exponent)


def _weighted_action(k, weights, exponent, vectors, columns):
    """(K ∘ W) X 2^exponent for X = vectors 2^columns, where K may be a variation.

    Each entry of K meets its weight and the scale of its row of X in one exponent. No
    intermediate leaves the range between K and the term that it contributes.
    """
    size = kernels.component_abs(vectors)
    size = kernels.max(kernels.where(kernels.isfinite(size), size, 0), axis=1)
    _, rows = kernels.frexp(size)
    largest = kernels.max(columns)
    # A zero row contributes nothing, also where its entry of K is large.
    weights = kernels.where(kernels.eq(size, 0)[None, :], 0, weights)
    entries = _weighted_entries(k, weights, rows[None, :] + largest + exponent)
    return _rescaled(entries @ _rescaled(vectors, -rows[:, None]), (columns - largest)[None, :])


def _weighted_pairing(k, weights, exponent, m):
    """Σᵢⱼ Kᵢⱼ Wᵢⱼ Mⱼᵢ 2^exponent with one combined exponent for each term."""
    m = m.T
    size = kernels.component_abs(m)
    _, power = kernels.frexp(size)
    weights = kernels.where(kernels.eq(size, 0), 0, weights)
    entries = _weighted_entries(k, weights, exponent + power)
    return kernels.sum(entries * _rescaled(m, -power))


_positive_metric = Property("positive_metric")
