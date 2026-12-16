"""The size of the terms of a sum before they cancel.

Each term of a sum is factorized, or added, with an error relative to its own size. The
eigenvalues of the sum can be far smaller, and then say nothing about that error."""

from functools import reduce
from operator import add, mul
from typing import Any

import numpy as np

from .. import kernels
from ..backends import working_dtype
from ..checks import pivot_tolerance
from ..ir import ask, require
from ..ir.trace import current
from ..operators import (
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Product,
    Sum,
    same,
)
from ..operators.helpers import weight_value
from ..properties import hermitian, positive_definite
from ..queries import apply, diagonal, eigvals, working_precision
from ..rules.core import properties_of
from ..rules.forms import blockwise, congruence, eigen
from .factorizations import diagonal_values
from .kronecker import aligned_axes

Array = Any


def _weighted(a):
    return [(weight_value(w, a.dtype), term) for w, term in zip(a.weights, a.terms, strict=True)]


def term_scale(a: Operator) -> Array:
    """The size of A, with the sizes of terms added where A is a sum.

    For a stored matrix this is a lower bound on ‖A‖, within the root of its order. The
    tolerances on pivots and eigenvalues leave more room than that, and an upper bound
    would refuse large matrices without any cancellation."""
    if isinstance(a, Factored):
        return term_scale(a.operator)
    if isinstance(a, Sum):
        return reduce(add, (kernels.abs(w) * term_scale(term) for w, term in _weighted(a)))
    if isinstance(a, Kronecker):
        return reduce(mul, map(term_scale, a.factors))
    bounds = a.norm_bounds()
    size = bounds.upper if bounds.lower is None else bounds.lower
    return kernels.max(kernels.abs(ask(eigvals(a)))) if size is None else size


def main_diagonal(a: Operator) -> Array:
    """The main diagonal of A, read from storage where that shows it."""
    if isinstance(a, Kronecker):
        return reduce(kernels.kron, map(main_diagonal, a.factors))
    if isinstance(a, (Diagonal, Identity)):
        return diagonal_values(a)
    if isinstance(a, Dense):
        return kernels.diagonal(a.in_orientation(a.matrix))
    return ask(diagonal(a))


def survives_cancellation(values: Array, sizes: Array, axes: Any, *, every: bool) -> Array:
    """Whether sums of eigenvalues keep digits beyond the rounding errors of terms of these
    sizes, whose factors on each axis are given. Every entry must where its sign or its
    reciprocal counts, as in a definite matrix. Otherwise entries may vanish, but not all of
    them."""
    # The least precise factor decides, as the sum can have a wider dtype than it.
    tolerance = max(
        pivot_tolerance(int(part.shape[0]), working_precision(part))
        for family in axes
        for part in family
    )
    left = kernels.abs(values)
    if not every:
        sizes, left = kernels.max(sizes), kernels.max(left)
    return kernels.all(left >= tolerance * sizes)


def resolved_diagonal(a: Sum) -> Array:
    """Whether every diagonal entry of a sum exceeds the rounding error of its own terms. No
    eigenvalue of a definite matrix can be resolved if its smallest entry there is not."""
    parts = [w * ask(diagonal(term)) for w, term in _weighted(a)]
    left, sizes = kernels.abs(reduce(add, parts)), reduce(add, map(kernels.abs, parts))
    return kernels.all(left >= pivot_tolerance(len(parts), a.dtype) * sizes)


def resolved_entries(a: Sum) -> Array:
    """Whether the entries of a sum of diagonal matrices are known, where they may be zero.

    An entry is known if it exceeds the rounding error of its terms, or if the error that its
    own products and additions made is far below it. A zero is then known only if they were
    exact, as in 1 − 1. In 3 + M − M a large M takes the digits of the three."""
    total, error, size = 0, 0, 0
    limits = np.finfo(working_dtype(a.dtype))
    for w, term in _weighted(a):
        part = w * ask(diagonal(term))
        magnitude = kernels.abs(part)
        # The error of an addition, after D. E. Knuth, The Art of Computer Programming, 4.2.2.
        added = total + part
        change = added - total
        error = error + kernels.abs((total - (added - change)) + (part - change))
        # The error of a product is bounded, since fused operations would hide it.
        entries, exact = _exact_entries(term, limits.dtype)
        _, exact = _exact_product(_exact_scalar(w, limits.dtype), (entries, exact))
        error = error + kernels.where(exact, 0, float(limits.eps) * magnitude + float(limits.tiny))
        total, size = added, size + magnitude
    tolerance = pivot_tolerance(len(a.terms), a.dtype)
    left = kernels.abs(total)
    return kernels.all((left >= tolerance * size) | (error <= tolerance * left))


def _exact_scalar(x, dtype):
    """The real part of X, and where that is all of X."""
    return kernels.astype(kernels.real(x), dtype=dtype), kernels.eq(x, kernels.real(x))


def _exact_entries(a, dtype):
    """The diagonal of A, and where it is formed without rounding."""
    if isinstance(a, (Kronecker, Product)):
        parts = [_exact_entries(part, dtype) for part in a.factors]
        if isinstance(a, Product):
            return reduce(_exact_product, parts)
        return reduce(_exact_tensor, parts)
    values, real = _exact_scalar(ask(diagonal(a)), dtype)
    return values, real & isinstance(a, (Diagonal, Identity))


def _exact_product(left, right):
    """The entrywise product of two such pairs. It is exact for a zero, a power of two, or
    two entries whose digits fill at most half of the precision."""
    (x, exact), (y, also) = left, right
    value = x * y
    zero = kernels.eq(x, 0) | kernels.eq(y, 0)
    normal = kernels.abs(value) >= float(np.finfo(value.dtype).tiny)
    (power, short), (other, brief) = _digits(x), _digits(y)
    return value, exact & also & (zero | normal & (power | other | short & brief))


def _exact_tensor(left, right):
    (x, exact), (y, also) = left, right
    value, known = _exact_product((x[:, None], exact[:, None]), (y[None], also[None]))
    return kernels.reshape(value, shape=(-1,)), kernels.reshape(known, shape=(-1,))


def _digits(x):
    """Whether each entry is a power of two, and whether half of the digits hold it."""
    mantissa, _ = kernels.frexp(x)
    stored = np.finfo(x.dtype).nmant
    digits = kernels.ldexp(mantissa, (stored + 1) // 2)
    # Adding this constant rounds to an integer.
    whole = 1.5 * 2.0**stored
    return kernels.eq(kernels.abs(mantissa), 0.5), kernels.eq((digits + whole) - whole, digits)


def sums_within(a: Operator) -> list[Sum]:
    """The sums whose spectra make up that of A."""
    if isinstance(a, Factored):
        return sums_within(a.operator)
    if isinstance(a, Inverse):
        return sums_within(a.operand)
    if isinstance(a, (Kronecker, BlockDiagonal)):
        parts = a.factors if isinstance(a, Kronecker) else a.blocks
        return [found for part in parts for found in sums_within(part)]
    if not isinstance(a, Sum) or not int(a.shape[0]):
        return []
    return [a] if len(a.terms) > 1 else sums_within(a.terms[0])


def _probes(n, dtype):
    """Three vectors without a common zero or symmetry, as columns."""
    rates = kernels.constant(value=(1.0, 2**0.5, 3**0.5), dtype=np.finfo(dtype).dtype)
    return kernels.astype(2 + kernels.cos(kernels.arange(n=n)[:, None] * rates), dtype=dtype)


def _axis_values(parts, *, separated, symmetric):
    """Columns that show the size of every factor on one axis: the eigenvalues, in one order
    for all of them, or products with a few vectors where the factors have no common
    eigenbasis or finding it would form a matrix."""
    if all(isinstance(part, (Diagonal, Identity)) for part in parts):
        return [main_diagonal(part)[:, None] for part in parts]
    (first, *others) = [part for part in parts if not isinstance(part, Identity)]
    values = None
    if all(same(first, part) for part in others):
        limit = current().limits.max_dense_entries
        formed = isinstance(first, Dense) or (
            limit is not None and int(first.shape[0]) ** 2 <= limit
        )
        if hermitian in properties_of(first) and (separated or formed):
            values = ask(eigvals(first))
        elif symmetric and isinstance(first, Dense):
            # The rest of A cancels a skew part, which is then a multiple of the identity.
            values, _ = kernels.eigh(first.in_orientation(first.matrix))
    if values is not None:
        pairs: list[Any] = [
            diagonal_values(p) if isinstance(p, Identity) else values for p in parts
        ]
        return [part[:, None] for part in pairs]
    vectors = _probes(int(first.shape[0]), working_precision(first))
    return [vectors if isinstance(p, Identity) else ask(apply(p, vectors)) for p in parts]


def _tensor_columns(x, y):
    """The Kronecker product of every column of X with the same column of Y."""
    return kernels.reshape(x[:, None] * y[None], shape=(x.shape[0] * y.shape[0], -1))


def resolved_modes(a: Operator, *, separated: bool = False) -> tuple[Array, ...]:
    """Statuses for a solve, sign or determinant of A from the spectra of its axes.

    These need every eigenvalue, so a large one must not stand in for another that the axes
    cancel. On an axis without a known spectrum the rows of A count instead, since A is
    within rounding of a singular matrix if one of them cancels. Definite sums are checked
    where their axes are combined, unless every term is diagonal. `separated` says that each
    axis already has an eigenform, so that its eigenvalues are at hand."""
    statuses = []
    for part in sums_within(a):
        axes = aligned_axes(part)
        factors = part.terms if axes is None else [factor for axis in axes for factor in axis]
        if all(isinstance(factor, (Diagonal, Identity)) for factor in factors):
            statuses.append(require(resolved_entries(part)))
            continue
        if axes is None or positive_definite in properties_of(part):
            continue
        symmetric = hermitian in properties_of(part)
        columns = [_axis_values(axis, separated=separated, symmetric=symmetric) for axis in axes]
        terms = [
            weight * reduce(_tensor_columns, factors)
            for (weight, _), factors in zip(
                _weighted(part), zip(*columns, strict=True), strict=True
            )
        ]
        left = kernels.max(kernels.abs(reduce(add, terms)), axis=1)
        sizes = kernels.max(reduce(add, map(kernels.abs, terms)), axis=1)
        statuses.append(require(survives_cancellation(left, sizes, axes, every=True)))
    return tuple(statuses)


def resolved_form(a: Operator, form: Operator) -> tuple[Array, ...]:
    """The statuses of `resolved_modes` where a form of A comes from its axes, and none where
    A was formed first, since its entries then cancel without the error of an eigensolver."""
    parts = eigen.parts(form) or congruence.parts(form)
    if parts is None:
        return () if blockwise.parts(form) is None else resolved_modes(a)
    basis, middle = parts
    if isinstance(basis, Leaf) and not isinstance(basis, Identity):
        return ()
    return resolved_modes(a, separated=isinstance(middle, Diagonal))
