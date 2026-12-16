"""Whether an operator promised Hermitian is, read from its stored entries.

A rule that factorizes one triangle, or that reads a spectrum as real, cannot see the part
of A that the promise excludes. One product A x − Aᴴ x cannot settle the question either,
since a skew part can annihilate any fixed x. The comparison below follows the structure of
A instead and reads every entry that could differ."""

from dataclasses import replace
from functools import reduce
from math import ceil, sqrt
from operator import add, matmul, mul
from typing import Any, NamedTuple

import numpy as np

from .. import kernels
from ..checks import column_norm, structure_tolerance
from ..ir import ask, require, verify_promise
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
    MappedDirectSum,
    Operator,
    Product,
    Sum,
    same,
)
from ..operators.capabilities import adjoint_defects
from ..operators.expressions import is_real
from ..operators.helpers import adjoint_pair_defect, weight_dtype
from ..properties import hermitian, implied
from ..queries import apply, dense_entries, diagonal, working_precision
from ..result import Status
from ..rules.core import properties_of
from ..rules.forms import congruent_product
from .kronecker import kron_axes
from .lowrank import thin_parts

Array = Any

# The order of the largest matrix that is formed only to compare its entries.
_FORMED_ORDER = 4096


def _plain(a: Operator) -> Operator:
    """A without its own promise, under which Aᴴ would be read as A."""
    return replace(a, properties=frozenset())


def _declared(a: Operator) -> bool:
    """Whether A is Hermitian by its structure and the promises on its parts. Each of those
    promises is compared on its own."""
    return hermitian in properties_of(a)


class _Match(NamedTuple):
    """Whether a comparison found no difference, and whether it could have found one."""

    holds: Array
    resolved: Array | None = None


def _close(error: Array, scale: Array, n: int) -> _Match:
    """Whether an error is rounding on its scale. Infinite or undefined entries show
    nothing about symmetry, and the caller leaves their answer unresolved."""
    holds = kernels.all(error <= structure_tolerance(n, scale.dtype) * scale)
    return _Match(holds | ~kernels.all(kernels.isfinite(scale)))


def _cancelled(error: Array, terms: Array, scale: Array, n: int) -> _Match:
    """Compare entries that are sums. `terms` is the size of the entries before terms
    cancel, whose rounding error can hide a difference or stand in for one. It must leave
    half of the digits on the scale of the result, or be within a moderate factor of it."""
    tolerance = structure_tolerance(n, scale.dtype)
    precision = float(np.finfo(scale.dtype).eps)
    finite = kernels.all(kernels.isfinite(terms) & kernels.isfinite(scale))
    holds = kernels.all(error <= tolerance * kernels.maximum(terms, scale))
    resolved = kernels.all(terms <= max(sqrt(precision) / tolerance, 64) * scale)
    return _Match(holds | ~finite, resolved | ~finite)


def stored_in_full(a: Operator) -> bool:
    """Whether A is stored in full, or is a sum that is factorized as such a matrix."""
    if isinstance(a, Sum) and all(isinstance(t, (Dense, Diagonal, Identity)) for t in a.terms):
        return any(isinstance(term, Dense) for term in a.terms)
    return isinstance(a, Dense)


def _formed(a: Operator) -> bool:
    """Whether the entries of A may be formed for a comparison."""
    n = int(a.shape[0])
    limit = current().limits.max_dense_entries
    return stored_in_full(a) or n <= _FORMED_ORDER and (limit is None or n * n <= limit)


def _entries_match(a: Operator, main: Array | None = None) -> list[_Match] | None:
    """Compare the formed entries of A. `main` is the diagonal of a sum that contains A,
    whose rounding error the entries of A may carry."""
    n = int(a.shape[0])
    if not _formed(a):
        return None
    entries: Array = ask(dense_entries(_plain(a)))
    main = kernels.diagonal(entries) if main is None else main
    error, scale = adjoint_pair_defect(entries, entries.T, main[:, None], main[None, :])
    if not isinstance(a, Sum) or len(a.terms) < 2 or not stored_in_full(a):
        return [_close(error, scale, n)]
    parts = zip(a.weights, a.terms, strict=True)
    terms = reduce(add, (kernels.abs(w * ask(dense_entries(part))) for w, part in parts))
    return [_cancelled(error, kernels.maximum(terms, terms.T), scale, n)]


def _product_matches(a: Kronecker) -> list[_Match] | None:
    """A ⊗ B is Hermitian when Aᴴ = c A and Bᴴ = B / c for a number c of modulus one, and
    c is read from each factor."""
    statuses, phases = [], []
    for part in a.factors:
        if _declared(part):
            continue
        n = int(part.shape[0])
        if part.shape[0] != part.shape[1] or not _formed(part):
            return None
        entries = ask(dense_entries(part))
        entries = kernels.astype(entries, dtype=working_precision(part))
        largest = kernels.max(kernels.component_abs(entries))
        entries = entries / kernels.where(largest > 0, largest, 1)
        adjoint = kernels.conj(entries).T
        size = kernels.sum(kernels.real(kernels.conj(entries) * entries))
        phase = kernels.sum(kernels.conj(entries) * adjoint) / kernels.where(size > 0, size, 1)
        main = kernels.diagonal(entries)
        _, scale = adjoint_pair_defect(entries, entries.T, main[:, None], main[None, :])
        statuses.append(_close(kernels.component_abs(adjoint - phase * entries), scale, n))
        phases.append(phase)
    if phases:
        phase = reduce(mul, phases)
        scale = kernels.maximum(kernels.abs(phase), 1)
        statuses.append(_close(kernels.abs(phase - 1), scale, int(a.shape[0])))
    return statuses


def _axes_match(a: Sum) -> list[_Match] | None:
    """Σ I ⊗ Aᵢ ⊗ I + s I is Hermitian when the off-diagonal entries of each wᵢ Aᵢ are, and
    the imaginary parts of the diagonals cancel in every sum across the axes."""
    axes, weights, shift, _ = kron_axes(a)
    if not all(_declared(axis) or _formed(axis) for axis in axes):
        return None
    mains = [w * ask(diagonal(axis)) for w, axis in zip(weights, axes, strict=True)]
    total = int(a.shape[0])
    lowest = [-kernels.max(-kernels.real(main)) for main in mains]
    shift = shift + kernels.constant(value=0, dtype=mains[0].dtype)
    statuses = []
    for i, (axis, weight) in enumerate(zip(axes, weights, strict=True)):
        if _declared(axis) and is_real(weight_dtype(weight)):
            continue
        n = int(axis.shape[0])
        entries = weight * ask(dense_entries(axis))
        away = kernels.ne(kernels.arange(n=n)[:, None], kernels.arange(n=n)[None, :])
        entries = kernels.where(away, entries, 0)
        # The smallest diagonal entries of the sum in two rows of this axis.
        others = [value for j, value in enumerate(lowest) if j != i]
        main = kernels.real(mains[i]) + reduce(add, others) + kernels.real(shift)
        error, scale = adjoint_pair_defect(entries, entries.T, main[:, None], main[None, :])
        statuses.append(_close(error, scale, n))
    if is_real(a.dtype):
        return statuses

    def grid(parts, start):
        """The sums of one entry from each axis, for every diagonal entry of A."""
        return reduce(lambda x, y: kernels.reshape(x[:, None] + y, shape=(-1,)), parts, start)

    origin = kernels.reshape(shift, shape=(1,))
    entries = grid(mains, origin)
    terms = grid([kernels.abs(kernels.imag(x)) for x in mains], kernels.abs(kernels.imag(origin)))
    scale = kernels.abs(kernels.real(entries))
    statuses.append(_cancelled(kernels.abs(kernels.imag(entries)), terms, scale, total))
    return statuses


def _factor_pair(a: Operator) -> tuple[Operator, Operator] | None:
    """A = L R for a product, cut at its smallest inner dimension."""
    if not isinstance(a, Product):
        return None
    thin = thin_parts(a)
    if thin is not None:
        return thin
    sizes = [int(part.shape[1]) for part in a.factors[:-1]]
    cut = sizes.index(min(sizes)) + 1
    return reduce(matmul, a.factors[:cut]), reduce(matmul, a.factors[cut:])


def _spans_match(a: Operator, terms) -> list[_Match]:
    """Compare E = Σ wᵢ Lᵢ Rᵢ with its adjoint, for the products in A.

    The rows of their difference lie in the span of the rows of R and the columns of L. Its
    product with an orthonormal basis of that span keeps the length of every row, so no
    skew part can be hidden. The diagonal of A scales both sides, so that each entry of E
    counts relative to the entries of A that a positive definite matrix allows there."""
    n = int(a.shape[0])
    main = kernels.abs(ask(diagonal(_plain(a))))
    roots = kernels.sqrt(kernels.where(main > 0, main, 1))[:, None]
    left = kernels.concatenate([w * ask(dense_entries(part)) for w, (part, _) in terms], axis=1)
    right = kernels.concatenate([ask(dense_entries(part)) for _, (_, part) in terms], axis=0)
    left, right_adjoint = left / roots, kernels.conj(right).T / roots
    left_adjoint, right = kernels.conj(left).T, kernels.conj(right_adjoint).T
    basis, _ = kernels.qr(kernels.concatenate((left, right_adjoint), axis=1))
    error = left @ (right @ basis) - right_adjoint @ (left_adjoint @ basis)
    lengths = column_norm(kernels.conj(error).T)
    # What each row adds up before the terms cancel, for basis vectors of length one.
    before = kernels.abs(left) @ column_norm(right_adjoint)[:, None]
    before = before + kernels.abs(right_adjoint) @ column_norm(left)[:, None]
    # A row of n entries of size one has this length.
    scale = sqrt(n) * kernels.ones((n,), dtype=lengths.dtype, like=lengths)
    # The errors of one inner product partly cancel, so they grow like the root of its length.
    return [_cancelled(lengths, before[:, 0], scale, ceil(sqrt(n)) + int(left.shape[1]))]


def _sum_matches(a: Sum) -> list[_Match] | None:
    """Compare the terms that are not Hermitian by themselves, formed where they must be."""
    if stored_in_full(a):
        return _entries_match(a)
    rest = [
        (weight, term)
        for weight, term in zip(a.weights, a.terms, strict=True)
        if not (_declared(term) and is_real(weight_dtype(weight)))
    ]
    parts = kron_axes(a)
    if parts is not None and not parts[3]:
        return _axes_match(a)
    pairs = [(weight, _factor_pair(term)) for weight, term in rest]
    if all(pair is not None for _, pair in pairs) and (
        _formed(a) or all(thin_parts(term) is not None for _, term in rest)
    ):
        return _spans_match(a, pairs)
    if len(rest) == 1 and is_real(weight_dtype(rest[0][0])) and not isinstance(rest[0][1], Dense):
        return _matches(rest[0][1])
    weights, terms = zip(*rest, strict=True)
    return _entries_match(Sum(weights, terms), ask(diagonal(_plain(a))))


def _matches(a: Operator) -> list[_Match] | None:
    """Conditions that hold together exactly where A is Hermitian up to rounding, or `None`
    where its structure does not show its entries."""
    n = int(a.shape[0])
    if not n or a.shape[0] != a.shape[1] or _declared(_plain(a)):
        return []
    if isinstance(a, Dense):
        return _entries_match(a)
    defects = adjoint_defects(a)
    if defects is not None:
        return [_close(error, scale, n) for error, scale in defects]
    if isinstance(a, Inverse):
        return _matches(a.operand)
    if isinstance(a, BlockDiagonal):
        blocks = [_matches(part) for part in a.blocks if not _declared(part)]
        if any(conditions is None for conditions in blocks):
            return None
        return [condition for conditions in blocks for condition in conditions or ()]
    if isinstance(a, Sum):
        return _sum_matches(a)
    if isinstance(a, Kronecker):
        return _product_matches(a)
    if isinstance(a, Product):
        congruence = congruent_product(a)
        if congruence is not None and thin_parts(a) is None:
            return _matches(congruence[1])
        if _formed(a) or thin_parts(a) is not None:
            return _spans_match(a, [(1, _factor_pair(a))])
        return None
    return None if isinstance(a, Leaf) else _entries_match(a)


def _action_matches(a: Operator) -> Array:
    """Compare A x with Aᴴ x for one x without zeros or sign patterns. A difference refutes
    the promise, and no difference leaves it to the caller."""
    n = a.shape[0]
    probe = kernels.astype(1 + kernels.cos(kernels.arange(n=n) * 1.0), dtype=working_precision(a))
    image: Array = ask(apply(_plain(a), probe))
    adjoint: Array = ask(apply(_plain(a).H, probe))
    bound = a.norm_bound()
    scale = (
        kernels.max(kernels.abs(image)) + kernels.max(kernels.abs(adjoint))
        if bound is None
        else bound * column_norm(probe[:, None])[0]
    )
    finite = kernels.all(kernels.isfinite(image) & kernels.isfinite(adjoint))
    close = kernels.abs(image - adjoint) <= structure_tolerance(n, image.dtype) * scale
    return kernels.all(close) | ~finite


def _promised(a: Operator, found: list[Operator]) -> list[Operator]:
    """The operators in A that are promised Hermitian themselves, each once. The blocks of a
    mapped direct sum are not read, since their arrays carry a batch axis."""
    if isinstance(a, Factored):
        return _promised(a.operator, found)
    if hermitian in implied(a.properties) and not any(same(a, other) for other in found):
        found.append(a)
    if not isinstance(a, MappedDirectSum):
        for part in a.operands():
            _promised(part, found)
    return found


def hermitian_evidence(a: Operator) -> tuple[Array, ...]:
    """Statuses for a rule whose answer is only right for a Hermitian A.

    Every promise in A is compared with the stored entries below it, on the scale of each
    entry, and is `VIOLATED` where they differ. It is `UNRESOLVED` where the terms of a sum
    cancel so far that their rounding could hide a difference. Where entries cannot be
    reached, one action of the operator can still refute the promise, which the plan then
    relies on."""
    statuses = []
    for part in _promised(a, []):
        conditions = _matches(part)
        if conditions is None:
            if part.bounded and not isinstance(part, MappedDirectSum):
                statuses.append(require(_action_matches(part), Status.VIOLATED))
        elif conditions:
            holds = reduce(kernels.logical_and, (match.holds for match in conditions))
            statuses.append(verify_promise(hermitian, part, holds))
            resolved = [m.resolved for m in conditions if m.resolved is not None]
            statuses += map(require, resolved)
    return tuple(statuses)
