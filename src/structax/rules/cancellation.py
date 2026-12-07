"""Shrinking inverse-factor identities with retained singularity checks."""

from functools import reduce
from operator import matmul

from .. import kernels
from ..fields import map_leaves
from ..ir import ask, guard, verify
from ..operators import (
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Permutation,
    Product,
    Triangular,
    identity_like,
    inv,
    same,
)
from ..properties import invertible
from ..queries import Query, slogdet
from .core import properties_of, reduction, rewrite
from .forwarding import forward_query

_PROOF = "Structax.InverseCancellation."


def _invertible(a):
    return a.shape[0] == a.shape[1] and invertible in properties_of(a)


def _pairs(a, *, promised=True):
    for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
        if (
            isinstance(left, Inverse)
            and same(left.operand, right)
            and (not promised or _invertible(right))
        ):
            yield i, right
        elif (
            isinstance(right, Inverse)
            and same(left, right.operand)
            and (not promised or _invertible(left))
        ):
            yield i, left


def _replace_pair(a, index, replacement=None):
    parts = a.factors[:index] + (() if replacement is None else (replacement,))
    parts += a.factors[index + 2 :]
    return reduce(matmul, parts) if parts else identity_like(a)


def _stored_certificate(a):
    """Whether invertibility can be checked without requesting or forming a matrix."""
    if isinstance(a, (Dense, Diagonal, Triangular, Identity, Permutation)):
        return True
    if isinstance(a, Product):
        return all(p.shape[0] == p.shape[1] and _stored_certificate(p) for p in a.factors)
    return False


def _nonsingular(a):
    if isinstance(a, Identity):
        return kernels.constant(value=True, dtype="bool")
    if isinstance(a, Permutation):
        indices = a.checked_indices()
        return kernels.all(kernels.eq(indices, indices))
    if isinstance(a, Product):
        return reduce(lambda x, y: x & y, (_nonsingular(p) for p in a.factors))
    if isinstance(a, Diagonal):
        entries = a.values
        return kernels.all(kernels.isfinite(entries) & kernels.ne(entries, 0))
    if isinstance(a, Triangular):
        stored = (
            kernels.tril(a.matrix, k=-1 if a.unit else 0)
            if a.lower
            else kernels.triu(a.matrix, k=1 if a.unit else 0)
        )
        finite = kernels.all(kernels.isfinite(stored))
        return finite if a.unit else finite & kernels.all(kernels.ne(kernels.diagonal(a.matrix), 0))
    finite = kernels.all(kernels.isfinite(a.matrix))
    lu, _ = kernels.lu(a.matrix)
    pivots = kernels.diagonal(lu)
    return finite & kernels.all(kernels.isfinite(pivots) & kernels.ne(pivots, 0))


def _certificate(a, holds):
    status = verify(invertible, a, holds)
    # A status can itself depend on guarded inputs (for example, safe indices).
    # Include those numeric statuses explicitly: checking a sanitized value must
    # never erase the failure that required sanitizing it.
    pending = list(holds.guards)
    seen = set()
    while pending:
        inherited = pending.pop()
        if inherited not in seen:
            seen.add(inherited)
            status = kernels.maximum(status, inherited)
            pending.extend(inherited.guards)
    return status


@rewrite(proof=_PROOF + "cancel_inverse_product")
def cancel_inverse_product(a: Product):
    """Cancel adjacent inverse factors, retaining a runtime invertibility certificate.

    Stored factors need only pivots, never a solve. The guarded unit weight retains
    that certificate even when the entire product becomes identity. More general
    operators use the companion query reduction so their checks can be planned.
    Each candidate removes exactly two factors; no reverse identity is offered.
    """
    for i, part in _pairs(a):
        if _stored_certificate(part):
            valid = _certificate(part, _nonsingular(part))
            unit = guard(kernels.constant(value=1, dtype=a.dtype), valid)
            yield _replace_pair(a, i) * unit


def _general_choices(a):
    if isinstance(a, Product):
        for i, part in _pairs(a):
            if not _stored_certificate(part):
                yield ("inverse factor", part), i


@reduction(Query, choices=_general_choices, proof=_PROOF + "cancel_inverse_product")
def cancel_inverse_product_query(query: Query, *, choice):
    """Cancel a general inverse pair while checking its determinant with planned work."""
    a = query.operator
    part = next(part for i, part in _pairs(a) if i == choice)
    phase, magnitude = ask(slogdet(part))
    valid = _certificate(part, kernels.ne(phase, 0) & kernels.isfinite(magnitude))
    answer = forward_query(query, _replace_pair(a, choice))
    return map_leaves(answer, lambda _, value: guard(value, valid))


def _form(a):
    # Factored is an explicit retained equality, not a user promise that two
    # unrelated arrays agree. The planner normally substitutes this form first.
    return a.form if isinstance(a, Factored) else a


def _root_pairs(a):
    for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
        for inverse, other, on_left in ((left, right, True), (right, left, False)):
            if not isinstance(inverse, Inverse):
                continue
            coefficient = _form(inverse.operand)
            if not isinstance(coefficient, Product) or len(coefficient.factors) != 2:
                continue
            first, second = coefficient.factors
            if first.shape[0] != first.shape[1] or not same(first.H, second):
                continue
            if not (_invertible(first) or _invertible(inverse.operand)):
                continue
            if on_left and same(other, first):
                replacement = inv(second)
            elif not on_left and same(other, second):
                replacement = inv(first)
            else:
                continue
            if isinstance(inverse.operand, Factored):
                replacement = replacement * guard(
                    kernels.constant(value=1, dtype=replacement.dtype), inverse.operand.status
                )
            yield i, replacement


@rewrite(proof=_PROOF + "cancel_inverse_root_factor")
def cancel_inverse_root_factor(a: Product):
    """Cancel a root or adjoint against an inverse root product or Gram product.

    The surviving inverse checks the same square factor for singularity. Matching
    the ordered pair also covers Gram products by taking the adjoint as the first
    factor. Every candidate replaces two adjacent factors by one inverse.
    """
    a = reduce(matmul, a.factors)
    if not isinstance(a, Product):
        return
    for i, replacement in _root_pairs(a):
        yield _replace_pair(a, i, replacement)
    # inv(Product) is normally distributed before rules run. In that normal
    # form, the inverse adjoint adjacent to a cancellable pair is a retained
    # singularity witness, so no extra pivot factorization is necessary.
    for i, part in _pairs(a, promised=False):
        if part.shape[0] != part.shape[1]:
            continue
        neighbours = a.factors[max(0, i - 1) : i] + a.factors[i + 2 : i + 3]
        if any(isinstance(p, Inverse) and same(p.operand, part.H) for p in neighbours):
            yield _replace_pair(a, i)


rules = (cancel_inverse_product, cancel_inverse_product_query, cancel_inverse_root_factor)
