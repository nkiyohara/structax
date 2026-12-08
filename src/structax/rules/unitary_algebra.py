"""Unitary cancellation and algebra in a shared diagonal basis."""

from functools import reduce
from operator import matmul

from ..ir import ask
from ..operators import (
    Identity,
    Product,
    Sum,
    identity,
    same,
)
from ..properties import Property, unitary
from ..queries import Apply, apply
from . import shapes
from .core import (
    fact,
    factorization,
    properties_of,
    reduction,
)
from .schur import _without_properties

_CANCEL = "Structax.AlgebraExtra.unitary_cancel"
_SHIFT = "Structax.AlgebraExtra.unitary_shift"


_unitary_pair = Property("product of a unitary and its adjoint")
_unitary_basis = Property("diagonal in a unitary basis")


def _adjoints(left, right):
    return shapes.adjoint_update_bases(_without_properties(left), _without_properties(right))


def _pair(a):
    return (
        len(a.factors) == 2
        and a.factors[0].shape[0] == a.factors[0].shape[1]
        and _adjoints(*a.factors)
    )


@fact(_unitary_pair, when=unitary, where=_pair, proof=_CANCEL)
def unitary_adjoint_pair(a: Product):
    """A unitary and its adjoint are inverse factors."""
    return (a.factors[0],)


@reduction(Apply, batchable=True, when=_unitary_pair, where=_pair, proof=_CANCEL)
def apply_unitary_cancellation(a: Product, vector):
    """U Uᴴ and Uᴴ U both act as identity for square unitary U."""
    return identity(a.shape[0], dtype=a.dtype).matvec(vector)


@factorization(shapes.diagonal, when=_unitary_pair, where=_pair, proof=_CANCEL)
def cancel_unitary(a: Product):
    """A unitary times its adjoint is the identity."""
    return identity(a.shape[0], dtype=a.dtype)


def _unitary_pair_choices(a):
    if len(a.factors) > 2:
        for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
            if (
                left.shape[0] == left.shape[1]
                and _adjoints(left, right)
                and unitary in properties_of(left)
            ):
                yield ("unitary factor", left), i


@reduction(Apply, batchable=True, choices=_unitary_pair_choices, proof=_CANCEL)
def apply_product_with_unitary_pair(a: Product, vector, *, choice):
    """An adjacent unitary pair in a product acts as identity."""
    before, pair, after = (
        a.factors[:choice],
        a.factors[choice : choice + 2],
        a.factors[choice + 2 :],
    )
    if after:
        vector = ask(apply(reduce(matmul, after), vector), columns=True)
    vector = ask(apply(Product(pair), vector), columns=True)
    return ask(apply(reduce(matmul, before), vector), columns=True) if before else vector


def _sandwich(a):
    if not isinstance(a, Product) or len(a.factors) < 3:
        return None
    basis, *middle, adjoint = a.factors
    if basis.shape[0] != basis.shape[1] or not _adjoints(basis, adjoint):
        return None
    diagonal = []
    i = 0
    while i < len(middle):
        part = middle[i]
        if shapes.diagonal_expression(part):
            diagonal.append(part)
            i += 1
        elif i + 1 < len(middle) and _adjoints(basis, part) and same(basis, middle[i + 1]):
            i += 2
        else:
            return None
    if diagonal:
        return basis, reduce(matmul, diagonal)
    return None


def _basis_parts(a):
    if isinstance(a, Product):
        return _sandwich(a) if len(a.factors) > 3 else None
    parts = []
    basis = None
    for term in a.terms:
        if isinstance(term, Identity):
            parts.append(term)
        elif (sandwich := _sandwich(term)) is not None:
            u, diagonal = sandwich
            if basis is not None and not same(u, basis):
                return None
            basis = u
            parts.append(diagonal)
        else:
            return None
    return (basis, Sum(a.weights, tuple(parts))) if basis is not None else None


def _has_shared_basis(a):
    return _basis_parts(a) is not None


@fact(_unitary_basis, when=unitary, where=_has_shared_basis, proof=_SHIFT)
def shared_unitary_basis(a: Sum | Product):
    """A product of conjugates and any scalar shifts share the unitary basis."""
    basis, _ = _basis_parts(a)
    return (basis,)


def _unitary_core(a):
    _, middle = _basis_parts(a)
    return (shapes.Request(middle, shapes.diagonal),)


@factorization(
    shapes.eigen,
    when=_unitary_basis,
    where=_has_shared_basis,
    forms=_unitary_core,
    proof=_SHIFT,
)
def factor_shared_unitary_basis(a: Sum | Product, forms):
    """Multiply the diagonal cores of products and shift them by wI in the same basis."""
    basis, _ = _basis_parts(a)
    return basis @ forms[0] @ basis.H


rules = (
    unitary_adjoint_pair,
    apply_unitary_cancellation,
    cancel_unitary,
    apply_product_with_unitary_pair,
    shared_unitary_basis,
    factor_shared_unitary_basis,
)
