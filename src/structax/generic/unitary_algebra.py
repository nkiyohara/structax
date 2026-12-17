"""Unitary cancellation and algebra in a shared diagonal basis."""

from functools import reduce
from operator import matmul

from .. import kernels
from ..algebra import TensorNetwork
from ..calculus.unitary_algebra import adjoints as _adjoints
from ..calculus.unitary_algebra import (
    sandwich,
    sum_parts,
    transform_basis,
    transform_diagonal,
)
from ..checks import pivot_tolerance
from ..ir import ask, guard, require
from ..operators import (
    Identity,
    Kronecker,
    Product,
    Sum,
    diag,
    identity,
    same,
)
from ..properties import Property, positive_definite, unitary
from ..queries import Apply, apply
from ..rules import forms as factored_forms
from ..rules.core import (
    fact,
    factorization,
    properties_of,
    reduction,
)

_CANCEL = "Structax.AlgebraExtra.unitary_cancel"
_SHIFT = "Structax.AlgebraExtra.unitary_shift"


_unitary_pair = Property("product of a unitary and its adjoint")
_unitary_basis = Property("diagonal in a unitary basis")


@fact(
    unitary,
    where=lambda a: a.as_axis_permutation() is not None,
    proof="Structax.AxisPerm.orthogonal",
)
def boundary_permutation_unitary(a: TensorNetwork):
    """A bijection of the boundary axes preserves the inner product."""
    return ()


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


@factorization(factored_forms.diagonal, when=_unitary_pair, where=_pair, proof=_CANCEL)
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
        vector = ask(apply(reduce(matmul, after), vector), per_column=True)
    vector = ask(apply(Product(pair), vector), per_column=True)
    return ask(apply(reduce(matmul, before), vector), per_column=True) if before else vector


def _basis_parts(a):
    if isinstance(a, Product):
        return sandwich(a) if len(a.factors) > 3 else None
    parts = []
    basis = None
    for term in a.terms:
        if isinstance(term, Identity):
            parts.append(term)
        elif (parts_found := sandwich(term)) is not None:
            u, diagonal = parts_found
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
    return (factored_forms.FormRequest(middle, factored_forms.diagonal),)


@factorization(
    factored_forms.eigen,
    when=_unitary_basis,
    where=_has_shared_basis,
    forms=_unitary_core,
    proof=_SHIFT,
)
def factor_shared_unitary_basis(a: Sum | Product, forms):
    """Multiply the diagonal cores of products and shift them by wI in the same basis."""
    basis, _ = _basis_parts(a)
    return basis @ forms[0] @ basis.H


@factorization(
    factored_forms.eigen,
    where=lambda a: transform_basis(a) is not None,
    proof="Structax.AlgebraExtra.unitary_shift",
)
def factor_transform_algebra(a: Sum | Product | Kronecker):
    """Compose fixed unitary spectral diagonals, including identity shifts."""
    basis = transform_basis(a)
    values = transform_diagonal(a)
    if (parts := sum_parts(a)) is not None and positive_definite in properties_of(a):
        # What is left of cancelled terms can be rounding error of either sign.
        noise = pivot_tolerance(int(a.shape[0]), a.dtype) * parts[1]
        values = guard(values, require(kernels.all(kernels.abs(values) > noise)))
    return basis @ diag(values) @ basis.H


rules = (
    boundary_permutation_unitary,
    unitary_adjoint_pair,
    apply_unitary_cancellation,
    cancel_unitary,
    apply_product_with_unitary_pair,
    shared_unitary_basis,
    factor_shared_unitary_basis,
    factor_transform_algebra,
)
