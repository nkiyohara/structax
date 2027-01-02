"""Basis and stored-entry witnesses used by several decompositions."""

from typing import Any

from .. import kernels
from ..errors import Unsupported
from ..ir import guard, verify_promise
from ..operators import Identity, Operator, diag, identity, same
from ..properties import positive_definite, positive_semidefinite, unitary
from ..queries import apply
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import factorization


def diagonal_root(values, subject, *, semidefinite=False):
    """Check positivity in the reals and keep the factor in the input field."""
    entries = kernels.real(values)
    sign = entries >= 0 if semidefinite else entries > 0
    valid = kernels.isfinite(entries) & sign & kernels.eq(kernels.imag(values), 0)
    promise = positive_semidefinite if semidefinite else positive_definite
    status = verify_promise(promise, subject, kernels.all(valid))
    root = kernels.sqrt(kernels.where(valid, entries, 1))
    if values.dtype.kind == "c":
        root = kernels.astype(root, dtype=values.dtype)
    return diag(guard(root, status))


def distinct(operators):
    unique = []
    for part in operators:
        if not any(same(part, other) for other in unique):
            unique.append(part)
    return tuple(unique)


def identity_family(operators):
    return (
        len(operators) >= 2
        and all(a.shape == operators[0].shape for a in operators)
        and len(distinct(tuple(a for a in operators if factored_forms.identity_weight(a) is None)))
        <= 1
    )


def _non_identity_eigen(operators):
    other = next((a for a in operators if factored_forms.identity_weight(a) is None), None)
    if other is None:
        other = identity(operators[0].shape[0], dtype=operators[0].dtype)
    return ((factored_forms.FormRequest(other, factored_forms.eigen),),)


@factorization(
    factored_forms.separated,
    where=identity_family,
    forms=_non_identity_eigen,
    proof="Structax.Separable.separate_with_identity",
)
def separate_with_identity(operators: tuple[Operator, ...], forms: Any) -> tuple[Operator, ...]:
    """A unitary eigenbasis also diagonalizes scalar identities and repeats of its operator."""
    basis, middle = factored_forms.eigen.parts(forms[0])
    if unitary not in core.properties_of(basis):
        raise Unsupported("separating with the identity needs a unitary eigenbasis")
    unit = kernels.ones((operators[0].shape[0],), dtype=middle.dtype)
    return tuple(
        basis
        @ (middle if (weight := factored_forms.identity_weight(a)) is None else diag(weight * unit))
        @ basis.H
        for a in operators
    )


def diagonal_values(part):
    if isinstance(part, Identity):
        return kernels.ones((part.n,), dtype=part.dtype)
    return (
        kernels.conj(part.values) if part.orientation in ("adjoint", "conjugate") else part.values
    )


def matrix_orientation(a, part):
    """Express entries in the orientation with the shorter domain, or undo that change."""
    if int(a.shape[0]) >= int(a.shape[1]):
        return part
    return part.H if isinstance(part, Operator) else part.conj().T


def matrix_action(a, dtype):
    """The single action on basis columns giving the entries of this operator."""
    operator = matrix_orientation(a, a)
    return apply(operator, kernels.eye(n=operator.shape[1], dtype=dtype))
