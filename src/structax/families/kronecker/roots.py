"""Kronecker identities and query reductions."""

from typing import Any

from ...operators import (
    Kronecker,
    Operator,
    kron,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization


@factorization(
    factored_forms.sqrt_factor,
    forms=lambda a: tuple(
        factored_forms.FormRequest(axis, factored_forms.sqrt_factor) for axis in a.factors
    ),
    proof="Structax.Kron.root",
)
def sqrt_factor_kron(a: Kronecker, forms: Any) -> Operator:
    """kron(A₁, …, A_k) = S Sᴴ with S = kron(S₁, …, S_k) when each Aᵢ = Sᵢ Sᵢᴴ,
    since the Kronecker product is multiplicative and commutes with the adjoint."""
    factor = kron(*(factored_forms.sqrt_factor.parts(form)[0] for form in forms))
    return factor @ factor.H


RULES = (sqrt_factor_kron,)
