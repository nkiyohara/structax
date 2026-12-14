"""Diagonal identities and query reductions."""

from ...calculus.factorizations import diagonal_root
from ...operators import (
    Diagonal,
    Operator,
)
from ...properties import (
    positive_definite,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization


@factorization(
    factored_forms.sqrt_factor,
    when=positive_definite,
    verifies=(positive_definite,),
    proof="Structax.Diagonal.root",
)
def sqrt_factor_diagonal(a: Diagonal) -> Operator:
    """diag(d) = S Sᴴ with S = diag(√d), for finite d > 0."""
    factor = diagonal_root(a.values, a)
    return factor @ factor.H


RULES = (sqrt_factor_diagonal,)
