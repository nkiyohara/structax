"""Block identities and query reductions."""

from typing import Any

from ...operators import (
    BlockDiagonal,
    Operator,
    block_diag,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization


@factorization(
    factored_forms.sqrt_factor,
    where=lambda a: all(part.shape[0] == part.shape[1] for part in a.blocks),
    forms=lambda a: tuple(
        factored_forms.FormRequest(part, factored_forms.sqrt_factor) for part in a.blocks
    ),
    proof="Structax.Closure.root_direct_sum",
)
def sqrt_factor_block_diagonal(a: BlockDiagonal, forms: Any) -> Operator:
    """A₁ ⊕ … ⊕ A_k = S Sᴴ with S = S₁ ⊕ … ⊕ S_k when each Aᵢ = Sᵢ Sᵢᴴ, since the direct
    sum is multiplicative and commutes with the adjoint."""
    factor = block_diag(*(factored_forms.sqrt_factor.parts(form)[0] for form in forms))
    return factor @ factor.H


RULES = (sqrt_factor_block_diagonal,)
