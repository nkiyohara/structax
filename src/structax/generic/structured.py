"""Shared eigenbasis constructions and homogeneous sums of leaves."""

from typing import Any

from ..calculus.structured import combine_terms, homogeneous_leaf_sum
from ..operators import (
    Operator,
    Sum,
)
from ..rules import forms as factored_forms
from ..rules.core import factorization

Array = Any


# Diagonalizations.


# The mapped_direct_sum map reduces child statuses across RHS columns.


@factorization(
    (
        factored_forms.sqrt_factor,
        factored_forms.congruence,
        factored_forms.solvable,
        factored_forms.eigen,
    ),
    where=homogeneous_leaf_sum,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def through_combined_leaf(a: Sum, forms: Any) -> Operator:
    """A sum that combines into one leaf has every form that leaf has."""
    return forms[0]


rules = (
    combine_terms,
    through_combined_leaf,
)
pending = ()
