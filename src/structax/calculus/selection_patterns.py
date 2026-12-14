"""Structural recognition of diagonal selection contractions."""

from ..operators import Selection
from ..rules import forms as factored_forms


def selection_sandwich(factors):
    left, *middle, right = factors
    return (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and left.orientation in ("adjoint", "transpose")
        and right.orientation in ("plain", "conjugate")
        and left.n == right.n
        and left.same_picks(right)
        and all(factored_forms.diagonal_expression(part) for part in middle)
    )


def contraction_ranges(a):
    for start, part in enumerate(a.factors[:-1]):
        if not isinstance(part, Selection) or part.orientation not in ("adjoint", "transpose"):
            continue
        for stop in range(start + 1, len(a.factors)):
            factors = a.factors[start : stop + 1]
            if selection_sandwich(factors) and len(factors) < len(a.factors):
                yield start, stop + 1
            if not factored_forms.diagonal_expression(a.factors[stop]):
                break
