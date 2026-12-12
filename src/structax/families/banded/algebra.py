"""Banded identities and query reductions."""

from typing import Any

from ... import kernels
from ...calculus.structured import combine_terms, homogeneous_leaf_sum
from ...ir import ask
from ...operators import (
    Banded,
    Diagonal,
    Identity,
    Operator,
    Product,
    Sum,
)
from ...queries import (
    diagonal,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of

Array = Any


def _banded_expression(a):
    if isinstance(a, (Banded, Diagonal, Identity)):
        return True
    if isinstance(a, Product):
        return all(_banded_expression(p) for p in a.factors)
    if isinstance(a, Sum):
        return all(_banded_expression(p) for p in a.terms)
    return False


def _bands(a):
    if isinstance(a, Banded):
        return {
            (-k if a.orientation in ("transpose", "adjoint") else k): kernels.conj(b)
            if a.orientation in ("adjoint", "conjugate")
            else b
            for k, b in zip(a.offsets, a.bands, strict=True)
        }
    return {0: ask(diagonal(a))}


@factorization(
    factored_forms.leaf,
    where=_banded_expression,
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.leaf) for p in a.factors),
    proof="Structax.Structured.multiply_banded",
)
def multiply_banded(a: Product, forms: Any) -> Operator:
    """Convolve the stored diagonals, clipping intermediate coordinates at boundaries."""
    n = int(a.shape[0])
    bands = _bands(forms[0])
    for part in forms[1:]:
        result = {}
        for i, x in bands.items():
            for j, y in _bands(part).items():
                k = i + j
                start, stop = max(0, -i, -k), min(n, n - i, n - k)
                if start >= stop:
                    continue
                values = (
                    x[start - max(0, -i) : stop - max(0, -i)]
                    * y[start + i - max(0, -j) : stop + i - max(0, -j)]
                )
                values = kernels.pad(values, before=start - max(0, -k), after=min(n, n - k) - stop)
                result[k] = result[k] + values if k in result else values
        bands = result
    if not bands:
        return Diagonal(kernels.zeros((a.shape[0],), dtype=a.dtype), properties=properties_of(a))
    offsets = tuple(sorted(bands))
    return Banded(tuple(bands[k] for k in offsets), offsets, properties=properties_of(a))


@factorization(
    factored_forms.leaf,
    where=lambda a: _banded_expression(a) and not homogeneous_leaf_sum(a),
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.leaf) for p in a.terms),
    proof="Structax.Structured.combine_terms",
)
def combine_banded_expressions(a: Sum, forms: Any) -> Operator:
    """Combine banded products and shifts after their costed leaf forms are chosen."""
    return combine_terms.body(Sum(a.weights, tuple(forms), properties=a.properties))


@factorization(
    (factored_forms.solvable, factored_forms.congruence, factored_forms.sqrt_factor),
    where=_banded_expression,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def through_banded_expression(a: Product | Sum, forms: Any) -> Operator:
    """Use a combined band only when its requested factorization is cheaper."""
    return forms[0]


RULES = (
    multiply_banded,
    combine_banded_expressions,
    through_banded_expression,
)
