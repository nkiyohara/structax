"""Selection identities and query reductions."""

from functools import reduce
from operator import matmul
from typing import Any

import numpy as np

from ... import kernels
from ...calculus.factorizations import diagonal_values
from ...calculus.selection_patterns import contraction_ranges, selection_sandwich
from ...ir import ask
from ...operators import (
    Diagonal,
    Identity,
    Operator,
    Product,
    diag,
)
from ...queries import (
    Apply,
    apply,
    diagonal,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction

Array = Any


@factorization(
    factored_forms.diagonal,
    where=lambda a: selection_sandwich(a.factors),
    proof="Structax.Structured.select_contraction",
    reference="M. Binois, R. B. Gramacy and M. Ludkovski, "
    "Practical heteroskedastic Gaussian process modeling for large simulation experiments, 2018",
)
def contract_selection(a: Product) -> Operator:
    """Rᴴ diag(d) R = diag(Σᵢ dᵢ e_{jᵢ}) for a selection R of indices j: entry k of the
    diagonal adds the dᵢ of every pick of k, a scatter-add, and Rᴴ R counts the picks.
    R is real, so Rᵀ gives the same, for complex d too. An index out of range makes it
    VIOLATED."""
    selection = a.factors[-1]
    indices = selection.checked_indices()
    middle = a.factors[1:-1]
    if len(middle) == 1 and isinstance(middle[0], Diagonal):
        weights = middle[0].in_orientation(middle[0].values)
    elif middle and not all(isinstance(part, Identity) for part in middle):
        ones = kernels.ones(
            indices.shape, dtype=diagonal(a).output_spec(frozenset())[1], like=indices
        )
        weights = ask(apply(reduce(matmul, middle), ones))
    else:
        count = indices.shape[0]
        dtype = np.int64 if int(count) > np.iinfo(np.int32).max else np.int32
        ones = kernels.ones((count,), dtype=dtype, like=indices)
        counts = kernels.scatter_add(ones, indices, n=selection.n)
        return diag(
            kernels.astype(counts, dtype=diagonal(a).output_spec(frozenset())[1]), *a.properties
        )
    return diag(kernels.scatter_add(weights, indices, n=selection.n), *a.properties)


def _contractions(a):
    return tuple(
        factored_forms.diagonal.of(reduce(matmul, a.factors[start:stop]))
        for start, stop in contraction_ranges(a)
    )


@reduction(
    Apply,
    batchable=True,
    forms=_contractions,
    where=lambda a: next(contraction_ranges(a), None) is not None,
    proof="Structax.Structured.apply_selection_contraction",
)
def apply_selection_contraction(a: Product, forms: Any, vector: Array, *, requests: Any) -> Array:
    """Apply the disjoint diagonal selection contractions in a product by associativity."""
    factors = a.factors
    end = len(factors)
    contractions = zip(contraction_ranges(a), forms, requests, strict=True)
    for (start, stop), form, request in reversed(tuple(contractions)):
        if stop < end:
            vector = ask(apply(reduce(matmul, factors[stop:end]), vector), per_column=True)
        entries = diagonal_values(form)
        if request.operators.dtype is None:
            entries = kernels.astype(entries, dtype=vector.dtype)
        vector = diag(entries).matvec(vector)
        end = start
    return ask(apply(reduce(matmul, factors[:end]), vector), per_column=True) if end else vector


RULES = (
    contract_selection,
    apply_selection_contraction,
)
