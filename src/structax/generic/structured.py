"""Shared eigenbasis constructions and homogeneous sums of leaves."""

from functools import reduce
from operator import add
from typing import Any

from .. import kernels
from ..backends import canonical_dtype
from ..ir import ask
from ..operators import (
    Banded,
    Circulant,
    Diagonal,
    Identity,
    Operator,
    Sum,
    Toeplitz,
    diag,
)
from ..queries import (
    diagonal,
)
from ..rules import forms as factored_forms
from ..rules.core import factorization, properties_of

Array = Any


def identity_family(kind: type, accepts=None) -> Any:
    """A test that every operator of a tuple is of `kind` or a multiple of the
    identity, all of one order."""

    def test(operators: tuple[Operator, ...]) -> bool:
        return (
            len(operators) >= 2
            and all(a.shape == operators[0].shape for a in operators)
            and all(
                factored_forms.identity_weight(a) is not None
                or (isinstance(a, kind) and (accepts is None or accepts(a)))
                for a in operators
            )
        )

    return test


# Diagonalizations.


def in_shared_basis(basis, values):
    return basis @ diag(values) @ basis.H


def shared_basis_forms(pair, basis, spectrum):
    forms = []
    for a in pair:
        weight = factored_forms.identity_weight(a)
        values = (
            spectrum(a)
            if weight is None
            else kernels.ones((a.shape[0],), dtype=a.dtype or "real") * weight
        )
        forms.append(in_shared_basis(basis, values))
    return tuple(forms)


# The mapped_direct_sum map reduces child statuses across RHS columns.


def homogeneous_leaf_sum(a):
    if not isinstance(a, Sum):
        return False
    parts = tuple(part for part in a.terms if not isinstance(part, Identity))
    if parts and all(isinstance(part, (Diagonal, Banded)) for part in parts):
        return True
    return (
        bool(parts)
        and isinstance(parts[0], (Toeplitz, Circulant, Diagonal, Banded))
        and all(type(part) is type(parts[0]) for part in parts[1:])
    )


def _add_columns(weighted):
    columns = tuple(weight * column for weight, column in weighted)
    length = max((column.shape[0] for column in columns), key=int)
    return reduce(
        add,
        (
            kernels.pad(v, after=length - v.shape[0]) if int(v.shape[0]) < int(length) else v
            for v in columns
        ),
    )


def _toeplitz_sides(part):
    lower = part.column[1:]
    upper = kernels.conj(lower) if part.row is None else part.row[1:]
    if part.orientation in ("transpose", "adjoint"):
        lower, upper = upper, lower
    diagonal = part.column[:1]
    if part.orientation in ("adjoint", "conjugate"):
        diagonal, lower, upper = kernels.conj(diagonal), kernels.conj(lower), kernels.conj(upper)
    return diagonal, lower, upper


def circulant_column(part: Circulant) -> Any:
    """Return the first column after applying the circulant's orientation."""
    column = part.column
    if part.orientation in ("transpose", "adjoint"):
        column = kernels.concatenate((column[:1], kernels.flip(column[1:])))
    return kernels.conj(column) if part.orientation in ("adjoint", "conjugate") else column


def _identity_as_leaf(part, first, dtype):
    if isinstance(first, Banded) and isinstance(part, Diagonal):
        return Banded(
            (part.values,), (0,), orientation=part.orientation, properties=part.properties
        )
    if not isinstance(part, Identity):
        return part
    n = part.shape[0]
    if isinstance(first, Toeplitz):
        return Toeplitz(kernels.ones((1,), dtype=dtype), None, n)
    if isinstance(first, Circulant):
        return Circulant(kernels.pad(kernels.ones((1,), dtype=dtype), after=n - 1))
    entries = kernels.ones((n,), dtype=dtype)
    if isinstance(first, Banded):
        return Banded((entries,), (0,))
    return diag(entries)


@factorization(
    factored_forms.leaf,
    where=homogeneous_leaf_sum,
    proof="Structax.Structured.combine_terms",
)
def combine_terms(a: Sum) -> Operator:
    """A weighted sum of Toeplitz matrices of one order is the Toeplitz matrix of the
    weighted sums of their columns and rows; the same holds for circulant, diagonal and
    banded matrices of one shape, including diagonal and scalar identity shifts. The `leaf` form is
    a choice for solves and determinants, never part of the normal form."""
    first = next((part for part in a.terms if not isinstance(part, Identity)), None)
    if first is None:
        return Diagonal(
            reduce(add, (w * ask(diagonal(p)) for w, p in zip(a.weights, a.terms, strict=True))),
            properties=properties_of(a),
        )
    first = next((part for part in a.terms if isinstance(part, Banded)), first)
    terms = tuple(_identity_as_leaf(part, first, a.dtype) for part in a.terms)
    properties = properties_of(a)
    if isinstance(first, Toeplitz):
        main_entries, lower, upper = zip(*map(_toeplitz_sides, terms), strict=True)
        main = _add_columns(zip(a.weights, main_entries, strict=True))
        below = _add_columns(zip(a.weights, lower, strict=True))
        column = kernels.concatenate((main, below))
        implicit = all(
            part.row is None
            and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
            for part, weight in zip(terms, a.weights, strict=True)
        )
        row = None
        if not implicit:
            above = _add_columns(zip(a.weights, upper, strict=True))
            row = kernels.concatenate((main, above))
        return Toeplitz(column, row, first.n, properties=properties)
    if isinstance(first, Banded):
        bands = {}
        for weight, part in zip(a.weights, terms, strict=True):
            for offset, entries in zip(part.offsets, part.bands, strict=True):
                if part.orientation in ("transpose", "adjoint"):
                    offset = -offset
                values = (
                    kernels.conj(entries)
                    if part.orientation in ("adjoint", "conjugate")
                    else entries
                )
                bands.setdefault(offset, []).append((weight, values))
        offsets = tuple(sorted(bands))
        return Banded(
            tuple(_add_columns(bands[i]) for i in offsets), offsets, properties=properties
        )
    if isinstance(first, Circulant):
        columns = map(circulant_column, terms)
        return Circulant(_add_columns(zip(a.weights, columns, strict=True)), properties=properties)
    values = (part.oriented(part.values) for part in terms)
    return Diagonal(_add_columns(zip(a.weights, values, strict=True)), properties=properties)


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
