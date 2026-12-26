"""Proposals for automatic preconditioning. Each approximation needs an exact inverse plan."""

from dataclasses import fields, is_dataclass
from itertools import groupby
from typing import Any

import numpy as np

from .. import kernels
from ..fields import literal_one
from ..ir import ask
from ..ir.layout import separate_storage
from ..operators import (
    Operator,
    Sum,
    Toeplitz,
    circulant,
    diag,
)
from ..preconditioning import (
    block_jacobi_preconditioner,
    incomplete_cholesky_preconditioner,
    kronecker_nearest_preconditioner,
    toeplitz_circulant_column,
)
from ..properties import Property, assume, positive_definite
from ..queries import diagonal
from ..rules.core import preconditioner, properties_of


def strang(a: Operator) -> Operator | None:
    """For a Toeplitz matrix, the circulant that keeps its central diagonals (G. Strang,
    Stud. Appl. Math. 74, 1986)."""
    if not isinstance(a, Toeplitz):
        return None
    column = toeplitz_circulant_column(a, kind="strang")
    return a.in_orientation(circulant(column))


def chan(a: Operator, *, source_properties: frozenset[Property] = frozenset()) -> Operator | None:
    """For a Toeplitz matrix, the circulant nearest in the Frobenius norm (T. F. Chan,
    SIAM J. Sci. Stat. Comput. 9, 1988). It is the average of the cyclic unitary
    conjugates of the input, so it is positive definite when the input is."""
    if not isinstance(a, Toeplitz):
        return None
    column = toeplitz_circulant_column(a, kind="chan")
    guarantees = source_properties.intersection((positive_definite,))
    return a.in_orientation(circulant(column, *guarantees))


def _structural_order(value):
    """A deterministic order without object addresses or unordered-set reprs."""
    kind = type(value)
    tag = (kind.__module__, kind.__qualname__)
    if is_dataclass(value) and not isinstance(value, type):
        content = tuple((f.name, _structural_order(getattr(value, f.name))) for f in fields(value))
    elif isinstance(value, (tuple, list)):
        content = tuple(map(_structural_order, value))
    elif isinstance(value, (set, frozenset)):
        content = tuple(sorted(map(_structural_order, value)))
    elif isinstance(value, dict):
        content = tuple(
            sorted((_structural_order(k), _structural_order(v)) for k, v in value.items())
        )
    elif isinstance(value, type) or callable(value):
        content = (getattr(value, "__module__", ""), getattr(value, "__qualname__", ""))
    elif value is None or isinstance(value, (str, bool, int, float, complex, np.dtype)):
        content = (str(value),)
    else:
        # Unknown static descriptors tie rather than acquire an address-based order.
        content = ()
    return tag, content


def _ordered_terms(a):
    """Order by structure only, never by values or input-slot discovery order."""

    def key(pair):
        weight, term = pair
        structure, _ = separate_storage(term, backend="numpy")
        # Equal structures remain a group: a prefix must never arbitrarily pick
        # one of several indistinguishable operands.
        return _structural_order(structure.tree)

    return tuple(
        tuple(group)
        for _, group in groupby(sorted(zip(a.weights, a.terms, strict=True), key=key), key=key)
    )


def prefixes(a):
    groups = _ordered_terms(a)
    for count in range(len(groups) - 1, 0, -1):
        pairs = tuple(pair for group in groups[:count] for pair in group)
        weights, terms = zip(*pairs, strict=True)
        ordered = Sum(weights, terms)
        yield _prefix(ordered, len(terms))


def _prefix(a, count):
    if count == 1:
        term, weight = a.terms[0], a.weights[0]
        return term if literal_one(weight) else term * weight
    return Sum(a.weights[:count], a.terms[:count])


def _prefix_choices(a):
    for prefix in prefixes(a):
        yield ("prefix", prefix), prefix


def leading_terms(a, *, choice):
    """A proper structural prefix of a sum, preserving weights and tied groups."""
    return choice


def jacobi(a: Operator, *, source_properties: frozenset[Property] = frozenset()) -> Operator | None:
    """The diagonal of the coefficient, when it has a structured exact plan. A positive
    definite coefficient has positive diagonal entries, so this diagonal is positive
    definite too."""
    if a.shape[0] != a.shape[1]:
        return None
    return diag(ask(diagonal(a)), *source_properties.intersection((positive_definite,)))


def block_jacobi(a, *, source_properties=frozenset()):
    """Stored diagonal blocks, with inherited positive-definite promises."""
    from ..families.block_banded.operators import BlockBanded
    from ..operators import Block, BlockDiagonal

    if isinstance(a, BlockDiagonal):
        if any(p.shape[0] != p.shape[1] for p in a.blocks):
            return None
    elif isinstance(a, Block):
        if len(a.rows) != len(a.rows[0]) or any(
            row[i].shape[0] != row[i].shape[1] for i, row in enumerate(a.rows)
        ):
            return None
    elif isinstance(a, BlockBanded):
        rows, cols = a.bands[0].shape[1:]
        if a.blocks[0] != a.blocks[1] or rows != cols or 0 not in a.offsets:
            return None
    else:
        return None
    return block_jacobi_preconditioner(assume(a, *source_properties))


def nearest_kronecker(a, *, source_properties=frozenset()):
    """Thin nearest-product approximation for compatible Kronecker summands."""
    from ..operators import Kronecker

    if not isinstance(a, Sum) or not all(isinstance(t, Kronecker) for t in a.terms):
        return None
    try:
        return kronecker_nearest_preconditioner(a)
    except (TypeError, ValueError):
        return None


def incomplete_cholesky(a, *, source_properties=frozenset()):
    """Zero-fill factorization on a declared positive-definite sparse pattern."""
    from ..families.sparse.direct.analysis import StaticSparse
    from ..operators import Banded

    if positive_definite not in source_properties or not isinstance(a, (Banded, StaticSparse)):
        return None
    return incomplete_cholesky_preconditioner(a)


def averaged_diagonal(a, *, source_properties=frozenset()):
    """Kronecker and Toeplitz terms with the mean of a varying diagonal in place of it.

    A varying diagonal leaves neither the eigenbasis of a Kronecker product nor a Toeplitz
    matrix. Its mean times the identity leaves both, and each Toeplitz term becomes its
    Chan circulant. Averaging the cyclic conjugates of a Toeplitz plus a diagonal matrix
    gives this sum, so it is positive definite when the input is
    (`Structax.MatFuncKron.cyclic_average`). Beside a Kronecker term the average is not
    cyclic, and definiteness follows from the definite terms alone."""
    from ..operators import Diagonal, Identity, Kronecker, identity, positive_scalar

    if (
        not isinstance(a, Sum)
        or not int(a.shape[0])
        or not any(isinstance(term, Diagonal) for term in a.terms)
        or not any(isinstance(term, (Kronecker, Toeplitz)) for term in a.terms)
        or not all(isinstance(t, (Diagonal, Identity, Kronecker, Toeplitz)) for t in a.terms)
    ):
        return None
    terms, weights = [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        definite = positive_definite in properties_of(term)
        average: Any = term
        if isinstance(term, Toeplitz):
            average = chan(
                term, source_properties=frozenset((positive_definite,) if definite else ())
            )
        elif isinstance(term, Diagonal):
            n = term.shape[0]
            mean = kernels.sum(ask(diagonal(term))) / int(n)
            # A typed weight keeps the sum definite beside a semidefinite product.
            weight = weight * (positive_scalar(kernels.real(mean)) if definite else mean)
            average = identity(n, dtype=term.dtype)
        terms.append(average)
        weights.append(weight)
    cyclic = not any(isinstance(term, Kronecker) for term in terms)
    guarantees = source_properties.intersection((positive_definite,)) if cyclic else ()
    return Sum(tuple(weights), tuple(terms), properties=frozenset(guarantees))


AUTOMATIC = (
    preconditioner(Toeplitz)(chan),
    preconditioner(Sum, choices=_prefix_choices)(leading_terms),
    preconditioner(Operator)(jacobi),
    preconditioner(Operator)(block_jacobi),
    preconditioner(Sum)(nearest_kronecker),
    preconditioner(Sum)(averaged_diagonal),
    preconditioner(Operator, inherits=(positive_definite,))(incomplete_cholesky),
)
