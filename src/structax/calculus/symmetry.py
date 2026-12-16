"""Pairwise checks of the Hermitian promise on stored coefficients."""

from dataclasses import replace
from functools import singledispatch
from typing import Any

from .. import checks, kernels
from ..ir import ask, require, verify_promise
from ..operators import (
    Banded,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Kronecker,
    Linear,
    Operator,
    Sparse,
    Sum,
    Toeplitz,
    operators_in,
)
from ..properties import assume, hermitian
from ..queries import dense_entries
from ..rules.core import properties_of
from .structured import combine_terms

Array = Any


def entries_match(entry: Array, mirror: Array, scale: Array, n: int) -> tuple[Array, Array]:
    """Whether aᵢⱼ and aⱼᵢ are finite, and conjugate on their own scale. `scale` is
    √|aᵢᵢ aⱼⱼ|, below which a difference is rounding of a positive semidefinite matrix.
    This is `checks.hermitian_pairs` for entries that are stored apart."""
    magnitude = kernels.maximum(kernels.component_abs(entry), kernels.component_abs(mirror))
    error = kernels.component_abs(entry - kernels.conj(mirror))
    finite = kernels.all(kernels.isfinite(entry) & kernels.isfinite(mirror))
    bound = checks.structure_tolerance(n, magnitude.dtype) * kernels.maximum(magnitude, scale)
    return finite, kernels.all(error <= bound)


def _formed(a):
    entries = ask(dense_entries(a))
    return kernels.all(kernels.isfinite(entries)), checks.hermitian_pairs(entries)


@singledispatch
def stored_pairs(a: Operator) -> tuple[Array, Array] | None:
    """Whether the stored entries of A are finite and match their adjoints, or None
    where A stores no entries of its own. An orientation does not change either."""
    return None


@stored_pairs.register(Dense)
@stored_pairs.register(Sparse)
@stored_pairs.register(Linear)
def _formed_pairs(a):
    # A direct rule forms the entries of these in any case.
    return _formed(a)


@stored_pairs.register
def _diagonal_pairs(a: Diagonal):
    return entries_match(a.values, a.values, kernels.zeros((), dtype="real"), a.shape[0])


@stored_pairs.register
def _toeplitz_pairs(a: Toeplitz):
    main, below = a.column[:1], a.column[1:]
    above = kernels.conj(below) if a.row is None else a.row[1:]
    size = max(int(below.shape[0]), int(above.shape[0]))
    below, above = (kernels.pad(v, after=size - int(v.shape[0])) for v in (below, above))
    lower, upper = (kernels.concatenate((main, v)) for v in (below, above))
    return entries_match(lower, upper, kernels.abs(main), a.shape[0])


@stored_pairs.register
def _banded_pairs(a: Banded):
    n, bands = int(a.shape[0]), dict(zip(a.offsets, a.bands, strict=True))
    zeros = kernels.zeros((n,), dtype=a.dtype, like=a.bands[0])
    roots = kernels.sqrt(kernels.abs(bands.get(0, zeros)))
    finite, matches = [], []
    for offset in sorted({abs(k) for k in a.offsets}):
        upper, lower = (bands.get(k, zeros[: n - offset]) for k in (offset, -offset))
        pair = entries_match(upper, lower, roots[: n - offset] * roots[offset:], n)
        finite.append(pair[0])
        matches.append(pair[1])
    return tuple(kernels.all(kernels.stack(tuple(v))) for v in (finite, matches))


@stored_pairs.register
def _sum_pairs(a: Sum):
    if all(isinstance(part, Banded | Diagonal | Identity) for part in a.terms):
        return stored_pairs(combine_terms.body(a))
    return None


@singledispatch
def assembled_around(leaf: Operator, a: Operator) -> Operator | None:
    """The single stored leaf that equals A, when `leaf` is a part of A whose type can
    absorb the others, or None."""
    return None


def assembled_leaf(a: Operator) -> Operator | None:
    """A as one stored leaf on the pattern of its sparse parts, or None."""
    leaves = (part for part in operators_in(a) if not part.operands())
    return next((x for x in (assembled_around(p, a) for p in leaves) if x is not None), None)


def _composed_pairs(a):
    """`stored_pairs` of a composed A that is Hermitian by promise and not by its parts."""
    if (pairs := stored_pairs(a)) is not None:
        return pairs
    if (leaf := assembled_leaf(a)) is not None:
        return stored_pairs(leaf)
    return _formed(a) if _forms_entries(a) else None


def _forms_entries(a):
    """Whether a factorization of A + diag(w) forms the entries of A in any case: where
    its dense parts already store as many, or where a shift destroys its structure."""
    stored = sum(int(p.shape[0]) * int(p.shape[1]) for p in operators_in(a) if isinstance(p, Dense))
    return isinstance(a, Kronecker) or stored >= int(a.shape[0]) ** 2


def hermitian_statuses(a: Operator, *, formed: bool = False) -> tuple[Array, ...]:
    """Statuses that are `VIOLATED` where stored entries refute a Hermitian promise.

    A factorization reads one triangle, and neither it nor an eigenvalue shows the skew
    part of A. Each stored pair is compared on its own scale, so a large entry elsewhere
    does not hide it. A property that follows from the parts of A is checked on those
    parts. `formed` says that the caller forms A, so that its entries decide. Any other
    promise stays one that the plan relies on.
    """
    if hermitian in properties_of(a):
        derived = a.operands() and hermitian in properties_of(replace(a, properties=frozenset()))
        if isinstance(a, BlockDiagonal) and not (formed or derived):
            return tuple(s for b in a.blocks for s in hermitian_statuses(assume(b, hermitian)))
        pairs = _formed(a) if formed else None if derived else _composed_pairs(a)
        if pairs is not None:
            finite, matches = pairs
            holds = kernels.where(finite, matches, True)
            return require(finite), verify_promise(hermitian, a, holds)
    return tuple(s for part in a.operands() for s in hermitian_statuses(part))
