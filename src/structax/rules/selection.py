"""Selection distribution, principal submatrices and thin selected factors."""

from dataclasses import replace
from typing import Any

from .. import kernels as k
from ..block_banded import BlockBanded
from ..errors import Unsupported
from ..ir import ask, guard
from ..operators import (
    Banded,
    Diagonal,
    Operator,
    Product,
    Selection,
    Sum,
    Toeplitz,
    diag,
    product,
    same,
)
from ..properties import (
    hermitian,
    positive_definite,
    positive_semidefinite,
    symmetric,
)
from ..queries import (
    Query,
)
from ..semiseparable import Semiseparable
from . import shapes
from .core import factorization, reduction, rewrite
from .lowrank import PROOF, lowrank, thin_parts, thin_requests

MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
)


def _principal(a):
    if len(a.factors) != 3:
        return False
    left, _, right = a.factors
    return (
        isinstance(left, Selection)
        and left.orientation in ("plain", "conjugate")
        and same(left.H, right)
    )


@rewrite(proof=PROOF + "select_distributes")
def select_distributes(a: Product):
    """Selection distributes over weighted sums on either side."""
    if not any(isinstance(p, Selection) for p in (a.factors[0], a.factors[-1])):
        return
    for i, part in enumerate(a.factors):
        if isinstance(part, Sum):
            yield Sum(
                part.weights,
                tuple(product(*a.factors[:i], term, *a.factors[i + 1 :]) for term in part.terms),
            )
            return


@factorization(
    shapes.diagonal,
    where=lambda a: _principal(a) and a.factors[0].distinct and isinstance(a.factors[1], Diagonal),
    proof=PROOF + "select_diagonal",
)
def select_diagonal(a: Product) -> Operator:
    """Distinct principal selection of a diagonal is the selected diagonal."""
    left, middle, _ = a.factors
    return diag(
        k.gather(middle.oriented(middle.checked_values()), left.checked_indices()), *a.properties
    )


def _slice(a):
    return (
        _principal(a)
        and a.factors[0].interval is not None
        and isinstance(a.factors[1], (Banded, Toeplitz, BlockBanded, Semiseparable))
    )


@factorization(shapes.leaf, where=_slice, proof=PROOF + "slice_entries")
def select_contiguous(a: Product) -> Operator:
    """A contiguous principal submatrix retains its bands or displacement generators."""
    left, middle, _ = a.factors
    middle = replace(
        middle,
        properties=middle.properties
        & frozenset({hermitian, symmetric, positive_definite, positive_semidefinite}),
    )
    valid = left.index_status()
    start, stop = left.interval
    size = stop - start

    def sliced(x, lo=start, hi=stop):
        return None if x is None else guard(x[lo:hi], valid)

    if isinstance(middle, Toeplitz):
        return replace(
            middle, column=sliced(middle.column, 0, size), row=sliced(middle.row, 0, size), n=size
        )
    if isinstance(middle, Banded):
        pairs = [
            (offset, sliced(band, start, stop - abs(offset)))
            for offset, band in zip(middle.offsets, middle.bands, strict=True)
            if abs(offset) < size
        ]
        if not pairs:
            return diag(guard(k.zeros((size,), dtype=middle.dtype), valid))
        offsets, bands = zip(*pairs, strict=True)
        return replace(middle, offsets=offsets, bands=bands)
    if isinstance(middle, BlockBanded):
        p, q = map(int, middle.bands[0].shape[1:])
        if p != q or start % p or stop % p:
            raise Unsupported("block-banded slices must align with square block boundaries")
        lo, hi = start // p, stop // p
        pairs = [
            (offset, sliced(band, lo, hi - abs(offset)))
            for offset, band in zip(middle.offsets, middle.bands, strict=True)
            if abs(offset) < hi - lo
        ]
        if not pairs:
            return diag(guard(k.zeros((size,), dtype=middle.dtype), valid))
        offsets, bands = zip(*pairs, strict=True)
        return replace(middle, bands=bands, offsets=offsets, blocks=(hi - lo, hi - lo))
    return replace(
        middle,
        diagonal=sliced(middle.diagonal),
        u=sliced(middle.u),
        v=sliced(middle.v),
        transitions=sliced(middle.transitions, start, max(start, stop - 1)),
        upper_u=sliced(middle.upper_u),
        upper_v=sliced(middle.upper_v),
        upper_transitions=sliced(middle.upper_transitions, start, max(start, stop - 1)),
    )


@reduction(
    Query,
    forms=lambda a: (shapes.Request(a, shapes.leaf),),
    where=lambda q: isinstance(q.operator, Product) and _slice(q.operator),
    proof=PROOF + "slice_entries",
)
def query_selected_leaf(query: Query, forms: Any):
    """Queries on a contiguous submatrix use the extracted structured leaf."""
    return ask(replace(query, operator=forms[0]))


@factorization(
    lowrank,
    where=lambda a: thin_parts(a) is not None and any(isinstance(p, Selection) for p in a.factors),
    forms=thin_requests,
    proof=PROOF + "select_lowrank",
)
def select_lowrank(a: Product, forms: Any) -> Operator:
    """R U C Vᴴ Sᴴ = (R U) C (S V)ᴴ; only thin selected factors are stored."""
    return forms[0] @ forms[1].H


rules = (
    select_distributes,
    select_diagonal,
    select_contiguous,
    query_selected_leaf,
    select_lowrank,
)
