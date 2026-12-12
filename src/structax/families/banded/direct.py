"""Direct reductions for banded operators."""

from typing import Any

from ... import kernels
from ...checks import resolved
from ...ir import ask, guard, require, verify_promise
from ...kernels import structured as structured_kernels
from ...operators import (
    Banded,
    BandedLU,
    Inverse,
    Operator,
    Product,
    diag,
    same,
)
from ...properties import hermitian, positive_definite
from ...queries import (
    Apply,
    DiagonalEntries,
    LogAbsDet,
    Query,
    SLogDet,
    diagonal,
    logabsdet,
    slogdet,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction

Array = Any


# Banded matrices.


def _pack(a, lower, upper, *, transpose=False):
    n = a.shape[0]
    offsets = tuple(-offset for offset in a.offsets) if transpose else a.offsets
    by_offset = dict(zip(offsets, a.bands, strict=True))
    rows = []
    for offset in range(upper, -lower - 1, -1):
        band = by_offset.get(offset)
        row = (
            kernels.pad(band, before=max(offset, 0), after=max(-offset, 0))
            if band is not None
            else kernels.zeros((n,), dtype=a.dtype)
        )
        rows.append(row[None, :])
    return kernels.concatenate(tuple(rows))


def _one_sided(a):
    return isinstance(a, Banded) and (min(a.offsets) >= 0 or max(a.offsets) <= 0)


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Structured.banded_cholesky",
    reference="Golub & Van Loan, §4.3",
)
def banded_cholesky(a: Banded) -> Operator:
    """A = L Lᴴ with L lower triangular and of the same bandwidth. A breakdown refutes
    positive definiteness, given that A is Hermitian."""
    width = max(abs(k) for k in a.offsets)
    packed = _pack(a, width, 0)
    lower = structured_kernels.banded_cholesky(packed, width=width)
    lower = guard(lower, verify_promise(positive_definite, a, kernels.all(kernels.isfinite(lower))))
    bands = tuple(lower[d, : int(a.shape[0]) - d] for d in range(width + 1))
    factor = Banded(bands, tuple(-d for d in range(width + 1)))
    return a.in_orientation(factor @ factor.H)


@factorization(
    factored_forms.solvable,
    proof="Structax.Structured.banded_lu",
    reference="Golub & Van Loan, §4.3",
)
def banded_lu(a: Banded) -> Operator:
    """A banded matrix as its pivoted LU factorization, of bandwidth lower + upper above
    the diagonal."""
    lower, upper = max(0, -min(a.offsets)), max(0, max(a.offsets))
    packed = _pack(a, lower, upper)
    factors, pivots = structured_kernels.banded_lu(packed, lower=lower, upper=upper)
    pivot = factors[lower + upper]
    valid = require(resolved(pivot, kernels.max(kernels.abs(packed))))
    return BandedLU(guard(factors, valid), pivots, lower, upper, orientation=a.orientation)


def _banded_triangle(a: Inverse) -> bool:
    """Whether the inverse is of a banded matrix whose offsets lie on one side of the
    diagonal."""
    return _one_sided(a.operand)


@reduction(
    Apply,
    batchable=True,
    where=_banded_triangle,
    reference="Golub & Van Loan, §4.3",
    proof="Structax.Closure.solve_triangular",
)
def solve_banded_triangular(a: Inverse, vector: Array) -> Array:
    """T⁻¹ x by substitution with a banded triangular matrix, in O(n w) for bandwidth w,
    in the orientation of T."""
    triangle = a.operand
    upper = min(triangle.offsets) >= 0
    width = max(abs(k) for k in triangle.offsets)
    packed = _pack(triangle, width, 0, transpose=upper)
    orientation = triangle.T.orientation if upper else triangle.orientation
    value = structured_kernels.banded_substitution(
        packed, vector, width=width, orientation=orientation
    )
    return guard(value, require(resolved(packed[0], kernels.max(kernels.abs(packed)))))


def _inverse_of_banded_lu(a: Inverse) -> bool:
    return isinstance(a.operand, BandedLU)


@reduction(
    Apply, batchable=True, where=_inverse_of_banded_lu, proof="Structax.Structured.banded_lu_solve"
)
def solve_banded_lu(a: Inverse, vector: Array) -> Array:
    """A⁻¹ x from the pivoted banded LU factorization of A, in its orientation."""
    f = a.operand
    return structured_kernels.banded_lu_solve(
        f.factors, f.pivots, vector, lower=f.lower, upper=f.upper, orientation=f.orientation
    )


@reduction(SLogDet, proof="Structax.Structured.pivoted_banded_lu_det")
def slogdet_banded_lu(a: BandedLU) -> tuple[Array, Array]:
    """det A is the product of the diagonal of U, with the sign of the row swaps."""
    diagonal = a.factors[a.lower + a.upper]
    phase, magnitude = ask(slogdet(diag(diagonal)))
    if a.orientation in ("conjugate", "adjoint"):
        phase = kernels.conj(phase)
    swaps = kernels.ne(kernels.arange(n=a.shape[0]), a.pivots)
    parity = kernels.prod(kernels.where(swaps, -1, 1))
    return phase * kernels.astype(parity, dtype=phase.dtype), magnitude


@reduction(LogAbsDet, proof="Structax.Structured.banded_lu_det")
def logabsdet_banded_lu(a: BandedLU) -> Array:
    """log |det A| is the sum of the logs of the magnitudes of the diagonal of U."""
    return ask(logabsdet(diag(a.factors[a.lower + a.upper])))


@reduction(SLogDet, where=_one_sided, proof="Structax.Structured.banded_triangular_det")
def slogdet_banded_triangular(a: Banded) -> tuple[Array, Array]:
    """The determinant of a banded triangle is the product of its diagonal."""
    return ask(slogdet(diag(ask(diagonal(a)))))


@reduction(LogAbsDet, where=_one_sided, proof="Structax.Structured.banded_triangular_det")
def logabsdet_banded_triangular(a: Banded) -> Array:
    """The log |det| of a banded triangle is the sum of the logs of the magnitudes of its
    diagonal."""
    return ask(logabsdet(diag(ask(diagonal(a)))))


def _inverse_of_banded_root(a: Product) -> bool:
    """Whether the inverse is of L Lᴴ with L a lower triangular banded matrix."""
    if len(a.factors) != 2:
        return False
    left, right = a.factors
    return (
        isinstance(left, Inverse)
        and isinstance(right, Inverse)
        and isinstance(right.operand, Banded)
        and max(right.operand.offsets) <= 0
        and right.operand.orientation in ("plain", "conjugate")
        and same(left.operand, right.operand.H)
    )


@reduction(
    Query,
    where=lambda q: (
        not q.offset and isinstance(q.operator, Product) and _inverse_of_banded_root(q.operator)
    ),
    proof="Structax.Structured.selected_inversion",
    reference="A. M. Erisman and W. F. Tinney, Communications of the ACM 18 (1975)",
)
def selected_inversion(query: DiagonalEntries) -> Array:
    """diag((L Lᴴ)⁻¹) for a banded lower triangular L, from the entries of the inverse
    within the band alone, in O(n w²)."""
    a = query.operator
    lower = a.factors[1].operand
    width = -min(lower.offsets)
    packed = _pack(lower, width, 0)
    values = structured_kernels.banded_inverse_diagonal(packed, width=width)
    valid = require(resolved(packed[0], kernels.max(kernels.abs(packed))))
    return guard(kernels.astype(values, dtype=a.dtype), valid)


RULES = (
    banded_cholesky,
    banded_lu,
    solve_banded_triangular,
    solve_banded_lu,
    slogdet_banded_lu,
    logabsdet_banded_lu,
    slogdet_banded_triangular,
    logabsdet_banded_triangular,
    selected_inversion,
)
