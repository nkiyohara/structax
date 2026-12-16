"""Direct reductions for banded operators."""

from math import log
from typing import Any

import numpy as np

from ... import kernels
from ...checks import pivot_tolerance, resolved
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
    working_precision,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction
from .pivoted import inverse_band_rows, inverse_norm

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
    the diagonal. A band with small entries is first scaled up by a power of two, which is
    exact, since a product of them could underflow in U. A large band keeps its scale,
    where a smaller one could only lose entries."""
    lower, upper = max(0, -min(a.offsets)), max(0, max(a.offsets))
    packed = _pack(a, lower, upper)
    largest = kernels.max(kernels.abs(packed))
    _, exponent = kernels.frexp(largest)
    exponent = kernels.where(kernels.lt(exponent, 0), exponent, 0)
    packed, largest = (kernels.ldexp(x, -exponent) for x in (packed, largest))
    factors, pivots = structured_kernels.banded_lu(packed, lower=lower, upper=upper)
    pivot = factors[lower + upper]
    valid = require(resolved(pivot, largest))
    factors = guard(factors, valid)
    return BandedLU(factors, pivots, lower, upper, exponent, orientation=a.orientation)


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


def solve_shift(f, dtype, largest, smallest=None):
    """The power of two that scales each right-hand side of a solve with the factors `f`.

    A = 2^e A₀ for the factors of A₀, so a shift of −e gives x itself from A₀. It can take
    a large right-hand side out of the range, where x is still in it. `largest` is the
    binary exponent of each column. The shift leaves room above it for an inverse as large
    as 1/ε, but never makes a column smaller than it needs to be finite. A column held by
    mantissas and exponents can have entries below the range. The shift then also brings
    the one of exponent `smallest` into the range, if there is room.
    """
    precision = np.finfo(dtype)
    top = precision.maxexp
    shift = -f.exponent
    if smallest is not None:
        shift = kernels.maximum(shift, precision.minexp + 1 - smallest)
    shift = -kernels.maximum(-shift, largest - (top - precision.nmant - 3))
    return kernels.maximum(shift, -kernels.maximum(largest - top, 0))


def solve_shifted(f, vector, shift):
    """A⁻¹ x for the columns x = 2^(−shift) · `vector`."""
    value = structured_kernels.banded_lu_solve(
        f.factors, f.pivots, vector, lower=f.lower, upper=f.upper, orientation=f.orientation
    )
    return kernels.ldexp(value, -(shift + f.exponent))


@reduction(
    Apply, batchable=True, where=_inverse_of_banded_lu, proof="Structax.Structured.banded_lu_solve"
)
def solve_banded_lu(a: Inverse, vector: Array) -> Array:
    """A⁻¹ x from the pivoted banded LU factorization of A, in its orientation."""
    f: Any = a.operand
    vector = kernels.astype(vector, dtype=working_precision(f, vector))
    largest = kernels.max(kernels.component_abs(vector), axis=0)
    _, exponent = kernels.frexp(largest)
    # A column that is not finite is not scaled.
    exponent = kernels.where(kernels.isfinite(largest), exponent, np.finfo(vector.dtype).maxexp)
    shift = solve_shift(f, vector.dtype, exponent)
    return solve_shifted(f, kernels.ldexp(vector, shift), shift)


def _scaled_back(a, magnitude):
    """Add log |det| of the common scale 2^exponent of the factors."""
    exponent = a.exponent
    if not isinstance(exponent, int):
        exponent = kernels.astype(exponent, dtype=magnitude.dtype)
    return magnitude + exponent * (int(a.shape[0]) * log(2))


@reduction(SLogDet, proof="Structax.Structured.pivoted_banded_lu_det")
def slogdet_banded_lu(a: BandedLU) -> tuple[Array, Array]:
    """det A is the product of the diagonal of U, with the sign of the row swaps."""
    diagonal = a.factors[a.lower + a.upper]
    phase, magnitude = ask(slogdet(diag(diagonal)))
    if a.orientation in ("conjugate", "adjoint"):
        phase = kernels.conj(phase)
    swaps = kernels.ne(kernels.arange(n=a.shape[0]), a.pivots)
    parity = kernels.prod(kernels.where(swaps, -1, 1))
    phase = phase * kernels.astype(parity, dtype=phase.dtype)
    return phase, _scaled_back(a, magnitude)


@reduction(LogAbsDet, proof="Structax.Structured.banded_lu_det")
def logabsdet_banded_lu(a: BandedLU) -> Array:
    """log |det A| is the sum of the logs of the magnitudes of the diagonal of U."""
    return _scaled_back(a, ask(logabsdet(diag(a.factors[a.lower + a.upper]))))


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


def stored_offset(a, offset):
    """The diagonal of the stored matrix that an oriented diagonal reads."""
    return -offset if a.orientation in ("transpose", "adjoint") else offset


def inverted_banded_lu(query):
    """The pivoted factor of A in a query of A⁻¹, when the diagonal it reads is in the band."""
    inverse = query.operator
    if not isinstance(inverse, Inverse) or not isinstance(inverse.operand, BandedLU):
        return None
    a = inverse.operand
    offset = stored_offset(a, getattr(query, "offset", 0))
    return a if int(a.shape[0]) > 0 and -a.upper <= offset <= a.lower else None


def _inverse_is_resolved(a):
    """Whether A is away from a singular matrix by more than the rounding of its factors.

    Small pivots miss an ill-conditioned matrix whose growth is spread over many steps,
    and so can the image of any chosen vector. An upper bound on ‖A⁻¹‖ is compared with
    the backward error of a band factorization relative to its largest pivot row entry.
    """
    width = 2 * a.lower + a.upper + 1
    scale = kernels.max(kernels.abs(a.factors[: a.lower + a.upper + 1]))
    return inverse_norm(a, scale) * pivot_tolerance(width, scale.dtype) < 1


@reduction(
    Query,
    where=lambda q: inverted_banded_lu(q) is not None,
    proof="Structax.BandedTensorTrain.pivoted_takahashi",
    reference="A. M. Erisman and W. F. Tinney, Communications of the ACM 18 (1975)",
)
def diagonal_inverse_banded_lu(query: DiagonalEntries) -> Array:
    """diag(A⁻¹) for a general band A = P₁L₁ ⋯ PₙLₙ U, by Takahashi's recurrence through
    the row swaps, in O(n w²). Only the entries of A⁻¹ on the transposed band are formed,
    which gives every diagonal there. A numerically singular A is `UNRESOLVED`."""
    a = inverted_banded_lu(query)
    (entries,) = inverse_band_rows(a)
    offset = stored_offset(a, query.offset)
    n = int(a.shape[0])
    values = entries[max(offset, 0) : n + min(offset, 0), a.lower - offset]
    if a.orientation in ("conjugate", "adjoint"):
        values = kernels.conj(values)
    valid = kernels.all(kernels.isfinite(values)) & _inverse_is_resolved(a)
    return guard(values, require(valid))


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
    diagonal_inverse_banded_lu,
)
