"""Scalar band elimination and Hermitian band spectral rules."""

from dataclasses import replace
from math import prod

import numpy as np

from ... import kernels as k
from ...calculus.derivatives import (
    apply_pullback,
    diagonal_pullback,
    eigvals_pullback,
    logdet_pullback,
    trace_pullback,
)
from ...calculus.tangents import (
    apply_tangent,
    diagonal_tangent,
    eigvals_tangent,
    logdet_tangent,
    trace_tangent,
)
from ...checks import gap_tolerance
from ...errors import Unsupported
from ...ir import ask, guard, require
from ...kernels.banded_spectral import (
    block_cyclic_selected,
    block_cyclic_slogdet,
    block_cyclic_solve,
    hermitian_banded_eigh,
    reblock_bands,
    secular_eigh,
)
from ...operators import (
    Array,
    Banded,
    BandedLU,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Product,
    Sum,
    diag,
    orthonormal,
)
from ...properties import hermitian, positive_definite
from ...queries import (
    Apply,
    DiagonalEntries,
    Eigenvalues,
    LogDet,
    SLogDet,
    Trace,
    apply,
    diagonal,
    solve,
    working_precision,
)
from ...rules import forms
from ...rules.core import Pullback, factorization, properties_of, pullback, reduction, tangent
from . import selected
from .algebra import banded_expression
from .direct import inverted_banded_lu, solve_saved, stored_offset
from .pivoted import band_residual, band_rows, inverse_band_rows

_CYCLIC = (
    "Buzbee, Golub and Nielson, On Direct Methods for Solving Poisson's Equations, "
    "SIAM J. Numer. Anal. 7 (1970)"
)
_SELECTED = "A. M. Erisman and W. F. Tinney, Communications of the ACM 18 (1975)"
_SPECTRAL = "Golub and Van Loan, Matrix Computations, 4th ed., §8.3"


def finite_values(values):
    return guard(values, require(k.all(k.isfinite(values))))


def scalar_bands(a, dtype):
    """Read scalar bands in the operator's declared orientation."""
    return {
        -offset if a.orientation in ("transpose", "adjoint") else offset: k.astype(
            k.conj(band) if a.orientation in ("adjoint", "conjugate") else band, dtype=dtype
        )
        for offset, band in zip(a.offsets, a.bands, strict=True)
    }


def narrow(a):
    return a.shape[0] > 0 and max(map(abs, a.offsets)) < a.shape[0]


def bandwidth(a):
    return max(1, *map(abs, a.offsets))


def reblocked(a, dtype, width=None):
    bands = scalar_bands(a, dtype)
    width = bandwidth(a) if width is None else width
    return reblock_bands(*bands.values(), offsets=tuple(bands), n=int(a.shape[0]), width=width)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, Banded) and narrow(a.operand),
    proof="Structax.BandedSpectral.scalar_cyclic_solve",
    reference=_CYCLIC,
)
def solve_banded_cyclic(a: Inverse, vector: Array) -> Array:
    """Group narrow scalar bands and eliminate independent odd block rows."""
    base = a.operand
    dtype = working_precision(base, vector)
    lower, diagonal, upper = reblocked(base, dtype)
    n, width = diagonal.shape[:2]
    rhs = k.pad(k.astype(vector, dtype=dtype), after=n * width - base.shape[0])
    rhs = k.reshape(rhs, shape=(n, width, prod(vector.shape[1:])))
    value, valid = block_cyclic_solve(
        lower, diagonal, upper, rhs, positive=positive_definite in properties_of(base)
    )
    return guard(
        k.reshape(value, shape=(n * width, *vector.shape[1:]))[: base.shape[0]], require(valid)
    )


@reduction(
    SLogDet, where=narrow, proof="Structax.BandedSpectral.scalar_cyclic_det", reference=_CYCLIC
)
def slogdet_banded_cyclic(a: Banded) -> tuple[Array, Array]:
    """The determinant multiplies the independent eliminated block pivots."""
    phase, value, valid = block_cyclic_slogdet(
        *reblocked(a, working_precision(a)), positive=positive_definite in properties_of(a)
    )
    status = require(valid)
    return guard(phase, status), guard(value, status)


@reduction(
    LogDet,
    when=positive_definite,
    where=narrow,
    proof="Structax.BandedSpectral.scalar_cyclic_det",
    reference=_CYCLIC,
)
def logdet_banded_cyclic(a: Banded) -> Array:
    """Sum positive eliminated pivot logarithms."""
    _, value, valid = block_cyclic_slogdet(*reblocked(a, working_precision(a)), positive=True)
    return guard(value, require(valid))


def banded_logdet_query(query):
    a = query.operator
    return (
        query.method is None
        and isinstance(a, Banded)
        and narrow(a)
        and positive_definite in properties_of(a)
    )


def banded_logdet_variation(a, fixed, direction=None):
    """Hold the selected inverse and pair only the three reblocked bands.

    A saved Cholesky root supplies the Schur pivots. The mixed variation
    follows the covariance equations using a separate source direction.
    """
    dtype = working_precision(a)
    parts = forms.sqrt_factor.parts(fixed)
    if parts is not None and isinstance(parts[0], Banded) and a.orientation == "plain":
        below, pivots, _ = reblocked(parts[0], dtype)
        diagonal, upper = selected.selected_covariances(pivots, below)
        lower = k.conj(k.moveaxis(upper, source=-1, destination=-2))
        if direction is not None:
            dl, dd, du = reblocked(direction.operator, dtype)
            # Padding represents isolated identities in the primal only.
            width = int(dd.shape[-1])
            if int(a.shape[0]) % width:
                active = k.arange(dd, n=int(dd.shape[0]) * width) < int(a.shape[0])
                dd = dd * k.reshape(active, shape=(dd.shape[0], width, 1))
            diagonal, upper, lower = selected.selected_covariance_tangent(
                pivots, below, diagonal, k.concatenate((dl, dd, du))
            )
        valid = k.all(k.isfinite(diagonal))
    elif direction is None:
        diagonal, lower, upper, valid = block_cyclic_selected(*reblocked(a, dtype), positive=True)
    else:
        raise Unsupported("second derivatives require a saved banded Cholesky root")

    def variation(operator):
        dl, dd, du = reblocked(operator, dtype)
        value = sum(
            k.sum(inverse * k.moveaxis(direction, source=-1, destination=-2))
            for inverse, direction in ((diagonal, dd), (lower, du), (upper, dl))
        )
        return guard(k.real(value), require(valid))

    return variation


@pullback(
    LogDet,
    specializes=logdet_pullback,
    where=banded_logdet_query,
    proof="Structax.BandedSpectral.selected_logdet_variation",
    reference=_CYCLIC,
)
def banded_logdet_pullback(query, value, cotangent, *, original, direction=None):
    """Jacobi's trace pairs band directions with selected inverse entries in O(n b²)."""
    variation = banded_logdet_variation(original.operator, query.operator, direction)
    return Pullback({}, lambda operator: cotangent * variation(operator))


@tangent(
    LogDet,
    specializes=logdet_tangent,
    where=banded_logdet_query,
    proof="Structax.BandedSpectral.selected_logdet_variation",
    reference=_CYCLIC,
)
def banded_logdet_tangent(query, value, d, *, original):
    """Contract the band tangent with a fixed selected inverse."""
    variation = banded_logdet_variation(original.operator, query.operator)
    return d(lambda q: variation(q.operator))


def _inverse_band_product(a):
    """The K and B of a trace tr(K⁻¹ B) with two scalar bands, in either order."""
    if not isinstance(a, Product) or len(a.factors) != 2:
        return None
    inverse, change = a.factors if isinstance(a.factors[0], Inverse) else a.factors[::-1]
    if not isinstance(inverse, Inverse) or not isinstance(change, Banded) or not narrow(change):
        return None
    base = inverse.operand
    if not isinstance(base, Banded) or not narrow(base):
        return None
    return (base, change) if positive_definite in properties_of(base) else None


@reduction(
    Trace,
    where=lambda a: _inverse_band_product(a) is not None,
    proof="Structax.Constrained.selected_trace",
    reference=_CYCLIC,
)
def trace_inverse_band_product(a: Product) -> Array:
    """tr(K⁻¹ B) pairs the nonzero bands of B with the same entries of K⁻¹ in O(n b²)."""
    base, change = _inverse_band_product(a)
    dtype = working_precision(a)
    width = max(bandwidth(base), bandwidth(change))
    diagonal, lower, upper, valid = block_cyclic_selected(
        *reblocked(base, dtype, width), positive=True
    )
    dl, dd, du = reblocked(change, dtype, width)
    n, blocks = int(a.shape[0]), int(dd.shape[0])
    if n % width:
        # The padding completes the last block of K with an identity, which B does not have.
        active = k.arange(dd, n=blocks * width) < n
        dd = dd * k.reshape(active, shape=(blocks, width, 1))
    value = sum(
        k.sum(inverse * k.moveaxis(part, source=-1, destination=-2))
        for inverse, part in ((diagonal, dd), (lower, du), (upper, dl))
    )
    return guard(value, require(valid))


def _inverse_band_query(query):
    a = query.operator
    return (
        query.method is None
        and isinstance(a, Inverse)
        and banded_expression(a.operand)
        and int(a.shape[0]) > 0
    )


def _plain(a):
    """A leaf in the coordinates of its storage."""
    return replace(a, orientation="plain")


def _expression_offsets(a, operator):
    """The offsets of the diagonals of a band expression that the factor `a` covers."""
    if isinstance(operator, Banded):
        return tuple(stored_offset(operator, i) for i in operator.offsets)
    n = int(a.shape[0])
    return tuple(stored_offset(a, i) for i in range(-a.lower, a.upper + 1) if abs(i) < n)


def _expression_bands(a, operator, dtype):
    """The diagonals of a band expression by offset."""
    if isinstance(operator, Banded):
        # A query for a stored band would plan factorizations just to read it.
        return scalar_bands(operator, dtype)
    offsets = _expression_offsets(a, operator)
    return {i: k.astype(ask(diagonal(operator, i)), dtype=dtype) for i in offsets}


def _stored_band(a, operator, dtype):
    """The rows of a band expression, in the storage coordinates of the factor `a`."""
    bands = _expression_bands(a, operator, dtype)
    conjugated = a.orientation in ("conjugate", "adjoint")
    return band_rows(
        {stored_offset(a, i): k.conj(band) if conjugated else band for i, band in bands.items()},
        a.lower,
        a.upper,
    )


def _moving_bands(original, direction):
    """The direction of a stored band, where a band without a tangent does not move."""
    if not isinstance(direction, Banded):
        raise Unsupported("second derivatives of a band inverse require a stored band")
    return replace(
        direction,
        bands=tuple(
            k.zeros(band.shape, dtype=band.dtype, like=band) if band is point else band
            for band, point in zip(direction.bands, original.bands, strict=True)
        ),
    )


def _inverse_band_pullback(query, cotangent, original, direction):
    """Contract dA with A⁻¹ D A⁻¹ on the band, where D places the conjugate cotangent.

    The weights are the variation of the inverse along D, so one sweep returns them all.
    """
    a = inverted_banded_lu(query)
    if a is None:
        return None
    dtype = working_precision(query.operator)
    n, offset = int(a.shape[0]), stored_offset(a, getattr(query, "offset", 0))
    seed = k.astype(cotangent, dtype=dtype)
    if a.orientation in ("plain", "transpose"):
        seed = k.conj(seed)
    if isinstance(query, Trace):
        seed = seed * k.ones((n,), dtype=dtype, like=seed)
    directions = [band_rows({-offset: seed}, a.lower, a.upper)]
    if direction is not None:
        moving = _moving_bands(original.operator.operand, direction.operator.operand)
        directions.append(_stored_band(a, moving, dtype))
    weights = inverse_band_rows(_plain(a), *directions)[-1]
    return Pullback(
        {}, lambda operator: k.real(k.sum(weights * _stored_band(a, operator.operand, dtype)))
    )


def _inverse_band_tangent(query, d):
    """Run elimination and the selected inverse once along dA, with the pivots held."""
    a = inverted_banded_lu(query)
    if a is None:
        return None
    dtype = working_precision(query.operator)
    change = d(lambda q: _stored_band(a, q.operator.operand, dtype))
    n, offset = int(a.shape[0]), stored_offset(a, getattr(query, "offset", 0))
    _, entries = inverse_band_rows(_plain(a), change)
    values = entries[max(offset, 0) : n + min(offset, 0), a.lower - offset]
    return k.conj(values) if a.orientation in ("conjugate", "adjoint") else values


@pullback(
    DiagonalEntries,
    specializes=diagonal_pullback,
    where=_inverse_band_query,
    proof="Structax.BandedTensorTrain.selected_pairing",
    reference=_SELECTED,
)
def banded_inverse_diagonal_pullback(
    query: DiagonalEntries, value, cotangent, *, original, direction=None
):
    """−tr(A⁻¹ D A⁻¹ dA) reads A⁻¹ D A⁻¹ on the band of A alone, in O(n w²)."""
    result = _inverse_band_pullback(query, cotangent, original, direction)
    return _general_pullback(diagonal_pullback, query, value, cotangent, result, direction)


@pullback(
    Trace,
    specializes=trace_pullback,
    where=_inverse_band_query,
    proof="Structax.BandedTensorTrain.selected_pairing",
    reference=_SELECTED,
)
def banded_inverse_trace_pullback(query: Trace, value, cotangent, *, original, direction=None):
    """−tr(A⁻² dA) reads A⁻² on the band of A alone, in O(n w²)."""
    result = _inverse_band_pullback(query, cotangent, original, direction)
    return _general_pullback(trace_pullback, query, value, cotangent, result, direction)


def _general_pullback(rule, query, value, cotangent, result, direction):
    if result is not None:
        return result
    if direction is not None:
        raise Unsupported("second derivatives of a band inverse require a saved pivoted band LU")
    return rule.body(query, value, cotangent)


@tangent(
    DiagonalEntries,
    specializes=diagonal_tangent,
    where=_inverse_band_query,
    proof="Structax.BandedTensorTrain.jet_inverse",
    reference=_SELECTED,
)
def banded_inverse_diagonal_tangent(query: DiagonalEntries, value, d):
    """diag(−A⁻¹ dA A⁻¹) from one linearized elimination and selected-inverse sweep."""
    change = _inverse_band_tangent(query, d)
    return diagonal_tangent.body(query, value, d) if change is None else change


@tangent(
    Trace,
    specializes=trace_tangent,
    where=_inverse_band_query,
    proof="Structax.BandedTensorTrain.jet_inverse",
    reference=_SELECTED,
)
def banded_inverse_trace_tangent(query: Trace, value, d):
    """tr(−A⁻¹ dA A⁻¹) sums the linearized selected inverse over its diagonal."""
    change = _inverse_band_tangent(query, d)
    return trace_tangent.body(query, value, d) if change is None else k.sum(change)


def _saved_lu(query):
    """The pivoted factor that answered a solve, if it is the saved form."""
    a = query.operator.operand
    return a if isinstance(a, BandedLU) else None


def _solve_change(a, bands, x, vector):
    """A⁻¹ (`vector` − dA x) for the diagonals of dA and the saved factor `a` of A.

    An entry of dA x can be below the range when its image under A⁻¹ is not. It is formed
    with its own exponent, which the solve takes along.
    """
    columns = x if len(x.shape) == 2 else x[:, None]
    mantissa, exponent = band_residual(bands, columns, k.reshape(vector, shape=columns.shape))
    if mantissa.shape[0] == 1:
        residual = mantissa[0]
    else:
        residual = mantissa[0] + 1j * mantissa[1]
    exponent = k.astype(exponent, dtype=np.int32)
    return k.reshape(solve_saved(a, residual, exponent), shape=x.shape)


@tangent(
    Apply,
    specializes=apply_tangent,
    where=_inverse_band_query,
    proof="Structax.Derivatives.apply_variation",
)
def banded_solve_tangent(query: Apply, value, d, *, original):
    """dx = A⁻¹ (db − dA x) with the saved band LU, where each entry of dA x keeps its own
    exponent."""
    a = _saved_lu(query)
    if a is None:
        return apply_tangent.body(query, value, d, original=original)
    n, dtype = int(a.shape[0]), value.dtype

    def rows(q):
        bands = _expression_bands(a, q.operator.operand, dtype)
        return k.concatenate(tuple(k.pad(x, after=abs(i))[None] for i, x in bands.items()))

    change = d(rows)
    offsets = _expression_offsets(a, original.operator.operand)
    bands = {i: change[j, : n - abs(i)] for j, i in enumerate(offsets)}
    return _solve_change(a, bands, value, d(lambda q: k.astype(q.vector, dtype=dtype)))


@pullback(
    Apply,
    specializes=apply_pullback,
    where=_inverse_band_query,
    proof="Structax.Derivatives.apply_pullback",
)
def banded_solve_pullback(query: Apply, value, cotangent, *, original, direction=None):
    """The cotangent of a band solve. Its variation solves for dx and dλ with the saved band
    LU, where each entry of dA x and dAᴴ λ keeps its own exponent."""
    a = _saved_lu(query)
    moving = None if direction is None else direction.operator.operand
    if a is None or not isinstance(moving, Banded):
        return apply_pullback.body(query, value, cotangent, original=original, direction=direction)
    dtype = value.dtype
    bands = scalar_bands(_moving_bands(original.operator.operand, moving), dtype)
    adjoint_bands = {-i: k.conj(band) for i, band in bands.items()}
    adjoint = ask(solve(a.H, k.astype(cotangent, dtype=dtype)), per_column=True)
    dx = _solve_change(a, bands, value, k.astype(direction.vector, dtype=dtype))
    still = k.zeros(value.shape, dtype=dtype, like=value)
    change = _solve_change(a.H, adjoint_bands, adjoint, still)

    def scalar(operator):
        pairs = ((change, value), (adjoint, dx))
        terms = (k.conj(y) * ask(apply(operator.operand, x), per_column=True) for y, x in pairs)
        return -sum(k.real(k.sum(term)) for term in terms)

    return Pullback({"vector": change}, scalar)


def hermitian_bands(a):
    bands = scalar_bands(a, working_precision(a))
    n = int(a.shape[0])
    width = max(map(abs, bands))
    zero = k.zeros((n,), dtype=working_precision(a), like=a.bands[0])
    rows = tuple(k.pad(bands[-i], after=i) if -i in bands else zero for i in range(width + 1))
    valid = k.all(k.isfinite(rows[0])) & k.all(k.eq(k.imag(rows[0]), 0))
    for i in range(1, width + 1):
        upper = k.pad(bands[i], after=i) if i in bands else zero
        valid = valid & k.all(k.eq(rows[i], k.conj(upper)))
    return guard(k.concatenate(tuple(x[None] for x in rows)), require(valid))


@reduction(
    Eigenvalues,
    when=hermitian,
    where=narrow,
    proof="Structax.BandedSpectral.banded_eigenvalues",
    reference=_SPECTRAL,
)
def eigvals_hermitian_banded(a: Banded, k: int | None, which: str) -> Array:
    """Read the compact Hermitian spectrum without forming the matrix."""
    values = hermitian_banded_eigh(hermitian_bands(a), vectors=False)
    if k is not None:
        values = values[:k] if which == "smallest" else values[::-1][:k]
    return finite_values(values)


@factorization(
    forms.eigen,
    when=hermitian,
    where=narrow,
    materializes_dense=True,
    proof="Structax.BandedSpectral.banded_eigenbasis",
    reference=_SPECTRAL,
)
def diagonalize_hermitian_banded(a: Banded):
    """Expose the unitary eigenbasis for eigenpairs and spectral equation derivatives."""
    if not int(a.shape[0]):
        raise Unsupported("empty band spectrum")
    values, basis = hermitian_banded_eigh(hermitian_bands(a), vectors=True)
    valid = require(k.all(k.isfinite(values)) & k.all(k.isfinite(basis)))
    q = orthonormal(guard(basis, valid))
    return q @ diag(guard(values, valid)) @ q.H


def secular_parts(a):
    """Recognize one stored Gram update and a diagonal base, structurally."""
    if len(a.terms) != 2:
        return None
    for i in range(2):
        diagonal, update = a.terms[i], a.terms[1 - i]
        factor = forms.gram_factor(update)
        if isinstance(diagonal, (Diagonal, Identity)) and isinstance(factor, Dense):
            if 0 < factor.shape[1] < a.shape[0]:
                return diagonal, factor, a.weights[i], a.weights[1 - i]
    return None


def secular_arrays(a):
    diagonal, factor, weight, rho = secular_parts(a)
    dtype = working_precision(a)
    values = (
        k.ones((a.shape[0],), dtype=dtype)
        if isinstance(diagonal, Identity)
        else k.astype(diagonal.in_orientation(diagonal.values), dtype=dtype)
    ) * weight
    vectors = k.astype(factor.in_orientation(factor.matrix), dtype=dtype)
    coefficient = k.ones((), dtype=dtype, like=vectors) * rho
    status = require(
        k.all(k.eq(k.imag(values), 0))
        & k.eq(k.imag(coefficient), 0)
        & k.all(k.isfinite(values))
        & k.all(k.isfinite(vectors))
        & k.isfinite(coefficient)
    )
    return guard(k.real(values), status), vectors, guard(k.real(coefficient), status)


@reduction(
    Eigenvalues,
    when=hermitian,
    where=lambda a: secular_parts(a) is not None,
    proof="Structax.BandedSpectral.secular_eigenvalues",
    reference=_SPECTRAL,
)
def eigvals_secular(a: Sum, k: int | None, which: str) -> Array:
    """Update a diagonal spectrum by deflated bracketed secular equations."""
    values = secular_eigh(*secular_arrays(a), vectors=False)
    if k is not None:
        values = values[:k] if which == "smallest" else values[::-1][:k]
    return finite_values(values)


@factorization(
    forms.eigen,
    when=hermitian,
    where=lambda a: secular_parts(a) is not None,
    materializes_dense=True,
    proof="Structax.BandedSpectral.secular_eigenbasis",
    reference=_SPECTRAL,
)
def diagonalize_secular(a: Sum):
    """Retain the secular eigenbasis for equation-based spectral derivatives."""
    values, basis = secular_eigh(*secular_arrays(a), vectors=True)
    valid = require(k.all(k.isfinite(values)) & k.all(k.isfinite(basis)))
    q = orthonormal(guard(basis, valid))
    return q @ diag(guard(values, valid)) @ q.H


def spectral_directions(query):
    """Pair the requested directions with a separation check at full spectral scale."""
    a = query.operator
    if isinstance(a, Banded):
        values, basis = hermitian_banded_eigh(hermitian_bands(a), vectors=True)
    else:
        values, basis = secular_eigh(*secular_arrays(a), vectors=True)
    finite = k.all(k.isfinite(values)) & k.all(k.isfinite(basis))
    gap = gap_tolerance(values.shape[0], values.dtype) * k.max(k.abs(values))
    if query.k is not None:
        if query.which == "largest":
            values, basis = values[::-1], basis[:, ::-1]
        # Include the gap across the cutoff, but ignore ties wholly outside it.
        values = values[: query.k + 1]
        basis = basis[:, : query.k]
    apart = k.gt(k.abs(values[1:] - values[:-1]), gap)
    return basis, require(finite & k.all(apart))


def spectral_projection(operator, basis):
    return k.real(k.sum(k.conj(basis) * ask(apply(operator, basis)), axis=0))


@pullback(
    Eigenvalues,
    specializes=eigvals_pullback,
    producers=(eigvals_hermitian_banded, eigvals_secular),
    proof="Structax.BandedSpectral.spectral_variation",
)
def compact_eigvals_pullback(query, value, cotangent):
    """Recompute fixed directions and differentiate the spectral equation."""
    basis, status = spectral_directions(query)

    def scalar(operator):
        return guard(
            k.real(k.sum(k.conj(cotangent) * spectral_projection(operator, basis))), status
        )

    return Pullback({}, scalar)


@tangent(
    Eigenvalues,
    specializes=eigvals_tangent,
    producers=(eigvals_hermitian_banded, eigvals_secular),
    proof="Structax.BandedSpectral.spectral_variation",
)
def compact_eigvals_tangent(query, value, d):
    """Use qᴴ dA q with the compact solver's eigenvectors held fixed."""
    basis, status = spectral_directions(query)
    return guard(d(lambda q: spectral_projection(q.operator, basis)), status)


banded_spectral_rules = (
    banded_logdet_pullback,
    banded_logdet_tangent,
    banded_inverse_diagonal_pullback,
    banded_inverse_trace_pullback,
    banded_inverse_diagonal_tangent,
    banded_inverse_trace_tangent,
    banded_solve_pullback,
    banded_solve_tangent,
    compact_eigvals_pullback,
    compact_eigvals_tangent,
    eigvals_secular,
    diagonalize_secular,
    solve_banded_cyclic,
    slogdet_banded_cyclic,
    logdet_banded_cyclic,
    trace_inverse_band_product,
    eigvals_hermitian_banded,
    diagonalize_hermitian_banded,
)
rules = banded_spectral_rules
