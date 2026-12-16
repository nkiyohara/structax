"""Scalar band elimination and Hermitian band spectral rules."""

from math import prod

from ... import kernels as k
from ...calculus.derivatives import eigvals_pullback, logdet_pullback
from ...calculus.differentials import eigenvalue_separation
from ...calculus.tangents import eigvals_tangent, logdet_tangent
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
from ...queries import Apply, Eigenvalues, LogDet, SLogDet, Trace, apply, working_precision
from ...rules import forms
from ...rules.core import Pullback, derivative, factorization, properties_of, reduction, tangent
from . import selected

_CYCLIC = (
    "Buzbee, Golub and Nielson, On Direct Methods for Solving Poisson's Equations, "
    "SIAM J. Numer. Anal. 7 (1970)"
)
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


@derivative(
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
    a = query.operator
    if isinstance(a, Banded):
        _, basis = hermitian_banded_eigh(hermitian_bands(a), vectors=True)
    else:
        _, basis = secular_eigh(*secular_arrays(a), vectors=True)
    if query.k is not None:
        basis = basis[:, : query.k] if query.which == "smallest" else basis[:, ::-1][:, : query.k]
    return basis


def spectral_projection(operator, basis):
    return k.real(k.sum(k.conj(basis) * ask(apply(operator, basis)), axis=0))


@derivative(
    Eigenvalues,
    specializes=eigvals_pullback,
    producers=(eigvals_hermitian_banded, eigvals_secular),
    proof="Structax.BandedSpectral.spectral_variation",
)
def compact_eigvals_pullback(query, value, cotangent):
    """Recompute fixed directions and differentiate the spectral equation."""
    basis = spectral_directions(query)
    status = eigenvalue_separation(value)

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
    basis = spectral_directions(query)
    return guard(d(lambda q: spectral_projection(q.operator, basis)), eigenvalue_separation(value))


banded_spectral_rules = (
    banded_logdet_pullback,
    banded_logdet_tangent,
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
