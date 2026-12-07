"""Displacement generators for Cauchy-like and Toeplitz matrices."""

from dataclasses import dataclass
from functools import cache
from math import pi
from typing import ClassVar

import numpy as np

from . import kernels as k
from .backends import canonical_dtype, register_kinds, working_dtype
from .ir import ask, check, guard, verify
from .ir.trace import Value
from .operators import (
    Array,
    Fourier,
    Inverse,
    Leaf,
    Operator,
    Toeplitz,
    ToeplitzLevinson,
    diag,
    fourier,
)
from .operators.helpers import _array
from .properties import Property, assume, hermitian, implied, positive_definite
from .queries import Apply, Diag, SLogDet, Trace, diagonal, slogdet, working_precision
from .rules import shapes
from .rules.core import factorization, reduction, rewrite

_AMMAR_GRAGG = "G. S. Ammar and W. B. Gragg, SIAM J. Matrix Anal. Appl. 9 (1988), 61–76"
_DISPLACEMENT = "T. Kailath, S.-Y. Kung and M. Morf, J. Math. Anal. Appl. 68 (1979), 395–407"
_GKO = "I. Gohberg, T. Kailath and V. Olshevsky, Math. Comp. 64 (1995), 1557–1576"
_TRANSPOSED = ("transpose", "adjoint")
_CONJUGATED = ("conjugate", "adjoint")


def _dtype(*arrays):
    dtype = working_dtype(*(canonical_dtype(x) for x in arrays))
    return np.dtype(np.float32) if dtype == np.dtype(np.float16) else dtype


def _vector_length(x):
    values = k.abs(x)
    scale = k.max(values) if all(x.shape) else k.sum(values)
    units = values / k.where(scale > 0, scale, 1)
    return scale * k.sqrt(k.sum(units * units))


@dataclass(frozen=True, repr=False, eq=False)
class CauchyLike(Leaf):
    """The entries (U Vᴴ)ᵢⱼ / (ωᵢ − λⱼ) for disjoint row and column nodes."""

    serializable: ClassVar[bool] = True

    omega: Array
    lam: Array
    u: Array
    v: Array

    @property
    def shape(self):
        return self._size((self.omega.shape[0], self.lam.shape[0]))

    @property
    def dtype(self):
        return _dtype(self.omega, self.lam, self.u, self.v)

    def _generators(self):
        omega, lam, u, v = (
            k.astype(x, dtype=self.dtype) for x in (self.omega, self.lam, self.u, self.v)
        )
        # Use bilinear generators internally, with the conjugation absorbed in V.
        v = k.conj(v)
        if self.orientation in _TRANSPOSED:
            omega, lam, u, v = lam, omega, -v, u
        if self.orientation in _CONJUGATED:
            omega, lam, u, v = (k.conj(x) for x in (omega, lam, u, v))
        return omega, lam, u, v

    def matvec(self, x):
        m, n = map(int, self.shape)
        dtype = working_dtype(self.dtype, canonical_dtype(x))
        if not m or not n or 0 in x.shape[1:]:
            return k.zeros((m, *x.shape[1:]), dtype=dtype, like=x)
        omega, lam, u, v = self._generators()

        def apply_row(i):
            node, generator = k.gather(omega, i), k.gather(u, i)
            denominator = node - lam
            separated = k.ne(denominator, 0)
            row = k.matmul(v, generator) / k.where(separated, denominator, 1)
            return k.matmul(row, x), k.all(separated)

        values, separated = k.map(apply_row, k.arange(omega, n=m), count=m)
        return _guard_separation(values, k.all(separated))

    def norm_bound(self):
        m, n = map(int, self.shape)
        omega, lam, u, v = self._generators()
        if not m or not n:
            return k.sum(k.abs(omega[:0]))

        # ||C||₂ ≤ ||C||F ≤ ||U||F ||V||F / minᵢⱼ |ωᵢ − λⱼ|.
        def nearest_to_row(i):
            return -k.max(-k.abs(k.gather(omega, i) - lam))

        nearest = k.map(nearest_to_row, k.arange(omega, n=m), count=m)
        separation = -k.max(-nearest)
        left, right = _vector_length(u), _vector_length(v)
        large, small = k.maximum(left, right), k.where(left >= right, right, left)
        bound = (large / k.where(separation > 0, separation, 1)) * small
        valid = (separation > 0) & k.isfinite(separation) & k.isfinite(bound)
        return k.where(valid, bound, float("inf"))


def cauchy_like(omega, lam, u, v, *properties: Property) -> CauchyLike:
    """Build a matrix from its row nodes, column nodes and displacement generators.

    The node vectors must be disjoint. The generators have one row per corresponding
    node and the same number of columns.
    """
    omega, lam = _array(omega, 1), _array(lam, 1)
    u, v = _array(u, 2), _array(v, 2)
    if u.shape[0] != omega.shape[0] or v.shape[0] != lam.shape[0] or u.shape[1] != v.shape[1]:
        raise ValueError("Cauchy-like generators need one row per node and matching ranks")
    return assume(CauchyLike(omega, lam, u, v), *properties)


def loewner(mu: Array, lam: Array, w: Array, v: Array, *properties: Property) -> Operator:
    """The rank-two displacement matrix (w[i] - v[j]) / (mu[i] - lam[j])."""
    mu, lam, w, v = (_array(x, 1) for x in (mu, lam, w, v))
    if mu.shape != w.shape or lam.shape != v.shape:
        raise ValueError("Loewner values need one entry per corresponding node")
    left = k.concatenate((w[:, None], k.ones((w.shape[0], 1), dtype=w.dtype, like=w)), axis=1)
    right = k.concatenate(
        (k.ones((v.shape[0], 1), dtype=v.dtype, like=v), -k.conj(v[:, None])), axis=1
    )
    return cauchy_like(mu, lam, left, right, *properties)


def _guard_separation(values, separated):
    return (
        guard(values, check(separated))
        if isinstance(values, Value)
        else k.where(separated, values, float("nan"))
    )


@reduction(Diag, proof="Structax.Displacement.cauchy_diagonal", reference=_DISPLACEMENT)
def diagonal_cauchy_like(a: CauchyLike, offset: int) -> Array:
    """Evaluate the displacement formula at the requested pairs of nodes."""
    i, j, count = diagonal(a, offset).span()
    omega, lam, u, v = a._generators()
    denominator = omega[i : i + count] - lam[j : j + count]
    separated = k.ne(denominator, 0)
    values = k.sum(u[i : i + count] * v[j : j + count], axis=1)
    return _guard_separation(values / k.where(separated, denominator, 1), k.all(separated))


@reduction(Trace, proof="Structax.Displacement.cauchy_trace", reference=_DISPLACEMENT)
def trace_cauchy_like(a: CauchyLike) -> Array:
    """Sum the paired entries on the main diagonal."""
    return k.sum(ask(diagonal(a)))


def _toeplitz_coordinates(a):
    dtype = _dtype(a.column, a.row if a.row is not None else a.column)
    column = k.pad(k.astype(a.column, dtype=dtype), after=a.n - a.column.shape[0])
    if a.row is None:
        return column, k.conj(column)
    row = k.pad(k.astype(a.row, dtype=dtype), after=a.n - a.row.shape[0])
    return column, row


def _toeplitz_cauchy_form(a):
    n = a.n
    column, row = _toeplitz_coordinates(a)
    if a.orientation in _TRANSPOSED:
        column, row = k.concatenate((column[:1], row[1:])), column
    if a.orientation in _CONJUGATED:
        column, row = k.conj(column), k.conj(row)

    indices = k.arange(column, n=n)
    dtype = np.promote_types(canonical_dtype(column), np.complex64)
    angles = k.astype(indices, dtype=dtype) * (1j * pi / n)
    phase = k.exp(-angles)
    omega = k.exp(2 * angles)
    lam = k.exp(2 * angles + (1j * pi / n))

    # Backward shifts Z₁ and Z₋₁ leave only the first column and last row.
    first = k.concatenate((column[1:] + k.flip(row[1:]), 2 * column[:1]))
    last = k.pad(row[1:] - k.flip(column[1:]), before=1)
    left = k.concatenate(
        (first[:, None], k.astype(k.eq(indices, n - 1), dtype=dtype)[:, None]), axis=1
    )
    right = k.concatenate(
        (k.astype(k.eq(indices, 0), dtype=dtype)[:, None], k.conj(last)[:, None]), axis=1
    )
    return CauchyLike(omega, lam, k.fft(left), k.fft(phase[:, None] * right)), phase


def toeplitz_to_cauchy_like(a: Toeplitz) -> CauchyLike:
    """Return F T D₀⁻¹ Fᴴ, where D₀[k,k] = exp(−πik/n) and F is the unitary DFT."""
    return _toeplitz_cauchy_form(a)[0]


def _heinig_product(a, middle, phase):
    transform = fourier(a.n)
    return transform.H @ middle @ transform @ diag(phase)


def _general_toeplitz(a):
    return positive_definite not in implied(a.properties)


# A rewrite preserves query dtypes. The solvable form also serves real Toeplitz
# inputs through the planner's conversion back to the query's original dtype.
@rewrite(
    where=lambda a: a.dtype.kind == "c" and _general_toeplitz(a),
    proof="Structax.Displacement.heinig",
    reference=_GKO,
)
def heinig_toeplitz(a: Toeplitz):
    """Express a Toeplitz matrix using the Fourier transform of its displacement."""
    cauchy, phase = _toeplitz_cauchy_form(a)
    yield assume(_heinig_product(a, cauchy, phase), *a.properties)


@reduction(SLogDet, proof="Structax.Displacement.fourier_det")
def slogdet_fourier(a: Fourier) -> tuple[Array, Array]:
    """The unitary Fourier determinant is the phase of its Vandermonde product."""
    n = int(a.n)
    phase = (-1j) ** ((n * (n - 1) // 2 + (n - 1) ** 2) % 4) if n else 1
    if a.orientation in _CONJUGATED:
        phase = phase.conjugate()
    phase_type = working_precision(a)
    _, (_, magnitude_type) = slogdet(a).result(frozenset())
    return k.constant(value=phase, dtype=phase_type), k.constant(value=0, dtype=magnitude_type)


def _fft_size(count):
    return 1 << (count - 1).bit_length()


@cache
def _schur_cost(count):
    if count <= 1:
        return 2
    left = count // 2
    length = _fft_size(count)
    # Two FFTs of coefficient pairs, one of four transfer columns, and two inverse pairs.
    fft = 12 * length * k.Poly.log2(length)
    return _schur_cost(left) + _schur_cost(count - left) + fft + 16 * length + 2 * left


def _schur_work(column):
    count = column.shape[0] - 1
    n = int(count)
    overhead = 20 * column.shape[0]
    if n and n == _fft_size(n):
        levels = k.Poly.log2(count)
        return count * (6 * levels**2 + 23 * levels + 2) + overhead
    return _schur_cost(n) + overhead


def _schur_output(column):
    n = column.shape[0]
    dtype = column.dtype
    return ((n,), dtype), ((n,), np.finfo(dtype).dtype), ((), np.bool_)


@k.kernel(
    result=_schur_output,
    flops=_schur_work,
    memory=lambda column: 112 * column.shape[0],
    kind="factorization",
)
def _generalized_schur(column):
    """Return the last inverse column and prediction variances by Schur doubling."""


@factorization(
    shapes.solvable,
    when=(hermitian, positive_definite),
    verifies=(hermitian, positive_definite),
    proof="Structax.Displacement.generalized_schur",
    reference=_AMMAR_GRAGG,
)
def superfast_toeplitz(a: Toeplitz) -> Operator:
    """Compute the Szegő polynomial and variances by FFT Schur doubling."""
    column, row = _toeplitz_coordinates(a)
    holds = k.eq(k.imag(column[0]), 0)
    if a.row is not None:
        holds = holds & k.all(k.eq(row[1:], k.conj(column[1:])))
    hermitian_status = verify(hermitian, a, holds)
    last, variances, refuted = _generalized_schur(column)
    positive_status = verify(positive_definite, a, k.eq(refuted, False))
    resolved = check(k.all(k.isfinite(variances) & (variances > 0)) & k.all(k.isfinite(last)))
    statuses = hermitian_status, positive_status, resolved
    return ToeplitzLevinson(
        guard(last, *statuses),
        guard(variances, *statuses),
        orientation=a.orientation,
        properties=frozenset((hermitian, positive_definite)),
    )


@dataclass(frozen=True, repr=False, eq=False)
class GKOFactor(Leaf):
    """Pivoted LU stored as the source and the generator rows at each pivot."""

    serializable: ClassVar[bool] = True

    source: CauchyLike
    permutation: Array
    left_pivots: Array
    right_pivots: Array
    pivots: Array

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.source.shape

    @property
    def dtype(self):
        return canonical_dtype(self.pivots)

    def matvec(self, x):
        return self.in_orientation(self.source).matvec(x)

    def norm_bound(self):
        return self.source.norm_bound()


def _gko_output(omega, lam, u, v):
    n = omega.shape[0]
    return ((n,), "index"), (u.shape, u.dtype), (v.shape, v.dtype), ((n,), u.dtype), ((), np.bool_)


@k.kernel(
    result=_gko_output,
    flops=lambda omega, lam, u, v: (12 * u.shape[1] + 34) * omega.shape[0] ** 2,
    memory=lambda omega, lam, u, v: (12 * u.shape[1] + 20) * omega.shape[0],
    kind="factorization",
)
def _gko_elimination(omega, lam, u, v):
    """Generate the pivot rows of the successive GKO Schur complements."""


@k.kernel(
    result=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (rhs.shape, rhs.dtype),
    flops=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (14 * u.shape[1] + 6 * _rhs_width(rhs) + 18) * omega.shape[0] ** 2
    ),
    memory=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (12 * u.shape[1] + 6 * _rhs_width(rhs) + 14) * omega.shape[0]
    ),
)
def _gko_substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed):
    """Solve with the unit triangles reconstructed from the pivot generators."""


def _rhs_width(rhs):
    return rhs.shape[1] if len(rhs.shape) == 2 else 1


def _square_displacement(a):
    return a.shape[0] == a.shape[1] and (not isinstance(a, Toeplitz) or _general_toeplitz(a))


def _gko_factor(a):
    omega, lam, u, v = a._generators()
    order, left, right, pivots, resolved = _gko_elimination(omega, lam, u, v)
    return GKOFactor(a, order, left, right, guard(pivots, check(resolved)))


@factorization(
    shapes.solvable,
    where=_square_displacement,
    proof="Structax.Displacement.gko_lu",
    reference=_GKO,
)
def gko_lu(a: CauchyLike | Toeplitz) -> Operator:
    """Eliminate a Cauchy-like matrix with partial pivoting on its generators."""
    if isinstance(a, Toeplitz):
        cauchy, phase = _toeplitz_cauchy_form(a)
        return _heinig_product(a, _gko_factor(cauchy), phase)
    return _gko_factor(a)


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, GKOFactor),
    proof="Structax.Displacement.gko_solve",
    reference=_GKO,
)
def solve_gko(a: Inverse, vector: Array) -> Array:
    """Substitute in the two implicit triangles and account for the row permutation."""
    factor = a.operand
    omega, lam, u, v = factor.source._generators()
    order = factor.permutation
    omega, u = k.gather(omega, order), k.gather(u, order)
    left, right, pivots = factor.left_pivots, factor.right_pivots, factor.pivots
    if factor.orientation in _CONJUGATED:
        omega, lam, u, v, left, right, pivots = (
            k.conj(x) for x in (omega, lam, u, v, left, right, pivots)
        )
    transposed = factor.orientation in _TRANSPOSED
    dtype = working_dtype(factor.dtype, canonical_dtype(vector))
    rhs = k.astype(vector, dtype=dtype)
    if not transposed:
        rhs = k.gather(rhs, order)
    answer = _gko_substitution(omega, lam, u, v, left, right, pivots, rhs, transposed=transposed)
    return k.scatter_add(answer, order, n=factor.shape[0]) if transposed else answer


@reduction(SLogDet, proof="Structax.Displacement.gko_det", reference=_GKO)
def slogdet_gko(a: GKOFactor) -> tuple[Array, Array]:
    """Multiply the permutation sign and pivot phases, and sum log absolute pivots."""
    pivots = k.conj(a.pivots) if a.orientation in _CONJUGATED else a.pivots
    phase, magnitude = ask(slogdet(diag(pivots)))
    return k.permutation_sign(a.permutation) * phase, magnitude


rules = (
    diagonal_cauchy_like,
    trace_cauchy_like,
    heinig_toeplitz,
    slogdet_fourier,
    superfast_toeplitz,
    gko_lu,
    solve_gko,
    slogdet_gko,
)

register_kinds()
