"""Displacement generators for Cauchy-like and Toeplitz matrices."""

import sys
from dataclasses import dataclass
from functools import cache
from math import pi, sqrt
from typing import ClassVar

import numpy as np

from . import kernels as k
from .backends import by_name, canonical_dtype, register_kinds, working_dtype
from .checks import tolerance
from .errors import Unsupported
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

    def conj(self):
        """Conjugate the entries."""
        return self.T.H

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


def _polynomial_fft(polynomials, length):
    columns = tuple(k.pad(x, after=length - x.shape[0])[:, None] for x in polynomials)
    return k.fft(k.concatenate(columns, axis=1))


def _reflect(polynomial):
    return k.pad(k.conj(k.flip(polynomial)), before=1)


def _schur_tail(alpha, beta, left_x, left_y):
    count, half = alpha.shape[0], left_x.shape[0]
    length = _fft_size(count)
    spectrum = _polynomial_fft((left_x, left_y, _reflect(left_x), _reflect(left_y)), length)
    x, y, reflected_x, reflected_y = k.transpose(spectrum)
    a, b = k.transpose(_polynomial_fft((alpha, beta), length))
    # Only degrees [half, count) are needed. Aliasing in the cyclic convolution
    # can affect degrees below half, which are discarded.
    tail = k.fft(
        k.concatenate(
            ((a * y - b * x)[:, None], (b * reflected_y - a * reflected_x)[:, None]), axis=1
        ),
        inverse=True,
    )[half:count] * sqrt(length)
    if canonical_dtype(alpha).kind != "c":
        tail = k.real(tail)
    # The common scale cancels in α/β and keeps long sequences away from underflow.
    scale = k.abs(tail[0, 1])
    tail = tail / k.where(scale > 0, scale, 1)
    return (tail[:, 0], tail[:, 1]), spectrum


def _schur_pair(alpha, beta, *, recurse, scan, cond):
    count = int(alpha.shape[0])
    if count == 1:
        gamma = alpha / beta
        return gamma, k.ones((1,), dtype=alpha.dtype, like=alpha), k.abs(gamma)
    half = count // 2
    length = _fft_size(count)
    first = alpha[:half], beta[:half]
    if cond is not None and count % 2 == 0:
        # Both children have the same size. Trace the child once and call it
        # in order on the original prefix and on the tail it defines.
        zero = k.zeros((half,), dtype=alpha.dtype, like=alpha)
        dtype = np.promote_types(canonical_dtype(alpha), np.complex64)
        empty_spectrum = k.zeros((length, 4), dtype=dtype, like=alpha)

        def step(left, second):
            inputs, spectrum = cond(
                second, lambda: _schur_tail(alpha, beta, *left), lambda: (first, empty_spectrum)
            )
            x, y, moduli = recurse(*inputs)
            return (x, y), (spectrum, moduli)

        steps = k.eq(k.arange(alpha, n=2), 1)
        (right_x, right_y), (spectra, moduli) = scan(step, (zero, zero), steps)
        spectrum = spectra[1]
        moduli = k.reshape(moduli, shape=(count,))
    else:
        left_x, left_y, left_moduli = recurse(*first)
        inputs, spectrum = _schur_tail(alpha, beta, left_x, left_y)
        right_x, right_y, right_moduli = recurse(*inputs)
        moduli = k.concatenate((left_moduli, right_moduli))

    x, y, reflected_x, reflected_y = k.transpose(spectrum)
    c, d = k.transpose(_polynomial_fft((right_x, right_y), length))
    composed = k.fft(
        k.concatenate(
            ((reflected_y * c + x * d)[:, None], (reflected_x * c + y * d)[:, None]), axis=1
        ),
        inverse=True,
    )[:count] * sqrt(length)
    if canonical_dtype(alpha).kind != "c":
        composed = k.real(composed)
    return composed[:, 0], composed[:, 1], moduli


def _prefix_products(values):
    n = values.shape[0]
    if n < 2:
        return values
    pairs = n // 2
    odd, even = values[1 : 2 * pairs : 2], values[::2]
    right = _prefix_products(even[:pairs] * odd)
    before = k.concatenate((k.ones((1,), dtype=values.dtype, like=values), right))
    left = even * before[: even.shape[0]]
    interleaved = k.concatenate((left[:pairs, None], right[:, None]), axis=1)
    result = k.reshape(interleaved, shape=(2 * pairs,))
    return k.concatenate((result, left[pairs:])) if n % 2 else result


def _run_schur(column, *, recurse):
    variance = k.real(column[:1])
    finite_variance = k.isfinite(variance[0])
    nonpositive = finite_variance & (variance[0] <= 0)
    if column.shape[0] == 1:
        return k.ones((1,), dtype=column.dtype, like=column), variance, nonpositive
    scale = k.abs(variance)
    column = column / k.where((scale > 0) & k.isfinite(scale), scale, 1)
    x, y, moduli = recurse(-column[1:], column[:-1])
    last = _reflect(y) + k.pad(k.conj(k.flip(x)), after=1)
    variances = variance * _prefix_products((1 - moduli) * (1 + moduli))
    # A nonfinite coefficient is a numerical breakdown. A finite first
    # failure of the Schur test refutes positive definiteness.
    count = moduli.shape[0]
    indices = k.arange(moduli, n=count)
    finite = k.isfinite(moduli)
    first_bad = -k.max(k.where(finite & (moduli < 1), -count, -indices))
    bad = first_bad < count
    finite_failure = bad & k.gather(finite, k.where(bad, first_bad, 0))
    refuted = nonpositive | (finite_variance & finite_failure)
    return last, k.concatenate((variance, variances)), refuted


@factorization(
    shapes.solvable,
    when=(hermitian, positive_definite),
    where=lambda a: _register_torch(),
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


def _swap_indices(indices, i, j):
    return k.where(k.eq(indices, i), j, k.where(k.eq(indices, j), i, indices))


def _maximum_abs(values):
    magnitude = k.abs(values)
    return k.max(magnitude) if all(values.shape) else k.sum(magnitude)


def _run_gko(omega, lam, u, v, *, scan):
    n = int(omega.shape[0])
    indices = k.arange(omega, n=n)
    peak = _maximum_abs(u)
    usable = k.all(k.isfinite(omega)) & k.all(k.isfinite(lam)) & k.isfinite(peak)
    usable = usable & k.isfinite(_maximum_abs(v))
    if n == 0:
        return indices, u, v, omega, usable
    real_dtype = canonical_dtype(k.real(omega))
    cutoff = tolerance(n, real_dtype)
    zero = k.zeros((), dtype=real_dtype, like=omega)

    def eliminate(state, i):
        nodes, left, right, order, scale, valid = state
        column_node, vk = k.gather(lam, i), k.gather(right, i)
        active = indices >= i
        den = k.where(active, nodes - column_node, 1)
        column = k.where(active, k.matmul(left, vk) / den, 0)
        magnitude = k.abs(column)
        largest = k.max(magnitude)
        # Break ties by the first active index.
        first = -k.max(k.where(active & k.eq(magnitude, largest), -indices, -n))
        selected = k.where(first < n, first, i)
        swaps = _swap_indices(indices, i, selected)
        nodes, left, order = (k.gather(x, swaps) for x in (nodes, left, order))
        uk, row_node = k.gather(left, i), k.gather(nodes, i)
        pivot = k.gather(column, selected)
        scale = k.maximum(scale, largest)
        resolved = (k.abs(pivot) > cutoff * scale) & k.isfinite(pivot)
        safe = k.where(resolved, pivot, 1)
        below = indices > i
        multipliers = k.where(below, k.gather(column, swaps) / safe, 0)
        row_den = k.where(below, row_node - lam, 1)
        upper = k.where(below, (k.matmul(right, uk) / row_den) / safe, 0)
        left = left - multipliers[:, None] * uk
        right = right - upper[:, None] * vk
        growth = k.maximum(_maximum_abs(left), _maximum_abs(right))
        valid = valid & resolved & k.isfinite(growth)
        valid = valid & k.all(k.isfinite(column)) & k.all(k.isfinite(upper))
        return (nodes, left, right, order, scale, valid), (uk, vk, pivot)

    (_, _, _, order, _, valid), (left, right, pivots) = scan(
        eliminate, (omega, u, v, indices, zero, usable), indices
    )
    return order, left, right, pivots, valid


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


def _triangular_column(nodes, generators, pivot, active=None):
    node, row, column, value = pivot
    separation = nodes - node
    if active is not None:
        separation = k.where(active, separation, 1)
    coefficients = (k.matmul(generators, row) / separation) / value
    if active is not None:
        coefficients = k.where(active, coefficients, 0)
    return generators - coefficients[:, None] * column, coefficients


def _forward_substitution(nodes, generators, pivots, rhs, *, scan):
    indices = k.arange(nodes, n=nodes.shape[0])

    def step(state, inputs):
        generators, rhs = state
        i, *pivot = inputs
        generators, lower = _triangular_column(nodes, generators, pivot, indices > i)
        value = k.gather(rhs, i)
        return (generators, rhs - lower[:, None] * value), value

    return scan(step, (generators, rhs), (indices, *pivots))[1]


def _back_substitution(nodes, generators, pivots, rhs, *, scan, cond, recurse):
    n = int(nodes.shape[0])
    if n == 1:
        return rhs
    half = n // 2
    left = tuple(x[:half] for x in pivots)
    right = tuple(x[half:] for x in pivots)
    trailing_nodes = nodes[half:]
    trailing_generators = generators[half:]

    # Generate the right child's Schur generators, then solve its trailing block.
    # Each off-diagonal rectangle is swept twice, without retaining its entries.
    def right_inputs():
        def advance(generators, pivot):
            updated, _ = _triangular_column(trailing_nodes, generators, pivot)
            return updated, pivot[3]

        tail, _ = scan(advance, trailing_generators, left)
        return trailing_nodes, tail, right, rhs[half:]

    def left_inputs(solved):
        def contract(generators, pivot):
            updated, row = _triangular_column(trailing_nodes, generators, pivot)
            return updated, k.matmul(row, solved)

        _, correction = scan(contract, trailing_generators, left)
        return nodes[:half], generators[:half], left, rhs[:half] - correction

    if cond is not None and n % 2 == 0:

        def step(solved, is_left):
            result = recurse(*cond(is_left, lambda: left_inputs(solved), right_inputs))
            return result, result

        steps = k.eq(k.arange(nodes, n=2), 1)
        _, (trailing, leading) = scan(step, rhs[half:], steps)
    else:
        trailing = recurse(*right_inputs())
        leading = recurse(*left_inputs(trailing))
    return k.concatenate((leading, trailing))


def _run_substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed, scan, backward):
    if not all(rhs.shape):
        return rhs
    lower = (omega, u, (lam, right, left, pivots))
    upper = (-lam, v, (-omega, left, right, pivots))
    forward, reverse = (upper, lower) if transposed else (lower, upper)
    vector = len(rhs.shape) == 1
    rhs = rhs[:, None] if vector else rhs
    y = _forward_substitution(*forward, rhs, scan=scan) / pivots[:, None]
    result = backward(*reverse, y)
    return result[:, 0] if vector else result


def _square_displacement(a):
    return (
        a.shape[0] == a.shape[1]
        and (not isinstance(a, Toeplitz) or _general_toeplitz(a))
        and _register_torch()
    )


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
    where=lambda a: isinstance(a.operand, GKOFactor) and _register_torch(),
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


def _numpy_scan(step, state, inputs, *, reverse=False):
    def first_length(tree):
        if isinstance(tree, (tuple, list)):
            for part in tree:
                length = first_length(part)
                if length is not None:
                    return length
            return None
        return len(tree)

    def slice_at(tree, index):
        if isinstance(tree, tuple):
            return tuple(slice_at(part, index) for part in tree)
        if isinstance(tree, list):
            return [slice_at(part, index) for part in tree]
        return tree[index]

    def stack_trees(items):
        sample = items[0]
        if isinstance(sample, tuple):
            return tuple(stack_trees([item[j] for item in items]) for j in range(len(sample)))
        if isinstance(sample, list):
            return [stack_trees([item[j] for item in items]) for j in range(len(sample))]
        return np.stack(items, axis=0)

    n = first_length(inputs) or 0
    order = range(n - 1, -1, -1) if reverse else range(n)
    outputs = []
    for i in order:
        state, item = step(state, slice_at(inputs, i))
        outputs.append(item)
    if reverse:
        outputs.reverse()
    return state, (stack_trees(outputs) if outputs else ())


def _register_kernels(name):
    backend = by_name(name)
    if _generalized_schur.__name__ in backend.kernels:
        return
    if name == "jax":
        from jax import jit
        from jax.lax import cond, scan
    elif name == "numpy":
        scan = _numpy_scan
        cond = None

        def jit(function):
            return function
    else:
        from .backends.torch_loops import scan

        cond = None

        def jit(function):
            return function

    @jit
    def schur_pair(alpha, beta):
        return _schur_pair(alpha, beta, recurse=schur_pair, scan=scan, cond=cond)

    @jit
    def backward(nodes, generators, pivots, rhs):
        return _back_substitution(
            nodes, generators, pivots, rhs, scan=scan, cond=cond, recurse=backward
        )

    def schur(column):
        return _run_schur(column, recurse=schur_pair)

    def elimination(omega, lam, u, v):
        return _run_gko(omega, lam, u, v, scan=scan)

    def substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed):
        return _run_substitution(
            omega,
            lam,
            u,
            v,
            left,
            right,
            pivots,
            rhs,
            transposed=transposed,
            scan=scan,
            backward=backward,
        )

    # The local kernels dispatch only the loop control. All array algebra uses kernels.
    backend.kernels.setdefault(_gko_elimination.__name__, jit(elimination))
    backend.kernels.setdefault(_gko_substitution.__name__, substitution)
    backend.kernels.setdefault(_generalized_schur.__name__, jit(schur))


def _register_torch():
    # The planner's active backend is loaded before it inspects a rule.
    if "torch" in sys.modules:
        _register_kernels("torch")
    if "structax.backends.numpy" in sys.modules:
        _register_kernels("numpy")
    return True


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
try:
    _register_kernels("jax")
except Unsupported:
    pass
