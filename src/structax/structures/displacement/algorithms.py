"""Displacement transformations and numerical algorithms."""

from functools import cache
from math import pi, sqrt

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype
from ...backends.operations import Operations
from ...ir import guard, require
from ...kernels.declare import composite_kernel
from ...operators import (
    Toeplitz,
    dft,
    diag,
)
from ...properties import implied, positive_definite
from .operators import _CONJUGATED, _TRANSPOSED, CauchyLike, GKOFactor, _dtype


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
    transform = dft(a.n)
    return transform.H @ middle @ transform @ diag(phase)


def _general_toeplitz(a):
    return positive_definite not in implied(a.properties)


@cache
def _jax_jit(function):
    """Reuse the compiled recurrence across calls of the same shape."""
    from jax import jit

    return jit(function, static_argnames=("backend",))


def _fft_size(count):
    return 1 << (count - 1).bit_length()


def _polynomial_fft(ops, polynomials, length):
    columns = tuple(ops.pad(x, after=length - x.shape[0])[:, None] for x in polynomials)
    return ops.fft(ops.concatenate(columns, axis=1))


def _reflect(ops, polynomial):
    return ops.pad(ops.conj(ops.flip(polynomial)), before=1)


def _schur_tail(ops, alpha, beta, left_x, left_y):
    count, half = alpha.shape[0], left_x.shape[0]
    length = _fft_size(count)
    spectrum = _polynomial_fft(
        ops, (left_x, left_y, _reflect(ops, left_x), _reflect(ops, left_y)), length
    )
    x, y, reflected_x, reflected_y = ops.transpose(spectrum)
    a, b = ops.transpose(_polynomial_fft(ops, (alpha, beta), length))
    # Only degrees [half, count) are needed. Aliasing in the cyclic convolution
    # can affect degrees below half, which are discarded.
    tail = ops.fft(
        ops.concatenate(
            ((a * y - b * x)[:, None], (b * reflected_y - a * reflected_x)[:, None]), axis=1
        ),
        inverse=True,
    )[half:count] * sqrt(length)
    if ops.dtype_of(alpha.dtype).kind != "c":
        tail = ops.real(tail)
    # The common scale cancels in α/β and keeps long sequences away from underflow.
    scale = ops.abs(tail[0, 1])
    tail = tail / ops.where(scale > 0, scale, 1)
    return (tail[:, 0], tail[:, 1]), spectrum


def _schur_pair(alpha, beta, *, backend):
    ops = Operations(backend.kernels)
    count = int(alpha.shape[0])
    if count == 1:
        gamma = alpha / beta
        return gamma, ops.ones((1,), dtype=alpha.dtype, like=alpha), ops.abs(gamma)
    half = count // 2
    length = _fft_size(count)
    first = alpha[:half], beta[:half]
    recurse = _jax_jit(_schur_pair) if backend.name == "jax" else _schur_pair
    if backend.name == "jax" and count % 2 == 0:
        from jax.lax import cond

        # Both children have the same size. Trace the child once and call it
        # in order on the original prefix and on the tail it defines.
        zero = ops.zeros((half,), dtype=alpha.dtype, like=alpha)
        dtype = np.promote_types(ops.dtype_of(alpha.dtype), np.complex64)
        empty_spectrum = ops.zeros((length, 4), dtype=dtype, like=alpha)

        def step(left, second):
            inputs, spectrum = cond(
                second,
                lambda: _schur_tail(ops, alpha, beta, *left),
                lambda: (first, empty_spectrum),
            )
            x, y, moduli = recurse(*inputs, backend=backend)
            return (x, y), (spectrum, moduli)

        steps = ops.eq(ops.arange(alpha, n=2), 1)
        (right_x, right_y), (spectra, moduli) = ops.scan(step, (zero, zero), steps)
        spectrum = spectra[1]
        moduli = ops.reshape(moduli, shape=(count,))
    else:
        left_x, left_y, left_moduli = recurse(*first, backend=backend)
        inputs, spectrum = _schur_tail(ops, alpha, beta, left_x, left_y)
        right_x, right_y, right_moduli = recurse(*inputs, backend=backend)
        moduli = ops.concatenate((left_moduli, right_moduli))

    x, y, reflected_x, reflected_y = ops.transpose(spectrum)
    c, d = ops.transpose(_polynomial_fft(ops, (right_x, right_y), length))
    composed = ops.fft(
        ops.concatenate(
            ((reflected_y * c + x * d)[:, None], (reflected_x * c + y * d)[:, None]), axis=1
        ),
        inverse=True,
    )[:count] * sqrt(length)
    if ops.dtype_of(alpha.dtype).kind != "c":
        composed = ops.real(composed)
    return composed[:, 0], composed[:, 1], moduli


def _prefix_products(ops, values):
    n = values.shape[0]
    if n < 2:
        return values
    pairs = n // 2
    odd, even = values[1 : 2 * pairs : 2], values[::2]
    right = _prefix_products(ops, even[:pairs] * odd)
    before = ops.concatenate((ops.ones((1,), dtype=values.dtype, like=values), right))
    left = even * before[: even.shape[0]]
    interleaved = ops.concatenate((left[:pairs, None], right[:, None]), axis=1)
    result = ops.reshape(interleaved, shape=(2 * pairs,))
    return ops.concatenate((result, left[pairs:])) if n % 2 else result


def _schur_factor(column, *, backend):
    ops = Operations(backend.kernels)
    variance = ops.real(column[:1])
    finite_variance = ops.isfinite(variance[0])
    nonpositive = finite_variance & (variance[0] <= 0)
    if column.shape[0] == 1:
        return ops.ones((1,), dtype=column.dtype, like=column), variance, nonpositive
    scale = ops.abs(variance)
    column = column / ops.where((scale > 0) & ops.isfinite(scale), scale, 1)
    recurse = _jax_jit(_schur_pair) if backend.name == "jax" else _schur_pair
    x, y, moduli = recurse(-column[1:], column[:-1], backend=backend)
    last = _reflect(ops, y) + ops.pad(ops.conj(ops.flip(x)), after=1)
    variances = variance * _prefix_products(ops, (1 - moduli) * (1 + moduli))
    # A nonfinite coefficient is a numerical breakdown. A finite first
    # failure of the Schur test refutes positive definiteness.
    count = moduli.shape[0]
    indices = ops.arange(moduli, n=count)
    finite = ops.isfinite(moduli)
    first_bad = -ops.max(ops.where(finite & (moduli < 1), -count, -indices))
    bad = first_bad < count
    finite_failure = bad & ops.gather(finite, ops.where(bad, first_bad, 0))
    refuted = nonpositive | (finite_variance & finite_failure)
    return last, ops.concatenate((variance, variances)), refuted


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


@composite_kernel(
    result=_schur_output,
    flops=_schur_work,
    memory=lambda column: 112 * column.shape[0],
    kind="factorization",
)
def _generalized_schur(column, *, backend):
    """Return the normalized last inverse column, prediction variances, and refutation flag."""
    factor = _jax_jit(_schur_factor) if backend.name == "jax" else _schur_factor
    return factor(column, backend=backend)


def _swap_indices(ops, indices, i, j):
    return ops.where(ops.eq(indices, i), j, ops.where(ops.eq(indices, j), i, indices))


def _maximum_abs(ops, values):
    magnitude = ops.abs(values)
    return ops.max(magnitude) if all(values.shape) else ops.sum(magnitude)


def _eliminate_generators(omega, lam, u, v, *, backend):
    ops = Operations(backend.kernels)
    n = int(omega.shape[0])
    indices = ops.arange(omega, n=n)
    peak = _maximum_abs(ops, u)
    usable = ops.all(ops.isfinite(omega)) & ops.all(ops.isfinite(lam)) & ops.isfinite(peak)
    usable = usable & ops.isfinite(_maximum_abs(ops, v))
    if n == 0:
        return indices, u, v, omega, usable
    real_dtype = ops.real(omega).dtype
    cutoff = 8 * n * np.finfo(ops.dtype_of(real_dtype)).eps
    zero = ops.zeros((), dtype=real_dtype, like=omega)

    def eliminate(state, i):
        nodes, left, right, order, scale, valid = state
        column_node, vk = ops.gather(lam, i), ops.gather(right, i)
        active = indices >= i
        den = ops.where(active, nodes - column_node, 1)
        column = ops.where(active, ops.matmul(left, vk) / den, 0)
        magnitude = ops.abs(column)
        largest = ops.max(magnitude)
        # Break ties by the first active index.
        first = -ops.max(ops.where(active & ops.eq(magnitude, largest), -indices, -n))
        selected = ops.where(first < n, first, i)
        swaps = _swap_indices(ops, indices, i, selected)
        nodes, left, order = (ops.gather(x, swaps) for x in (nodes, left, order))
        uk, row_node = ops.gather(left, i), ops.gather(nodes, i)
        pivot = ops.gather(column, selected)
        scale = ops.maximum(scale, largest)
        resolved = (ops.abs(pivot) > cutoff * scale) & ops.isfinite(pivot)
        safe = ops.where(resolved, pivot, 1)
        below = indices > i
        multipliers = ops.where(below, ops.gather(column, swaps) / safe, 0)
        row_den = ops.where(below, row_node - lam, 1)
        upper = ops.where(below, (ops.matmul(right, uk) / row_den) / safe, 0)
        left = left - multipliers[:, None] * uk
        right = right - upper[:, None] * vk
        growth = ops.maximum(_maximum_abs(ops, left), _maximum_abs(ops, right))
        valid = valid & resolved & ops.isfinite(growth)
        valid = valid & ops.all(ops.isfinite(column)) & ops.all(ops.isfinite(upper))
        return (nodes, left, right, order, scale, valid), (uk, vk, pivot)

    (_, _, _, order, _, valid), (left, right, pivots) = ops.scan(
        eliminate, (omega, u, v, indices, zero, usable), indices
    )
    return order, left, right, pivots, valid


def _gko_output(omega, lam, u, v):
    n = omega.shape[0]
    return ((n,), "index"), (u.shape, u.dtype), (v.shape, v.dtype), ((n,), u.dtype), ((), np.bool_)


@composite_kernel(
    result=_gko_output,
    flops=lambda omega, lam, u, v: (12 * u.shape[1] + 34) * omega.shape[0] ** 2,
    memory=lambda omega, lam, u, v: (12 * u.shape[1] + 20) * omega.shape[0],
    kind="factorization",
)
def _gko_elimination(omega, lam, u, v, *, backend):
    """Generate the pivot rows of the successive GKO Schur complements."""
    eliminate = _jax_jit(_eliminate_generators) if backend.name == "jax" else _eliminate_generators
    return eliminate(omega, lam, u, v, backend=backend)


def _triangular_column(ops, nodes, generators, pivot, active=None):
    node, row, column, value = pivot
    separation = nodes - node
    if active is not None:
        separation = ops.where(active, separation, 1)
    coefficients = (ops.matmul(generators, row) / separation) / value
    if active is not None:
        coefficients = ops.where(active, coefficients, 0)
    return generators - coefficients[:, None] * column, coefficients


def _forward_substitution(ops, nodes, generators, pivots, rhs):
    indices = ops.arange(nodes, n=nodes.shape[0])

    def step(state, inputs):
        generators, rhs = state
        i, *pivot = inputs
        generators, lower = _triangular_column(ops, nodes, generators, pivot, indices > i)
        value = ops.gather(rhs, i)
        return (generators, rhs - lower[:, None] * value), value

    return ops.scan(step, (generators, rhs), (indices, *pivots))[1]


def _back_substitution(nodes, generators, pivots, rhs, *, backend):
    n = int(nodes.shape[0])
    if n == 1:
        return rhs
    half = n // 2
    left = tuple(x[:half] for x in pivots)
    right = tuple(x[half:] for x in pivots)
    trailing_nodes = nodes[half:]
    trailing_generators = generators[half:]
    ops = Operations(backend.kernels)
    recurse = _jax_jit(_back_substitution) if backend.name == "jax" else _back_substitution

    # Generate the right child's Schur generators, then solve its trailing block.
    # Each off-diagonal rectangle is swept twice, without retaining its entries.
    def right_inputs():
        def advance(generators, pivot):
            updated, _ = _triangular_column(ops, trailing_nodes, generators, pivot)
            return updated, pivot[3]

        tail, _ = ops.scan(advance, trailing_generators, left)
        return trailing_nodes, tail, right, rhs[half:]

    def left_inputs(solved):
        def contract(generators, pivot):
            updated, row = _triangular_column(ops, trailing_nodes, generators, pivot)
            return updated, ops.matmul(row, solved)

        _, correction = ops.scan(contract, trailing_generators, left)
        return nodes[:half], generators[:half], left, rhs[:half] - correction

    if backend.name == "jax" and n % 2 == 0:
        from jax.lax import cond

        def step(solved, is_left):
            result = recurse(
                *cond(is_left, lambda: left_inputs(solved), right_inputs), backend=backend
            )
            return result, result

        steps = ops.eq(ops.arange(nodes, n=2), 1)
        _, (trailing, leading) = ops.scan(step, rhs[half:], steps)
    else:
        trailing = recurse(*right_inputs(), backend=backend)
        leading = recurse(*left_inputs(trailing), backend=backend)
    return ops.concatenate((leading, trailing))


@composite_kernel(
    result=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (rhs.shape, rhs.dtype),
    flops=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (14 * u.shape[1] + 6 * _rhs_width(rhs) + 18) * omega.shape[0] ** 2
    ),
    memory=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (12 * u.shape[1] + 6 * _rhs_width(rhs) + 14) * omega.shape[0]
    ),
)
def _gko_substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed, backend):
    """Solve with the unit triangles reconstructed from the pivot generators."""
    if not all(rhs.shape):
        return rhs
    lower = (omega, u, (lam, right, left, pivots))
    upper = (-lam, v, (-omega, left, right, pivots))
    forward, reverse = (upper, lower) if transposed else (lower, upper)
    vector = len(rhs.shape) == 1
    rhs = rhs[:, None] if vector else rhs
    ops = Operations(backend.kernels)
    backward = _jax_jit(_back_substitution) if backend.name == "jax" else _back_substitution
    y = _forward_substitution(ops, *forward, rhs) / pivots[:, None]
    result = backward(*reverse, y, backend=backend)
    return result[:, 0] if vector else result


def _rhs_width(rhs):
    return rhs.shape[1] if len(rhs.shape) == 2 else 1


def _square_displacement(a):
    return a.shape[0] == a.shape[1] and (not isinstance(a, Toeplitz) or _general_toeplitz(a))


def _gko_factor(a):
    omega, lam, u, v = a._generators()
    order, left, right, pivots, resolved = _gko_elimination(omega, lam, u, v)
    return GKOFactor(a, order, left, right, guard(pivots, require(resolved)))
