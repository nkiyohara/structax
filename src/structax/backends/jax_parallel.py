"""Parallel width-one Cholesky and substitution with sequential fallbacks."""

from functools import partial

import jax
import jax.numpy as jnp

_MIN_PARALLEL_SIZE = 64
_ORIENTATIONS = ("plain", "transpose", "adjoint", "conjugate")


def _magnitude(x):
    if jnp.iscomplexobj(x):
        return jnp.maximum(jnp.abs(x.real), jnp.abs(x.imag))
    return jnp.abs(x)


def _in_range(value, may_be_zero, tiny):
    return jnp.isfinite(value) & ((_magnitude(value) >= tiny) | (may_be_zero & (value == 0)))


def _amplifies(multiplier):
    """Whether a step x[i] = rhs[i] + m[i] x[i-1] can enlarge an earlier error.

    Reduction rounds and drops other terms than the sequential scan. Without amplification
    a unit error in every row moves no entry by more than the number of rows. With it, an
    error below the rounding of one row can exceed a later entry, although every row holds.
    """
    return jnp.any(jnp.abs(multiplier) > 1)


def _reduce_rows(multiplier, rhs, safe, tiny):
    """Cyclic reduction (Hockney, JACM 12, 1965) of x[i] = rhs[i] + m[i] x[i-1].

    Also report whether every nonzero product of multipliers stayed in range, and whether
    every product stayed finite."""
    if rhs.shape[0] == 1:
        return rhs, safe[0, 0], jnp.all(jnp.isfinite(multiplier))

    # Eliminate the even rows in parallel, then recover them from the solved odd rows.
    odd_m = multiplier[1::2]
    even_m = multiplier[::2]
    even_rhs = rhs[::2]
    count = odd_m.shape[0]
    left_m = even_m[:count]
    product = odd_m * left_m
    safe_product = _in_range(product, (odd_m == 0) | (left_m == 0), tiny)
    paired_safe = safe[1::2] & safe[: 2 * count : 2] & safe_product
    odd, valid, finite = _reduce_rows(
        product, rhs[1::2] + odd_m * even_rhs[:count], paired_safe, tiny
    )
    finite = finite & jnp.all(jnp.isfinite(multiplier))
    if rhs.shape[0] % 2:
        valid = valid & safe[-1, 0]
    even = jnp.concatenate((even_rhs[:1], even_rhs[1:] + even_m[1:] * odd[: even_rhs.shape[0] - 1]))
    paired = jnp.stack((even[:count], odd), axis=1).reshape(2 * count, rhs.shape[1])
    return jnp.concatenate((paired, even[count:])), valid, finite


def _candidate(diagonal, below, rhs):
    """Try reduction and check its range and the original substitution step.

    Return the solution with two independent verdicts. The first requires every product of
    multipliers to stay in range. In a decaying recurrence those products vanish, although
    the terms they drop are far below the rounding of the solution. The second verdict lets
    products underflow, but never overflow, if each original row holds and no term of these
    rows is itself lost.

    The row check alone is not enough. An error after a cancellation fits the tolerance of
    its row, and a later multiplier can amplify it, so the second verdict refuses every
    amplifying recurrence. A level then drops less than 8 tiny max|x| from a row, which all
    levels and rows add up. That must stay below the rounding of each row.
    """
    precision = jnp.finfo(rhs.dtype)
    # Leave headroom at the normal/subnormal boundary, including for complex products.
    tiny = 4 * precision.tiny
    multiplier = -below / diagonal
    normalized_rhs = rhs / diagonal
    entries = (
        jnp.isfinite(diagonal)
        & (diagonal != 0)
        & jnp.isfinite(below)
        & _in_range(multiplier, below == 0, tiny)
    )
    size = rhs.shape[0]
    solution, safe, finite = _reduce_rows(multiplier, normalized_rhs, entries, tiny)

    # Check the unnormalized row arithmetic as well. Scaling by the largest local
    # term allows for cancellation and avoids overflow in the error bound.
    previous = jnp.concatenate((jnp.zeros_like(solution[:1]), solution[:-1]))
    previous_term = below * previous
    numerator = rhs - previous_term
    recovered = numerator / diagonal
    scale = jnp.maximum(_magnitude(rhs), _magnitude(previous_term)) / _magnitude(diagonal)
    scale = jnp.maximum(scale, _magnitude(solution))
    agrees = _magnitude(solution - recovered) <= (16 * precision.eps) * scale
    valid = jnp.all(
        _in_range(normalized_rhs, rhs == 0, tiny)
        & jnp.isfinite(solution)
        & jnp.isfinite(recovered)
        & jnp.isfinite(scale)
        & agrees
    )
    observed = jnp.all(entries) & jnp.all(
        _in_range(previous_term, (below == 0) | (previous == 0), tiny)
    )
    # An entry before the first nonzero one of the right-hand side is exactly zero.
    nonzero = rhs != 0
    first = jnp.where(jnp.any(nonzero, axis=0), jnp.argmax(nonzero, axis=0), size)
    exact = jnp.arange(size)[:, None] < first
    dropped = 2 * size.bit_length() * tiny * size
    largest = jnp.max(_magnitude(solution), axis=0, initial=0)
    negligible = jnp.all(exact | (dropped * (1 + largest) <= precision.eps * scale))
    certified = finite & observed & negligible & ~_amplifies(multiplier)
    return solution, valid & safe, valid & certified


def _on_cpu(x):
    if not isinstance(x, jax.core.Tracer):
        devices = getattr(x, "devices", None)
        if callable(devices):
            placed = devices()
            if placed:
                return all(device.platform == "cpu" for device in placed)
    return jax.default_backend() == "cpu"


def banded_substitution(reference, factor, b, *, width, orientation="plain"):
    """Use cyclic reduction at depth O(log n) and work O(n) per right-hand side
    on accelerators; keep the lower-work sequential scan on CPU."""
    if (
        width != 1
        or b.ndim not in (1, 2)
        or b.shape[0] < _MIN_PARALLEL_SIZE
        or factor.shape != (2, b.shape[0])
        or orientation not in _ORIENTATIONS
        or _on_cpu(factor)
    ):
        return reference(factor, b, width=width, orientation=orientation)

    if orientation in ("adjoint", "conjugate"):
        factor = jnp.conj(factor)
    transpose = orientation in ("transpose", "adjoint")
    rhs = b[:, None] if b.ndim == 1 else b
    diagonal = factor[0, :, None]
    off_diagonal = factor[1, :-1, None]

    def pad(x):
        return jnp.concatenate((jnp.zeros_like(x[:1]), x))

    def matvec(x):
        off = off_diagonal * (x[1:] if transpose else x[:-1])
        zero = jnp.zeros_like(off[:1])
        return diagonal * x + jnp.concatenate((off, zero) if transpose else (zero, off))

    def solve(v, backwards):
        d, off = (diagonal[::-1], off_diagonal[::-1]) if backwards else (diagonal, off_diagonal)
        result, in_range, certified = _candidate(d, pad(off), v[::-1] if backwards else v)
        return jax.lax.cond(
            in_range | certified,
            lambda: result[::-1] if backwards else result,
            lambda: reference(
                factor, v, width=1, orientation="transpose" if backwards else "plain"
            ),
        )

    # Differentiate the triangular equation, including when the trial reduction
    # fails. A rejected trial can contain infinities even when substitution succeeds.
    result = jax.lax.custom_linear_solve(
        matvec, rhs, lambda _, v: solve(v, transpose), lambda _, v: solve(v, not transpose)
    )
    return result[:, 0] if b.ndim == 1 else result


def _reduce_pivots(a, b, c):
    """Cyclic reduction of q[i] = a[i] - b[i] / (q[i-1] + c[i]), where b[0] = 0.

    Two steps compose to a step of the same form. Each divisor s is a Schur complement of
    the matrix, so that it is positive for a positive definite one."""
    if a.shape[0] == 1:
        return a
    count = a.shape[0] // 2
    a1, b1, c1 = (x[: 2 * count : 2] for x in (a, b, c))
    a2, b2, c2 = (x[1::2] for x in (a, b, c))
    s = a1 + c2
    into, out = b1 / s, b2 / s
    odd = _reduce_pivots(a2 - out, out * into, c1 - into)
    rest = a[2::2].shape[0]
    even = jnp.concatenate((a[:1], a[2::2] - b[2::2] / (odd[:rest] + c[2::2])))
    paired = jnp.stack((even[:count], odd), axis=1).reshape(2 * count)
    return jnp.concatenate((paired, even[count:]))


def _after_first(x):
    return jnp.concatenate((jnp.zeros_like(x[:1]), x))


def _cholesky_candidate(bands):
    """Try cyclic reduction for the pivots, then check the original Cholesky recurrence.

    The pivots of D^(-1/2) A D^(-1/2), with D = diag(A), lie in (0, 1] and satisfy
    q[i] = 1 - r[i] / q[i-1]. One Newton step removes the error that the reduction gathers
    over an ill-conditioned matrix.

    The step also bounds how far rounding can move a pivot. Let h[i] = r[i] / q[i-1]² and
    g[i] = 1 + (1 + t) h[i] g[i-1]. If e g[i] <= q[i] t / (1 + t) in every row, induction
    shows that errors of at most e per row move q[i] by at most e g[i]. Then every pivot of
    the sequential recurrence is positive too. Otherwise, as for an indefinite or a nearly
    singular matrix, or if h amplifies an error, the sequential recurrence decides.

    The realized pivots must be normal numbers, and the diagonal so large that the
    tolerance of its row check is one. Otherwise a flushed pivot or residual could pass.
    """
    precision = jnp.finfo(bands.dtype)
    tiny, tolerance = 4 * precision.tiny, 8 * precision.eps
    diagonal, off = bands[0].real, bands[1, :-1]
    ratio = _after_first(jnp.abs(off / diagonal[:-1]) * jnp.abs(off / diagonal[1:]))
    one = jnp.ones_like(diagonal)
    trial = _reduce_pivots(one, ratio, jnp.zeros_like(one))

    before = jnp.concatenate((one[:1], trial[:-1]))
    quotient = ratio / before
    sources = jnp.stack((1 - quotient - trial, one), axis=1)
    slope = quotient / before
    # A contraction leaves room for a large t. Otherwise (1 + t)^n must stay bounded.
    slack = jnp.maximum((1 - jnp.max(slope)) / 2, 1 / slope.shape[0])
    steady = ~_amplifies(slope)
    slope = jnp.stack((slope, (1 + slack) * slope), axis=1)
    corrected, _, finite = _reduce_rows(slope, sources, jnp.isfinite(slope), tiny)
    # Without a barrier XLA fuses the recovery stages into each of the checks below and
    # evaluates them again, at four times the cost on a GPU.
    correction, growth = jax.lax.optimization_barrier(corrected).T
    scaled = trial + correction
    # The tolerance of the row check and the rounding of one sequential step.
    error = 2 * tolerance * growth

    pivot = diagonal * scaled
    root = jnp.sqrt(pivot)
    below = off / root[:-1]
    recovered = diagonal - _after_first(jnp.abs(below) ** 2)
    valid = (
        finite
        & steady
        & jnp.all(jnp.isfinite(bands[0]) & (bands[0].imag == 0))
        & jnp.all(tolerance * diagonal >= tiny)
        & jnp.all(jnp.isfinite(root) & (root > 0) & (pivot >= tiny))
        & jnp.all(jnp.isfinite(off) & _in_range(below, off == 0, tiny))
        & jnp.all(error < scaled * (slack / (1 + slack)))
        & jnp.all(jnp.abs(pivot - recovered) <= tolerance * diagonal)
    )
    return jnp.stack((root.astype(bands.dtype), jnp.pad(below, (0, 1)))), valid


def _tangent_slope(factor):
    """The coefficient w[i] / l[i-1] of the tangent and the square of its modulus."""
    ratio = factor[1, :-1] / factor[0, :-1].real
    return ratio, jnp.abs(ratio) ** 2


def _tangent_in_range(factor):
    """Whether no nonzero coefficient of the tangent is lost or amplifies an error. A large
    direction can make the term of a vanished coefficient matter."""
    absent = factor[1, :-1] == 0
    tiny = 4 * jnp.finfo(factor.dtype).tiny
    ratio, slope = _tangent_slope(factor)
    kept = _in_range(ratio, absent, tiny) & _in_range(slope, absent, tiny)
    return jnp.all(kept) & ~_amplifies(slope)


def _cholesky_tangent(substitute, factor, direction):
    """Differentiate l[i]² = a[i] - |w[i]|² and w[i] = b[i] / l[i-1] along the bands.

    The unknowns are y[i] = 2 l[i] l'[i], so that terms which cancel meet before the division
    by a small pivot. That division could overflow for each of them."""
    root, below = factor[0].real, factor[1, :-1]
    diagonal, off = direction
    ratio, slope = _tangent_slope(factor)
    moved = off / root[:-1]
    source = diagonal - _after_first(2 * (jnp.conj(below) * moved).real)
    step = jnp.stack((jnp.ones_like(root), jnp.pad(-slope, (0, 1))))
    change = substitute(step, source, width=1) / (2 * root)
    return change, moved - ratio * change[:-1]


def _solve_cholesky_tangent(sequential, substitute, bands, factor, direction):
    """Solve A' = L' L^H + L L'^H for L' in parallel, or by the scan if that overflows.

    Overflow depends on the direction. As a linear solve the choice stays differentiable,
    and the transposed solve makes its own."""
    fixed_bands, fixed = jax.lax.stop_gradient((bands, factor))

    def pack(diagonal, off):
        return jnp.stack((diagonal.astype(bands.dtype), jnp.pad(off, (0, 1))))

    def matvec(tangent):
        change, lower = tangent
        root, below = factor[0].real, factor[1, :-1]
        diagonal = 2 * root * change + _after_first(2 * (jnp.conj(below) * lower).real)
        return diagonal, lower * root[:-1] + below * change[:-1]

    def parallel(direction):
        return _cholesky_tangent(substitute, fixed, direction)

    def scan(direction):
        tangent = jax.jvp(sequential, (fixed_bands,), (pack(*direction),))[1]
        return tangent[0].real, tangent[1, :-1]

    def solve(method, fallback, direction):
        result = method(direction)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(part)) for part in result]))
        return jax.lax.cond(finite, lambda: result, lambda: fallback(direction))

    def transposed(method, like):
        return lambda cotangent: jax.linear_transpose(method, like)(cotangent)[0]

    return pack(
        *jax.lax.custom_linear_solve(
            matvec,
            (direction[0].real, direction[1, :-1]),
            lambda _, v: solve(parallel, scan, v),
            lambda _, v: solve(transposed(parallel, v), transposed(scan, v), v),
        )
    )


def banded_cholesky(reference, substitute, bands, *, width):
    """Use cyclic reduction at depth O(log n) and work O(n) for a tridiagonal matrix on
    accelerators; keep the sequential scan on CPU, for other widths and for any matrix
    whose pivots are not clearly positive."""
    if (
        width != 1
        or bands.ndim != 2
        or bands.shape[0] != 2
        or bands.shape[1] < _MIN_PARALLEL_SIZE
        or _on_cpu(bands)
    ):
        return reference(bands, width=width)
    sequential = partial(reference, width=1)

    @jax.custom_jvp
    def factorize(bands):
        factor, valid = _cholesky_candidate(bands)
        return jax.lax.cond(valid, lambda: factor, lambda: sequential(bands))

    @factorize.defjvp
    def derivative(primals, tangents):
        # A rejected trial can contain infinities, so only the recurrence is differentiated.
        (bands,), (direction,) = primals, tangents
        factor = factorize(bands)
        fixed, valid = _cholesky_candidate(jax.lax.stop_gradient(bands))
        return factor, jax.lax.cond(
            valid & _tangent_in_range(fixed),
            lambda: _solve_cholesky_tangent(sequential, substitute, bands, factor, direction),
            lambda: jax.jvp(sequential, (bands,), (direction,))[1],
        )

    return factorize(bands)


def _dplr_action(a, u, v, x):
    return a[..., :, None] * x + u @ (v @ x)


def _dplr_reduce(a, u, v, rhs):
    """Eliminate even rows, retaining exact low-rank factors at every level."""
    if rhs.shape[0] == 1:
        return rhs, jnp.all(jnp.isfinite(rhs))
    count = rhs.shape[0] // 2
    a1, u1, v1, c1 = (x[: 2 * count : 2] for x in (a, u, v, rhs))
    a2, u2, v2, c2 = (x[1::2] for x in (a, u, v, rhs))
    product = a2 * a1
    left = jnp.concatenate((_dplr_action(a2, u2, v2, u1), u2), axis=2)
    right = jnp.concatenate((v1, v2 * a1[:, None, :]), axis=1)
    source = c2 + _dplr_action(a2, u2, v2, c1)
    odd, valid = _dplr_reduce(product, left, right, source)
    # A normal nonzero diagonal product must not disappear during reassociation.
    tiny = 4 * jnp.finfo(rhs.dtype).tiny
    valid &= jnp.all(_in_range(product, (a1 == 0) | (a2 == 0), tiny))
    valid &= jnp.all(jnp.isfinite(left)) & jnp.all(jnp.isfinite(right))
    even = jnp.concatenate(
        (rhs[:1], rhs[2::2] + _dplr_action(a[2::2], u[2::2], v[2::2], odd[: rhs[2::2].shape[0]]))
    )
    paired = jnp.stack((even[:count], odd), axis=1).reshape(2 * count, *rhs.shape[1:])
    return jnp.concatenate((paired, even[count:])), valid


def _structured_candidate(diagonal, off, u, v, rhs):
    multiplier = -off / diagonal
    left = -u / diagonal[:, :, None]
    source = rhs / diagonal[:, :, None]
    result, valid = _dplr_reduce(multiplier, left, v, source)
    previous = jnp.concatenate((jnp.zeros_like(result[:1]), result[:-1]))
    incoming = _dplr_action(off, u, v, previous)
    recovered = (rhs - incoming) / diagonal[:, :, None]
    scale = jnp.maximum(_magnitude(rhs), _magnitude(incoming)) / _magnitude(diagonal[:, :, None])
    scale = jnp.maximum(scale, _magnitude(result))
    eps = jnp.finfo(rhs.dtype).eps
    valid &= jnp.all(
        jnp.isfinite(result)
        & jnp.isfinite(recovered)
        & jnp.isfinite(scale)
        & (_magnitude(result - recovered) <= 32 * eps * scale)
    )
    tiny = 4 * jnp.finfo(rhs.dtype).tiny
    valid &= jnp.all(_in_range(source, rhs == 0, tiny))
    valid &= jnp.all(_in_range(multiplier, off == 0, tiny))
    valid &= jnp.all(_in_range(left, u == 0, tiny))
    return result, valid


def structured_bidiagonal_scan(sequential, step, state, *arrays):
    """Try exact structured cyclic reduction on accelerators, then verify each row."""
    if arrays[0].shape[0] < _MIN_PARALLEL_SIZE or _on_cpu(arrays[0]):
        return sequential(step, state, *arrays)
    result, valid = _structured_candidate(*arrays)

    def parallel():
        return result[-1], result, jnp.zeros((result.shape[0],), dtype=jnp.int32)

    return jax.lax.cond(valid, parallel, lambda: sequential(step, state, *arrays))
