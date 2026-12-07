"""Parallel bidiagonal substitution with a sequential fallback."""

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


def _reduce_rows(multiplier, rhs, safe, tiny):
    """Cyclic reduction (Hockney, JACM 12, 1965) of x[i] = rhs[i] + m[i] x[i-1]."""
    if rhs.shape[0] == 1:
        return rhs, safe[0, 0]

    # Eliminate the even rows in parallel, then recover them from the solved odd rows.
    odd_m = multiplier[1::2]
    even_m = multiplier[::2]
    even_rhs = rhs[::2]
    count = odd_m.shape[0]
    left_m = even_m[:count]
    product = odd_m * left_m
    safe_product = _in_range(product, (odd_m == 0) | (left_m == 0), tiny)
    paired_safe = safe[1::2] & safe[: 2 * count : 2] & safe_product
    odd, valid = _reduce_rows(product, rhs[1::2] + odd_m * even_rhs[:count], paired_safe, tiny)
    if rhs.shape[0] % 2:
        valid = valid & safe[-1, 0]
    even = jnp.concatenate((even_rhs[:1], even_rhs[1:] + even_m[1:] * odd[: even_rhs.shape[0] - 1]))
    paired = jnp.stack((even[:count], odd), axis=1).reshape(2 * count, rhs.shape[1])
    return jnp.concatenate((paired, even[count:])), valid


def _candidate(diagonal, below, rhs):
    """Try reduction and check its range and the original substitution step."""
    precision = jnp.finfo(rhs.dtype)
    # Leave headroom at the normal/subnormal boundary, including for complex products.
    tiny = 4 * precision.tiny
    multiplier = -below / diagonal
    normalized_rhs = rhs / diagonal
    safe = (
        jnp.isfinite(diagonal)
        & (diagonal != 0)
        & jnp.isfinite(below)
        & _in_range(multiplier, below == 0, tiny)
    )
    solution, safe = _reduce_rows(multiplier, normalized_rhs, safe, tiny)

    # Check the unnormalized row arithmetic as well. Scaling by the largest local
    # term allows for cancellation and avoids overflow in the error bound.
    previous_term = below * jnp.concatenate((jnp.zeros_like(solution[:1]), solution[:-1]))
    numerator = rhs - previous_term
    recovered = numerator / diagonal
    scale = jnp.maximum(_magnitude(rhs), _magnitude(previous_term)) / _magnitude(diagonal)
    scale = jnp.maximum(scale, _magnitude(solution))
    agrees = _magnitude(solution - recovered) <= (16 * precision.eps) * scale
    valid = safe & jnp.all(
        _in_range(normalized_rhs, rhs == 0, tiny)
        & jnp.isfinite(solution)
        & jnp.isfinite(recovered)
        & jnp.isfinite(scale)
        & agrees
    )
    return solution, valid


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
        result, safe = _candidate(d, pad(off), v[::-1] if backwards else v)
        return jax.lax.cond(
            safe,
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
