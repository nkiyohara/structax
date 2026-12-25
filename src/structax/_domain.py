"""Shared numerical helpers for domain computations."""

import numpy as np
from array_api_compat import array_namespace

from .backends import array_dtype, backend_of, canonical_dtype, native_backend_of, query_key
from .operators import dense, identity, kron, kron_sum
from .result import Status


def adjoint(x):
    return x.conj().swapaxes(-1, -2)


def stop_gradient(x):
    return native_backend_of(x).stop_gradient(x)


def sample_key(key, like):
    """Normalize one explicit seed or native generator for a domain sampler."""
    if key is None:
        raise ValueError("sample requires an explicit random key")
    normalized = query_key(key, like)
    if normalized is key:
        normalized = backend_of(like).sample_key(key, like=like)
    canonical_dtype(normalized, key=True)
    return normalized


def eye_like(n, like):
    return array_namespace(like).eye(
        n, dtype=like.dtype, device=native_backend_of(like).device_of(like)
    )


def default_rtol(dtype, scale=1):
    return 64 * scale * np.finfo(canonical_dtype(dtype)).eps


def entry_scale(x, *, axis=None, keepdims=False):
    """Largest absolute real or imaginary component, before any norm or squaring."""
    xp = array_namespace(x)
    if array_dtype(x).kind == "c":
        magnitude = xp.maximum(xp.abs(xp.real(x)), xp.abs(xp.imag(x)))
    else:
        magnitude = xp.abs(x)
    return xp.max(magnitude, axis=axis, keepdims=keepdims)


def pd_status(matrix, *, positive=True):
    """Check Hermiticity and a PD (or PSD) promise on the last two axes."""
    a = stop_gradient(matrix)
    xp = array_namespace(a)
    finite = xp.all(xp.isfinite(a), axis=(-2, -1))
    safe = xp.where(finite[..., None, None], a, eye_like(a.shape[-1], a))
    scale = entry_scale(safe, axis=(-2, -1), keepdims=True)
    safe = safe / xp.where(scale > 0, scale, 1)
    tol = default_rtol(safe.dtype, a.shape[-1])
    hermitian = xp.max(xp.abs(safe - adjoint(safe)), axis=(-2, -1)) <= tol
    least = xp.min(xp.linalg.eigvalsh(safe), axis=-1)
    valid = least > 0 if positive else least >= -tol
    status = xp.where(hermitian & valid, 0, int(Status.VIOLATED))
    if positive:
        status = xp.where(hermitian & valid & (least <= tol), int(Status.UNRESOLVED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED))


def equation_operator(closed, discrete):
    """Row-major Lyapunov or Stein tangent equation on matrix coordinates."""
    axis = dense(closed)
    if discrete:
        return identity(closed.shape[0] ** 2, dtype=canonical_dtype(closed)) - kron(axis.H, axis.T)
    return kron_sum(axis.H, axis.T)


def stability_status(closed, discrete, margin):
    """Certify separation of the spectrum from the stability boundary."""
    xp = array_namespace(closed)
    finite = xp.all(xp.isfinite(closed))
    values = xp.linalg.eigvals(xp.where(finite, closed, xp.zeros_like(closed)))
    gap = 1 - xp.max(xp.abs(values)) if discrete else -xp.max(xp.real(values))
    norm = xp.linalg.vector_norm(closed)
    scale = xp.where(norm > 1, norm, 1)
    threshold = margin + default_rtol(closed.dtype, closed.shape[0]) * scale
    status = xp.where(gap > threshold, 0, int(Status.UNRESOLVED))
    status = xp.where(gap < -threshold, int(Status.VIOLATED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED)), xp.where(finite, gap, float("nan"))


def guard_derivatives(value, valid, sources):
    """Preserve a checked value and connect failures to the original inputs.

    Safe substitutions before a solve can erase the entire numerical path from
    an input. Carry those inputs directly through the derivative boundary so a
    failed output has no apparently finite derivative, even for a zero tangent.
    A zero cotangent on a failed output leaves other outputs independent.
    """
    xp = array_namespace(value)

    def tangent(arguments, directions, result):
        change = directions[0]
        if change is None:
            change = xp.zeros_like(result)
        return xp.where(arguments[1], change, float("nan"))

    def pullback(arguments, result, seed):
        if seed is None:
            return (None,) * len(arguments)
        _, ok, *inputs = arguments
        failed = xp.any(~ok & (seed != 0))
        direct = tuple(
            xp.where(failed, xp.full_like(a, float("nan")), xp.zeros_like(a)) for a in inputs
        )
        return seed, None, *direct

    def second(arguments, result, seeds, directions):
        return (None,) * len(arguments)

    return backend_of(value).implicit(
        lambda x, ok, *inputs: x, jvp=tangent, vjp=pullback, second=second
    )(value, valid, *sources)
