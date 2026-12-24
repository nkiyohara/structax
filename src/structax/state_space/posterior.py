"""Block-tridiagonal posterior moments and their linearization."""

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from ..api import results as execute_results
from ..backends import backend_of
from ..families.block_banded import block_tridiagonal, inverse_blocks
from ..families.lti_state_space.algorithms import time_scan
from ..properties import positive_definite
from ..queries import logdet, solve
from ._numerics import _mv


def _posterior_tangent(args, directions, result):
    """Differentiate block inverse identities in O(T d^3), never a factorization.

    E[t] is the inverse forward Schur complement and G[t] its conditional
    transfer. Recover them from selected covariance blocks. Differentiate
    E = S^-1 by dE = -E dS E, then the backward covariance recurrence.
    The transpose of these two recurrences also has linear work and storage.
    """
    diagonal, lower, linear = args
    dd, dl, db = directions
    mean, cov, cross = result[:3]
    xp = array_namespace(diagonal)
    n = diagonal.shape[0]
    if n == 1:
        dc = -cov @ dd @ cov
        dm = _mv(cov, db - _mv(dd, mean))
        return dm, dc, cross, xp.real(xp.sum(cov * dd.swapaxes(-1, -2)))
    gain = _adjoint(xp.linalg.solve(cov[1:], _adjoint(cross)))
    conditional = xp.concat((cov[:-1] - gain @ _adjoint(cross), cov[-1:]), axis=0)

    def forward(previous, row):
        e, ep, below, de, dli = row
        change = (
            de
            - dli @ ep @ _adjoint(below)
            - below @ previous @ _adjoint(below)
            - below @ ep @ _adjoint(dli)
        )
        value = -e @ change @ e
        return value, value

    first = -conditional[0] @ dd[0] @ conditional[0]
    _, tail = time_scan(forward, first, (conditional[1:], conditional[:-1], lower, dd[1:], dl))
    de = xp.concat((first[None], tail), axis=0)
    dg = -de[:-1] @ _adjoint(lower) - conditional[:-1] @ _adjoint(dl)

    def backward(next_change, row):
        e, g, dgi, c = row
        value = e + dgi @ c @ _adjoint(g) + g @ next_change @ _adjoint(g) + g @ c @ _adjoint(dgi)
        return value, value

    _, head = time_scan(backward, de[-1], (de[:-1], gain, dg, cov[1:]), reverse=True)
    dc = xp.concat((head, de[-1:]), axis=0)
    dx = dg @ cov[1:] + gain @ dc[1:]
    zero = xp.zeros_like(linear[:1])
    rhs = db - _mv(dd, mean)
    rhs = rhs - xp.concat((zero, _mv(dl, mean[:-1])), axis=0)
    rhs = rhs - xp.concat((_mv(_adjoint(dl), mean[1:]), zero), axis=0)

    def eliminate(previous, row):
        e, below, b = row
        value = _mv(e, b - _mv(below, previous))
        return value, value

    first = _mv(conditional[0], rhs[0])
    _, tail = time_scan(eliminate, first, (conditional[1:], lower, rhs[1:]))
    load = xp.concat((first[None], tail), axis=0)

    def substitute(next_value, row):
        b, g = row
        value = b + _mv(g, next_value)
        return value, value

    _, head = time_scan(substitute, load[-1], (load[:-1], gain), reverse=True)
    dm = xp.concat((head, load[-1:]), axis=0)
    dlog = xp.real(xp.sum(cov * dd.swapaxes(-1, -2)) + 2 * xp.sum(cross * dl.swapaxes(-1, -2)))
    return dm, dc, dx, dlog


def _posterior(diagonal, lower, linear, limits, rules, verify_residuals):
    backend = backend_of(diagonal)
    xp = array_namespace(diagonal)

    def value(diagonal, lower, linear):
        precision = block_tridiagonal(diagonal, lower, positive_definite, upper=None)
        queries = (
            solve(precision, linear.reshape(-1)),
            inverse_blocks(precision),
            logdet(precision),
        )
        if diagonal.shape[0] > 1:
            queries += (inverse_blocks(precision, 1),)
        parts = execute_results(
            queries, limits=limits, rules=rules, verify_residuals=verify_residuals
        )
        mean, covariance, determinant = parts[:3]
        cross = parts[3].value if len(parts) > 3 else lower
        status = xp.max(xp.stack(tuple(xp.max(p.status) for p in parts)))
        return (
            mean.value.reshape(linear.shape),
            covariance.value,
            cross,
            determinant.value,
            status,
            xp.max(mean.diagnostics.backward_error),
        )

    def jvp(args, tangents, result):
        tangents = tuple(
            xp.zeros_like(a) if t is None else t for a, t in zip(args, tangents, strict=True)
        )
        return (*_posterior_tangent(args, tangents, result), None, xp.zeros_like(result[-1]))

    def vjp(args, result, cotangents):
        zeros = tuple(xp.zeros_like(a) for a in args)
        seeds = tuple(
            xp.zeros_like(a) if c is None else c
            for a, c in zip(result[:4], cotangents[:4], strict=True)
        )
        return backend.vjp(lambda ds: _posterior_tangent(args, ds, result), zeros, seeds)

    return backend.implicit(value, jvp=jvp, vjp=vjp)(diagonal, lower, linear)
