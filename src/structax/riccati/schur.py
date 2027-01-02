"""Triangular Lyapunov factors and their implicit differentials."""

from __future__ import annotations

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from .._domain import adjoint as _adjoint
from .._domain import default_rtol
from ..backends import array_dtype, backend_of, canonical_dtype
from ..result import Status
from ._numerics import _norm, _unit


def _hammarling(t, forcing, continuous):
    """Eliminate the last scalar Schur pivot and downdate only the forcing factor."""
    xp = array_namespace(t)
    n = t.shape[0]
    columns = []
    for j in reversed(range(n)):
        a = t[j, j]
        separation = -2 * xp.real(a) if continuous else 1 - xp.abs(a) ** 2
        scale = xp.sqrt(separation)
        norm = _norm(forcing[j])
        beta = norm / scale
        direction = forcing[j] / xp.where(norm > 0, norm, 1)
        top = forcing[:j]
        if j:
            d, u = t[:j, :j], t[:j, j]
            g = top @ direction.conj()
            if continuous:
                z = kernels.solve_triangular(
                    d + a.conj() * _unit(d), -(u * beta + scale * g), lower=False
                )
                forcing = top - (scale * z)[:, None] * direction
            else:
                z = kernels.solve_triangular(
                    _unit(d) - a.conj() * d, a.conj() * u * beta + scale * g, lower=False
                )
                change = scale * (d @ z + u * beta) - (1 + a) * g
                forcing = top + change[:, None] * direction
        else:
            z = t[:0, 0]
        columns.append(xp.concat((z, xp.astype(beta[None], t.dtype), xp.zeros_like(t[j + 1 :, j]))))
    return xp.stack(columns[::-1], axis=1)


def _schur_response(t, basis, forcing, continuous):
    """Solve the differentiated equation by triangular back substitution."""
    xp = array_namespace(t)
    rhs = _adjoint(basis) @ xp.astype(forcing, t.dtype) @ basis
    unit = _unit(t)
    columns, images = [], []
    for j in reversed(range(t.shape[0])):
        node = t[j, j].conj()
        load = rhs[:, j]
        if columns:
            load = load + xp.stack(images[::-1], axis=1) @ t[j, j + 1 :].conj()
        system = -(t + node * unit) if continuous else unit - node * t
        column = kernels.solve_triangular(system, load, lower=False)
        columns.append(column)
        images.append(column if continuous else t @ column)
    value = basis @ xp.stack(columns[::-1], axis=1) @ _adjoint(basis)
    return xp.real(value) if array_dtype(forcing).kind != "c" else value


def _schur_root(a, b, continuous):
    xp = array_namespace(a)
    dtype = xp.complex64 if canonical_dtype(a) in (np.float32, np.complex64) else xp.complex128
    t, basis, status = kernels.schur(xp.astype(a, dtype))
    nodes = xp.linalg.diagonal(t)
    gap = 1 - xp.max(xp.abs(nodes)) if not continuous else -xp.max(xp.real(nodes))
    uncertainty = 16 * a.shape[0] * np.finfo(canonical_dtype(a)).eps * _norm(t)
    status = xp.maximum(status, xp.where(gap > uncertainty, 0, int(Status.UNRESOLVED)))
    status = xp.maximum(status, xp.where(gap <= 0, int(Status.VIOLATED), 0))
    t = xp.where(status == 0, t, -0.5 * _unit(t))
    basis = xp.where(status == 0, basis, _unit(t))
    z = basis @ _hammarling(t, _adjoint(basis) @ xp.astype(b, dtype), continuous)
    if array_dtype(a).kind != "c":
        z = xp.concat((xp.real(z), xp.imag(z)), axis=1)
    # QR of the adjoint gives the canonical lower root without forming ZZᴴ.
    root = _adjoint(xp.linalg.qr(_adjoint(z)).R)
    diagonal = xp.linalg.diagonal(root)
    magnitude = xp.abs(diagonal)
    phase = xp.where(magnitude > 0, diagonal.conj(), 1) / xp.where(magnitude > 0, magnitude, 1)
    return root * phase, t, basis, status, gap


def _direct_factor(a, b, continuous):
    xp = array_namespace(a)
    backend = backend_of(a)

    def sqrt_factor_tangent(args, directions, result):
        a, b = args
        factor, t, basis, _, _ = result
        da, db = (
            xp.zeros_like(x) if d is None else d for x, d in zip(args, directions, strict=True)
        )
        change = da @ factor @ _adjoint(factor if continuous else a @ factor) + db @ _adjoint(b)
        dp = _schur_response(t, basis, change + _adjoint(change), continuous)
        # dL = L Phi(L⁻¹ dP L⁻ᴴ), where Phi halves the real diagonal.
        # At a singular Gramian the canonical square root has no unrestricted
        # derivative. Keep LAPACK away from singular pivots and propagate NaN.
        singular_values = xp.linalg.svdvals(factor)
        smooth = (
            singular_values[-1] > default_rtol(factor.dtype, factor.shape[0]) * singular_values[0]
        )
        triangular = xp.where(smooth, factor, _unit(factor))
        whitened = kernels.solve_triangular(triangular, dp, lower=True)
        whitened = _adjoint(kernels.solve_triangular(triangular, _adjoint(whitened), lower=True))
        return xp.where(smooth, 1.0, float("nan")) * (
            factor
            @ (xp.tril(whitened, k=-1) + _unit(factor) * xp.real(xp.linalg.diagonal(whitened)) / 2)
        )

    def tangent(args, directions, result):
        return (
            sqrt_factor_tangent(args, directions, result),
            xp.zeros_like(result[1]),
            xp.zeros_like(result[2]),
            None,
            xp.zeros_like(result[4]),
        )

    def pullback(args, result, seeds):
        zeros = tuple(xp.zeros_like(x) for x in args)
        seed = seeds[0]
        if seed is None:
            return zeros
        # Transposing the singular-factor tangent would multiply a zero seed by NaN.
        return backend.cond(
            xp.all(seed == 0),
            lambda: zeros,
            lambda: backend.vjp(lambda ds: sqrt_factor_tangent(args, ds, result), zeros, seed),
        )

    factor, _, _, status, gap = backend.implicit(
        lambda a, b: _schur_root(a, b, continuous), jvp=tangent, vjp=pullback
    )(a, b)
    return factor, status, gap
