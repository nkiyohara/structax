"""Streaming Cholesky and QR modifications with shape-only resource models."""

from math import isfinite

import numpy as np

from ..backends.operations import Operations
from .declare import composite_kernel, inexact
from .library import Kernels


def _adjoint(k, a):
    return k.conj(k.transpose(a))


def _status(k, like):
    return k.zeros((), dtype=np.int32, like=like)


def _relative_tolerance(rtol, eps, dimension=1):
    """Validate the user scalar before doing any symbolic shape arithmetic."""
    if rtol is None:
        return 8 * max(dimension, 1) * eps
    if not isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    return rtol


def _cholesky_work(lower, u, weights, *, bandwidth=None, **_):
    return 16 * u.shape[0] * (u.shape[0] if bandwidth is None else bandwidth + 1) * u.shape[1]


@composite_kernel(
    version=2,
    result=lambda lower, u, weights, **_: (
        (lower.shape, inexact(lower, u, weights)),
        ((), "index"),
    ),
    flops=_cholesky_work,
    memory=lambda lower, u, weights, **_: 2 * lower.shape[0] * lower.shape[1] + 2 * u.shape[0],
    depth=lambda lower, u, weights, **_: u.shape[0] * u.shape[1],
    kind="factorization",
)
def cholesky_update(lower, u, weights, *, bandwidth=None, rtol=None, backend):
    """Return L' and status for L'L'ᴴ = LLᴴ + U diag(weights) Uᴴ.

    With ``bandwidth=b``, lower has shape (b+1,n), lower[d,j]=L[j+d,j].
    Every update column must have support span at most b; this is checked at
    runtime. A failed pivot or envelope returns a nonzero status and NaNs.
    """
    k = Operations(backend.kernels)
    scan = k.scan
    if k.dtype_of(weights.dtype).kind == "c":
        raise TypeError("Cholesky weights must be real")
    lower, u, weights = backend.promote_inexact(lower, u, weights)
    weights = k.real(weights)
    n, rank = u.shape
    band = bandwidth is not None
    width = bandwidth if band else n - 1
    expected = (width + 1, n) if band else (n, n)
    if lower.shape != expected or weights.shape != (rank,):
        raise ValueError("Incompatible Cholesky factor, update, or weight shapes")
    if band and not 0 <= width < max(n, 1):
        raise ValueError("The bandwidth must lie between zero and n - 1")
    real_info = np.finfo(k.dtype_of(k.real(lower).dtype))
    eps = real_info.eps
    tiny = float(real_info.tiny)
    safe_lo = float(np.sqrt(real_info.tiny))
    cutoff = _relative_tolerance(rtol, eps)
    downdate_lo = float(np.sqrt(real_info.tiny / max(cutoff, eps)) * 4.0)
    indices = k.arange(u, n=n)
    if band:
        offsets = k.arange(lower, n=width + 1)
        lower = k.where(offsets[:, None] + indices[None, :] < n, lower, 0)
    else:
        lower = k.tril(lower)
    valid = k.all(k.isfinite(lower)) & k.all(k.isfinite(u)) & k.all(k.isfinite(weights))
    code = k.where(valid, _status(k, lower), 2)
    diagonal = lower[0] if band else k.diagonal(lower)
    refuted = k.isfinite(diagonal) & ((k.real(diagonal) <= 0) | ~k.eq(k.imag(diagonal), 0))
    code = k.maximum(code, k.where(k.all(~refuted), 0, 3))
    # Failed inputs cannot escape the final NaN guard. Keep inactive
    # arithmetic finite so NumPy does not warn and AD does not see 0/0.
    lower = k.where(k.isfinite(lower), lower, 1)
    u = k.where(k.isfinite(u), u, 0)
    weights = k.where(k.isfinite(weights), weights, 0)
    # A support interval of length at most b+1 guarantees that U Uᴴ fits
    # the envelope. Never truncate an update that violates this contract.
    if band and n:
        first = -k.max(k.where(k.abs(u) > 0, -indices[:, None], -n), axis=0)
        last = k.max(k.where(k.abs(u) > 0, indices[:, None], -1), axis=0)
        code = k.maximum(code, k.where(k.all(last - first <= width), 0, 3))
    columns = k.transpose(lower) if band else k.transpose(k.tril(lower))

    def rank_one(state, data):
        columns, code = state
        vector, weight = data
        # Keep the weight in the metric rather than taking sqrt(abs(w)).
        # This is differentiable through a zero signed weight as well.
        x, sign = vector, weight
        if band:
            front = k.pad(x, after=width + 1)[: width + 1]
            incoming = k.pad(x, after=width + 1)[width + 1 : width + 1 + n]
        else:
            front, incoming = x, indices

        def pivot(state, data):
            x, code = state
            i, column, incoming = data
            d = k.real(column[0] if band else k.gather(column, i))
            original = column[0] if band else k.gather(column, i)
            xi = x[0] if band else k.gather(x, i)
            magnitude = k.abs(sign)
            weight_root = k.where(magnitude > 0, k.sqrt(k.where(magnitude > 0, magnitude, 1)), 0)
            # Detach the pivot scale outside [sqrt(tiny), 1]: for scale > 1, scaling keeps
            # bar_radicand = bar_r * scale / 2 normal and avoids 1/scale^2 cancellation;
            # inside [sqrt(tiny), 1], unit scale (when xi == 0 or |xi|*sqrt(|w|) >= sqrt(tiny)
            # and |w| >= tiny) keeps conj(xi)*(sign*xi) normal without shrinking bar_radicand.
            zero_xi = k.eq(k.abs(xi), 0)
            xi_term = k.abs(xi) * weight_root
            scale = backend.stop_gradient(k.maximum(k.abs(d), xi_term))
            scale_pos = k.where(scale > 0, scale, 1)
            unit_scale = (
                (scale >= safe_lo)
                & (scale <= 1)
                & (zero_xi | ((xi_term >= safe_lo) & (magnitude >= tiny)))
                & ((sign >= 0) | (scale >= downdate_lo))
            )
            safe_scale = k.where(unit_scale, 1, scale_pos)
            xi_scaled = xi / safe_scale
            radicand = (d / safe_scale) ** 2 + k.real(k.conj(xi_scaled) * (sign * xi_scaled))
            d_det = backend.stop_gradient(d)
            xi_det = backend.stop_gradient(xi)
            sign_det = backend.stop_gradient(sign)
            xi_norm = xi_det / scale_pos
            radicand_norm = (d_det / scale_pos) ** 2 + k.real(
                k.conj(xi_norm) * (sign_det * xi_norm)
            )
            finite = (
                k.isfinite(radicand) & k.isfinite(radicand_norm) & k.isfinite(d) & k.isfinite(xi)
            )
            positive = (d > 0) & (radicand_norm > 0) & (radicand > 0) & k.eq(k.imag(original), 0)
            resolved = finite & positive & (radicand_norm > cutoff)
            failure = k.where(finite & ~positive, 3, 2)
            code = k.maximum(code, k.where(resolved, 0, failure))
            den = k.where(resolved, d, 1)
            s = xi / den
            s_zero = k.where(zero_xi, s, 0)
            # Outside the unit-scale band, keep both exact dL/dd = 1 and exact second
            # derivative d^2 r / dxi^2 = sign / d at xi == 0 via flat = sqrt(1 + sign |s|^2).
            flat = k.sqrt(1 + k.real(k.conj(s_zero) * (sign * s_zero)))
            r_scaled = safe_scale * k.sqrt(k.where(resolved, radicand, 1))
            r = k.where(resolved, k.where(zero_xi & ~unit_scale, den * flat, r_scaled), 1)
            c = k.where(zero_xi & ~unit_scale, flat, r / den)
            updated = (column + sign * k.conj(s) * x) / c
            tail = c * x - s * updated
            if band:
                updated = k.concatenate((k.astype(r[None], dtype=lower.dtype), updated[1:]))
                updated = k.where(offsets + i < n, updated, 0)
                tail = k.concatenate((tail[1:], incoming[None]))
            else:
                updated = k.where(indices > i, updated, k.where(k.eq(indices, i), r, 0))
                tail = k.where(indices > i, tail, 0)
            return (tail, code), updated

        (_, code), columns = scan(pivot, (front, code), (indices, columns, incoming))
        return (columns, code), weight

    if n and rank:
        (columns, code), _ = scan(rank_one, (columns, code), (k.transpose(u), weights))
    result = k.transpose(columns)
    code = k.maximum(code, k.where(k.all(k.isfinite(result)), 0, 2))
    return k.where(k.eq(code, 0), result, float("nan")), k.astype(code, dtype=np.int32)


@composite_kernel(
    version=2,
    result=lambda q, r, u, v, **_: (
        (q.shape, inexact(q, r, u, v)),
        (r.shape, inexact(q, r, u, v)),
        ((), "index"),
    ),
    flops=lambda q, r, u, v, **_: 40 * q.shape[0] * q.shape[1] * u.shape[1],
    memory=lambda q, r, u, v, **_: 4 * (q.shape[0] + q.shape[1]) * (q.shape[1] + 1),
    depth=lambda q, r, u, v, **_: 2 * (q.shape[1] + 1) * u.shape[1],
    kind="factorization",
)
def qr_update(q, r, u, v, *, rtol=None, backend):
    """Thin QR of QR + UVᴴ by two Givens sweeps, using O(mnk) arithmetic.

    Tall factors use an orthogonal residual column. An unresolved rank returns
    UNRESOLVED and NaNs. No dense refactorization is performed.
    """
    k = Operations(backend.kernels)
    q, r, u, v = backend.promote_inexact(q, r, u, v)
    if not all(x.ndim == 2 for x in (q, r, u, v)):
        raise ValueError("QR updates need matrix operands")
    m, n = q.shape
    if m < n or r.shape != (n, n) or u.shape[0] != m or v.shape != (n, u.shape[1]):
        raise ValueError("QR updates need thin Q, square R, and compatible U and V")

    def value(q, r, u, v):
        return _qr(q, r, u, v, rtol, k)

    def tangent(inputs, directions, result):
        q, r, u, v = inputs
        dq, dr, du, dv = directions
        new_q, new_r, _ = result
        da = (
            k.matmul(dq, r)
            + k.matmul(q, dr)
            + k.matmul(du, _adjoint(k, v))
            + k.matmul(u, _adjoint(k, dv))
        )
        return (*_qr_tangent(new_q, new_r, da, k), None)

    # Inactive storage must be invisible to the value, tangent and pullback.
    return backend.apply_jvp(value, tangent, q, k.triu(r), u, v)


def _norm(k, a):
    # Scaling avoids overflow in the sum of squares. Safe zero branches also
    # keep reverse mode finite for zero update columns.
    scale = k.max(k.abs(a)) if a.shape[0] else k.sum(k.abs(a))
    scale = k.where(scale > 0, scale, 1)
    square = k.sum(k.abs(a / scale) ** 2)
    return scale * k.where(square > 0, k.sqrt(k.where(square > 0, square, 1)), 0)


def _givens(k, f, g):
    af, ag = k.abs(f), k.abs(g)
    scale = k.maximum(af, ag)
    safe = k.where(scale > 0, scale, 1)
    square = (af / safe) ** 2 + (ag / safe) ** 2
    length = safe * k.sqrt(k.where(square > 0, square, 1))
    alpha = k.where(af > 0, f / k.where(af > 0, af, 1), 1)
    c = k.where(scale > 0, af / length, 1)
    s = k.where(scale > 0, alpha * k.conj(g) / length, 0)
    return c, s, k.where(scale > 0, alpha * length, 0)


def _qr(q, r, u, v, rtol, k):
    m, n = q.shape
    scan = k.scan
    eps = np.finfo(k.dtype_of(k.real(q).dtype)).eps
    cutoff = _relative_tolerance(rtol, eps, max(m, n))
    code = _status(k, q)

    def rank_one(state, data):
        q, r, code = state
        u, v = data
        w = k.matmul(_adjoint(k, q), u)
        if m > n:
            residual = u - k.matmul(q, w)
            correction = k.matmul(_adjoint(k, q), residual)
            residual = residual - k.matmul(q, correction)
            w = w + correction
            length = _norm(k, residual)
            active = length > cutoff * _norm(k, u)
            extra = residual / k.where(active, length, 1)
            extra = k.where(active, extra, 0)
            q = k.concatenate((q, extra[:, None]), axis=1)
            r = k.concatenate((r, k.zeros((1, n), dtype=r.dtype, like=r)))
            w = k.concatenate((w, k.astype(k.where(active, length, 0)[None], dtype=w.dtype)))
        count = q.shape[1]

        # Bottom-up reduction: each rotation finalizes one right column of Q
        # and one bottom row of R. Only O(m+n) values are carried by the scan.
        def reduce_w(state, data):
            qr, rr, wr = state
            ql, rl, wl = data
            c, s, value = _givens(k, wl, wr)
            left, right = c * ql + k.conj(s) * qr, -s * ql + c * qr
            top, bottom = c * rl + s * rr, -k.conj(s) * rl + c * rr
            return (left, top, value), (right, bottom)

        if count > 1:
            (left, top, value), (right, bottom) = scan(
                reduce_w,
                (q[:, -1], r[-1], w[-1]),
                (k.transpose(q[:, :-1]), r[:-1], w[:-1]),
                reverse=True,
            )
            q = k.concatenate((left[:, None], k.transpose(right)), axis=1)
            r = k.concatenate(((top + value * k.conj(v))[None], bottom))
        else:
            r = r + w[0] * k.conj(v)[None]

        def restore(state, data):
            ql, top = state
            qr, bottom, i = data
            c, s, _ = _givens(k, k.gather(top, i), k.gather(bottom, i))
            left, right = c * ql + k.conj(s) * qr, -s * ql + c * qr
            row, rest = c * top + s * bottom, -k.conj(s) * top + c * bottom
            return (right, rest), (left, row)

        if count > 1:
            (last, tail), (cols, rows) = scan(
                restore,
                (q[:, 0], r[0]),
                (k.transpose(q[:, 1:]), r[1:], k.arange(r, n=count - 1)),
            )
            q = k.concatenate((k.transpose(cols), last[:, None]), axis=1)[:, :n]
            r = k.triu(k.concatenate((rows, tail[None]))[:n])
        finite = k.all(k.isfinite(q)) & k.all(k.isfinite(r))
        resolved = k.all(k.abs(k.diagonal(r)) > cutoff * k.max(k.abs(r)))
        code = k.maximum(code, k.where(finite & resolved, 0, 2))
        return (q, r, code), code

    if n and u.shape[1]:
        (q, r, code), _ = scan(rank_one, (q, r, code), (k.transpose(u), k.transpose(v)))
    code = k.maximum(code, k.where(k.all(k.isfinite(q)) & k.all(k.isfinite(r)), 0, 2))
    # Fix the phase gauge so the factor derivative is uniquely defined.
    diagonal = k.diagonal(r)
    phase = diagonal / k.where(k.abs(diagonal) > 0, k.abs(diagonal), 1)
    phase = k.where(k.abs(diagonal) > 0, phase, 1)
    q, r = q * phase[None, :], k.conj(phase)[:, None] * r
    return (
        k.where(k.eq(code, 0), q, float("nan")),
        k.where(k.eq(code, 0), r, float("nan")),
        k.astype(code, dtype=np.int32),
    )


def _qr_tangent(q, r, da, k):
    # Differentiate the defining QR equations, not the normalization of the
    # extra residual column. The latter is singular at zero/span updates.
    # This also gives derivatives at zero update vectors without rerunning QR.
    projected = k.matmul(_adjoint(k, q), da)
    m = k.transpose(k.solve_triangular(k.transpose(r), k.transpose(projected), lower=True))
    below = k.tril(m, k=-1)
    omega = below - _adjoint(k, below)
    if k.dtype_of(q.dtype).kind == "c":
        diagonal = k.diagonal(m)
        omega = omega + k.eye(q, n=q.shape[1], dtype=q.dtype) * (1j * k.imag(diagonal))[None, :]
    perpendicular = da - k.matmul(q, projected)
    dq = k.transpose(
        k.solve_triangular(k.transpose(r), k.transpose(perpendicular), lower=True)
    ) + k.matmul(q, omega)
    dr = projected - k.matmul(omega, r)
    return dq, k.triu(dr)


KERNELS = Kernels(
    cholesky_update,
    qr_update,
)

cholesky_update = KERNELS.entry(cholesky_update)
qr_update = KERNELS.entry(qr_update)
