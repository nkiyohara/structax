"""Streaming Cholesky and QR modifications with shape-only resource models."""

from collections.abc import Sequence
from math import isfinite
from operator import index as _operator_index

import numpy as np

from ..backends.operations import Operations
from .declare import composite_kernel, inexact
from .library import Kernels
from .safe_math import guarded_branch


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


def normalize_delete_indices(indices, n: int) -> tuple[int, ...]:
    """Validate and sort distinct row/column indices to delete from an ``n x n`` factor."""
    if n < 1:
        raise ValueError("cannot delete rows or columns from an empty factor")
    if isinstance(indices, (bool, np.bool_)):
        raise TypeError("delete indices must be integers, not booleans")
    if hasattr(indices, "shape"):
        array = np.asarray(indices)
        if array.dtype == np.bool_ or array.dtype.kind not in "iu":
            raise TypeError("delete indices must be integers")
        if array.ndim == 0:
            raw: Sequence[int] = (int(array.item()),)
        elif array.ndim == 1:
            raw = tuple(int(item) for item in array.tolist())
        else:
            raise ValueError("delete indices must be an integer or a 1-D sequence")
    elif isinstance(indices, (str, bytes)):
        raise TypeError("delete indices must be integers")
    elif isinstance(indices, Sequence):
        raw_list = []
        for item in indices:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError("delete indices must be integers, not booleans")
            raw_list.append(_operator_index(item))
        raw = tuple(raw_list)
    else:
        raw = (_operator_index(indices),)

    seen: set[int] = set()
    for i in raw:
        if not 0 <= i < n:
            raise ValueError(f"delete index {i} is outside [0, {n})")
        if i in seen:
            raise ValueError(f"duplicate delete index {i}")
        seen.add(i)
    if len(seen) >= n:
        raise ValueError("cannot delete all rows and columns from a factor")
    return tuple(sorted(seen))


def _runs(indices: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    if not indices:
        return ()
    runs = []
    start = prev = indices[0]
    for i in indices[1:]:
        if i == prev + 1:
            prev = i
        else:
            runs.append((start, prev + 1))
            start = prev = i
    runs.append((start, prev + 1))
    return tuple(runs)


def _slice_axis(k, x, indices: tuple[int, ...], *, axis: int = 0):
    runs = _runs(indices)
    if not runs:
        shape = list(x.shape)
        shape[axis] = 0
        return k.zeros(tuple(shape), dtype=x.dtype, like=x)
    parts = tuple(x[a:b] if axis == 0 else x[:, a:b] for a, b in runs)
    return parts[0] if len(parts) == 1 else k.concatenate(parts, axis=axis)


def _cholesky_work(lower, u, weights, *, bandwidth=None, **_):
    return 16 * u.shape[0] * (u.shape[0] if bandwidth is None else bandwidth + 1) * u.shape[1]


def _cholesky_update_impl(lower, u, weights, *, bandwidth=None, rtol=None, backend):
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
    info = np.finfo(k.dtype_of(k.real(lower).dtype))
    eps = info.eps
    tiny = float(info.tiny)
    sqrt_tiny = float(np.sqrt(tiny))
    cutoff = _relative_tolerance(rtol, eps)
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
    subnormal_diag = k.isfinite(diagonal) & (k.real(diagonal) > 0) & (k.real(diagonal) < tiny)
    code = k.maximum(code, k.where(k.all(~subnormal_diag), 0, 2))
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
            d_det = backend.stop_gradient(d)
            xi_det = backend.stop_gradient(xi)
            sign_det = backend.stop_gradient(sign)
            mag_det = k.abs(sign_det)
            weight_root = k.sqrt(k.where(mag_det > 0, mag_det, 0))
            xi_mag_det = k.abs(xi_det) * weight_root
            scale_det = k.maximum(k.abs(d_det), xi_mag_det)
            scale_ok = k.isfinite(scale_det) & (scale_det >= tiny)
            safe_scale_det = k.where(scale_ok, scale_det, 1)
            # Keep safe_scale tied to live `d` when `d` dominates and lies in
            # [sqrt(tiny), 2**16]: this preserves exact dL/dd under tiny
            # cotangents (where `g * scale` underflows) while keeping `xi` and
            # `sign` detached inside the scale (avoiding abs(0) Hessian poles)
            # and preventing 1/scale^2 overflow or NaN VJP on extreme/failed pivots.
            live_d_scale = (
                scale_ok
                & (d_det > 0)
                & k.isfinite(d_det)
                & (d_det >= xi_mag_det)
                & (scale_det >= sqrt_tiny)
                & (scale_det <= 65536.0)
            )
            safe_scale = k.where(live_d_scale, k.where(live_d_scale, d, 1), safe_scale_det)
            root = k.maximum(weight_root, 1)

            d_s = k.where(live_d_scale, 1, d / k.where(live_d_scale, 1, safe_scale_det))
            xi_s = (xi / safe_scale) * root
            if k.dtype_of(xi_s.dtype).kind == "c":
                # Smooth scaled polynomial |z|^2 = ((s2*Re)^2 + (s2*Im)^2) / s2^2
                # avoids both abs(0) Hessian poles and subnormal Re^2/Im^2 FTZ
                # when |z|^2 >= tiny (e.g. d = 2^63, u = 0.75 + 0.75j in c64).
                xi_re, xi_im = k.real(xi_s), k.imag(xi_s)
                small_xi = (
                    k.maximum(
                        k.abs(backend.stop_gradient(xi_re)),
                        k.abs(backend.stop_gradient(xi_im)),
                    )
                    < 1.0
                )
                xi_re_2 = k.where(small_xi, xi_re + xi_re, xi_re)
                xi_im_2 = k.where(small_xi, xi_im + xi_im, xi_im)
                xi_sq_raw = xi_re_2 * xi_re_2 + xi_im_2 * xi_im_2
                xi_sq = k.where(small_xi, xi_sq_raw * 0.25, xi_sq_raw)
            else:
                xi_sq = xi_s * xi_s
            xi_sq_finite = k.isfinite(backend.stop_gradient(xi_sq))
            xi_sq_safe = k.where(xi_sq_finite, xi_sq, 0)
            radicand = d_s * d_s + (sign / root / root) * xi_sq_safe

            rad_det = backend.stop_gradient(radicand)
            finite = (
                scale_ok
                & k.isfinite(rad_det)
                & k.isfinite(d_det)
                & k.isfinite(xi_det)
                & (xi_sq_finite | k.eq(sign_det, 0))
            )
            positive = (
                (d_det > 0) & (rad_det > 0) & k.eq(k.imag(backend.stop_gradient(original)), 0)
            )
            resolved = finite & positive & (rad_det > cutoff)
            failure = k.where(finite & ~positive, 3, 2)
            sqrt_rad = guarded_branch(resolved, k.sqrt, 1, radicand, safe_true=1, ops=k)
            r = safe_scale * sqrt_rad
            r_det = backend.stop_gradient(r)
            r_ok = resolved & k.isfinite(r_det) & (r_det >= tiny)

            # For nonnegative weight, use bounded orthogonal Givens rotation
            # (cos = d/r <= 1, sin = xi/r) without dividing by d to prevent
            # catastrophic cancellation and 1/d overflow when d << |xi|.
            # For negative weight, use the Chambers hyperbolic downdate (r/d < 1).
            nonneg = sign_det >= 0
            pos_active = r_ok & nonneg
            neg_active = r_ok & ~nonneg
            safe_sqrt_rad = k.where(r_ok, sqrt_rad, 1)

            cos_pos = k.where(pos_active, d_s / safe_sqrt_rad, 1)
            sin_pos = k.where(pos_active, (xi / safe_scale) / safe_sqrt_rad, 0)
            sin_pos_w = k.where(pos_active, (sign / root) * k.conj(xi_s) / safe_sqrt_rad, 0)
            col_pos = k.where(pos_active, column, 0)
            x_pos = k.where(pos_active, x, 0)
            updated_pos = cos_pos * col_pos + sin_pos_w * x_pos
            tail_pos = cos_pos * x_pos - sin_pos * col_pos

            safe_d_s = k.where(neg_active, d_s, 1)
            c_neg = k.where(neg_active, safe_sqrt_rad / safe_d_s, 1)
            s_neg = k.where(neg_active, (xi / safe_scale) / safe_d_s, 0)
            sign_neg = k.where(neg_active, sign, 0)
            col_neg = k.where(neg_active, column, 0)
            x_neg = k.where(neg_active, x, 0)
            updated_neg = (col_neg + sign_neg * k.conj(s_neg) * x_neg) / c_neg
            upd_neg_ok = k.all(k.isfinite(backend.stop_gradient(updated_neg)))
            updated_neg_safe = k.where(upd_neg_ok, updated_neg, 0)
            tail_neg = c_neg * x_neg - s_neg * updated_neg_safe

            updated = k.where(nonneg, updated_pos, updated_neg_safe)
            tail = k.where(nonneg, tail_pos, tail_neg)
            step_finite = (
                r_ok
                & (nonneg | upd_neg_ok)
                & k.all(k.isfinite(backend.stop_gradient(updated)))
                & k.all(k.isfinite(backend.stop_gradient(tail)))
            )
            code = k.maximum(code, k.where(step_finite, 0, failure))
            updated = k.where(step_finite, updated, 0)
            tail = k.where(step_finite, tail, 0)
            r_out = k.where(step_finite, r, 1)
            if band:
                updated = k.concatenate((k.astype(r_out[None], dtype=lower.dtype), updated[1:]))
                updated = k.where(offsets + i < n, updated, 0)
                tail = k.concatenate((tail[1:], incoming[None]))
            else:
                updated = k.where(
                    indices > i,
                    updated,
                    k.where(k.eq(indices, i), k.astype(r_out, dtype=lower.dtype), 0),
                )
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
    return _cholesky_update_impl(lower, u, weights, bandwidth=bandwidth, rtol=rtol, backend=backend)


def _cholesky_append_result(lower, b, d, **_):
    n = lower.shape[0]
    width = b.shape[1]
    return ((n + width, n + width), inexact(lower, b, d)), ((), "index")


def _cholesky_append_flops(lower, b, d, **_):
    n, width = lower.shape[0], b.shape[1]
    return n * n * width + n * width * width + (width**3) / 3


def _cholesky_append_memory(lower, b, d, **_):
    n, width = lower.shape[0], b.shape[1]
    return (n + width) ** 2 + n * n + 2 * n * width + 2 * width**2


@composite_kernel(
    name="cholesky_append",
    version=1,
    result=_cholesky_append_result,
    flops=_cholesky_append_flops,
    memory=_cholesky_append_memory,
    depth=lambda lower, b, d, **_: lower.shape[0] + b.shape[1],
    kind="factorization",
)
def _cholesky_append(lower, b, d, *, rtol=None, backend):
    """Bordered lower Cholesky factor of ``[[L Lᴴ, B], [Bᴴ, D]]`` in O(n²k + k³).

    Solves ``L W = B``, forms the Schur complement ``S = D - Wᴴ W``, factors
    ``S = L_S L_Sᴴ`` and returns ``[[L, 0], [Wᴴ, L_S]]`` with a scalar status.
    Fails closed with ``VIOLATED`` when ``L`` has a non-positive/complex diagonal,
    ``D`` is non-Hermitian beyond tolerance, or ``S`` is not positive definite,
    and with ``UNRESOLVED`` on nonfinite inputs, overflow, or near-singular ``S``.
    """
    k = Operations(backend.kernels)
    lower, b, d = backend.promote_inexact(lower, b, d)
    if lower.ndim != 2 or b.ndim != 2 or d.ndim != 2:
        raise ValueError("cholesky_append requires 2-D factor, border, and corner matrices")
    n, n2 = lower.shape
    bn, width = b.shape
    dk1, dk2 = d.shape
    if n != n2 or bn != n or dk1 != width or dk2 != width:
        raise ValueError("Incompatible Cholesky factor, border, or corner shapes")
    info = np.finfo(k.dtype_of(k.real(lower).dtype))
    eps = info.eps
    tiny = float(info.tiny)
    max_shift = min(-info.minexp, info.maxexp - 1)
    cutoff = _relative_tolerance(rtol, eps, max(n + width, 1))
    sym_tol = 8.0 * max(width, 1) * eps

    def value(lower, b, d):
        lower = k.tril(lower)
        finite_l = k.all(k.isfinite(lower))
        finite_b = k.all(k.isfinite(b))
        finite_d = k.all(k.isfinite(d))
        finite = finite_l & finite_b & finite_d
        code = k.where(finite, _status(k, lower), 2)

        if n:
            diag_l = k.diagonal(lower)
            lower_refuted = k.isfinite(diag_l) & ((k.real(diag_l) <= 0) | ~k.eq(k.imag(diag_l), 0))
            lower_subnormal = k.isfinite(diag_l) & (k.real(diag_l) > 0) & (k.real(diag_l) < tiny)
            lower_ok = finite_l & k.all(~lower_refuted) & k.all(~lower_subnormal)
            code = k.maximum(code, k.where(k.all(~lower_subnormal), 0, 2))
            code = k.maximum(code, k.where(k.all(~lower_refuted), 0, 3))
        else:
            lower_ok = finite_l

        if width:
            safe_d_check = k.where(k.isfinite(d), d, 0)
            mag = k.component_abs(safe_d_check)
            scale_d = k.maximum(mag, k.transpose(mag))
            roots_d = k.sqrt(k.abs(k.diagonal(safe_d_check)))
            scale_d = k.maximum(scale_d, roots_d[:, None] * roots_d[None, :])
            err_d = k.component_abs(safe_d_check - _adjoint(k, safe_d_check))
            d_hermitian = k.all(err_d <= sym_tol * scale_d)
            code = k.maximum(code, k.where(~finite_d | d_hermitian, 0, 3))
        else:
            d_hermitian = finite_d

        eye_n = k.eye(lower, n=n, dtype=lower.dtype)
        eye_k = k.eye(d, n=width, dtype=d.dtype)
        safe_l = k.where(lower_ok, lower, eye_n)
        safe_b = k.where(finite_b, b, 0)
        safe_d = k.where(finite_d & d_hermitian, d, eye_k)

        if n and width:
            w = k.solve_triangular(safe_l, safe_b, lower=True)
            w_finite = k.all(k.isfinite(w))
            code = k.maximum(code, k.where(w_finite, 0, 2))
            safe_w = k.where(w_finite, w, 0)
        else:
            w_finite = finite
            safe_w = k.zeros((n, width), dtype=lower.dtype, like=lower)

        if width:
            # Per-column congruent power-of-two scaling E = diag(2^{-col_e})
            # puts every column of D_s = E D E and W_s = W E at O(1) so
            # multi-scale diagonals of D and subnormal Gram products retain
            # full precision without cross-column distortion.
            d_diag = k.diagonal(safe_d)
            d_diag_pos = k.all(k.real(d_diag) > 0)
            pre_pd_ok = finite & lower_ok & d_hermitian
            code = k.maximum(code, k.where(~pre_pd_ok | d_diag_pos, 0, 3))

            d_diag_mag = k.abs(d_diag)
            has_d = d_diag_mag > 0
            _, d_exp = k.frexp(k.where(has_d, d_diag_mag, 1))
            if n:
                w_col_peak = k.max(k.component_abs(safe_w), axis=0)
                has_w = w_col_peak > 0
                _, w_exp = k.frexp(k.where(has_w, w_col_peak, 1))
                e_raw = k.where(
                    has_d & has_w,
                    k.maximum(d_exp, 2 * w_exp),
                    k.where(has_d, d_exp, k.where(has_w, 2 * w_exp, 0)),
                )
            else:
                e_raw = k.where(has_d, d_exp, 0)
            col_e = e_raw // 2
            col_e = k.where(
                col_e > max_shift, max_shift, k.where(col_e < -max_shift, -max_shift, col_e)
            )
            pair_e = -(col_e[:, None] + col_e[None, :])
            e_hi = pair_e // 2
            e_lo = pair_e - e_hi
            d_s = k.ldexp(k.ldexp(safe_d, e_hi), e_lo)
            d_s_finite = k.all(k.isfinite(d_s))
            # If D is finite, Hermitian with positive diagonal, an overflow in
            # E D E implies |D_ij| >> sqrt(D_ii D_jj), refuting positive definiteness.
            code = k.maximum(code, k.where(~(pre_pd_ok & d_diag_pos) | d_s_finite, 0, 3))
            safe_d_s = k.where(d_s_finite, d_s, eye_k)
            if n:
                w_s = k.ldexp(safe_w, -col_e[None, :])
                gram_s = k.matmul(_adjoint(k, w_s), w_s)
                ww_diag_s = k.sum_squares(w_s)
            else:
                gram_s = k.zeros((width, width), dtype=d.dtype, like=d)
                ww_diag_s = k.zeros((width,), dtype=k.real(d).dtype, like=k.real(d))
            schur_s = safe_d_s - gram_s
            s_finite = k.all(k.isfinite(schur_s))
            code = k.maximum(code, k.where(s_finite, 0, 2))
            safe_schur_s = k.where(s_finite, schur_s, eye_k)
            ls_s = k.cholesky(safe_schur_s)
            ls_s_finite = k.all(k.isfinite(ls_s))
            ls_s_diag = k.real(k.diagonal(ls_s))
            ls_pd = ls_s_finite & k.all(ls_s_diag > 0)
            can_refute_pd = pre_pd_ok & d_diag_pos & d_s_finite & w_finite & s_finite
            code = k.maximum(code, k.where(~can_refute_pd | ls_pd, 0, 3))

            safe_ls_s = k.where(ls_pd, ls_s, eye_k)
            pivots_s_sq = k.real(k.diagonal(safe_ls_s)) ** 2
            pivot_scale_s = k.maximum(k.abs(k.diagonal(safe_d_s)), ww_diag_s)
            resolved = k.all(pivots_s_sq > cutoff * pivot_scale_s)
            ls = k.ldexp(safe_ls_s, col_e[:, None])
            ls_range_ok = (
                k.all(k.isfinite(ls))
                & k.all(k.real(k.diagonal(ls)) >= tiny)
                & ~k.any_subnormal(k.real(d_diag))
            )
            code = k.maximum(
                code, k.where(~(can_refute_pd & ls_pd) | (resolved & ls_range_ok), 0, 2)
            )
            safe_ls = k.where(ls_pd & ls_range_ok, ls, eye_k)

            if n:
                top = k.concatenate(
                    (safe_l, k.zeros((n, width), dtype=lower.dtype, like=lower)), axis=1
                )
                bottom = k.concatenate((_adjoint(k, safe_w), safe_ls), axis=1)
                assembled = k.concatenate((top, bottom), axis=0)
            else:
                assembled = safe_ls
        else:
            assembled = safe_l

        code = k.maximum(code, k.where(k.all(k.isfinite(assembled)), 0, 2))
        return k.where(k.eq(code, 0), assembled, float("nan")), k.astype(code, dtype=np.int32)

    def tangent(inputs, directions, result):
        lower, b, d = inputs
        dl, db, dd = directions
        out, code = result
        ok = k.eq(code, 0)
        dl = k.tril(dl)
        if not width:
            return k.where(ok, dl, 0), None

        eye_n = k.eye(lower, n=n, dtype=lower.dtype)
        eye_k = k.eye(d, n=width, dtype=d.dtype)
        ls_blk = k.where(ok, out[n:, n:], eye_k)
        if n:
            l_blk = k.where(ok, out[:n, :n], eye_n)
            wh_blk = k.where(ok, out[n:, :n], 0)
            w_blk = _adjoint(k, wh_blk)
            dw = k.solve_triangular(l_blk, db - k.matmul(dl, w_blk), lower=True)
            dwh = _adjoint(k, dw)
            ds = dd - k.matmul(dwh, w_blk) - k.matmul(wh_blk, dw)
        else:
            dwh = k.zeros((width, 0), dtype=d.dtype, like=d)
            ds = dd

        # Solve L_S dL_S^H + dL_S L_S^H = dS_herm column by column via k.scan:
        #   x_j[j] = Re(r_j[j]) / (2 L_S[j, j])
        #   x_j[i] = (r_j[i] - L_S[i, j] x_j[j]) / L_S[j, j]   (i > j)
        #   R <- R - l_below x_below^H - x_below l_below^H
        # Only the integer exponent e_diag is detached; mant_diag stays live for
        # exact 2nd-order derivatives/HVPs. Every power-of-two factor is built
        # from constant ones via k.ldexp (JAX 0.10.2 transpose-safe) and grouped
        # monotonically (>= 1 when amplifying, <= 1 when attenuating) so neither
        # JVP nor VJP has intermediate overflow or subnormal FTZ.
        ds_diag = k.real(k.diagonal(ds))
        ds_off = 0.5 * ds + 0.5 * _adjoint(k, ds)
        r_init = k.tril(ds_off, k=-1) + eye_k * k.astype(ds_diag, dtype=d.dtype)[None, :]

        ls_diag_live = k.real(k.diagonal(ls_blk))
        ls_diag_det = backend.stop_gradient(ls_diag_live)
        ls_diag_pos = ls_diag_det > 0
        _, e_diag_raw = k.frexp(k.where(ls_diag_pos, ls_diag_det, 1))
        e_diag = k.where(ls_diag_pos, e_diag_raw - 1, 0)
        e_diag = k.where(
            e_diag > max_shift, max_shift, k.where(e_diag < -max_shift, -max_shift, e_diag)
        )
        inv_hi = (-e_diag) // 2
        inv_lo = (-e_diag) - inv_hi
        one_k = k.ones((width,), dtype=ls_diag_live.dtype, like=ls_diag_live)
        mant_diag = (ls_diag_live * k.ldexp(one_k, inv_hi)) * k.ldexp(one_k, inv_lo)
        mant_diag = k.where(ls_diag_pos, mant_diag, 1)

        one_r = k.ones((), dtype=ls_diag_live.dtype, like=ls_diag_live)
        two_r = one_r + one_r
        col_indices = k.arange(d, n=width)

        def _div_primal(val, exp_i, mant_i):
            s = -exp_i
            amplify = s > 0
            q = k.where(amplify, s - 1, s)
            q1 = q // 2
            q2 = q - q1
            f1 = k.ldexp(one_r, q1)
            f2 = k.ldexp(one_r, q2)
            scale_m = k.where(amplify, two_r, one_r) / mant_i
            return ((val * f1) * scale_m) * f2

        def _lyap_col(rem, data):
            j, l_col, e_j, u_j = data
            r_col = k.gather(k.transpose(rem), j)
            r_jj = k.real(k.gather(r_col, j))
            x_jj = _div_primal(r_jj, e_j + 1, u_j)
            x_jj_c = k.astype(x_jj, dtype=d.dtype)
            below = col_indices > j
            l_below = k.where(below, l_col, 0)
            rhs_below = k.where(below, r_col, 0) - l_below * x_jj_c
            x_below = k.where(below, _div_primal(rhs_below, e_j, u_j), 0)
            x_col = k.where(below, x_below, k.where(k.eq(col_indices, j), x_jj_c, 0))
            next_rem = (
                rem
                - l_below[:, None] * k.conj(x_below)[None, :]
                - x_below[:, None] * k.conj(l_below)[None, :]
            )
            return next_rem, x_col

        _, dls_t = k.scan(_lyap_col, r_init, (col_indices, k.transpose(ls_blk), e_diag, mant_diag))
        dls = k.tril(k.transpose(dls_t))
        if n:
            top = k.concatenate((dl, k.zeros((n, width), dtype=lower.dtype, like=lower)), axis=1)
            bottom = k.concatenate((dwh, dls), axis=1)
            dout = k.concatenate((top, bottom), axis=0)
        else:
            dout = dls
        return k.where(ok, dout, 0), None

    # Inactive upper triangle of lower must be invisible to value, tangent and pullback.
    return backend.apply_jvp(value, tangent, k.tril(lower), b, d)


def _cholesky_delete_tail(lower, indices):
    n = lower.shape[0]
    deleted = normalize_delete_indices(indices, n)
    m = n - len(deleted)
    p = deleted[0] if deleted else n
    return m, m - p, len(deleted)


def _cholesky_delete_result(lower, *, indices, **_):
    m, _, _ = _cholesky_delete_tail(lower, indices)
    return ((m, m), inexact(lower)), ((), "index")


def _cholesky_delete_flops(lower, *, indices, **_):
    _, tail, count = _cholesky_delete_tail(lower, indices)
    return 16 * tail * tail * count


def _cholesky_delete_memory(lower, *, indices, **_):
    n = lower.shape[0]
    m, tail, count = _cholesky_delete_tail(lower, indices)
    return n * n + m * m + 2 * tail * tail + tail * (n + count + 2)


def _cholesky_delete_depth(lower, *, indices, **_):
    _, tail, count = _cholesky_delete_tail(lower, indices)
    return tail * count


@composite_kernel(
    name="cholesky_delete",
    version=1,
    result=_cholesky_delete_result,
    flops=_cholesky_delete_flops,
    memory=_cholesky_delete_memory,
    depth=_cholesky_delete_depth,
    kind="factorization",
)
def _cholesky_delete(lower, *, indices, rtol=None, backend):
    """Lower Cholesky factor of the principal submatrix obtained by deleting ``indices``.

    Partitions ``L`` around the deleted rows/columns and updates the trailing block
    with a positive-definite rank-k Cholesky update ``L_tail' L_tail'ᴴ = L_tail L_tailᴴ + U Uᴴ``,
    avoiding hyperbolic downdate cancellation.
    """
    k = Operations(backend.kernels)
    (lower,) = backend.promote_inexact(lower)
    if lower.ndim != 2 or lower.shape[0] != lower.shape[1]:
        raise ValueError("cholesky_delete requires a square 2-D lower Cholesky factor")
    n = lower.shape[0]
    deleted = normalize_delete_indices(indices, n)
    info = np.finfo(k.dtype_of(k.real(lower).dtype))
    eps = info.eps
    tiny = float(info.tiny)
    _relative_tolerance(rtol, eps)

    lower = k.tril(lower)
    valid_finite = k.all(k.isfinite(lower))
    pre_code = k.where(valid_finite, _status(k, lower), 2)
    diag_l = k.diagonal(lower)
    refuted = k.isfinite(diag_l) & ((k.real(diag_l) <= 0) | ~k.eq(k.imag(diag_l), 0))
    subnormal_diag = k.isfinite(diag_l) & (k.real(diag_l) > 0) & (k.real(diag_l) < tiny)
    pre_code = k.maximum(pre_code, k.where(k.all(~subnormal_diag), 0, 2))
    pre_code = k.maximum(pre_code, k.where(k.all(~refuted), 0, 3))
    eye_n = k.eye(lower, n=n, dtype=lower.dtype)
    safe_lower = k.where(k.eq(pre_code, 0), lower, eye_n)

    if not deleted:
        return k.where(k.eq(pre_code, 0), safe_lower, float("nan")), k.astype(
            pre_code, dtype=np.int32
        )

    deleted_set = set(deleted)
    kept = tuple(i for i in range(n) if i not in deleted_set)
    p = deleted[0]
    tail_rows = tuple(i for i in kept if i >= p)
    tail = len(tail_rows)
    l11 = safe_lower[:p, :p]

    if not tail:
        assembled = l11
        code = pre_code
    else:
        rows_part = _slice_axis(k, safe_lower, tail_rows, axis=0)
        l_tail_1 = rows_part[:, :p]
        l_tail_tail = _slice_axis(k, rows_part, tail_rows, axis=1)
        u_block = _slice_axis(k, rows_part, deleted, axis=1)
        weights = k.ones((len(deleted),), dtype=k.real(lower).dtype, like=k.real(lower))
        new_tail, update_code = _cholesky_update_impl(
            l_tail_tail, u_block, weights, bandwidth=None, rtol=rtol, backend=backend
        )
        code = k.maximum(pre_code, update_code)
        if p:
            top = k.concatenate((l11, k.zeros((p, tail), dtype=lower.dtype, like=lower)), axis=1)
            bottom = k.concatenate((l_tail_1, new_tail), axis=1)
            assembled = k.concatenate((top, bottom), axis=0)
        else:
            assembled = new_tail

    code = k.maximum(code, k.where(k.all(k.isfinite(assembled)), 0, 2))
    return k.where(k.eq(code, 0), assembled, float("nan")), k.astype(code, dtype=np.int32)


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
    return scale * guarded_branch(square > 0, k.sqrt, 0, square, safe_true=1, ops=k)


def _givens(k, f, g):
    af, ag = k.abs(f), k.abs(g)
    scale = k.maximum(af, ag)
    safe = k.where(scale > 0, scale, 1)
    square = (af / safe) ** 2 + (ag / safe) ** 2
    length = safe * k.sqrt(k.where(square > 0, square, 1))
    alpha = guarded_branch(af > 0, lambda num, den: num / den, 1, f, af, safe_true=(None, 1), ops=k)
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
    _cholesky_append,
    _cholesky_delete,
    qr_update,
)

cholesky_update = KERNELS.entry(cholesky_update)
cholesky_append = KERNELS.entry(_cholesky_append)
cholesky_delete = KERNELS.entry(_cholesky_delete)
qr_update = KERNELS.entry(qr_update)
