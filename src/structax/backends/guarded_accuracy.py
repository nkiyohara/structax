"""Guarded normal-range fast path for ``backward_error`` and ``backward_error_metrics``.

Mathematical proof of overflow, underflow, and exact-zero safety
----------------------------------------------------------------
Let the working real IEEE floating-point format (``float32`` or ``float64``, or the
real component format of ``complex64`` / ``complex128``) have parameters
``tiny = finfo.tiny`` (smallest positive normal), ``max = finfo.max``, and
``eps = finfo.eps``. Let ``N`` be the number of real squared components summed per
column (``n`` for real vectors of length ``n``, ``2n`` for complex vectors of length
``n``).

Define:
    hi_sq    = max / 16                 (upper bound on ‖b‖², ‖Ax‖², ‖x‖²)
    hi_sq_r  = max / 4                  (upper bound on ‖b − Ax‖²)
    hi_bound = sqrt(hi_sq) = sqrt(max) / 4
    lo_sq(N) = 4 * N * tiny / eps       (lower bound on positive sum of squares)
    lo_norm  = sqrt(lo_sq(N_res))

1. **Overflow safety**:
   - Every term in ``sum_squares(v)`` is nonnegative, so partial sums are monotone.
     Thus ``sum_squares(v) <= hi_sq`` proves that no entry is NaN/Inf, no square or
     partial sum overflowed, and every component satisfies ``|v_j| <= sqrt(max) / 4``.
   - Together, ``‖b‖² <= max / 16`` and ``‖b − Ax‖² <= max / 4`` guarantee by the
     triangle inequality that no component of ``Ax`` is NaN/Inf, no subtraction
     ``b_j − (Ax)_j`` overflowed, and ``‖b − Ax‖₂ <= sqrt(max) / 2``.
   - When ``norm`` is provided, requiring ``isfinite(norm) & (0 <= norm <= hi_bound)``
     and ``‖x‖₂ <= hi_bound`` guarantees ``norm * ‖x‖₂ <= max / 16 < max``, and
     requiring ``bound = norm * ‖x‖₂ <= hi_bound`` guarantees
     ``denom = bound + ‖b‖₂ <= sqrt(max) / 2``.

2. **Underflow, subnormal-flushing, and exact-zero safety**:
   - If ``sum_squares(v) >= lo_sq(N) = 4 * N * tiny / eps``, then all components
     whose squares underflow (``v_j² < tiny``) contribute at most
     ``N * tiny <= (eps / 4) * sum_squares(v)`` (< 0.25 ulp of the sum of squares,
     < 0.125 ulp of ``‖v‖₂``).
   - Exact-zero residuals (``b == Ax`` in every entry) are admitted whenever
     ``‖b‖²`` and ``‖x‖²`` (or ``‖Ax‖²``) satisfy their normal-range bounds: since
     ``‖b‖² <= hi_sq`` guarantees every entry of ``b`` is finite, ``all(b == Ax)``
     guarantees ``b - Ax`` is identically zero with no underflow and exact
     ``‖r‖₂ = 0``, ``backward_error = 0``, and finite zero AD cotangents.
   - Any nonzero residual whose entries all satisfy ``|r_j| < sqrt(tiny)`` (so
     ``r_sq == 0`` while ``b != Ax``) fails ``all(b == Ax)`` and falls back to the
     full ``frexp``/``ldexp`` scaled path.

3. **Autodiff safety**:
   - Reverse/forward derivatives of ``‖v‖₂`` use the unit-normalized direction
     ``u = v / ‖v‖₂`` (with ``u = 0`` where ``‖v‖₂ = 0``), and division ``r / d``
     uses ``(dr - (r / d) * dd) / d`` without forming ``d²``, avoiding spurious
     ``1 / (2 ‖v‖)`` or ``1 / d²`` overflow/underflow at small/large normal scales.
"""

from __future__ import annotations

from math import sqrt
from sys import modules
from typing import Any

import numpy as np


def _torch() -> Any:
    return modules["torch"]


def normal_range_bounds(
    real_dtype: np.dtype, n_res: int, n_x: int | None = None
) -> tuple[float, float, float, float, float, float]:
    """Return ``(lo_sq_res, lo_sq_x, hi_sq, hi_sq_r, lo_norm, hi_bound)``."""
    info = np.finfo(real_dtype)
    tiny = float(info.tiny)
    eps = float(info.eps)
    fmax = float(info.max)
    hi_sq = fmax / 16.0
    hi_sq_r = fmax / 4.0
    lo_sq_res = 4.0 * int(n_res) * tiny / eps
    lo_sq_x = 4.0 * int(n_res if n_x is None else n_x) * tiny / eps
    return lo_sq_res, lo_sq_x, hi_sq, hi_sq_r, sqrt(lo_sq_res), sqrt(hi_sq)


def supports_normal_range_dtype(dtype: np.dtype) -> bool:
    """True for IEEE float32/float64/complex64/complex128 (maxexp >= 128)."""
    return dtype.kind in "fc" and int(np.finfo(dtype).maxexp) >= 128


def _lengths_guard(
    r_sq: Any,
    b_sq: Any,
    r_exact_zero: Any,
    lo_sq_res: float,
    hi_sq: float,
    hi_sq_r: float,
) -> Any:
    """Single-source normal-range guard for ``(r_sq, b_sq)`` admitting exact zeros."""
    r_ok = ((r_sq >= lo_sq_res) & (r_sq <= hi_sq_r)) | (r_exact_zero & (r_sq == 0))
    b_ok = (b_sq >= lo_sq_res) & (b_sq <= hi_sq)
    return r_ok & b_ok


def _bound_guard(
    bound_sq: Any,
    bound: Any,
    norm_arr: Any,
    has_norm: bool,
    lo_sq_x: float,
    hi_sq: float,
    lo_norm: float,
    hi_bound: float,
    isfinite: Any,
) -> Any:
    """Single-source normal-range guard for ``‖Ax‖`` or ``norm * ‖x‖``."""
    sq_ok = (bound_sq >= lo_sq_x) & (bound_sq <= hi_sq)
    if not has_norm:
        return sq_ok
    norm_ok = isfinite(norm_arr) & (norm_arr >= 0) & (norm_arr <= hi_bound)
    prod_ok = (bound <= hi_bound) & ((norm_arr == 0) | (bound >= lo_norm))
    return sq_ok & norm_ok & prod_ok


# ---------------------------------------------------------------------------
# NumPy guarded normal-range path (accumulates float32/complex64 in float64)
# ---------------------------------------------------------------------------


def _sum_squares_numpy(x: Any) -> np.ndarray:
    """Column sum of squared magnitudes; widens float32/complex64 sums to float64."""
    if x.dtype == np.complex64:
        re, im = x.real, x.imag
        return np.sum(re * re + im * im, axis=0, dtype=np.float64)
    if x.dtype == np.float32:
        return np.sum(x * x, axis=0, dtype=np.float64)
    if x.dtype.kind == "c":
        return np.einsum("i...,i...->...", x.real, x.real) + np.einsum(
            "i...,i...->...", x.imag, x.imag
        )
    return np.einsum("i...,i...->...", x, x)


def _cast_real_numpy(x: Any, real_dtype: np.dtype) -> np.ndarray:
    arr = np.asarray(x, dtype=real_dtype)
    return arr if isinstance(x, np.ndarray) else real_dtype.type(arr)


def numpy_fast_lengths(
    a_x: Any, b: Any, res_dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray] | None:
    """Try unscaled normal-range ``(residual_norm, rhs_norm)`` on NumPy arrays."""
    if b.ndim == 0 or a_x.shape != b.shape:
        return None
    n = int(b.shape[0])
    if n <= 0 or not supports_normal_range_dtype(res_dtype):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    c_factor = 2 if res_dtype.kind == "c" else 1
    lo_sq_res, _, hi_sq, hi_sq_r, _, _ = normal_range_bounds(real_dtype, c_factor * n)
    if a_x.dtype != res_dtype:
        a_x = np.asarray(a_x, dtype=res_dtype)
    if b.dtype != res_dtype:
        b = np.asarray(b, dtype=res_dtype)
    with np.errstate(all="ignore"):
        residual = b - a_x
        r_sq = _sum_squares_numpy(residual)
        b_sq = _sum_squares_numpy(b)
        r_zero = np.all(b == a_x, axis=0)
        safe = _lengths_guard(r_sq, b_sq, r_zero, lo_sq_res, hi_sq, hi_sq_r)
        if not bool(np.all(safe)):
            return None
        return _cast_real_numpy(np.sqrt(r_sq), real_dtype), _cast_real_numpy(
            np.sqrt(b_sq), real_dtype
        )


def numpy_fast_error(
    a_x: Any,
    x: Any,
    norm: Any,
    r_norm: np.ndarray,
    b_norm: np.ndarray,
    res_dtype: np.dtype,
) -> np.ndarray | None:
    """Try unscaled normal-range backward error given already-verified ``(r_norm, b_norm)``."""
    real_dtype = np.finfo(res_dtype).dtype
    c_res = 2 if res_dtype.kind == "c" else 1
    n_res = c_res * int(a_x.shape[0])
    if norm is None:
        lo_sq_res, _, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(real_dtype, n_res)
        if a_x.dtype != res_dtype:
            a_x = np.asarray(a_x, dtype=res_dtype)
        with np.errstate(all="ignore"):
            ax_sq = _sum_squares_numpy(a_x)
            safe = _bound_guard(
                ax_sq, ax_sq, None, False, lo_sq_res, hi_sq, lo_norm, hi_bound, np.isfinite
            )
            if not bool(np.all(safe)):
                return None
            ax_norm = _cast_real_numpy(np.sqrt(ax_sq), real_dtype)
            return r_norm / (ax_norm + b_norm)
    x_dtype = np.dtype(getattr(x, "dtype", res_dtype))
    if not isinstance(x, (np.ndarray, np.generic)):
        return None
    x_arr = np.asarray(x)
    if (
        x_arr.ndim == 0
        or x_arr.shape[1:] != b_norm.shape
        or int(x_arr.shape[0]) <= 0
        or x_dtype.kind not in "fc"
        or np.finfo(x_dtype).dtype != real_dtype
    ):
        return None
    c_x = 2 if x_dtype.kind == "c" else 1
    n_x = c_x * int(x_arr.shape[0])
    _, lo_sq_x, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(real_dtype, n_res, n_x)
    if isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
        norm, (bool, np.bool_)
    ):
        norm_val = float(norm)
        if not (np.isfinite(norm_val) and 0.0 <= norm_val <= hi_bound):
            return None
        norm_arr: Any = real_dtype.type(norm_val)
    elif isinstance(norm, (np.ndarray, np.generic)):
        if (
            norm.dtype.kind not in "f"
            or np.promote_types(norm.dtype, real_dtype) != real_dtype
            or norm.ndim > b_norm.ndim
        ):
            return None
        norm_arr = np.asarray(norm, dtype=real_dtype)
    else:
        return None
    with np.errstate(all="ignore"):
        x_sq = _sum_squares_numpy(x_arr)
        x_norm = _cast_real_numpy(np.sqrt(x_sq), real_dtype)
        bound = norm_arr * x_norm
        safe = _bound_guard(
            x_sq, bound, norm_arr, True, lo_sq_x, hi_sq, lo_norm, hi_bound, np.isfinite
        )
        if not bool(np.all(safe)):
            return None
        return r_norm / (bound + b_norm)


# ---------------------------------------------------------------------------
# PyTorch guarded normal-range path (torch.compile fullgraph=True via torch.cond;
# NEVER executes Python bool(safe.all()) inside Accuracy execution paths)
# ---------------------------------------------------------------------------


def _torch_real_dtype(dt: Any) -> Any:
    torch = _torch()
    if dt == torch.complex64:
        return torch.float32
    if dt == torch.complex128:
        return torch.float64
    return dt


def _torch_promote_residual_dtype(a_dtype: Any, b_dtype: Any) -> Any | None:
    torch = _torch()
    if not (a_dtype.is_floating_point or a_dtype.is_complex):
        return None
    if not (b_dtype.is_floating_point or b_dtype.is_complex):
        return None
    promoted = torch.promote_types(a_dtype, b_dtype)
    if promoted not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        return None
    return promoted


def torch_residual_format(a_dtype: Any, b_dtype: Any) -> tuple[str, bool, bool, int, int]:
    """Dynamo-safe ``residual_format`` for PyTorch tensors using pure ``torch.finfo``."""
    torch = _torch()
    real_dts = []
    any_complex = False
    for dt in (a_dtype, b_dtype):
        if dt.is_complex:
            any_complex = True
            real_dts.append(_torch_real_dtype(dt))
        elif dt.is_floating_point:
            real_dts.append(dt)
    if real_dts:
        real_dt = real_dts[0]
        for rd in real_dts[1:]:
            real_dt = torch.promote_types(real_dt, rd)
    else:
        real_dt = torch.get_default_dtype()
    if any_complex:
        res_dt = torch.complex64 if real_dt == torch.float32 else torch.complex128
    else:
        res_dt = real_dt
    finfo = torch.finfo(real_dt)
    if finfo.bits == 32:
        maxexp, nmant = 128, 23
    elif finfo.bits == 64:
        maxexp, nmant = 1024, 52
    else:
        maxexp, nmant = 16, 10
    cast_a = (not (a_dtype.is_floating_point or a_dtype.is_complex)) or (
        _torch_real_dtype(a_dtype) != real_dt
    )
    cast_b = (not (b_dtype.is_floating_point or b_dtype.is_complex)) or (
        _torch_real_dtype(b_dtype) != real_dt
    )
    return str(res_dt).removeprefix("torch."), cast_a, cast_b, maxexp, nmant


def _torch_sum_squares(x: Any) -> Any:
    torch = _torch()
    if x.is_complex():
        x = x.resolve_conj()
        if x.dtype == torch.complex64 and x.device.type != "mps":
            re, im = x.real, x.imag
            return torch.sum(re * re + im * im, dim=0, dtype=torch.float64)
        return torch.sum(x.real * x.real + x.imag * x.imag, dim=0)
    if x.dtype == torch.float32 and x.device.type != "mps":
        return torch.sum(x * x, dim=0, dtype=torch.float64)
    return torch.sum(x * x, dim=0)


def _torch_col_norm(x: Any, real_dt: Any) -> Any:
    """AD-safe unit-normalized 2-norm with float64 accumulation for float32/complex64."""
    torch = _torch()
    if x.is_complex():
        x = x.resolve_conj()
    if real_dt == torch.float32 and x.device.type != "mps":
        wide_dt = torch.complex128 if x.is_complex() else torch.float64
        return torch.linalg.vector_norm(x.to(wide_dt), dim=0).to(real_dt)
    return torch.linalg.vector_norm(x, dim=0)


class _TorchCompiledVmapState:
    def __init__(self) -> None:
        self.depth = 0


_torch_compiled_vmap = _TorchCompiledVmapState()


def torch_in_compiled_vmap() -> bool:
    """True while tracing inside ``torch.func.vmap`` under ``torch.compile``."""
    return _torch_compiled_vmap.depth > 0


def torch_call_in_compiled_vmap(function: Any, *args: Any) -> Any:
    """Run ``function(*args)`` marked as inside a compiled ``torch.func.vmap`` region."""
    _torch_compiled_vmap.depth += 1
    try:
        return function(*args)
    finally:
        _torch_compiled_vmap.depth -= 1


def torch_compiled_backward_error_metrics(
    accuracy: Any, a_x: Any, x: Any, b: Any, norm: Any
) -> tuple[Any, Any, Any] | None:
    """Full-graph ``torch.compile`` guarded path via ``torch.cond`` (no host sync)."""
    torch = _torch()
    if not torch.compiler.is_compiling():
        return None
    fallback_mod = modules.get("structax.backends.torch_scaling")
    fallback_accuracy = getattr(fallback_mod, "accuracy", accuracy)
    torch_loops = modules.get("structax.backends.torch_loops")
    in_vmap = getattr(fallback_mod, "in_dynamo_vmap", None)
    # torch.cond fails under vmap (multi-output treespec mismatch), nonstrict_trace
    # (flat_apply weakref), and compiled jvp (_selection.active). Dispatch directly
    # to Torch's pure-tensor scaled path there (fullgraph + vmap + AD safe).
    if (
        not torch.compiler.is_dynamo_compiling()
        or _torch_compiled_vmap.depth > 0
        or (in_vmap is not None and in_vmap())
        or (torch_loops is not None and torch_loops._selection.active)
    ):
        return fallback_accuracy._backward_error_metrics_scaled(a_x, x, b, norm)
    if b.ndim == 0 or a_x.shape != b.shape:
        return None
    n = int(b.shape[0])
    if n <= 0:
        return None
    res_t_dt = _torch_promote_residual_dtype(a_x.dtype, b.dtype)
    if res_t_dt is None:
        return None
    real_t_dt = _torch_real_dtype(res_t_dt)
    finfo = torch.finfo(real_t_dt)
    tiny, eps, fmax = float(finfo.tiny), float(finfo.eps), float(finfo.max)
    c_res = 2 if res_t_dt.is_complex else 1
    n_res = c_res * n
    hi_sq = fmax / 16.0
    hi_sq_r = fmax / 4.0
    lo_sq_res = 4.0 * n_res * tiny / eps
    lo_norm = sqrt(lo_sq_res)
    hi_bound = sqrt(hi_sq)

    has_norm = norm is not None
    if has_norm:
        if x.ndim == 0 or x.shape[1:] != b.shape[1:] or int(x.shape[0]) <= 0:
            return None
        if not (x.dtype.is_floating_point or x.dtype.is_complex):
            return None
        if _torch_real_dtype(x.dtype) != real_t_dt:
            return None
        c_x = 2 if x.dtype.is_complex else 1
        lo_sq_x = 4.0 * c_x * int(x.shape[0]) * tiny / eps
        if isinstance(norm, (bool, np.bool_)):
            return None
        if isinstance(norm, (int, float, np.integer, np.floating)):
            norm_t = torch.full((), float(norm), dtype=real_t_dt, device=b.device)
        elif isinstance(norm, torch.Tensor):
            norm_tensor: Any = norm
            if not norm_tensor.dtype.is_floating_point or norm_tensor.ndim > b.ndim - 1:
                return None
            if torch.promote_types(norm_tensor.dtype, real_t_dt) != real_t_dt:
                return None
            norm_t = norm_tensor if norm_tensor.dtype == real_t_dt else norm_tensor.to(real_t_dt)
        else:
            return None
    else:
        lo_sq_x = lo_sq_res
        norm_t = torch.ones((), dtype=real_t_dt, device=b.device)

    a_c = a_x if a_x.dtype == res_t_dt else a_x.to(res_t_dt)
    b_c = b if b.dtype == res_t_dt else b.to(res_t_dt)
    x_c = x if has_norm else a_c

    # Under autograd, torch.cond requires matching backward grad strides across branches;
    # dispatch directly to Torch's pure-tensor scaled path (fullgraph AD + vmap safe).
    if torch.is_grad_enabled() and any(t.requires_grad for t in (a_c, x_c, b_c, norm_t)):
        return fallback_accuracy._backward_error_metrics_scaled(
            a_c, x_c, b_c, norm_t if has_norm else None
        )

    with torch.no_grad():
        a_d, b_d, x_d, n_d = a_c.detach(), b_c.detach(), x_c.detach(), norm_t.detach()
        r_d = b_d - a_d
        r_sq = _torch_sum_squares(r_d)
        b_sq = _torch_sum_squares(b_d)
        bound_sq = _torch_sum_squares(x_d)
        r_zero = torch.all(b_d == a_d, dim=0)
        bound_val = n_d * torch.sqrt(torch.clamp(bound_sq, min=0.0)) if has_norm else bound_sq
        safe = _lengths_guard(r_sq, b_sq, r_zero, lo_sq_res, hi_sq, hi_sq_r) & _bound_guard(
            bound_sq,
            bound_val,
            n_d,
            has_norm,
            lo_sq_x,
            hi_sq,
            lo_norm,
            hi_bound,
            torch.isfinite,
        )
        all_safe = torch.all(safe)

    def fast_branch(a_i: Any, x_i: Any, b_i: Any, n_i: Any) -> tuple[Any, Any, Any]:
        rn = _torch_col_norm(b_i - a_i, real_t_dt)
        bn = _torch_col_norm(b_i, real_t_dt)
        xn = _torch_col_norm(x_i if has_norm else a_i, real_t_dt)
        bound = n_i * xn if has_norm else xn
        return (rn / (bound + bn)).clone(), rn.clone(), bn.clone()

    def slow_branch(a_i: Any, x_i: Any, b_i: Any, n_i: Any) -> tuple[Any, Any, Any]:
        err, rn, bn = fallback_accuracy._backward_error_metrics_scaled(
            a_i, x_i, b_i, n_i if has_norm else None
        )
        return err.clone(), rn.clone(), bn.clone()

    return torch.cond(all_safe, fast_branch, slow_branch, (a_c, x_c, b_c, norm_t))


# ---------------------------------------------------------------------------
# JAX guarded normal-range path (single Primitive supporting jit, grad, jvp,
# single/nested vmap; eager non-traced JAX uses direct check without lax.cond)
# ---------------------------------------------------------------------------

_JAX_PRIMITIVE: Any = None


def _jax_sum_sq(v: Any, axis: int, jnp: Any) -> Any:
    if jnp.iscomplexobj(v):
        re, im = v.real, v.imag
        return jnp.sum(re * re + im * im, axis=axis)
    return jnp.sum(v * v, axis=axis)


def _jax_norm_and_jvp(v: Any, dv: Any, axis: int, jnp: Any) -> tuple[Any, Any]:
    """Euclidean 2-norm and its unit-normalized JVP along ``axis`` (AD-safe at all scales)."""
    sq = _jax_sum_sq(v, axis, jnp)
    zero = sq == 0
    nrm = jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, sq)))
    safe_nrm = jnp.where(zero, 1, nrm)
    u = jnp.where(jnp.expand_dims(zero, axis), 0, v / jnp.expand_dims(safe_nrm, axis))
    if jnp.iscomplexobj(v):
        dnrm = jnp.sum((u.conj() * dv).real, axis=axis)
    else:
        dnrm = jnp.sum(u * dv, axis=axis)
    return nrm, dnrm


def _align_trail(arr: Any, batch_dims: int, target_trail_ndim: int, jnp: Any) -> Any:
    """Right-align trailing column/norm axes while keeping the leading ``batch_dims`` fixed."""
    cur_trail_ndim = arr.ndim - batch_dims
    if cur_trail_ndim >= target_trail_ndim:
        return arr
    pad = (1,) * (target_trail_ndim - cur_trail_ndim)
    return jnp.reshape(arr, (*arr.shape[:batch_dims], *pad, *arr.shape[batch_dims:]))


def _jax_fast_and_safe(
    a_x: Any, x: Any, b: Any, norm: Any, *, batch_dims: int, has_norm: bool, jnp: Any
) -> tuple[Any, tuple[Any, Any, Any]]:
    """Compute ``(all_safe, (err, r_norm, b_norm))`` in one pass over ``(r, b, x/ax)``."""
    real_dtype = np.finfo(b.dtype).dtype
    c_res = 2 if jnp.iscomplexobj(b) else 1
    n_res = c_res * int(b.shape[batch_dims])
    c_x = 2 if jnp.iscomplexobj(x) else 1
    n_x = c_x * int(x.shape[batch_dims]) if has_norm else n_res
    lo_sq_res, lo_sq_x, hi_sq, hi_sq_r, lo_norm, hi_bound = normal_range_bounds(
        real_dtype, n_res, n_x
    )
    r = b - a_x
    r_sq = _jax_sum_sq(r, batch_dims, jnp)
    b_sq = _jax_sum_sq(b, batch_dims, jnp)
    bound_sq = _jax_sum_sq(x if has_norm else a_x, batch_dims, jnp)
    r_zero = jnp.all(b == a_x, axis=batch_dims)

    rn = jnp.where(r_zero, 0, jnp.sqrt(jnp.where(r_zero, 1, r_sq)))
    bn = jnp.sqrt(b_sq)
    xn = jnp.sqrt(bound_sq)

    col_ndim = b.ndim - batch_dims - 1
    if has_norm:
        trail_ndim = max(col_ndim, norm.ndim - batch_dims)
        rn_e = _align_trail(rn, batch_dims, trail_ndim, jnp)
        bn_e = _align_trail(bn, batch_dims, trail_ndim, jnp)
        xn_e = _align_trail(xn, batch_dims, trail_ndim, jnp)
        norm_e = _align_trail(norm, batch_dims, trail_ndim, jnp)
        bound_sq_e = _align_trail(bound_sq, batch_dims, trail_ndim, jnp)
        bound = norm_e * xn_e
        err = rn_e / (bound + bn_e)
    else:
        norm_e = norm
        bound_sq_e = bound_sq
        bound = xn
        err = rn / (bound + bn)

    len_safe = _lengths_guard(r_sq, b_sq, r_zero, lo_sq_res, hi_sq, hi_sq_r)
    bnd_safe = _bound_guard(
        bound_sq_e, bound, norm_e, has_norm, lo_sq_x, hi_sq, lo_norm, hi_bound, jnp.isfinite
    )
    return jnp.all(len_safe) & jnp.all(bnd_safe), (err, rn, bn)


def _get_jax_primitive() -> Any:
    global _JAX_PRIMITIVE
    if _JAX_PRIMITIVE is not None:
        return _JAX_PRIMITIVE

    import jax
    import jax.numpy as jnp
    from jax.core import ShapedArray
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir

    def _slow_batched(a_x: Any, x: Any, b: Any, norm: Any, batch_dims: int, has_norm: bool) -> Any:
        jax_accuracy = modules["structax.backends.jax_scaling"].accuracy

        def single(a: Any, xv: Any, bv: Any, nv: Any) -> Any:
            return jax_accuracy._backward_error_metrics_scaled(a, xv, bv, nv if has_norm else None)

        fn = single
        for _ in range(batch_dims):
            fn = jax.vmap(fn)
        return fn(a_x, x, b, norm)

    def _fast_jvp_core(
        primals: tuple[Any, ...], tangents: tuple[Any, ...], batch_dims: int, has_norm: bool
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
        a_x, x, b, norm = primals
        da_x, dx, db, dnorm = tangents
        rn, drn = _jax_norm_and_jvp(b - a_x, db - da_x, batch_dims, jnp)
        bn, dbn = _jax_norm_and_jvp(b, db, batch_dims, jnp)
        col_ndim = b.ndim - batch_dims - 1
        if has_norm:
            xn, dxn = _jax_norm_and_jvp(x, dx, batch_dims, jnp)
            trail_ndim = max(col_ndim, norm.ndim - batch_dims)
            rn_e = _align_trail(rn, batch_dims, trail_ndim, jnp)
            drn_e = _align_trail(drn, batch_dims, trail_ndim, jnp)
            bn_e = _align_trail(bn, batch_dims, trail_ndim, jnp)
            dbn_e = _align_trail(dbn, batch_dims, trail_ndim, jnp)
            xn_e = _align_trail(xn, batch_dims, trail_ndim, jnp)
            dxn_e = _align_trail(dxn, batch_dims, trail_ndim, jnp)
            norm_e = _align_trail(norm, batch_dims, trail_ndim, jnp)
            dnorm_e = _align_trail(dnorm, batch_dims, trail_ndim, jnp)
            bound = norm_e * xn_e
            dbound = dnorm_e * xn_e + norm_e * dxn_e
            denom = bound + bn_e
            err = rn_e / denom
            derr = (drn_e - err * (dbound + dbn_e)) / denom
        else:
            bound, dbound = _jax_norm_and_jvp(a_x, da_x, batch_dims, jnp)
            denom = bound + bn
            err = rn / denom
            derr = (drn - err * (dbound + dbn)) / denom
        return (err, rn, bn), (derr, drn, dbn)

    prim = Primitive("structax_backward_error_metrics")
    prim.multiple_results = True

    def _eager_impl(a_x: Any, x: Any, b: Any, norm: Any, *, batch_dims: int, has_norm: bool) -> Any:
        all_safe, fast_out = _jax_fast_and_safe(
            a_x, x, b, norm, batch_dims=batch_dims, has_norm=has_norm, jnp=jnp
        )
        if bool(all_safe):
            return fast_out
        return _slow_batched(a_x, x, b, norm, batch_dims, has_norm)

    def _traced_impl(
        a_x: Any, x: Any, b: Any, norm: Any, *, batch_dims: int, has_norm: bool
    ) -> Any:
        all_safe, fast_out = _jax_fast_and_safe(
            a_x, x, b, norm, batch_dims=batch_dims, has_norm=has_norm, jnp=jnp
        )
        return jax.lax.cond(
            all_safe,
            lambda operands: operands[4],
            lambda operands: _slow_batched(
                operands[0], operands[1], operands[2], operands[3], batch_dims, has_norm
            ),
            (a_x, x, b, norm, fast_out),
        )

    def _abstract(a_x: Any, x: Any, b: Any, norm: Any, *, batch_dims: int, has_norm: bool) -> Any:
        real_dt = np.finfo(b.dtype).dtype
        batch_shape = b.shape[:batch_dims]
        col_shape = b.shape[batch_dims + 1 :]
        if has_norm:
            err_trail = np.broadcast_shapes(col_shape, norm.shape[batch_dims:])
        else:
            err_trail = col_shape
        err_shape = (*batch_shape, *err_trail)
        r_shape = (*batch_shape, *col_shape)
        return (
            ShapedArray(err_shape, real_dt),
            ShapedArray(r_shape, real_dt),
            ShapedArray(r_shape, real_dt),
        )

    def _jvp(primals: Any, tangents: Any, *, batch_dims: int, has_norm: bool) -> Any:
        a_x, x, b, norm = primals
        t_clean = tuple(
            jnp.zeros_like(p) if isinstance(t, ad.Zero) else t
            for p, t in zip(primals, tangents, strict=True)
        )
        all_safe, _ = _jax_fast_and_safe(
            jax.lax.stop_gradient(a_x),
            jax.lax.stop_gradient(x),
            jax.lax.stop_gradient(b),
            jax.lax.stop_gradient(norm),
            batch_dims=batch_dims,
            has_norm=has_norm,
            jnp=jnp,
        )

        def fast_branch(op: Any) -> Any:
            return _fast_jvp_core(op[0], op[1], batch_dims, has_norm)

        def slow_branch(op: Any) -> Any:
            return jax.jvp(
                lambda a, xv, bv, nv: _slow_batched(a, xv, bv, nv, batch_dims, has_norm),
                op[0],
                op[1],
            )

        return jax.lax.cond(all_safe, fast_branch, slow_branch, (primals, t_clean))

    def _batch(args: Any, axes: Any, *, batch_dims: int, has_norm: bool) -> Any:
        size = next(a.shape[d] for a, d in zip(args, axes, strict=True) if d is not None)
        moved = tuple(
            jnp.broadcast_to(jnp.expand_dims(a, 0), (size, *a.shape))
            if d is None
            else jnp.moveaxis(a, d, 0)
            for a, d in zip(args, axes, strict=True)
        )
        out = prim.bind(*moved, batch_dims=batch_dims + 1, has_norm=has_norm)
        return out, (0, 0, 0)

    prim.def_impl(_eager_impl)
    prim.def_abstract_eval(_abstract)
    mlir.register_lowering(prim, mlir.lower_fun(_traced_impl, multiple_results=True))
    ad.primitive_jvps[prim] = _jvp
    batching.primitive_batchers[prim] = _batch
    _JAX_PRIMITIVE = prim
    return prim


def jax_guarded_backward_error_metrics(
    accuracy: Any, a_x: Any, x: Any, b: Any, norm: Any, res_dtype: np.dtype
) -> tuple[Any, Any, Any] | None:
    """Guarded normal-range path for traced JAX arrays (supports jit/grad/jvp/vmap)."""
    import jax.numpy as jnp
    from jax.core import Tracer

    if b.ndim == 0 or a_x.shape != b.shape:
        return None
    if int(b.shape[0]) <= 0 or not supports_normal_range_dtype(res_dtype):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    a_c = jnp.asarray(a_x, dtype=res_dtype)
    b_c = jnp.asarray(b, dtype=res_dtype)
    has_norm = norm is not None
    if has_norm:
        x_dt = np.dtype(getattr(x, "dtype", res_dtype))
        if (
            getattr(x, "ndim", 0) == 0
            or tuple(x.shape[1:]) != tuple(b_c.shape[1:])
            or int(x.shape[0]) <= 0
            or x_dt.kind not in "fc"
            or np.finfo(x_dt).dtype != real_dtype
        ):
            return None
        x_c = jnp.asarray(x)
        if isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
            norm, (bool, np.bool_)
        ):
            norm_c = jnp.asarray(float(norm), dtype=real_dtype)
        else:
            norm_dt = np.dtype(getattr(norm, "dtype", object))
            if norm_dt.kind != "f" or np.promote_types(norm_dt, real_dtype) != real_dtype:
                return None
            norm_c = jnp.asarray(norm, dtype=real_dtype)
            try:
                np.broadcast_shapes(b_c.shape[1:], norm_c.shape)
            except ValueError:
                return None
    else:
        x_c = a_c
        norm_c = jnp.asarray(1.0, dtype=real_dtype)

    if not any(isinstance(v, Tracer) for v in (a_c, x_c, b_c, norm_c)):
        all_safe, fast_out = _jax_fast_and_safe(
            a_c, x_c, b_c, norm_c, batch_dims=0, has_norm=has_norm, jnp=jnp
        )
        if not isinstance(all_safe, Tracer):
            if bool(all_safe):
                return fast_out
            return accuracy._backward_error_metrics_scaled(a_x, x, b, norm)

    prim = _get_jax_primitive()
    return tuple(prim.bind(a_c, x_c, b_c, norm_c, batch_dims=0, has_norm=has_norm))


def jax_eager_fast_lengths(a_x: Any, b: Any, res_dtype: np.dtype) -> tuple[Any, Any] | None:
    """Fast normal-range ``(r_norm, b_norm)`` for eager non-traced JAX arrays."""
    import jax.numpy as jnp
    from jax.core import Tracer

    if b.ndim == 0 or a_x.shape != b.shape or int(b.shape[0]) <= 0:
        return None
    if not supports_normal_range_dtype(res_dtype):
        return None
    a_c = jnp.asarray(a_x, dtype=res_dtype)
    b_c = jnp.asarray(b, dtype=res_dtype)
    if isinstance(a_c, Tracer) or isinstance(b_c, Tracer):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    c_res = 2 if res_dtype.kind == "c" else 1
    lo_sq_res, _, hi_sq, hi_sq_r, _, _ = normal_range_bounds(real_dtype, c_res * int(b_c.shape[0]))
    r = b_c - a_c
    if isinstance(r, Tracer):
        return None
    r_sq = _jax_sum_sq(r, 0, jnp)
    b_sq = _jax_sum_sq(b_c, 0, jnp)
    r_zero = jnp.all(b_c == a_c, axis=0)
    all_safe = jnp.all(_lengths_guard(r_sq, b_sq, r_zero, lo_sq_res, hi_sq, hi_sq_r))
    if isinstance(all_safe, Tracer) or not bool(all_safe):
        return None
    return jnp.where(r_zero, 0, jnp.sqrt(jnp.where(r_zero, 1, r_sq))), jnp.sqrt(b_sq)


def jax_eager_fast_error(
    a_x: Any, x: Any, norm: Any, r_norm: Any, b_norm: Any, res_dtype: np.dtype
) -> Any | None:
    """Fast normal-range backward error for eager non-traced JAX arrays."""
    import jax.numpy as jnp
    from jax.core import Tracer

    real_dtype = np.finfo(res_dtype).dtype
    c_res = 2 if res_dtype.kind == "c" else 1
    n_res = c_res * int(a_x.shape[0])
    if norm is None:
        a_c = jnp.asarray(a_x, dtype=res_dtype)
        if isinstance(a_c, Tracer):
            return None
        lo_sq_res, _, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(real_dtype, n_res)
        ax_sq = _jax_sum_sq(a_c, 0, jnp)
        all_safe = jnp.all(
            _bound_guard(
                ax_sq, ax_sq, None, False, lo_sq_res, hi_sq, lo_norm, hi_bound, jnp.isfinite
            )
        )
        if isinstance(all_safe, Tracer) or not bool(all_safe):
            return None
        return r_norm / (jnp.sqrt(ax_sq) + b_norm)
    x_dt = np.dtype(getattr(x, "dtype", res_dtype))
    if (
        getattr(x, "ndim", 0) == 0
        or tuple(x.shape[1:]) != tuple(b_norm.shape)
        or int(x.shape[0]) <= 0
        or x_dt.kind not in "fc"
        or np.finfo(x_dt).dtype != real_dtype
    ):
        return None
    x_c = jnp.asarray(x)
    if isinstance(x_c, Tracer):
        return None
    c_x = 2 if x_dt.kind == "c" else 1
    _, lo_sq_x, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(
        real_dtype, n_res, c_x * int(x_c.shape[0])
    )
    if isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
        norm, (bool, np.bool_)
    ):
        norm_c = jnp.asarray(float(norm), dtype=real_dtype)
    else:
        norm_dt = np.dtype(getattr(norm, "dtype", object))
        if norm_dt.kind != "f" or np.promote_types(norm_dt, real_dtype) != real_dtype:
            return None
        norm_c = jnp.asarray(norm, dtype=real_dtype)
        if isinstance(norm_c, Tracer):
            return None
        try:
            np.broadcast_shapes(b_norm.shape, norm_c.shape)
        except ValueError:
            return None
    x_sq = _jax_sum_sq(x_c, 0, jnp)
    bound = norm_c * jnp.sqrt(x_sq)
    all_safe = jnp.all(
        _bound_guard(x_sq, bound, norm_c, True, lo_sq_x, hi_sq, lo_norm, hi_bound, jnp.isfinite)
    )
    if isinstance(all_safe, Tracer) or not bool(all_safe):
        return None
    return r_norm / (bound + b_norm)
