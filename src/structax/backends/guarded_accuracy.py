"""Guarded normal-range fast path for ``backward_error`` and ``backward_error_metrics``.

Mathematical proof of overflow and underflow safety
---------------------------------------------------
Let the working real IEEE floating-point format (``float32`` or ``float64``, or the
real component format of ``complex64`` / ``complex128``) have parameters
``tiny = finfo.tiny`` (smallest positive normal), ``max = finfo.max``, and
``eps = finfo.eps``.  Let ``N`` be the number of real squared components summed per
column (``n`` for real vectors of length ``n``, ``2n`` for complex vectors of length
``n``).

Define:
    hi_sq    = max / 16                 (upper bound on ‖b‖², ‖Ax‖², ‖x‖²)
    hi_sq_r  = max / 4                  (upper bound on ‖b − Ax‖²)
    hi_bound = sqrt(hi_sq) = sqrt(max) / 4
    lo_sq(N) = 4 * N * tiny / eps       (lower bound on sum of squares of N terms)
    lo_norm  = sqrt(lo_sq(N_res))

1. **Overflow safety**:
   - Every term in ``sum_squares(v)`` is nonnegative, so partial sums are monotone.
     Thus ``sum_squares(v) <= hi_sq`` proves that no entry is NaN/Inf, no square or
     partial sum overflowed, and every component satisfies ``|v_j| <= sqrt(max) / 4``.
   - Together, ``‖b‖² <= max / 16`` and ``‖b − Ax‖² <= max / 4`` guarantee by the
     triangle inequality that no component of ``Ax`` is NaN/Inf, no subtraction
     ``b_j − (Ax)_j`` overflowed, and ``‖b − Ax‖₂ <= sqrt(max) / 2``.
   - When ``norm`` is provided, requiring ``isfinite(norm) & (0 <= norm <= hi_bound)``
     together with ``‖x‖₂ <= hi_bound`` guarantees ``norm * ‖x‖₂ <= max / 16 < max``
     (cannot overflow), and requiring ``bound = norm * ‖x‖₂ <= hi_bound`` guarantees
     ``denom = bound + ‖b‖₂ <= sqrt(max) / 2``, so even ``denom² <= max / 4 < max``
     in reverse-mode AD of ``r_norm / denom`` cannot overflow.

2. **Underflow and subnormal-flushing safety**:
   - If ``sum_squares(v) >= lo_sq(N) = 4 * N * tiny / eps``, then all components whose
     squares underflow (``v_j² < tiny``) contribute at most ``N * tiny <= (eps / 4) *
     sum_squares(v)`` (< 0.25 ulp of the sum of squares).
   - Likewise, any entry where ``b_j − (Ax)_j`` flushes a subnormal (``< tiny``) to
     zero on FTZ hardware contributes at most ``N * tiny² << (tiny * eps / 4) * ‖r‖²``
     to ``‖b − Ax‖²`` when ``‖r‖² >= lo_sq(N_res)``.
   - Requiring ``r_sq >= lo_sq(N_res)``, ``b_sq >= lo_sq(N_res)``, and
     ``bound_sq >= lo_sq(N_bound)`` keeps every ``sqrt`` strictly away from zero
     (smooth, finite VJP/JVP).  When ``norm > 0``, additionally requiring
     ``bound >= lo_norm`` guarantees ``denom >= lo_norm``, so
     ``denom² >= 4 * N_res * tiny / eps >> tiny`` cannot underflow in division VJP.

Whenever any column falls outside these bounds (zero residual, zero RHS, subnormals,
mixed-scale cancellation/underflow, near-overflow, negative/nonfinite ``norm``, or
NaN/Inf entries), the guard rejects the fast path and falls back to the full
``frexp``/``ldexp`` scaled implementation.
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


def _sum_squares_numpy(x: Any) -> np.ndarray:
    if x.dtype.kind == "c":
        return np.einsum("i...,i...->...", x.real, x.real) + np.einsum(
            "i...,i...->...", x.imag, x.imag
        )
    return np.einsum("i...,i...->...", x, x)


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
        safe = (r_sq >= lo_sq_res) & (r_sq <= hi_sq_r) & (b_sq >= lo_sq_res) & (b_sq <= hi_sq)
        if not bool(np.all(safe)):
            return None
        return np.sqrt(r_sq), np.sqrt(b_sq)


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
        lo_sq_res, _, hi_sq, _, _, _ = normal_range_bounds(real_dtype, n_res)
        if a_x.dtype != res_dtype:
            a_x = np.asarray(a_x, dtype=res_dtype)
        with np.errstate(all="ignore"):
            ax_sq = _sum_squares_numpy(a_x)
            if not bool(np.all((ax_sq >= lo_sq_res) & (ax_sq <= hi_sq))):
                return None
            return r_norm / (np.sqrt(ax_sq) + b_norm)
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
        if not bool(np.all(np.isfinite(norm_arr) & (norm_arr >= 0) & (norm_arr <= hi_bound))):
            return None
        x_sq = _sum_squares_numpy(x)
        if not bool(np.all((x_sq >= lo_sq_x) & (x_sq <= hi_sq))):
            return None
        bound = norm_arr * np.sqrt(x_sq)
        if not bool(np.all((bound <= hi_bound) & ((norm_arr == 0) | (bound >= lo_norm)))):
            return None
        return r_norm / (bound + b_norm)


# ---------------------------------------------------------------------------
# PyTorch guarded normal-range path
# ---------------------------------------------------------------------------


def _torch_is_mapped(*values: Any) -> bool:
    torch = _torch()

    ft = torch._C._functorch
    for value in values:
        cur = value
        while isinstance(cur, torch.Tensor) and ft.is_functorch_wrapped_tensor(cur):
            if ft.is_batchedtensor(cur):
                return True
            cur = ft.get_unwrapped(cur)
    return False


def _torch_sum_squares(x: Any) -> Any:
    torch = _torch()

    if x.is_complex():
        x = x.resolve_conj()
        return torch.einsum("i...,i...->...", x.real, x.real) + torch.einsum(
            "i...,i...->...", x.imag, x.imag
        )
    return torch.einsum("i...,i...->...", x, x)


def _torch_dtype(np_dt: np.dtype) -> Any:
    torch = _torch()

    return getattr(torch, np_dt.name)


def torch_fast_lengths(a_x: Any, b: Any, res_dtype: np.dtype) -> tuple[Any, Any] | None:
    """Eager unmapped PyTorch normal-range ``(residual_norm, rhs_norm)`` fast path."""
    torch = _torch()

    if (
        torch.compiler.is_compiling()
        or _torch_is_mapped(a_x, b)
        or torch.autograd.forward_ad._current_level >= 0
        or b.ndim == 0
        or a_x.shape != b.shape
    ):
        return None
    n = int(b.shape[0])
    if n <= 0 or not supports_normal_range_dtype(res_dtype):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    c_factor = 2 if res_dtype.kind == "c" else 1
    lo_sq_res, _, hi_sq, hi_sq_r, _, _ = normal_range_bounds(real_dtype, c_factor * n)
    t_res = _torch_dtype(res_dtype)
    a_c = a_x.to(t_res) if a_x.dtype != t_res else a_x
    b_c = b.to(t_res) if b.dtype != t_res else b
    residual = b_c - a_c
    r_sq = _torch_sum_squares(residual)
    b_sq = _torch_sum_squares(b_c)
    with torch.no_grad():
        r_d, b_d = r_sq.detach(), b_sq.detach()
        safe = (r_d >= lo_sq_res) & (r_d <= hi_sq_r) & (b_d >= lo_sq_res) & (b_d <= hi_sq)
        if not bool(safe.all()):
            return None
    return torch.sqrt(r_sq), torch.sqrt(b_sq)


def torch_fast_error(
    a_x: Any,
    x: Any,
    norm: Any,
    r_norm: Any,
    b_norm: Any,
    res_dtype: np.dtype,
) -> Any | None:
    """Eager unmapped PyTorch normal-range error given verified ``(r_norm, b_norm)``."""
    torch = _torch()

    if (
        torch.compiler.is_compiling()
        or _torch_is_mapped(a_x, x, norm)
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    c_res = 2 if res_dtype.kind == "c" else 1
    n_res = c_res * int(a_x.shape[0])
    if norm is None:
        lo_sq_res, _, hi_sq, _, _, _ = normal_range_bounds(real_dtype, n_res)
        t_res = _torch_dtype(res_dtype)
        a_c = a_x.to(t_res) if a_x.dtype != t_res else a_x
        ax_sq = _torch_sum_squares(a_c)
        with torch.no_grad():
            ad = ax_sq.detach()
            if not bool(((ad >= lo_sq_res) & (ad <= hi_sq)).all()):
                return None
        return r_norm / (torch.sqrt(ax_sq) + b_norm)
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim == 0
        or x.shape[1:] != b_norm.shape
        or int(x.shape[0]) <= 0
    ):
        return None
    x_np_dt = np.dtype(str(x.dtype).removeprefix("torch."))
    if x_np_dt.kind not in "fc" or np.finfo(x_np_dt).dtype != real_dtype:
        return None
    t_real = _torch_dtype(real_dtype)
    if isinstance(norm, torch.Tensor):
        n_np_dt = np.dtype(str(norm.dtype).removeprefix("torch."))
        if (
            n_np_dt.kind != "f"
            or np.promote_types(n_np_dt, real_dtype) != real_dtype
            or norm.ndim > b_norm.ndim
        ):
            return None
        norm_t = norm.to(t_real) if norm.dtype != t_real else norm
    elif isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
        norm, (bool, np.bool_)
    ):
        norm_t = torch.as_tensor(float(norm), dtype=t_real, device=b_norm.device)
    else:
        return None
    c_x = 2 if x_np_dt.kind == "c" else 1
    n_x = c_x * int(x.shape[0])
    _, lo_sq_x, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(real_dtype, n_res, n_x)
    x_sq = _torch_sum_squares(x)
    with torch.no_grad():
        nd, xd = norm_t.detach(), x_sq.detach()
        ok = (
            torch.isfinite(nd).all()
            & (nd >= 0).all()
            & (nd <= hi_bound).all()
            & ((xd >= lo_sq_x) & (xd <= hi_sq)).all()
        )
        if not bool(ok):
            return None
    x_norm = torch.sqrt(x_sq)
    bound = norm_t * x_norm
    with torch.no_grad():
        bd, nd = bound.detach(), norm_t.detach()
        if not bool(((bd <= hi_bound) & ((nd == 0) | (bd >= lo_norm))).all()):
            return None
    return r_norm / (bound + b_norm)


_TORCH_EXPONENTS: dict[str, tuple[int, int]] = {
    "float16": (16, 10),
    "bfloat16": (128, 7),
    "float32": (128, 23),
    "float64": (1024, 52),
    "complex64": (128, 23),
    "complex128": (1024, 52),
}


def _torch_real_dtype(torch: Any, dt: Any) -> Any:
    if dt == torch.complex64:
        return torch.float32
    if dt == torch.complex128:
        return torch.float64
    return dt


def torch_residual_format(a_dtype: Any, b_dtype: Any) -> tuple[str, bool, bool, int, int]:
    """Dynamo-safe ``residual_format`` for PyTorch tensors using pure Torch dtype ops."""
    torch = _torch()
    a_float = a_dtype.is_floating_point or a_dtype.is_complex
    b_float = b_dtype.is_floating_point or b_dtype.is_complex
    if a_float and b_float:
        t_res = torch.promote_types(a_dtype, b_dtype)
    elif a_float:
        t_res = a_dtype
    elif b_float:
        t_res = b_dtype
    elif a_dtype in (torch.int64, torch.uint64) or b_dtype in (torch.int64, torch.uint64):
        t_res = torch.float64
    else:
        t_res = torch.get_default_dtype()
    res_real = _torch_real_dtype(torch, t_res)
    cast_a = (not a_float) or (_torch_real_dtype(torch, a_dtype) != res_real)
    cast_b = (not b_float) or (_torch_real_dtype(torch, b_dtype) != res_real)
    name = str(t_res).removeprefix("torch.")
    maxexp, nmant = _TORCH_EXPONENTS[name]
    return name, cast_a, cast_b, maxexp, nmant


def torch_compiled_backward_error_metrics(
    accuracy: Any, a_x: Any, x: Any, b: Any, norm: Any
) -> tuple[Any, Any, Any] | None:
    """Guarded normal-range fast path for ``torch.compile(fullgraph=True)`` via ``torch.cond``."""
    torch = _torch()

    if (
        not torch.compiler.is_compiling()
        or torch.autograd.forward_ad._current_level >= 0
        or b.ndim == 0
        or a_x.shape != b.shape
    ):
        return None
    if not (a_x.is_floating_point() or a_x.is_complex()) or not (
        b.is_floating_point() or b.is_complex()
    ):
        return None
    t_res = torch.promote_types(a_x.dtype, b.dtype)
    if t_res not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        return None
    n = int(b.shape[0])
    if n <= 0:
        return None
    t_real = _torch_real_dtype(torch, t_res)
    info = torch.finfo(t_real)
    has_norm = norm is not None
    if has_norm:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim == 0
            or x.shape[1:] != b.shape[1:]
            or int(x.shape[0]) <= 0
            or not (x.is_floating_point() or x.is_complex())
            or _torch_real_dtype(torch, x.dtype) != t_real
        ):
            return None
        if isinstance(norm, torch.Tensor):
            if (
                not norm.is_floating_point()
                or torch.promote_types(norm.dtype, t_real) != t_real
                or norm.ndim > b.ndim - 1
            ):
                return None
            norm_t = norm.to(t_real) if norm.dtype != t_real else norm
        elif isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
            norm, (bool, np.bool_)
        ):
            norm_t = torch.as_tensor(float(norm), dtype=t_real, device=b.device)
        else:
            return None
        n_x = (2 if x.is_complex() else 1) * int(x.shape[0])
    else:
        norm_t = torch.zeros((), dtype=t_real, device=b.device)
        n_x = (2 if t_res.is_complex else 1) * n

    n_res = (2 if t_res.is_complex else 1) * n
    hi_sq = float(info.max) / 16.0
    hi_sq_r = float(info.max) / 4.0
    lo_sq_res = 4.0 * n_res * float(info.tiny) / float(info.eps)
    lo_sq_x = 4.0 * n_x * float(info.tiny) / float(info.eps)
    lo_norm = sqrt(lo_sq_res)
    hi_bound = sqrt(hi_sq)

    a_c = a_x.to(t_res) if a_x.dtype != t_res else a_x
    b_c = b.to(t_res) if b.dtype != t_res else b
    x_c = x if has_norm else a_c

    with torch.no_grad():
        a_d, x_d, b_d, n_d = a_c.detach(), x_c.detach(), b_c.detach(), norm_t.detach()
        r_sq = _torch_sum_squares(b_d - a_d)
        b_sq = _torch_sum_squares(b_d)
        bound_sq = _torch_sum_squares(x_d if has_norm else a_d)
        safe = (
            (r_sq >= lo_sq_res)
            & (r_sq <= hi_sq_r)
            & (b_sq >= lo_sq_res)
            & (b_sq <= hi_sq)
            & (bound_sq >= lo_sq_x)
            & (bound_sq <= hi_sq)
        )
        if has_norm:
            n_ok = torch.isfinite(n_d) & (n_d >= 0) & (n_d <= hi_bound)
            safe_bsq = torch.where(bound_sq > 0, bound_sq, torch.ones_like(bound_sq))
            bound = n_d * torch.where(
                bound_sq > 0, torch.sqrt(safe_bsq), torch.zeros_like(bound_sq)
            )
            safe = safe & n_ok & (bound <= hi_bound) & ((n_d == 0) | (bound >= lo_norm))
        pred = safe.all()

    def fast_branch(a_i, x_i, b_i, n_i):
        rn = torch.sqrt(_torch_sum_squares(b_i - a_i))
        bn = torch.sqrt(_torch_sum_squares(b_i))
        xn = torch.sqrt(_torch_sum_squares(x_i if has_norm else a_i))
        bound_i = n_i * xn if has_norm else xn
        return (rn / (bound_i + bn)).clone(), rn.clone(), bn.clone()

    torch_scaling = modules.get("structax.backends.torch_scaling")
    fallback_accuracy = torch_scaling.accuracy if torch_scaling is not None else accuracy

    def slow_branch(a_i, x_i, b_i, n_i):
        err, rn, bn = fallback_accuracy._backward_error_metrics_scaled(
            a_i, x_i, b_i, n_i if has_norm else None
        )
        return err.clone(), rn.clone(), bn.clone()

    return torch.cond(pred, fast_branch, slow_branch, (a_c, x_c, b_c, norm_t))


# ---------------------------------------------------------------------------
# JAX guarded normal-range Primitive (supports jit, grad, jvp, vmap, nested vmap)
# ---------------------------------------------------------------------------

_JAX_PRIMITIVE: Any = None


def _get_jax_primitive() -> Any:
    global _JAX_PRIMITIVE
    if _JAX_PRIMITIVE is not None:
        return _JAX_PRIMITIVE

    import jax
    import jax.numpy as jnp
    from jax.core import ShapedArray
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir

    def _sum_sq(x: Any, axis: int) -> Any:
        if jnp.iscomplexobj(x):
            return jnp.sum(x.real * x.real + x.imag * x.imag, axis=axis)
        return jnp.sum(x * x, axis=axis)

    def _align_norm(norm: Any, target: Any, batch_dims: int) -> Any:
        extra = target.ndim - norm.ndim
        if extra > 0:
            shape = norm.shape[:batch_dims] + (1,) * extra + norm.shape[batch_dims:]
            return jnp.reshape(norm, shape)
        return norm

    def _eval_pred_and_fast(
        ax: Any, x: Any, b: Any, norm: Any, *, has_norm: bool, batch_dims: int
    ) -> tuple[Any, Any, Any, Any]:
        axis = batch_dims
        real_dtype = np.finfo(b.dtype).dtype
        c_res = 2 if jnp.iscomplexobj(b) else 1
        n_res = c_res * int(b.shape[axis])
        n_x = ((2 if jnp.iscomplexobj(x) else 1) * int(x.shape[axis])) if has_norm else n_res
        lo_sq_res, lo_sq_x, hi_sq, hi_sq_r, lo_norm, hi_bound = normal_range_bounds(
            real_dtype, n_res, n_x
        )

        r = b - ax
        r_sq = _sum_sq(r, axis)
        b_sq = _sum_sq(b, axis)
        bound_sq = _sum_sq(x if has_norm else ax, axis)

        rn = jnp.sqrt(r_sq)
        bn = jnp.sqrt(b_sq)
        xn = jnp.sqrt(bound_sq)
        if has_norm:
            na = _align_norm(norm, bound_sq, batch_dims)
            bound = na * xn
            safe = (
                (r_sq >= lo_sq_res)
                & (r_sq <= hi_sq_r)
                & (b_sq >= lo_sq_res)
                & (b_sq <= hi_sq)
                & (bound_sq >= lo_sq_x)
                & (bound_sq <= hi_sq)
                & jnp.isfinite(na)
                & (na >= 0)
                & (na <= hi_bound)
                & (bound <= hi_bound)
                & ((na == 0) | (bound >= lo_norm))
            )
        else:
            bound = xn
            safe = (
                (r_sq >= lo_sq_res)
                & (r_sq <= hi_sq_r)
                & (b_sq >= lo_sq_res)
                & (b_sq <= hi_sq)
                & (bound_sq >= lo_sq_x)
                & (bound_sq <= hi_sq)
            )
        err = rn / (bound + bn)
        return jnp.all(safe), err, rn, bn

    def _fast_diff(
        ax: Any, x: Any, b: Any, norm: Any, *, has_norm: bool, batch_dims: int
    ) -> tuple[Any, Any, Any]:
        axis = batch_dims
        rn = jnp.sqrt(_sum_sq(b - ax, axis))
        bn = jnp.sqrt(_sum_sq(b, axis))
        xn = jnp.sqrt(_sum_sq(x if has_norm else ax, axis))
        bound = _align_norm(norm, xn, batch_dims) * xn if has_norm else xn
        return rn / (bound + bn), rn, bn

    def _slow_batched(
        ax: Any, x: Any, b: Any, norm: Any, *, accuracy: Any, has_norm: bool, batch_dims: int
    ) -> tuple[Any, Any, Any]:
        def single(a: Any, xv: Any, bv: Any, nv: Any) -> tuple[Any, Any, Any]:
            return accuracy._backward_error_metrics_scaled(a, xv, bv, nv if has_norm else None)

        fn: Any = single
        for _ in range(batch_dims):
            fn = jax.vmap(fn)
        return fn(ax, x, b, norm)

    prim = Primitive("structax_backward_error_metrics")
    prim.multiple_results = True

    def _impl(
        ax: Any, x: Any, b: Any, norm: Any, *, accuracy: Any, has_norm: bool, batch_dims: int
    ) -> tuple[Any, Any, Any]:
        safe, err, rn, bn = _eval_pred_and_fast(
            ax, x, b, norm, has_norm=has_norm, batch_dims=batch_dims
        )
        return jax.lax.cond(
            safe,
            lambda args: (args[4], args[5], args[6]),
            lambda args: _slow_batched(
                args[0],
                args[1],
                args[2],
                args[3],
                accuracy=accuracy,
                has_norm=has_norm,
                batch_dims=batch_dims,
            ),
            (ax, x, b, norm, err, rn, bn),
        )

    def _abstract(
        ax: Any, x: Any, b: Any, norm: Any, *, accuracy: Any, has_norm: bool, batch_dims: int
    ) -> list[Any]:
        out_shape = b.shape[:batch_dims] + b.shape[batch_dims + 1 :]
        real_dt = np.finfo(b.dtype).dtype
        aval = ShapedArray(out_shape, real_dt)
        return [aval, aval, aval]

    def _jvp(
        primals: Any, tangents: Any, *, accuracy: Any, has_norm: bool, batch_dims: int
    ) -> tuple[Any, Any]:
        safe, _, _, _ = _eval_pred_and_fast(
            *jax.lax.stop_gradient(primals), has_norm=has_norm, batch_dims=batch_dims
        )
        t_vals = tuple(
            jnp.zeros_like(p) if isinstance(t, ad.Zero) else t
            for p, t in zip(primals, tangents, strict=True)
        )
        return jax.lax.cond(
            safe,
            lambda p, t: jax.jvp(
                lambda a, xv, bv, nv: _fast_diff(
                    a, xv, bv, nv, has_norm=has_norm, batch_dims=batch_dims
                ),
                p,
                t,
            ),
            lambda p, t: jax.jvp(
                lambda a, xv, bv, nv: _slow_batched(
                    a, xv, bv, nv, accuracy=accuracy, has_norm=has_norm, batch_dims=batch_dims
                ),
                p,
                t,
            ),
            primals,
            t_vals,
        )

    def _batch(
        args: Any, axes: Any, *, accuracy: Any, has_norm: bool, batch_dims: int
    ) -> tuple[Any, tuple[int, int, int]]:
        size = next(x.shape[d] for x, d in zip(args, axes, strict=True) if d is not None)
        moved = [
            jnp.broadcast_to(jnp.expand_dims(x, 0), (size, *x.shape))
            if d is None
            else jnp.moveaxis(x, d, 0)
            for x, d in zip(args, axes, strict=True)
        ]
        out = prim.bind(*moved, accuracy=accuracy, has_norm=has_norm, batch_dims=batch_dims + 1)
        return out, (0, 0, 0)

    prim.def_impl(_impl)
    prim.def_abstract_eval(_abstract)
    mlir.register_lowering(prim, mlir.lower_fun(_impl, multiple_results=True))
    ad.primitive_jvps[prim] = _jvp
    batching.primitive_batchers[prim] = _batch
    _JAX_PRIMITIVE = prim
    return prim


def jax_guarded_backward_error_metrics(
    accuracy: Any, a_x: Any, x: Any, b: Any, norm: Any, res_dtype: np.dtype
) -> tuple[Any, Any, Any] | None:
    """Guarded normal-range fast path for JAX (single, ``jit``, ``grad``, ``jvp``, ``vmap``)."""
    import jax.numpy as jnp

    a_c = jnp.asarray(a_x, dtype=res_dtype)
    b_c = jnp.asarray(b, dtype=res_dtype)
    if b_c.ndim == 0 or a_c.shape != b_c.shape:
        return None
    n = int(b_c.shape[0])
    if n <= 0 or not supports_normal_range_dtype(res_dtype):
        return None
    real_dtype = np.finfo(res_dtype).dtype
    has_norm = norm is not None
    if has_norm:
        x_c = jnp.asarray(x)
        x_dt = np.dtype(x_c.dtype)
        if (
            x_c.ndim == 0
            or x_c.shape[1:] != b_c.shape[1:]
            or int(x_c.shape[0]) <= 0
            or x_dt.kind not in "fc"
            or np.finfo(x_dt).dtype != real_dtype
        ):
            return None
        if np.isscalar(norm):
            if isinstance(norm, (bool, complex, np.complexfloating)):
                return None
            norm_c = jnp.asarray(norm, dtype=real_dtype)
        else:
            norm_arr = jnp.asarray(norm)
            n_dt = np.dtype(norm_arr.dtype)
            if (
                n_dt.kind != "f"
                or np.promote_types(n_dt, real_dtype) != real_dtype
                or norm_arr.ndim > b_c.ndim - 1
            ):
                return None
            norm_c = jnp.asarray(norm_arr, dtype=real_dtype)
    else:
        x_c = a_c
        norm_c = jnp.zeros((), dtype=real_dtype)
    prim = _get_jax_primitive()
    return tuple(
        prim.bind(a_c, x_c, b_c, norm_c, accuracy=accuracy, has_norm=has_norm, batch_dims=0)
    )
