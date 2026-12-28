"""Guarded normal-range fast path for backward_error and backward_error_metrics.

Verifies exact numerical parity with the full frexp/ldexp scaled fallback across
NumPy, JAX, and PyTorch (float32, float64, complex64, complex128), including
overflow/underflow boundaries, subnormals, mixed-scale cancellation, 0/0 = 0,
NaN/Inf propagation, norm=None/scalar/array, finite VJP/JVP gradients, vmap,
torch.compile(fullgraph=True), end-to-end solve status parity, and failing
controls proving the admission guard rejects out-of-range inputs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax import checks
from structax.backends.guarded_accuracy import (
    _lengths_guard,
    normal_range_bounds,
    numpy_fast_error,
    numpy_fast_lengths,
)
from structax.result import Status

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)


def _draw(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: type, scale: float
) -> np.ndarray:
    arr = rng.standard_normal(shape) * scale
    if np.issubdtype(dtype, np.complexfloating):
        arr = arr + 1j * rng.standard_normal(shape) * scale
    return arr.astype(dtype)


def _reference_metrics(ax: np.ndarray, x: np.ndarray, b: np.ndarray, norm):
    with stx.use_backend("numpy"):
        return checks._accuracy._backward_error_metrics_scaled(ax, x, b, norm)


def _unguarded_direct(ax: np.ndarray, x: np.ndarray, b: np.ndarray, norm):
    """Naive unscaled formula without the admission guard (used by failing controls)."""

    def sq(v: np.ndarray) -> np.ndarray:
        if v.dtype.kind == "c":
            return np.einsum("i...,i...->...", v.real, v.real) + np.einsum(
                "i...,i...->...", v.imag, v.imag
            )
        return np.einsum("i...,i...->...", v, v)

    with np.errstate(all="ignore"):
        r_norm = np.sqrt(sq(b - ax))
        b_norm = np.sqrt(sq(b))
        bound = np.sqrt(sq(ax)) if norm is None else norm * np.sqrt(sq(x))
        denom = bound + b_norm
        error = r_norm / np.where(denom == 0, 1.0, denom)
    return error, r_norm, b_norm


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("norm_kind", ["none", "scalar", "array", "zero_scalar"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_normal_range_and_extreme_regimes_match_scaled_reference(backend, dtype, norm_kind):
    rng = np.random.default_rng(701)
    info = np.finfo(dtype)
    real_dt = info.dtype
    eps = float(info.eps)
    lo_sq, _, hi_sq, _, lo_norm, hi_bound = normal_range_bounds(
        real_dt, (2 if np.issubdtype(dtype, np.complexfloating) else 1) * 6
    )
    regimes = [
        ("normal", 1.0),
        ("upper_normal", hi_bound / 32.0),
        ("lower_normal", lo_norm * 32.0),
        ("near_overflow", float(info.max) / 4.0),
        ("near_underflow", float(info.tiny) * 8.0),
        ("subnormal", float(info.tiny) / 4.0),
        ("zero", 0.0),
    ]
    for label, scale in regimes:
        ax_np = _draw(rng, (6, 3), dtype, scale)
        x_np = _draw(rng, (4, 3), dtype, scale)  # Rectangular m != n.
        b_np = ax_np + _draw(rng, (6, 3), dtype, scale * 1e-2 if scale else 0.0)
        if norm_kind == "none":
            norm_np = None
            norm_b = None
        elif norm_kind == "scalar":
            norm_np = 2.5
            norm_b = 2.5
        elif norm_kind == "zero_scalar":
            norm_np = 0.0
            norm_b = 0.0
        else:
            norm_np = np.array([1.25, 2.5, 0.5], dtype=real_dt)
            norm_b = backend.array(norm_np)

        ax, x, b = backend.array(ax_np), backend.array(x_np), backend.array(b_np)
        # backward_error must never emit RuntimeWarning at any scale.
        with stx.use_backend(backend.name):
            err = checks.backward_error(ax, x, b, norm_b)
        # Compare against the same backend's scaled fallback (XLA flushes subnormal inputs
        # to zero, so comparing within-backend verifies exact guard/fallback parity).
        with np.errstate(over="ignore" if label == "near_overflow" else "warn"):
            with stx.use_backend(backend.name):
                ref_e, ref_r, ref_b = checks._accuracy._backward_error_metrics_scaled(
                    ax, x, b, norm_b
                )
                m_err, m_r, m_b = checks.backward_error_metrics(ax, x, b, norm_b)

        rtol = 16.0 * eps
        ref_e_h, ref_r_h, ref_b_h = (
            to_host_array(ref_e),
            to_host_array(ref_r),
            to_host_array(ref_b),
        )
        np.testing.assert_allclose(
            to_host_array(err),
            ref_e_h,
            rtol=rtol,
            atol=0,
            err_msg=f"{backend.name} {dtype} {label}",
        )
        np.testing.assert_allclose(to_host_array(m_err), ref_e_h, rtol=rtol, atol=0)
        np.testing.assert_allclose(to_host_array(m_r), ref_r_h, rtol=rtol, atol=0)
        np.testing.assert_allclose(to_host_array(m_b), ref_b_h, rtol=rtol, atol=0)
        assert to_host_array(m_err).dtype == real_dt


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_zero_over_zero_exact_zero_residual_and_nonfinite_propagation(backend, dtype):
    real_dt = np.finfo(dtype).dtype
    # Column 0: 0/0 = 0; Column 1: exact zero residual; Column 2: b=0, norm=0, ax!=0.
    ax_np = np.array([[0.0, 3.0, 2.0], [0.0, 4.0, 0.0]], dtype=dtype)
    b_np = np.array([[0.0, 3.0, 0.0], [0.0, 4.0, 0.0]], dtype=dtype)
    x_np = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]], dtype=dtype)
    for norm_np in (None, 0.0, 2.0):
        ref_e, ref_r, ref_b = _reference_metrics(ax_np, x_np, b_np, norm_np)
        ax, x, b = backend.array(ax_np), backend.array(x_np), backend.array(b_np)
        with stx.use_backend(backend.name):
            m_e, m_r, m_b = checks.backward_error_metrics(ax, x, b, norm_np)
        np.testing.assert_allclose(to_host_array(m_e), ref_e, rtol=8 * np.finfo(dtype).eps, atol=0)
        np.testing.assert_allclose(to_host_array(m_r), ref_r, rtol=8 * np.finfo(dtype).eps, atol=0)
        np.testing.assert_allclose(to_host_array(m_b), ref_b, rtol=8 * np.finfo(dtype).eps, atol=0)
        assert float(to_host_array(m_e)[0]) == 0.0
        assert float(to_host_array(m_e)[1]) == 0.0

    # NaN and Inf propagation in ax, x, b, and norm (including complex imaginary parts).
    nan_val = (
        dtype(1.0 + 1j * np.nan) if np.issubdtype(dtype, np.complexfloating) else dtype(np.nan)
    )
    inf_val = (
        dtype(1.0 + 1j * np.inf) if np.issubdtype(dtype, np.complexfloating) else dtype(np.inf)
    )
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    cases = [
        (np.array([[nan_val, 2.0], [3.0, 4.0]], dtype=dtype), base, base, None),
        (np.array([[inf_val, 2.0], [3.0, 4.0]], dtype=dtype), base, base, None),
        (base, np.array([[nan_val, 2.0], [3.0, 4.0]], dtype=dtype), base, 1.0),
        (base, base, np.array([[inf_val, 2.0], [3.0, 4.0]], dtype=dtype), 1.0),
        (base, base, base, np.array([np.nan, 1.0], dtype=real_dt)),
        (base, base, base, np.array([np.inf, 1.0], dtype=real_dt)),
        (base, base, base, np.array([-1.0, 1.0], dtype=real_dt)),
    ]
    for a_np, x_c, b_c, n_c in cases:
        with np.errstate(invalid="ignore", over="ignore"):
            ref_e, ref_r, ref_b = _reference_metrics(a_np, x_c, b_c, n_c)
            n_b = backend.array(n_c) if isinstance(n_c, np.ndarray) else n_c
            with stx.use_backend(backend.name):
                got_e, got_r, got_b = checks.backward_error_metrics(
                    backend.array(a_np), backend.array(x_c), backend.array(b_c), n_b
                )
        for got, ref in ((got_e, ref_e), (got_r, ref_r), (got_b, ref_b)):
            got_h = to_host_array(got)
            np.testing.assert_array_equal(np.isnan(got_h), np.isnan(ref))
            np.testing.assert_array_equal(np.isinf(got_h), np.isinf(ref))
            finite = np.isfinite(ref)
            if np.any(finite):
                np.testing.assert_allclose(got_h[finite], ref[finite], rtol=8 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_mixed_scales_and_norm_product_boundaries(backend, dtype):
    info = np.finfo(dtype)
    real_dt = info.dtype
    eps = float(info.eps)
    big_normal = float(np.sqrt(info.max)) / 10.0
    tiny_normal = float(np.sqrt(info.tiny)) / 10.0

    # 1. Mixed-scale cancellation: row 0 cancels completely, row 1 underflows if squared directly.
    b_mix = np.array([[1.0], [tiny_normal]], dtype=dtype)
    ax_mix = np.array([[1.0], [0.0]], dtype=dtype)
    ref_e, ref_r, ref_b = _reference_metrics(ax_mix, ax_mix, b_mix, None)
    with stx.use_backend(backend.name):
        e, r, bn = checks.backward_error_metrics(
            backend.array(ax_mix), backend.array(ax_mix), backend.array(b_mix), None
        )
    np.testing.assert_allclose(to_host_array(r), ref_r, rtol=8 * eps)
    np.testing.assert_allclose(to_host_array(e), ref_e, rtol=8 * eps)
    np.testing.assert_allclose(to_host_array(bn), ref_b, rtol=8 * eps)

    # 2. norm * ||x|| near overflow (each factor below hi_bound, product exceeds hi_bound / max).
    ax_n = np.array([[1.0], [2.0]], dtype=dtype)
    b_n = np.array([[1.5], [2.0]], dtype=dtype)
    x_big = np.array([[big_normal], [0.0]], dtype=dtype)
    norm_big = float(big_normal)
    ref_e, _, _ = _reference_metrics(ax_n, x_big, b_n, norm_big)
    with stx.use_backend(backend.name):
        got_e = checks.backward_error(
            backend.array(ax_n), backend.array(x_big), backend.array(b_n), norm_big
        )
    np.testing.assert_allclose(to_host_array(got_e), ref_e, rtol=8 * eps)

    # 3. norm * ||x|| near underflow (both nonzero, product underflows to 0 if multiplied directly).
    x_small = np.array([[tiny_normal], [0.0]], dtype=dtype)
    norm_small = float(tiny_normal)
    b_small = np.array([[tiny_normal * 4], [0.0]], dtype=dtype)
    ax_small = np.array([[tiny_normal * 3], [0.0]], dtype=dtype)
    ref_e, _, _ = _reference_metrics(ax_small, x_small, b_small, norm_small)
    with stx.use_backend(backend.name):
        got_e = checks.backward_error(
            backend.array(ax_small),
            backend.array(x_small),
            backend.array(b_small),
            backend.array(np.asarray(norm_small, dtype=real_dt)),
        )
    np.testing.assert_allclose(to_host_array(got_e), ref_e, rtol=8 * eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_failing_control_guard_rejects_unsafe_inputs_and_accepts_normal_inputs(dtype):
    """Prove the admission guard fires on normal range and rejects out-of-range inputs where
    an unguarded direct formula overflows or underflows."""
    info = np.finfo(dtype)
    real_dt = info.dtype

    # Positive control: normal-range inputs ARE admitted by the fast path and skip frexp.
    b_ok = np.array([[3.0, 2.0], [4.0, -1.0]], dtype=dtype)
    ax_ok = np.array([[2.5, 1.5], [4.0, -2.0]], dtype=dtype)
    x_ok = np.array([[1.0, 1.0], [2.0, 3.0]], dtype=dtype)
    res_fast = numpy_fast_lengths(ax_ok, b_ok, np.dtype(dtype))
    assert res_fast is not None
    err_fast = numpy_fast_error(ax_ok, x_ok, 2.0, res_fast[0], res_fast[1], np.dtype(dtype))
    assert err_fast is not None

    # Failing controls: outside the safe range, the guard MUST reject, AND unguarded direct fails.
    # (a) Near-overflow: squaring overflows to inf -> unguarded gives NaN/0, guarded gives exact.
    scale_hi = float(info.max) / 4.0
    b_hi = np.array([[scale_hi], [0.5 * scale_hi]], dtype=dtype)
    ax_hi = np.array([[0.5 * scale_hi], [scale_hi]], dtype=dtype)
    assert numpy_fast_lengths(ax_hi, b_hi, np.dtype(dtype)) is None
    bad_e, bad_r, _ = _unguarded_direct(ax_hi, ax_hi, b_hi, None)
    assert not np.isfinite(bad_e).all() or not np.isfinite(bad_r).all()
    good_e, _, _ = checks.backward_error_metrics(ax_hi, ax_hi, b_hi, None)
    np.testing.assert_allclose(good_e, 1.0 / np.sqrt(10.0), rtol=8 * float(info.eps))

    # (b) Mixed-scale underflow: row 0 cancels, row 1 is normal yet squares to exact 0.
    small = float(np.sqrt(info.smallest_subnormal)) / 4.0
    b_lo = np.array([[1.0], [small]], dtype=dtype)
    ax_lo = np.array([[1.0], [0.0]], dtype=dtype)
    assert numpy_fast_lengths(ax_lo, b_lo, np.dtype(dtype)) is None
    _, bad_r_lo, _ = _unguarded_direct(ax_lo, ax_lo, b_lo, None)
    assert float(bad_r_lo[0]) == 0.0  # Unguarded lost the residual completely!
    _, good_r_lo, _ = checks.backward_error_metrics(ax_lo, ax_lo, b_lo, None)
    np.testing.assert_allclose(good_r_lo, [small], rtol=8 * float(info.eps))

    # (c) norm * ||x|| overflow while (ax, b) are normal: numpy_fast_error MUST reject.
    big_x = np.array([[float(np.sqrt(info.max)) / 10.0], [0.0]], dtype=dtype)
    big_norm = float(np.sqrt(info.max)) / 2.0
    assert (
        numpy_fast_error(
            ax_ok[:, :1], big_x, big_norm, res_fast[0][:1], res_fast[1][:1], np.dtype(dtype)
        )
        is None
    )
    ref_e, _, _ = _reference_metrics(ax_ok[:, :1], big_x, b_ok[:, :1], big_norm)
    got_e = checks.backward_error(ax_ok[:, :1], big_x, b_ok[:, :1], big_norm)
    np.testing.assert_allclose(got_e, ref_e, rtol=8 * float(info.eps))
    assert got_e.dtype == real_dt


def test_numpy_fast_path_skips_frexp_on_normal_range(monkeypatch):
    """Verify the guarded fast path executes zero frexp calls on normal-range NumPy inputs."""
    from structax.backends import by_name

    def forbidden_frexp(*args, **kwargs):
        raise AssertionError("frexp must not run on normal-range NumPy backward_error")

    ax = np.array([[2.5, 1.5], [4.0, -2.0]], dtype=np.float64)
    b = np.array([[3.0, 2.0], [4.0, -1.0]], dtype=np.float64)
    x = np.array([[1.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    monkeypatch.setattr(checks._accuracy.k, "frexp", forbidden_frexp)
    with stx.use_backend("numpy"):
        err, rn, bn = checks.backward_error_metrics(ax, x, b, 2.0)
        err_none = checks.backward_error(ax, x, b, None)
    np.testing.assert_allclose(rn, np.linalg.norm(b - ax, axis=0))
    np.testing.assert_allclose(bn, np.linalg.norm(b, axis=0))
    np.testing.assert_allclose(
        err, np.linalg.norm(b - ax, axis=0) / (2.0 * np.linalg.norm(x, axis=0) + bn)
    )
    np.testing.assert_allclose(
        err_none, np.linalg.norm(b - ax, axis=0) / (np.linalg.norm(ax, axis=0) + bn)
    )
    assert by_name("numpy") is not None


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_autodiff_vjp_and_jvp_stay_finite_across_all_regimes(autodiff_backend, dtype):
    """Verify finite and accurate VJP and JVP cotangents across normal, subnormal,
    extreme-scale, mixed-scale, and zero-RHS inputs on JAX and PyTorch."""
    backend = autodiff_backend
    info = np.finfo(dtype)
    eps = float(info.eps)
    is_complex = np.issubdtype(dtype, np.complexfloating)

    def _to(arr):
        return backend.array(np.asarray(arr, dtype=dtype))

    small = float(np.sqrt(info.smallest_subnormal)) / 4.0
    regimes = [
        ("normal", [[3.0], [4.0]], [[2.5], [3.5]], 2.0),
        (
            "near_overflow",
            [[float(info.max) / 8], [0.0]],
            [[float(info.max) / 16], [float(info.max) / 16]],
            1.0,
        ),
        (
            "near_underflow",
            [[float(info.tiny) * 16], [0.0]],
            [[float(info.tiny) * 8], [float(info.tiny) * 8]],
            1.0,
        ),
        ("subnormal_diff", [[float(info.tiny) * 1.5], [0.0]], [[float(info.tiny)], [0.0]], 1.0),
        ("subnormal_input", [[float(info.tiny) / 2], [0.0]], [[float(info.tiny) / 4], [0.0]], 1.0),
        ("mixed_scale", [[2.0**20], [small]], [[2.0**20], [0.0]], None),
        ("zero_rhs", [[0.0], [0.0]], [[0.0], [0.0]], None),
    ]
    for label, b_list, ax_list, norm in regimes:
        b_np = np.array(b_list, dtype=dtype)
        ax_np = np.array(ax_list, dtype=dtype)
        if is_complex:
            b_np = b_np + 1j * (0.25 * b_np)
            ax_np = ax_np + 1j * (0.25 * ax_np)
        b_arr, ax_arr = _to(b_np), _to(ax_np)
        direction = _to(np.ones_like(b_np))

        def metric_fn(b_in):
            return checks.backward_error_metrics(ax_arr, ax_arr, b_in, norm)[1].sum()

        def err_fn(b_in):
            return checks.backward_error(ax_arr, ax_arr, b_in, norm).sum()

        with stx.use_backend(backend.name):
            if backend.name == "jax":
                g_err = jax.jit(jax.grad(err_fn))(b_arr)
                g_ref = jax.jit(
                    jax.grad(
                        lambda b_in: checks._accuracy._backward_error_metrics_scaled(
                            ax_arr, ax_arr, b_in, norm
                        )[0].sum()
                    )
                )(b_arr)
                assert bool(jnp.all(jnp.isfinite(g_err))), f"jax grad nonfinite {dtype} {label}"
                np.testing.assert_allclose(
                    to_host_array(g_err), to_host_array(g_ref), rtol=64 * eps, atol=64 * eps
                )
                _, t_err = jax.jvp(err_fn, (b_arr,), (direction,))
                assert bool(jnp.isfinite(t_err)), f"jax jvp nonfinite {dtype} {label}"
                if label == "zero_rhs":
                    assert float(jax.jit(err_fn)(b_arr)) == 0.0
                if label == "mixed_scale" and not is_complex:
                    g_rn = jax.jit(jax.grad(metric_fn))(b_arr)
                    np.testing.assert_allclose(to_host_array(g_rn), [[0.0], [1.0]], atol=16 * eps)
            else:
                import torch

                if not is_complex:
                    b_req = b_arr.clone().requires_grad_(True)
                    err_fn(b_req).backward()
                    assert torch.isfinite(b_req.grad).all(), f"torch grad nonfinite {dtype} {label}"
                    b_ref = b_arr.clone().requires_grad_(True)
                    checks._accuracy._backward_error_metrics_scaled(ax_arr, ax_arr, b_ref, norm)[
                        0
                    ].sum().backward()
                    torch.testing.assert_close(b_req.grad, b_ref.grad, rtol=64 * eps, atol=64 * eps)
                    _, t_err = torch.func.jvp(err_fn, (b_arr,), (direction,))
                    assert torch.isfinite(t_err).all(), f"torch jvp nonfinite {dtype} {label}"
                    if label == "zero_rhs":
                        assert float(err_fn(b_arr)) == 0.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_vmap_and_nested_vmap_including_mixed_batches_and_ad(dtype):
    """Test JAX vmap, nested vmap, vmap(grad), grad(vmap), and mixed-regime batches."""
    rng = np.random.default_rng(709)
    info = np.finfo(dtype)
    real_dt = info.dtype
    eps = float(info.eps)
    batch = 8
    ax_np = _draw(rng, (batch, 4, 3), dtype, 1.0)
    x_np = _draw(rng, (batch, 4, 3), dtype, 1.0)
    b_np = ax_np + _draw(rng, (batch, 4, 3), dtype, 1e-3)
    norms_np = rng.uniform(0.5, 3.0, size=(batch,)).astype(real_dt)

    # All-normal batch (takes fast branch inside vmap).
    ax_j, x_j, b_j, n_j = map(jnp.asarray, (ax_np, x_np, b_np, norms_np))
    e_v, r_v, bn_v = jax.jit(jax.vmap(checks.backward_error_metrics))(ax_j, x_j, b_j, n_j)
    e_ref, r_ref, bn_ref = jax.jit(jax.vmap(checks._accuracy._backward_error_metrics_scaled))(
        ax_j, x_j, b_j, n_j
    )
    np.testing.assert_allclose(np.asarray(e_v), np.asarray(e_ref), rtol=16 * eps)
    np.testing.assert_allclose(np.asarray(r_v), np.asarray(r_ref), rtol=16 * eps)
    np.testing.assert_allclose(np.asarray(bn_v), np.asarray(bn_ref), rtol=16 * eps)

    # Shared unbatched scalar norm (in_axes=(0, 0, 0, None)).
    e_s = jax.jit(jax.vmap(checks.backward_error, in_axes=(0, 0, 0, None)))(ax_j, x_j, b_j, 2.0)
    e_s_ref = jax.jit(
        jax.vmap(
            lambda a, xv, bv: checks._accuracy._backward_error_metrics_scaled(a, xv, bv, 2.0)[0]
        )
    )(ax_j, x_j, b_j)
    np.testing.assert_allclose(np.asarray(e_s), np.asarray(e_s_ref), rtol=16 * eps)

    # Nested vmap(vmap(...)).
    e_vv, _, _ = jax.jit(jax.vmap(jax.vmap(checks.backward_error_metrics)))(
        ax_j.reshape(2, 4, 4, 3),
        x_j.reshape(2, 4, 4, 3),
        b_j.reshape(2, 4, 4, 3),
        n_j.reshape(2, 4),
    )
    np.testing.assert_allclose(np.asarray(e_vv).reshape(batch, 3), np.asarray(e_ref), rtol=16 * eps)

    # Mixed batch: lane 1 near overflow, lane 2 subnormal, lane 3 zero -> fallback covers all.
    ax_mix = ax_np.copy()
    x_mix = x_np.copy()
    b_mix = b_np.copy()
    ax_mix[1] *= float(info.max) / 16.0
    x_mix[1] *= float(info.max) / 16.0
    b_mix[1] *= float(info.max) / 16.0
    ax_mix[2] *= float(info.tiny) / 2.0
    x_mix[2] *= float(info.tiny) / 2.0
    b_mix[2] *= float(info.tiny) / 2.0
    ax_mix[3] = 0
    x_mix[3] = 0
    b_mix[3] = 0
    ax_mj, x_mj, b_mj = map(jnp.asarray, (ax_mix, x_mix, b_mix))
    e_m, r_m, bn_m = jax.jit(jax.vmap(checks.backward_error_metrics))(ax_mj, x_mj, b_mj, n_j)
    e_mr, r_mr, bn_mr = jax.jit(jax.vmap(checks._accuracy._backward_error_metrics_scaled))(
        ax_mj, x_mj, b_mj, n_j
    )
    np.testing.assert_allclose(np.asarray(e_m), np.asarray(e_mr), rtol=16 * eps)
    np.testing.assert_allclose(np.asarray(r_m), np.asarray(r_mr), rtol=16 * eps)
    np.testing.assert_allclose(np.asarray(bn_m), np.asarray(bn_mr), rtol=16 * eps)

    # vmap(grad) and grad(vmap) stay finite and match scaled reference.
    if not np.issubdtype(dtype, np.complexfloating):
        g_vg = jax.jit(
            jax.vmap(
                jax.grad(lambda b_i, a_i, x_i, n_i: checks.backward_error(a_i, x_i, b_i, n_i).sum())
            )
        )(b_j, ax_j, x_j, n_j)
        g_gv = jax.jit(
            jax.grad(lambda b_all: jax.vmap(checks.backward_error)(ax_j, x_j, b_all, n_j).sum())
        )(b_j)
        g_ref = jax.jit(
            jax.grad(
                lambda b_all: jax.vmap(
                    lambda a, xv, bv, nv: checks._accuracy._backward_error_metrics_scaled(
                        a, xv, bv, nv
                    )[0]
                )(ax_j, x_j, b_all, n_j).sum()
            )
        )(b_j)
        assert bool(jnp.all(jnp.isfinite(g_vg))) and bool(jnp.all(jnp.isfinite(g_gv)))
        np.testing.assert_allclose(
            np.asarray(g_vg), np.asarray(g_ref), rtol=64 * eps, atol=64 * eps
        )
        np.testing.assert_allclose(
            np.asarray(g_gv), np.asarray(g_ref), rtol=64 * eps, atol=64 * eps
        )


@pytest.mark.torch
@pytest.mark.parametrize("dtype_name", ["float32", "float64", "complex64", "complex128"])
def test_torch_compile_fullgraph_and_vmap_and_guard(dtype_name):
    torch = pytest.importorskip("torch")
    dt = getattr(torch, dtype_name)
    np_dt = np.dtype(dtype_name)
    eps = float(np.finfo(np_dt).eps)
    rng = np.random.default_rng(713)

    ax_t = torch.as_tensor(_draw(rng, (6, 3), np_dt.type, 1.0), dtype=dt)
    x_t = torch.as_tensor(_draw(rng, (6, 3), np_dt.type, 1.0), dtype=dt)
    b_t = ax_t + torch.as_tensor(_draw(rng, (6, 3), np_dt.type, 1e-3), dtype=dt)
    real_t_dt = torch.float32 if dt in (torch.float32, torch.complex64) else torch.float64
    norm_t = torch.tensor(2.0, dtype=real_t_dt)

    # Production guard admits normal range and rejects overflow on Torch tensors.
    c_res = 2 if dt.is_complex else 1
    lo_sq_res, _, hi_sq, hi_sq_r, _, _ = normal_range_bounds(np.finfo(np_dt).dtype, c_res * 6)
    r_sq = torch.sum((b_t - ax_t).abs() ** 2, dim=0)
    b_sq = torch.sum(b_t.abs() ** 2, dim=0)
    assert bool(
        torch.all(
            _lengths_guard(r_sq, b_sq, torch.all(b_t == ax_t, dim=0), lo_sq_res, hi_sq, hi_sq_r)
        )
    )
    huge = float(np.finfo(np_dt).max) / 4.0
    r_sq_h = torch.sum(((b_t - ax_t) * huge).abs() ** 2, dim=0)
    b_sq_h = torch.sum((b_t * huge).abs() ** 2, dim=0)
    assert not bool(
        torch.all(
            _lengths_guard(
                r_sq_h,
                b_sq_h,
                torch.all((b_t * huge) == (ax_t * huge), dim=0),
                lo_sq_res,
                hi_sq,
                hi_sq_r,
            )
        )
    )

    # torch.compile(fullgraph=True) with both normal and out-of-range inputs + autograd.
    def fn(a, x, b, n):
        return checks.backward_error_metrics(a, x, b, n)

    compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
    try:
        with stx.use_backend("torch"):
            e_c, r_c, b_c = compiled(ax_t, x_t, b_t, norm_t)
            e_ref, r_ref, b_ref = checks._accuracy._backward_error_metrics_scaled(
                ax_t, x_t, b_t, norm_t
            )
            torch.testing.assert_close(e_c, e_ref, rtol=16 * eps, atol=0)
            torch.testing.assert_close(r_c, r_ref, rtol=16 * eps, atol=0)
            torch.testing.assert_close(b_c, b_ref, rtol=16 * eps, atol=0)

            # Out-of-range input through the SAME compiled graph takes fallback branch!
            e_h, r_h, b_h = compiled(ax_t * huge, x_t * huge, b_t * huge, norm_t)
            e_hr, r_hr, b_hr = checks._accuracy._backward_error_metrics_scaled(
                ax_t * huge, x_t * huge, b_t * huge, norm_t
            )
            torch.testing.assert_close(e_h, e_hr, rtol=16 * eps, atol=0)
            torch.testing.assert_close(r_h, r_hr, rtol=16 * eps, atol=0)
            torch.testing.assert_close(b_h, b_hr, rtol=16 * eps, atol=0)

            if not dt.is_complex:
                b_req = b_t.clone().requires_grad_(True)
                compiled(ax_t, x_t, b_req, norm_t)[0].sum().backward()
                assert torch.isfinite(b_req.grad).all()
    finally:
        torch._dynamo.reset()

    # torch.func.vmap parity.
    ax_b = torch.stack([ax_t, ax_t * 2.0])
    x_b = torch.stack([x_t, x_t * 2.0])
    b_b = torch.stack([b_t, b_t * 2.0])
    n_b = torch.stack([norm_t, norm_t])
    with stx.use_backend("torch"):
        ev, rv, bv = torch.func.vmap(fn)(ax_b, x_b, b_b, n_b)
        for i in range(2):
            er, rr, br = checks._accuracy._backward_error_metrics_scaled(
                ax_b[i], x_b[i], b_b[i], n_b[i]
            )
            torch.testing.assert_close(ev[i], er, rtol=16 * eps, atol=0)
            torch.testing.assert_close(rv[i], rr, rtol=16 * eps, atol=0)
            torch.testing.assert_close(bv[i], br, rtol=16 * eps, atol=0)


def test_end_to_end_solve_status_parity(backend):
    """Exact OK / UNRESOLVED / NOT_CONVERGED status parity across normal and extreme solves."""
    a_ok = backend.array(np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64))
    b_ok = backend.array(np.array([1.0, 2.0], dtype=np.float64))
    ans_ok = stx.results(stx.solve(stx.dense(a_ok, stx.positive_definite), b_ok))
    assert int(to_host_array(ans_ok.status)) == int(Status.OK)
    assert float(to_host_array(ans_ok.diagnostics.backward_error)) < 1e-13

    a_sing = backend.array(np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64))
    ans_sing = stx.results(stx.solve(stx.dense(a_sing), b_ok))
    assert int(to_host_array(ans_sing.status)) == int(Status.UNRESOLVED)

    method = stx.methods.CG(rtol=0.0, atol=1e-24, max_iterations=1, preconditioner=None)
    a_eye = backend.array(np.eye(2, dtype=np.float32))
    b_ext = backend.array(np.array([1e25, 1e-22], dtype=np.float32))
    ans_nc = stx.results(stx.solve(stx.dense(a_eye, stx.positive_definite), b_ext, method=method))
    assert int(to_host_array(ans_nc.status)) == int(Status.NOT_CONVERGED)


def test_exact_zero_residuals_admitted_in_normal_range_and_vmap():
    """Exact-zero residuals (b == Ax) stay on the fast path in single and vmap batches,
    while nonzero sub-sqrt(tiny) underflowed residuals still fall back."""
    from structax.backends.guarded_accuracy import _jax_fast_and_safe

    b_np = np.array([[3.0, 2.0], [4.0, -1.0]], dtype=np.float64)
    ax_np = b_np.copy()
    ax_np[:, 1] = np.array([1.5, -2.0], dtype=np.float64)
    res_np = numpy_fast_lengths(ax_np, b_np, np.dtype(np.float64))
    assert res_np is not None
    np.testing.assert_array_equal(res_np[0][0], 0.0)
    np.testing.assert_allclose(res_np[0][1], np.linalg.norm(b_np[:, 1] - ax_np[:, 1]))

    # JAX vmap batch with exact-zero residual lanes stays on fast path and keeps finite AD.
    rng = np.random.default_rng(731)
    b_v = jnp.asarray(rng.standard_normal((16, 4)), dtype=jnp.float64)
    ax_v = b_v.at[0].set(b_v[0] + 1e-3)
    x_v = jnp.asarray(rng.standard_normal((16, 4)), dtype=jnp.float64)
    n_v = jnp.ones((16,), dtype=jnp.float64)
    all_safe, _ = _jax_fast_and_safe(ax_v, x_v, b_v, n_v, batch_dims=1, has_norm=True, jnp=jnp)
    assert bool(all_safe) is True
    ev, rv, bv = jax.jit(jax.vmap(checks.backward_error_metrics))(ax_v, x_v, b_v, n_v)
    er, rr, br = jax.jit(jax.vmap(checks._accuracy._backward_error_metrics_scaled))(
        ax_v, x_v, b_v, n_v
    )
    np.testing.assert_allclose(np.asarray(ev), np.asarray(er), rtol=1e-13, atol=0)
    np.testing.assert_allclose(np.asarray(rv), np.asarray(rr), rtol=1e-13, atol=0)
    np.testing.assert_allclose(np.asarray(bv), np.asarray(br), rtol=1e-13, atol=0)
    gv = jax.jit(
        jax.grad(
            lambda b_in: jax.vmap(checks.backward_error_metrics)(ax_v, x_v, b_in, n_v)[0].sum()
        )
    )(b_v)
    assert np.isfinite(np.asarray(gv)).all()


def test_extreme_small_and_large_x_autodiff_cotangents_match_scaled(autodiff_backend):
    """d/dx at small (1e-14) and large (1e17) float32 x must match scaled AD without inf/zero."""
    ax_s = np.array([1.0], dtype=np.float32)
    b_s = np.array([1e-14], dtype=np.float32)
    x_s = np.array([1e-14], dtype=np.float32)

    ax_l = np.array([1e17], dtype=np.float32)
    b_l = np.array([1e17 + 1e10], dtype=np.float32)
    x_l = np.array([1e17], dtype=np.float32)

    if autodiff_backend.name == "jax":
        for ax_np, b_np, x_np in ((ax_s, b_s, x_s), (ax_l, b_l, x_l)):
            ax_j, b_j, x_j = jnp.asarray(ax_np), jnp.asarray(b_np), jnp.asarray(x_np)
            norm_j = jnp.asarray(1.0, dtype=jnp.float32)
            g_got = jax.jit(jax.grad(lambda xv: checks.backward_error(ax_j, xv, b_j, norm_j)))(x_j)
            g_ref = jax.grad(
                lambda xv: checks._accuracy._backward_error_metrics_scaled(ax_j, xv, b_j, norm_j)[0]
            )(x_j)
            assert np.isfinite(np.asarray(g_got)).all()
            assert float(np.asarray(g_got)[0]) != 0.0
            np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=0)
    else:
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            for ax_np, b_np, x_np in ((ax_s, b_s, x_s), (ax_l, b_l, x_l)):
                ax_t = torch.as_tensor(ax_np)
                b_t = torch.as_tensor(b_np)
                norm_t = torch.tensor(1.0, dtype=torch.float32)
                x_ref = torch.as_tensor(x_np).requires_grad_(True)
                checks._accuracy._backward_error_metrics_scaled(ax_t, x_ref, b_t, norm_t)[
                    0
                ].backward()
                x_got = torch.as_tensor(x_np).requires_grad_(True)
                checks.backward_error(ax_t, x_got, b_t, norm_t).backward()
                assert torch.isfinite(x_got.grad).all()
                assert float(x_got.grad[0]) != 0.0
                torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-4, atol=0)
                # Also inside torch.compile(fullgraph=True).
                x_c = torch.as_tensor(x_np).requires_grad_(True)
                c_be = torch.compile(checks.backward_error, fullgraph=True, backend="aot_eager")
                try:
                    c_be(ax_t, x_c, b_t, norm_t).backward()
                    assert torch.isfinite(x_c.grad).all()
                    torch.testing.assert_close(x_c.grad, x_ref.grad, rtol=1e-4, atol=0)
                finally:
                    torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_jax_jit_broadcasting_norm_shape(dtype):
    """(2, 1) inputs with norm=[1, 2] must broadcast cleanly under jax.jit and vmap."""
    a = jnp.array([[2.0], [3.0]], dtype=dtype)
    b = jnp.array([[2.1], [3.2]], dtype=dtype)
    x = jnp.array([[1.0], [1.5]], dtype=dtype)
    norm = jnp.array([1.0, 2.0], dtype=dtype)
    eps = float(np.finfo(dtype).eps)

    e_j, r_j, bn_j = jax.jit(checks.backward_error_metrics)(a, x, b, norm)
    e_s, r_s, bn_s = checks._accuracy._backward_error_metrics_scaled(a, x, b, norm)
    assert e_j.shape == (2,) and r_j.shape == (1,) and bn_j.shape == (1,)
    np.testing.assert_allclose(np.asarray(e_j), np.asarray(e_s), rtol=16 * eps, atol=0)
    np.testing.assert_allclose(np.asarray(r_j), np.asarray(r_s), rtol=16 * eps, atol=0)
    np.testing.assert_allclose(np.asarray(bn_j), np.asarray(bn_s), rtol=16 * eps, atol=0)

    # Also under vmap.
    ab = jnp.stack([a, a * 2.0])
    bb = jnp.stack([b, b * 2.0])
    xb = jnp.stack([x, x * 2.0])
    nb = jnp.stack([norm, norm * 0.5])
    ev, rv, bnv = jax.jit(jax.vmap(checks.backward_error_metrics))(ab, xb, bb, nb)
    esv, rsv, bnsv = jax.jit(jax.vmap(checks._accuracy._backward_error_metrics_scaled))(
        ab, xb, bb, nb
    )
    assert ev.shape == (2, 2) and rv.shape == (2, 1) and bnv.shape == (2, 1)
    np.testing.assert_allclose(np.asarray(ev), np.asarray(esv), rtol=16 * eps, atol=0)
    np.testing.assert_allclose(np.asarray(rv), np.asarray(rsv), rtol=16 * eps, atol=0)
    np.testing.assert_allclose(np.asarray(bnv), np.asarray(bnsv), rtol=16 * eps, atol=0)


def test_large_n_float32_and_complex64_within_tolerance_accuracy(backend):
    """Large-n float32/complex64 sums keep full precision and exact within_tolerance decisions."""
    b_c64 = np.array([1.0] + [2.0**-12] * 16384, dtype=np.complex64)
    z_c64 = np.zeros_like(b_c64)
    with stx.use_backend(backend.name):
        wt = checks.within_tolerance(backend.array(z_c64), backend.array(b_c64), 0.0, 1.0003)
    assert bool(to_host_array(wt)) is False

    if backend.name == "numpy":
        rng = np.random.default_rng(739)
        x1m = np.ones((1_000_000, 2), dtype=np.float32) + np.float32(0.01) * rng.standard_normal(
            (1_000_000, 2)
        ).astype(np.float32)
        b1m = x1m + np.float32(1e-3)
        with stx.use_backend("numpy"):
            _, rn, bn = checks.backward_error_metrics(x1m, x1m, b1m, 1.0)
        ref_r = np.sqrt(np.sum((b1m - x1m).astype(np.float64) ** 2, axis=0))
        ref_b = np.sqrt(np.sum(b1m.astype(np.float64) ** 2, axis=0))
        np.testing.assert_allclose(rn, ref_r, rtol=1e-6, atol=0)
        np.testing.assert_allclose(bn, ref_b, rtol=1e-6, atol=0)


@pytest.mark.torch
def test_torch_tracing_meta_fake_and_make_fx_safety():
    """PyTorch path never uses Python bool(safe.all()): torch.jit.trace, Meta, FakeTensorMode,
    and make_fx all succeed and never bake in an unsafe fast branch."""
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    def fn(a, x, b, n):
        return checks.backward_error_metrics(a, x, b, n)

    with stx.use_backend("torch"):
        a0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        b0 = torch.tensor([1.1, 2.0], dtype=torch.float64)
        n0 = torch.tensor(1.0, dtype=torch.float64)
        if hasattr(torch.jit, "trace"):
            traced = torch.jit.trace(fn, (a0, x0, b0, n0))
            for scale in (0.0, 1e200, 1e-200):
                e, rn, bn = traced(a0 * scale, x0 * scale, b0 * scale, n0)
                er, rnr, bnr = checks._accuracy._backward_error_metrics_scaled(
                    a0 * scale, x0 * scale, b0 * scale, n0
                )
                assert torch.isfinite(e).all()
                torch.testing.assert_close(e, er, rtol=1e-12, atol=0)
                torch.testing.assert_close(rn, rnr, rtol=1e-12, atol=0)
                torch.testing.assert_close(bn, bnr, rtol=1e-12, atol=0)

        am = torch.empty((4, 2), dtype=torch.float64, device="meta")
        em, rnm, bnm = fn(am, am, am, torch.empty((), dtype=torch.float64, device="meta"))
        assert em.shape == (2,) and rnm.shape == (2,) and bnm.shape == (2,)

        with FakeTensorMode():
            af = torch.empty((4, 2), dtype=torch.float64)
            ef, _, _ = fn(af, af, af, torch.empty((), dtype=torch.float64))
            assert ef.shape == (2,)

        gm = make_fx(fn)(a0, x0, b0, n0)
        e_fx, _, _ = gm(a0, x0, b0, n0)
        assert torch.isfinite(e_fx).all()


def test_default_jax_backend_keeps_consistent_return_types_for_numpy_inputs():
    """With JAX as default backend, NumPy inputs must never flip return types across scales."""
    with stx.use_backend("jax"):
        metric_types = set()
        error_types = set()
        for val in (1.0, 0.0, 1e30, 1e-30):
            arr = np.array([val, val], dtype=np.float32)
            b = arr * np.float32(1.1)
            e, rn, bn = checks.backward_error_metrics(arr, arr, b, 2.0)
            e2 = checks.backward_error(arr, arr, b, 2.0)
            metric_types.add((type(e), type(rn), type(bn)))
            error_types.add(type(e2))
        assert len(metric_types) == 1
        assert len(error_types) == 1


def test_planned_solves_and_kronecker_emit_and_execute_guarded_backward_error_metrics(backend):
    """Planned stx.solve (dense, diagonal, Kronecker product & sum) emit the CORE
    backward_error_metrics kernel and execute the guarded fast path across all backends."""
    rng = np.random.default_rng(743)
    a_np = np.eye(4, dtype=np.float64) * 3.0 + 0.1 * rng.standard_normal((4, 4))
    b_np = rng.standard_normal((4, 2))
    q_dense = stx.solve(stx.dense(backend.array(a_np)), backend.array(b_np))
    p_dense = stx.plan(q_dense)
    assert any(ins.op == "backward_error_metrics" for ins in p_dense._program.body)
    ans_dense = p_dense.results(q_dense)
    assert np.all(to_host_array(ans_dense.status) == int(Status.OK))
    np.testing.assert_allclose(
        to_host_array(ans_dense.value), np.linalg.solve(a_np, b_np), rtol=1e-12, atol=1e-12
    )

    # Kronecker product and Kronecker sum solves also emit and execute backward_error_metrics.
    k1 = np.eye(3, dtype=np.float64) * 2.5 + 0.1 * np.ones((3, 3), dtype=np.float64)
    k2 = np.eye(2, dtype=np.float64) * 3.0 + 0.2 * np.ones((2, 2), dtype=np.float64)
    rhs_k = rng.standard_normal((6, 2))
    op_prod = stx.kron(stx.dense(backend.array(k1)), stx.dense(backend.array(k2)))
    p_prod = stx.plan(stx.solve(op_prod, backend.array(rhs_k)))
    assert any(ins.op == "backward_error_metrics" for ins in p_prod._program.body)
    ans_prod = p_prod.results(stx.solve(op_prod, backend.array(rhs_k)))
    assert np.all(to_host_array(ans_prod.status) == int(Status.OK))
    np.testing.assert_allclose(
        to_host_array(ans_prod.value), np.linalg.solve(np.kron(k1, k2), rhs_k), rtol=1e-12
    )

    op_sum = stx.kron(
        stx.dense(backend.array(k1), stx.positive_definite), stx.identity(2)
    ) + stx.kron(stx.identity(3), stx.dense(backend.array(k2), stx.positive_definite))
    p_sum = stx.plan(stx.solve(op_sum, backend.array(rhs_k)))
    assert any(ins.op == "backward_error_metrics" for ins in p_sum._program.body)
    ans_sum = p_sum.results(stx.solve(op_sum, backend.array(rhs_k)))
    assert np.all(to_host_array(ans_sum.status) == int(Status.OK))
    full_sum = np.kron(k1, np.eye(2)) + np.kron(np.eye(3), k2)
    np.testing.assert_allclose(
        to_host_array(ans_sum.value), np.linalg.solve(full_sum, rhs_k), rtol=1e-12
    )


@pytest.mark.parametrize("batch_size", [2, 3])
def test_jax_jit_vmap_per_batch_multicolumn_norm_and_grad(batch_size):
    """Critic R2 #1: jit(vmap(backward_error)) with scalar col_shape=() and per-batch
    2-column norm broadcasts batch vs column axes cleanly for any B (including B=2 and B=3)."""
    ax = jnp.ones((batch_size, 1), dtype=jnp.float64)
    x = jnp.ones((batch_size, 1), dtype=jnp.float64)
    b = jnp.arange(1.0, batch_size + 1.0, dtype=jnp.float64)[:, None]
    norm = jnp.broadcast_to(jnp.array([1.0, 2.0], dtype=jnp.float64), (batch_size, 2))

    got = jax.jit(jax.vmap(checks.backward_error))(ax, x, b, norm)
    ref = jax.jit(
        jax.vmap(
            lambda a, xv, bv, nv: checks._accuracy._backward_error_metrics_scaled(a, xv, bv, nv)[0]
        )
    )(ax, x, b, norm)
    assert got.shape == (batch_size, 2)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=0)
    # Exact lane-by-lane analytical values: lane i has |i+1 - 1| / (norm_j * 1 + (i+1)).
    expected = np.array(
        [[i / (1.0 + (i + 1.0)), i / (2.0 + (i + 1.0))] for i in range(batch_size)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-13, atol=0)

    # Reverse-mode AD through the same jit(vmap(...)) must match scaled reference too.
    g_got = jax.jit(jax.grad(lambda bv: jax.vmap(checks.backward_error)(ax, x, bv, norm).sum()))(b)
    g_ref = jax.jit(
        jax.grad(
            lambda bv: jax.vmap(
                lambda a, xv, bi, nv: checks._accuracy._backward_error_metrics_scaled(
                    a, xv, bi, nv
                )[0]
            )(ax, x, bv, norm).sum()
        )
    )(b)
    np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-12, atol=0)


def test_jax_closed_over_concrete_arrays_inside_jit():
    """Critic R2 #2: closed-over concrete JAX arrays inside jax.jit never raise
    TracerBoolConversionError."""
    a = jnp.ones(2, dtype=jnp.float64)
    b = 2.0 * a
    out_be = jax.jit(lambda z: checks.backward_error(a, a, b, None) + z)(0.0)
    ref_be = checks._accuracy._backward_error_metrics_scaled(a, a, b, None)[0]
    np.testing.assert_allclose(np.asarray(out_be), np.asarray(ref_be), rtol=1e-13, atol=0)

    out_m = jax.jit(lambda z: checks.backward_error_metrics(a, a, b, 1.5)[0] + z)(0.0)
    ref_m = checks._accuracy._backward_error_metrics_scaled(a, a, b, 1.5)[0]
    np.testing.assert_allclose(np.asarray(out_m), np.asarray(ref_m), rtol=1e-13, atol=0)


def test_mixed_f64_matrix_and_f32_rhs_keeps_consistent_rhs_norm_dtype(backend):
    """Opus R3 #3: f64 matrix + f32 rhs must produce float64 diagnostics unconditionally,
    independent of whether b is nonzero or zero, across NumPy, JAX, and PyTorch."""
    a_np = np.array([2.0, 4.0], dtype=np.float64)
    for b_np in (np.array([1.0, 2.0], dtype=np.float32), np.zeros(2, dtype=np.float32)):
        op = stx.diag(backend.array(a_np), stx.positive_definite)
        res = stx.results(stx.solve(op, backend.array(b_np)))
        for field in (
            res.diagnostics.backward_error,
            res.diagnostics.residual_norm,
            res.diagnostics.rhs_norm,
        ):
            assert np.dtype(to_host_array(field).dtype) == np.float64
        # Direct checks.backward_error_metrics must match too.
        ax = backend.array(np.array([1.0, 2.0], dtype=np.float64))
        x = backend.array(np.array([0.5, 0.5], dtype=np.float64))
        b = backend.array(b_np)
        err, rn, bn = checks.backward_error_metrics(ax, x, b, None)
        for out in (err, rn, bn):
            assert np.dtype(to_host_array(out).dtype) == np.float64


@pytest.mark.torch
@pytest.mark.parametrize("fullgraph", [False, True])
def test_torch_compile_direct_vmap_backward_error_metrics(fullgraph):
    """R4 regression: direct ``torch.compile(torch.func.vmap(f), fullgraph=...)`` over
    ``checks.backward_error_metrics`` works without UncapturedHigherOrderOpError."""
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):

        def fn(a, xv, bv):
            return checks.backward_error_metrics(a, xv, bv, None)

        compiled = torch.compile(torch.func.vmap(fn), fullgraph=fullgraph, backend="aot_eager")
        try:
            for scale in (1.0, 1e200, 1e-200, 0.0):
                ax = torch.ones((4, 3), dtype=torch.float64) * scale
                x = torch.ones((4, 3), dtype=torch.float64) * scale
                b = torch.ones((4, 3), dtype=torch.float64) * (2.0 * scale)
                e, rn, bn = compiled(ax, x, b)
                er, rnr, bnr = torch.func.vmap(
                    lambda a, xv, bv: checks._accuracy._backward_error_metrics_scaled(
                        a, xv, bv, None
                    )
                )(ax, x, b)
                torch.testing.assert_close(e, er, rtol=1e-12, atol=0)
                torch.testing.assert_close(rn, rnr, rtol=1e-12, atol=0)
                torch.testing.assert_close(bn, bnr, rtol=1e-12, atol=0)
        finally:
            torch._dynamo.reset()
