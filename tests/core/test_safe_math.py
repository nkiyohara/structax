"""Tests for AD-safe and scale-safe math primitives in ``structax.kernels.safe_math``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.kernels.safe_math import Gate, guarded_branch, sanitize_for_recover, weighted_norm_sq


@pytest.mark.parametrize("complex_u", [False, True])
def test_weighted_norm_sq_matches_exact_and_extreme_scales(backend, complex_u):
    dtype = np.complex64 if complex_u else np.float32
    u_raw = np.array([1e20, -2e20], dtype=np.float32)
    if complex_u:
        u_raw = u_raw + 1j * np.array([1e20, 0.0], dtype=np.float32)
    u = backend.array(u_raw.astype(dtype))
    w = backend.array(np.float32(1e-35))
    val = weighted_norm_sq(u, w)
    expected = (6.0 if complex_u else 5.0) * 1e5
    np.testing.assert_allclose(np.asarray(val), expected, rtol=1e-5, atol=0)

    # Opposite extreme: tiny u with huge w.
    u_tiny = backend.array(np.array([1e-25, 2e-25], dtype=np.float32))
    w_huge = backend.array(np.float32(1e35))
    np.testing.assert_allclose(np.asarray(weighted_norm_sq(u_tiny, w_huge)), 5e-15, rtol=1e-5)


@pytest.mark.parametrize("complex_u", [False, True])
def test_weighted_norm_sq_smooth_second_derivatives_at_zero_jax(complex_u):
    with jax.enable_x64():
        u = (
            jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex128)
            if complex_u
            else jnp.array([3.0, -4.0], dtype=jnp.float64)
        )
        w0 = jnp.float64(0.0)
        g_w = jax.grad(lambda w: weighted_norm_sq(u, w))(w0)
        h_ww = jax.grad(jax.grad(lambda w: weighted_norm_sq(u, w)))(w0)
        expected_norm_sq = float(np.sum(np.abs(np.asarray(u)) ** 2))
        np.testing.assert_allclose(float(g_w), expected_norm_sq, rtol=1e-13)
        np.testing.assert_allclose(float(h_ww), 0.0, atol=1e-15)
        if not complex_u:
            h_uw = jax.jacfwd(
                jax.grad(lambda uu, ww: weighted_norm_sq(uu, ww), argnums=0), argnums=1
            )(u, w0)
            np.testing.assert_allclose(np.asarray(h_uw), 2.0 * np.asarray(u), rtol=1e-13)


@pytest.mark.torch
@pytest.mark.parametrize("complex_u", [False, True])
def test_weighted_norm_sq_smooth_second_derivatives_at_zero_torch(complex_u):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        if complex_u:
            u_re = torch.tensor([1.0, -3.0], dtype=torch.float64, requires_grad=True)
            u_im = torch.tensor([2.0, 4.0], dtype=torch.float64, requires_grad=True)
            u = torch.complex(u_re, u_im)
        else:
            u = torch.tensor([3.0, -4.0], dtype=torch.float64, requires_grad=True)
        w = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        val = weighted_norm_sq(u, w)
        (g_w,) = torch.autograd.grad(val, w, create_graph=True)
        (h_ww,) = torch.autograd.grad(g_w, w, allow_unused=True)
        expected_norm_sq = float(np.sum(np.abs(u.detach().numpy()) ** 2))
        np.testing.assert_allclose(g_w.detach().numpy(), expected_norm_sq, rtol=1e-13)
        assert h_ww is None or np.allclose(h_ww.detach().numpy(), 0.0, atol=1e-15)
        h_w_func = torch.autograd.functional.hessian(lambda ww: weighted_norm_sq(u.detach(), ww), w)
        np.testing.assert_allclose(h_w_func.detach().numpy(), 0.0, atol=1e-15)
        if complex_u:
            g_re, g_im = torch.autograd.grad(val, (u_re, u_im), create_graph=True)
            (h_re_w,) = torch.autograd.grad(g_re.sum(), w, retain_graph=True)
            (h_im_w,) = torch.autograd.grad(g_im.sum(), w)
            np.testing.assert_allclose(
                h_re_w.detach().numpy(), 2.0 * u_re.detach().numpy().sum(), rtol=1e-13
            )
            np.testing.assert_allclose(
                h_im_w.detach().numpy(), 2.0 * u_im.detach().numpy().sum(), rtol=1e-13
            )
        else:
            (g_u,) = torch.autograd.grad(val, u, create_graph=True)
            (h_uw,) = torch.autograd.grad(g_u.sum(), w)
            np.testing.assert_allclose(
                h_uw.detach().numpy(), 2.0 * u.detach().numpy().sum(), rtol=1e-13
            )


def test_guarded_branch_blocks_pole_nan_in_reverse_ad_jax():
    with jax.enable_x64():
        x = jnp.array([0.0, 4.0, -1.0], dtype=jnp.float64)
        g_sqrt = jax.grad(lambda v: jnp.sum(guarded_branch(v > 0, k.sqrt, 0.0, v, safe_true=1.0)))(
            x
        )
        np.testing.assert_allclose(np.asarray(g_sqrt), [0.0, 0.25, 0.0], rtol=1e-13)

        # Two-sided poles: 1 / a on true branch, log(b) on false branch.
        a = jnp.array([2.0, 0.0], dtype=jnp.float64)
        b = jnp.array([0.0, 4.0], dtype=jnp.float64)
        cond = a > 0

        def two_sided(aa, bb):
            return jnp.sum(
                guarded_branch(
                    cond,
                    lambda p, _q: 1 / p,
                    lambda _p, q: k.log(q),
                    aa,
                    bb,
                    safe_true=(1.0, None),
                    safe_false=(None, 1.0),
                )
            )

        ga, gb = jax.grad(two_sided, argnums=(0, 1))(a, b)
        np.testing.assert_allclose(np.asarray(ga), [-0.25, 0.0], rtol=1e-13)
        np.testing.assert_allclose(np.asarray(gb), [0.0, 0.25], rtol=1e-13)


@pytest.mark.torch
def test_guarded_branch_blocks_pole_nan_in_reverse_ad_torch():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        x = torch.tensor([0.0, 4.0, -1.0], dtype=torch.float64, requires_grad=True)
        out = guarded_branch(x > 0, k.sqrt, 0.0, x, safe_true=1.0).sum()
        out.backward()
        np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.25, 0.0], rtol=1e-13)


def test_gate_and_sanitize_for_recover_isolate_failed_vmap_lanes_jax():
    with jax.enable_x64():

        def step(x):
            gate = Gate.start(like=x)
            # Scaling by 1e100 overflows at x = 1e250 while keeping du/dx finite;
            # squaring u without check_finite would leak 0 * inf = NaN into recover.
            u = x * 1e100
            safe_u, gate = gate.check_finite(u, fallback=0.0)
            y = sanitize_for_recover((safe_u * safe_u) * 1e-200, gate.ok, fallback=0.0)
            return stx.Result(jnp.where(gate.ok, y, jnp.nan), gate.status, stx.Diagnostics())

        def loss(xs):
            res = jax.vmap(step)(xs)
            fallback = stx.Result(
                jnp.zeros_like(xs), jnp.zeros(xs.shape, dtype=jnp.int32), stx.Diagnostics()
            )
            recovered = stx.recover(res, fallback)
            return jnp.sum(recovered.value)

        xs = jnp.array([2.0, 1e250, 4.0], dtype=jnp.float64)
        g = jax.grad(loss)(xs)
        np.testing.assert_allclose(np.asarray(g), [4.0, 0.0, 8.0], rtol=1e-13)
        assert Gate.start(like=xs).require(
            jnp.array(False), failure=stx.Status.VIOLATED
        ).status == (int(stx.Status.VIOLATED))


@pytest.mark.torch
def test_gate_and_sanitize_for_recover_isolate_failed_lanes_torch():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        xs = torch.tensor([2.0, 1e250, 4.0], dtype=torch.float64, requires_grad=True)
        outputs = []
        statuses = []
        for i in range(3):
            xi = xs[i]
            gate = Gate.start(like=xi)
            safe_u, gate = gate.check_finite(xi * 1e100, fallback=0.0)
            y = sanitize_for_recover((safe_u * safe_u) * 1e-200, gate.ok, fallback=0.0)
            outputs.append(torch.where(gate.ok, y, torch.tensor(float("nan"), dtype=torch.float64)))
            statuses.append(gate.status)
        res = stx.Result(torch.stack(outputs), torch.stack(statuses), stx.Diagnostics())
        fallback = stx.Result(
            torch.zeros(3, dtype=torch.float64),
            torch.zeros(3, dtype=torch.int32),
            stx.Diagnostics(),
        )
        recovered = stx.recover(res, fallback)
        recovered.value.sum().backward()
        np.testing.assert_allclose(xs.grad.numpy(), [4.0, 0.0, 8.0], rtol=1e-13)
