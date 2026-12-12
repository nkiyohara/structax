"""Exact SDE integrals, Hermiticity without projection, and zero-safe derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm, solve_continuous_lyapunov

import structax as stx


def test_ou_zero_tiny_and_irregular_intervals():
    dt = np.array([0.0, 1e-20, 1e-10, 0.13, 0.7, 2.0])
    with stx.use_backend("numpy"):
        f, q = stx.state_space.van_loan_step(
            np.array([[-0.8]]), np.array([[1.7]]), dt, errors="raise"
        )
    np.testing.assert_allclose(f[:, 0, 0], np.exp(-0.8 * dt), rtol=3e-15)
    np.testing.assert_allclose(q[:, 0, 0], -1.7 * np.expm1(-1.6 * dt) / 1.6, rtol=3e-15)
    assert q[0, 0, 0] == 0
    assert f[0, 0, 0] == 1


@pytest.mark.parametrize("order", [2, 3])
def test_matern_companion_closed_form(order):
    # (D + lambda)^order x = white noise: Matérn 3/2 and 5/2.
    lam = 1.3
    a = np.zeros((order, order))
    a[:-1, 1:] = np.eye(order - 1)
    a[-1] = -np.poly([-lam] * order)[:0:-1]
    diffusion = np.zeros_like(a)
    diffusion[-1, -1] = 2.4
    stationary = solve_continuous_lyapunov(a, -diffusion)
    nilpotent = a + lam * np.eye(order)
    with stx.use_backend("numpy"):
        for dt in (0.03, 0.2, 0.9):
            f, q = stx.state_space.van_loan_step(a, diffusion, dt, errors="raise")
            exact = np.eye(order) + dt * nilpotent
            if order == 3:
                exact += dt**2 / 2 * nilpotent @ nilpotent
            exact *= np.exp(-lam * dt)
            np.testing.assert_allclose(f, exact, atol=1e-15, rtol=2e-15)
            np.testing.assert_allclose(q, stationary - exact @ stationary @ exact.T, atol=3e-15)


@pytest.mark.parametrize("complex", [False, True])
def test_independent_quadrature_and_unmodified_hermiticity(complex):
    a = np.array([[-0.6, 0.4], [-0.2, -0.8]])
    b = np.array([[0.8, 0.2], [-0.1, 0.6]])
    if complex:
        a = a + 1j * np.array([[0.3, -0.2], [0.4, -0.1]])
        b = b + 1j * np.array([[0.2, 0.1], [-0.3, 0.4]])
    diffusion = b @ b.conj().T
    with stx.use_backend("numpy"):
        for dt in (0.0, 1e-12, 0.17, 0.6):
            f, q = stx.state_space.van_loan_step(a, diffusion, dt, errors="raise")
            reference, _ = quad_vec(
                lambda s: expm(s * a) @ diffusion @ expm(s * a.conj().T),
                0,
                dt,
                epsabs=1e-14,
                epsrel=1e-14,
            )
            np.testing.assert_allclose(f, expm(dt * a), rtol=2e-15, atol=2e-15)
            np.testing.assert_allclose(q, reference, rtol=2e-15, atol=2e-15)
            assert np.linalg.norm(q - q.conj().T) <= 8 * np.finfo(float).eps * np.linalg.norm(q)
            # Require the literal Van Loan product; no hidden Hermitian projection.
            block = expm(dt * np.block([[-a, diffusion], [np.zeros_like(a), a.conj().T]]))
            np.testing.assert_array_equal(q, block[2:, 2:].conj().T @ block[:2, 2:])


@pytest.mark.parametrize("dt", [0.0, 1e-20, 0.3])
def test_jax_jit_grad_jvp_vmap(dt):
    a = jnp.array([[-0.6, 0.2], [-0.1, -0.7]])
    q = jnp.array([[0.8, 0.1], [0.1, 0.5]])
    run = jax.jit(lambda a, q, t: stx.state_space.van_loan_step(a, q, t))
    (f, cov), (df, dq) = jax.jvp(lambda t: run(a, q, t), (jnp.array(dt),), (jnp.array(1.0),))
    np.testing.assert_allclose(df, a @ f, atol=2e-15)
    np.testing.assert_allclose(dq, f @ q @ f.T, atol=2e-15)
    gradients = jax.jit(jax.grad(lambda a, q, t: sum(x.sum() for x in run(a, q, t)), (0, 1, 2)))(
        a, q, jnp.array(dt)
    )
    assert all(np.isfinite(g).all() for g in gradients)
    intervals = jnp.array([0.0, 1e-20, dt, 0.8])
    batched = jax.jit(jax.vmap(lambda t: stx.state_space.van_loan_step(a, q, t)))(intervals)
    direct = run(a, q, intervals)
    for x, y in zip(batched, direct, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-15)


def test_complex_jax_parameter_derivatives():
    a = jnp.array([[-0.5 + 0.2j, 0.3j], [0.1, -0.8 - 0.1j]])
    q = jnp.array([[0.7, 0.1j], [-0.1j, 0.4]])
    direction = jnp.array([[0.2j, 0.1], [-0.2j, 0.3]])

    def fn(a):
        return sum(jnp.real(x).sum() for x in stx.state_space.van_loan_step(a, q, 0.2))

    _, tangent = jax.jvp(fn, (a,), (direction,))
    reverse = jnp.real(jnp.sum(jax.grad(fn)(a) * direction))
    finite = (fn(a + 1e-5 * direction) - fn(a - 1e-5 * direction)) / 2e-5
    np.testing.assert_allclose(tangent, reverse, atol=2e-15)
    np.testing.assert_allclose(tangent, finite, atol=2e-11)


@pytest.mark.torch
@pytest.mark.parametrize("dt", [0.0, 1e-20, 0.3])
def test_torch_autograd(dt):
    torch = pytest.importorskip("torch")
    a = torch.tensor([[-0.6, 0.2], [-0.1, -0.7]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[0.8, 0.1], [0.1, 0.5]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor(dt, dtype=torch.float64, requires_grad=True)
    with stx.use_backend("torch"):
        f, covariance = stx.state_space.van_loan_step(a, q, t, errors="raise")
        gradients = torch.autograd.grad(f.sum() + covariance.sum(), (a, q, t))
        expected = (a @ f + f @ q @ f.T).sum()
        torch.testing.assert_close(gradients[-1], expected, atol=3e-15, rtol=3e-15)
        assert all(torch.isfinite(g).all() for g in gradients)
        fs, qs = stx.state_space.van_loan_step(
            a, q, torch.tensor([0.0, dt], dtype=torch.float64), errors="raise"
        )
        torch.testing.assert_close(fs[1], f)
        torch.testing.assert_close(qs[1], covariance)


def test_empty_intervals_and_shape_validation():
    with stx.use_backend("numpy"):
        a, q = -np.eye(2), np.eye(2)
        assert stx.state_space.van_loan_step(a, q, np.empty(0), errors="raise")[0].shape == (
            0,
            2,
            2,
        )
        for drift, diffusion, dt in ((a[:, :1], q, 0.1), (a, q, np.ones((2, 1))), (a, q, 0.1j)):
            with pytest.raises(ValueError):
                stx.state_space.van_loan_step(drift, diffusion, dt)


def test_high_precision_covariance_integral():
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60), stx.use_backend("numpy"):
        drift = np.diag([-0.7 + 0.3j, -1.1 - 0.2j])
        diffusion = np.array([[0.8, 0.1 + 0.2j], [0.1 - 0.2j, 0.5]])
        for dt in (1e-18, 0.37):
            _, covariance = stx.state_space.van_loan_step(drift, diffusion, dt, errors="raise")
            reference = np.empty((2, 2), dtype=complex)
            for i in range(2):
                for j in range(2):
                    rate = mp.mpc(drift[i, i]) + mp.conj(mp.mpc(drift[j, j]))
                    reference[i, j] = complex(
                        mp.mpc(diffusion[i, j])
                        * mp.quad(lambda s: mp.exp(rate * s), [0, mp.mpf(dt)])
                    )
            np.testing.assert_allclose(covariance, reference, atol=0, rtol=8e-16)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("scaling", ["auto", "none"])
def test_checked_inputs_before_exponential(backend, scaling):
    if backend == "torch":
        pytest.importorskip("torch")
    from support.arrays import to_backend_array, to_host_array

    def run(a, q, t):
        return stx.state_space.van_loan_step.results(a, q, t, scaling=scaling)

    if backend == "jax":
        run = jax.jit(run)
    with stx.use_backend(backend):
        a, intervals = to_backend_array(
            (-100 * np.eye(2), np.array([0.0, 0.2, -0.5, np.inf])), backend
        )
        for q, expected in (
            (np.eye(2), [0, 0, stx.Status.VIOLATED, stx.Status.UNRESOLVED]),
            (np.array([[1.0, 0.9], [-0.9, 1.0]]), [3, 3, 3, 2]),
            (np.array([[1.0, 2.0], [2.0, 1.0]]), [3, 3, 3, 2]),
            (np.diag([1.0, np.nan]), [2, 2, 2, 2]),
        ):
            result = run(a, to_backend_array(q, backend), intervals)
            np.testing.assert_array_equal(to_host_array(result.status), expected)
            for values in result.value:
                assert np.isnan(to_host_array(values)[np.asarray(expected) != 0]).all()
        bad = run(
            to_backend_array(np.diag([np.inf, -1.0]), backend),
            to_backend_array(np.eye(2), backend),
            intervals,
        )
        np.testing.assert_array_equal(to_host_array(bad.status), np.full(4, stx.Status.UNRESOLVED))


def test_negative_python_interval_before_float32_rounding():
    with stx.use_backend("numpy"):
        q = np.eye(1, dtype=np.float32)
        assert stx.state_space.van_loan_step.results(-q, q, -1e-100).status_name == "VIOLATED"


def test_large_representable_covariance_survives_doubling():
    with stx.use_backend("numpy"), np.errstate(over="raise"):
        f, q = stx.state_space.van_loan_step(
            np.array([[355.0]]), np.array([[300.0]]), 1.0, errors="raise"
        )
    np.testing.assert_allclose(f, np.exp(355.0), rtol=1e-11)
    np.testing.assert_allclose(q, (300.0 / 710.0 * np.exp(355.0)) * np.exp(355.0), rtol=1e-11)
