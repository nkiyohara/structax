"""Independent integration and precision-form derivatives for Gaussian Rényi divergence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import nquad

import structax as stx
from structax.distributions import Gaussian


def parameters(d):
    p = np.array([[0.8, 0.15], [0.15, 0.7]])
    q = np.array([[1.1, -0.1], [-0.1, 1.3]])
    return p[:d, :d], q[:d, :d], np.arange(1, d + 1) * 0.2, np.arange(d) * -0.3


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("alpha", [0.35, 1.7])
def test_integral(d, alpha):
    p, q, m, n = parameters(d)

    def logpdf(cov, mean):
        precision = np.linalg.inv(cov)
        norm = d * np.log(2 * np.pi) + np.log(np.linalg.det(cov))

        def evaluate(x):
            delta = x - mean
            return -0.5 * (norm + delta @ precision @ delta)

        return evaluate

    left, right = logpdf(p, m), logpdf(q, n)
    integral, _ = nquad(
        lambda *x: np.exp(alpha * left(x) + (1 - alpha) * right(x)),
        [(-np.inf, np.inf)] * d,
        opts={"epsabs": 1e-10, "epsrel": 1e-10},
    )
    with stx.use_backend("numpy"):
        a = Gaussian.from_covariance(stx.dense(p), mean=m)
        b = Gaussian.from_precision(stx.dense(np.linalg.inv(q)), linear=np.linalg.solve(q, n))
        result = a.renyi_divergence.results(b, alpha)
        assert result.ok
        np.testing.assert_allclose(result.value, np.log(integral) / (alpha - 1), atol=2e-10, rtol=0)


def test_channels_complex_and_kl_limit():
    with stx.use_backend("numpy"):
        p, q, m, n = parameters(2)
        a = Gaussian.from_covariance(stx.dense(p), mean=np.stack((m, 2 * m), axis=1))
        b = Gaussian.from_covariance(stx.dense(q), mean=n)
        for alpha in [1, 1 - 1e-12, 1 + 1e-12]:
            np.testing.assert_allclose(
                a.renyi_divergence(b, alpha), a.kl_divergence(b), atol=1e-11, rtol=0
            )
        for dtype, scale in [(float, 0.5), (complex, 1)]:
            limits = stx.Limits(max_dense_entries=0)
            x = Gaussian.from_precision(
                stx.diag(np.ones(2, dtype=dtype)),
                mean=(1j if dtype is complex else 1) * m,
                limits=limits,
            )
            y = Gaussian.from_covariance(stx.diag(np.ones(2, dtype=dtype)), limits=limits)
            np.testing.assert_allclose(x.renyi_divergence(y, 2), scale * 2 * (m @ m))


def test_orders_and_singular_refusal():
    with stx.use_backend("numpy"):
        a = Gaussian.from_covariance(stx.diag(np.ones(2)))
        for alpha in [True, False, 0, -1, np.nan, np.inf, -np.inf]:
            with pytest.raises(ValueError, match="alpha"):
                a.renyi_divergence(a, alpha)
        with pytest.raises(ValueError, match="positive definite"):
            a.renyi_divergence(Gaussian.from_low_rank(np.ones((2, 1)), rank=1), 0.5)


@pytest.mark.parametrize("diag", [False, True])
def test_certification_and_failed_derivatives(diag):
    def run(p, q, m, n):
        def law(cov, mean):
            return Gaussian.from_covariance(
                stx.diag(cov) if diag else stx.dense(jnp.diag(cov)), mean=mean
            )

        return law(p, m).renyi_divergence.results(law(q, n), 2.0)

    unit = jnp.ones(2)

    def value(*xs):
        return run(*xs).value

    for scale in (2.0, 3.0, 2.0 - 1e-15):
        args = (scale * unit, unit, unit, -unit)
        result = jax.jit(run)(*args)
        assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
        assert np.isnan(result.value)
        assert np.isnan(jax.jvp(value, args, args)[1])
        for grad in jax.grad(value, (0, 1, 2, 3))(*args):
            assert np.isnan(grad).all(), grad


@pytest.mark.parametrize("alpha", [0.4, 1.6])
def test_derivatives_against_precision_integral(alpha):
    def actual(p, q, m, n):
        a = Gaussian.from_covariance(stx.dense(p), mean=m)
        b = Gaussian.from_covariance(stx.dense(q), mean=n)
        return a.renyi_divergence(b, alpha)

    def reference(p, q, m, n):
        u, v = alpha * jnp.linalg.inv(p), (1 - alpha) * jnp.linalg.inv(q)
        b = u @ m + v @ n

        def ld(a):
            return jnp.linalg.slogdet(a)[1]

        return (
            alpha * ld(p)
            + (1 - alpha) * ld(q)
            + ld(u + v)
            + m @ u @ m
            + n @ v @ n
            - b @ jnp.linalg.solve(u + v, b)
        ) / (2 * (1 - alpha))

    args = tuple(map(jnp.asarray, parameters(2)))

    def compare(fn):
        def symmetric(p, q, m, n):
            return fn((p + p.T) / 2, (q + q.T) / 2, m, n)

        return (
            *jax.jvp(symmetric, args, tuple(jnp.ones_like(x) for x in args)),
            *jax.jit(jax.grad(symmetric, (0, 1, 2, 3)))(*args),
        )

    for got, expected in zip(compare(actual), compare(reference), strict=True):
        np.testing.assert_allclose(got, expected, atol=2e-12, rtol=0)


def test_mixed_validity_channels_and_invalid_covariance():
    with stx.use_backend("numpy"):
        a = Gaussian.from_covariance(
            stx.dense(np.eye(2)), mean=np.array([[1.0, np.nan], [0.0, 0.0]])
        )
        b = Gaussian.from_covariance(stx.dense(np.eye(2)))
        result = a.renyi_divergence.results(b, 0.5)
        np.testing.assert_allclose(result.value[0], 0.25)
        np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED])
        assert np.isnan(result.value[1])
        for cov in (np.diag([-1.0, 2.0]), np.array([[1.0, 1.0], [0.0, 1.0]])):
            for make in (Gaussian.from_precision, Gaussian.from_covariance):
                answer = make(stx.dense(cov)).renyi_divergence.results(b, 0.5)
                assert not answer.ok and np.isnan(answer.value)


@pytest.mark.parametrize(
    "dtype,small,rtol",
    [(np.float64, 1e-12, 2e-5), (np.float64, 1e-10, 5e-7), (np.float32, 1e-4, 2e-4)],
)
def test_opposite_conditioning(dtype, small, rtol):
    # The exact generalized eigenvalues span 1/small**2. Use the common
    # eigenbasis as an independent reference before rounding the rotations.
    u, _ = np.linalg.qr(np.random.default_rng(2 if dtype == np.float32 else 24).normal(size=(3, 3)))
    p, q = np.array([1.0, 0.3, small]), np.array([small, 0.5, 1.0])
    with stx.use_backend("numpy"):

        def law(values):
            return Gaussian.from_covariance(stx.dense(((u * values) @ u.T).astype(dtype)))

        a, b = law(p), law(q)
        for alpha in (0.1, 0.5, 0.9, 1 - 1e-6, 1.0):
            beta = 1 - alpha
            change = p / q - 1
            expected = 0.5 * np.sum(
                (np.log1p(beta * change) / beta if beta else change) - np.log(p / q)
            )
            result = a.renyi_divergence.results(b, alpha)
            assert result.ok
            np.testing.assert_allclose(result.value, expected, rtol=rtol)


@pytest.mark.parametrize("precision", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_bad_covariance_derivatives(precision, compiled):
    def run(p, q, m, n):
        make = Gaussian.from_precision if precision else Gaussian.from_covariance
        a = make(stx.dense(p), mean=m)
        b = Gaussian.from_covariance(stx.dense(q), mean=n)
        return a.renyi_divergence(b, 0.5)

    args = (jnp.diag(jnp.array([2.0, -1.0])), jnp.eye(2), jnp.ones(2), jnp.zeros(2))

    def evaluate(*args):
        return *jax.jvp(run, args, args), *jax.grad(run, (0, 1, 2, 3))(*args)

    results = (jax.jit(evaluate) if compiled else evaluate)(*args)
    assert all(np.isnan(x).all() for x in results), results


def test_unrepresentable_order():
    law = Gaussian.from_covariance(stx.diag(jnp.ones(1)))
    with pytest.raises(ValueError, match="alpha"):
        law.renyi_divergence(law, 10**400)


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_failed_canonical_linear_derivatives(diagonal, reverse):
    def run(linear):
        entries = jnp.array([2.0, -1.0])
        precision = stx.diag(entries) if diagonal else stx.dense(jnp.diag(entries))
        bad = Gaussian.from_precision(precision, linear=linear)
        good = Gaussian.from_covariance(stx.diag(jnp.ones(2)))
        left, right = (good, bad) if reverse else (bad, good)
        return left.renyi_divergence(right, 0.5)

    linear = jnp.ones(2)
    value, tangent = jax.jvp(run, (linear,), (linear,))
    assert np.isnan(value)
    assert np.isnan(tangent)
    assert np.isnan(jax.grad(run)(linear)).all()
    assert np.isnan(jax.jit(jax.grad(run))(linear)).all()


@pytest.mark.parametrize("alpha", [1 - 1.1e-4, 0.999, 1.001, 1.01])
def test_large_scale_float32_near_kl(alpha):
    u, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(12, 12)))
    p = (1e8 * (u * np.geomspace(1.7e-4, 1, 12)) @ u.T).astype(np.float32)
    q = 1e8 * np.eye(12, dtype=np.float32)
    # Evaluate the determinant formula in float64 on the rounded inputs.
    left, right = p.astype(np.float64), q.astype(np.float64)
    beta = 1 - alpha
    lp, lq, lm = (np.linalg.slogdet(a)[1] for a in (left, right, beta * left + alpha * right))
    expected = (lm - beta * lp - alpha * lq) / (2 * beta)
    with stx.use_backend("numpy"):
        a = Gaussian.from_covariance(stx.dense(p))
        b = Gaussian.from_covariance(stx.dense(q))
        result = a.renyi_divergence.results(b, alpha)
        assert result.ok and result.value.dtype == np.float32
        np.testing.assert_allclose(result.value, expected, rtol=3e-6)
