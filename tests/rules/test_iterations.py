"""GMRES, LSMR, Lanczos and LOBPCG, and automatic
preconditioners, on JAX in float64."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.cases import representative_cases
from support.matrices import random_spd

import structax as stx
from structax.operators import toeplitz
from structax.queries import lstsq, svdvals

rng = np.random.default_rng(4)

n = 40


general = rng.standard_normal((n, n)) + n * np.eye(n)

symmetric = random_spd(n, seed=rng)

tall = rng.standard_normal((60, n))


def action(matrix, *properties):
    """A map known only by its action, so that no direct method applies."""
    return stx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


def test_gmres_solves_a_nonsymmetric_system():
    y = rng.standard_normal(n)
    x = stx.results(stx.solve(action(general), y, method=stx.methods.GMRES(rtol=1e-12)))
    assert x.ok and np.allclose(x.value, np.linalg.solve(general, y))


def test_lsmr_solves_least_squares():
    b = rng.standard_normal(60)
    x = stx.results(lstsq(action(tall), b, method=stx.methods.LSMR(rtol=1e-12, max_iterations=400)))
    assert x.ok and np.allclose(x.value, np.linalg.lstsq(tall, b, rcond=None)[0], atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("method", [stx.methods.Lanczos(rtol=1e-10), stx.methods.LOBPCG(rtol=1e-8)])
def test_extreme_eigenvalues(method):
    values = stx.compute(
        stx.eigvals(action(symmetric, stx.hermitian), k=3, method=method, key=jax.random.key(0))
    )
    assert np.allclose(np.sort(values), np.linalg.eigvalsh(symmetric)[-3:], rtol=1e-6)


def test_largest_singular_values_by_lanczos():
    values = stx.compute(
        svdvals(action(tall), k=2, method=stx.methods.Lanczos(rtol=1e-10), key=jax.random.key(1))
    )
    assert np.allclose(values, np.linalg.svd(tall, compute_uv=False)[:2], rtol=1e-6)


def test_jacobian_gram_spectrum_uses_singular_values_and_lanczos_respects_the_form_limit():
    features = jnp.asarray(np.random.default_rng(85).normal(size=(7, 4)))
    point = jnp.linspace(-0.2, 0.2, 4)

    def residual(x, weights):
        return jnp.sin(weights @ x)

    j = stx.jacobian(residual, point, features)
    gram = j @ j.H
    singular = np.linalg.svd(jax.jacfwd(residual)(point, features), compute_uv=False)
    full = stx.eigvals(gram)
    exact = stx.plan(full, limits=stx.Limits(max_dense_entries=features.size))
    assert "eigvals_gram" in exact.explain()
    answer = exact.results(full)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.r_[np.zeros(3), singular[::-1] ** 2], rtol=1e-11)

    matrix_free = stx.Limits(max_dense_entries=0)
    for query in (full, stx.svdvals(j)):
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=matrix_free)
    method = stx.methods.Lanczos(rtol=1e-10)
    key = jax.random.key(5)
    queries = (
        stx.eigvals(gram, k=2, method=method, key=key),
        stx.svdvals(j, k=2, method=method, key=key),
    )
    plan = stx.plan(queries, limits=matrix_free)
    text = plan.explain()
    assert "lanczos_eigenvalues" in text and "lanczos_singular_values" in text
    eigenvalues, values = plan.results(queries)
    assert eigenvalues.ok and values.ok
    np.testing.assert_allclose(eigenvalues.value, singular[:2] ** 2, rtol=1e-10)
    np.testing.assert_allclose(values.value, singular[:2], rtol=1e-10)


def test_automatic_preconditioner_for_a_toeplitz_system():
    column = 1.0 / (1.0 + np.arange(64)) ** 2
    column[0] += 1.0
    T = toeplitz(column, stx.positive_definite)
    y = rng.standard_normal(64)
    query = stx.solve(T, y, method=stx.methods.CG(rtol=1e-12))
    x = stx.results(query)
    assert x.ok and np.allclose(x.value, np.linalg.solve(sla.toeplitz(column), y))
    assert "preconditioner: Diagonal (jacobi)" in stx.explain(query)
    chan = stx.plan(query, rules=stx.api.default_rules.without("jacobi"))
    assert "preconditioner: Circulant (chan)" in chan.explain()
    accelerated = chan.results(query)
    np.testing.assert_allclose(accelerated.unwrap(), np.linalg.solve(sla.toeplitz(column), y))
    unpreconditioned = stx.results(
        stx.solve(T, y, method=stx.methods.CG(rtol=1e-12, preconditioner=None))
    )
    assert accelerated.diagnostics.iterations.max() < unpreconditioned.diagnostics.iterations.max()


def test_gradient_through_gmres():
    y = rng.standard_normal(n)

    def loss(scale):
        operator = stx.dense(general) + scale * stx.identity(n)
        return y @ stx.compute(stx.solve(operator, y, method=stx.methods.GMRES(rtol=1e-12)))

    def dense_loss(scale):
        return y @ np.linalg.solve(general + scale * np.eye(n), y)

    gradient = jax.grad(loss)(0.5)
    step = 1e-6
    assert np.isclose(gradient, (dense_loss(0.5 + step) - dense_loss(0.5 - step)) / (2 * step))


@pytest.mark.parametrize(
    *representative_cases(
        ("method", [stx.methods.Lanczos(rtol=1e-10), stx.methods.LOBPCG(rtol=1e-8)])
    )
)
def test_extreme_eigenvalues_smoke(method):
    test_extreme_eigenvalues(method)
