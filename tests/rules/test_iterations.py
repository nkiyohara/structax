"""Phase 1, second slice: GMRES, LSMR, Lanczos and LOBPCG, and automatic
preconditioners, on JAX in float64."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.cases import representative_cases

import structax as sx
from structax.operators import toeplitz
from structax.queries import lstsq, svdvals

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(4)

n = 40


def spd(size):
    x = rng.standard_normal((size, size))
    return x @ x.T + size * np.eye(size)


general = rng.standard_normal((n, n)) + n * np.eye(n)

symmetric = spd(n)

tall = rng.standard_normal((60, n))


def action(matrix, *properties):
    """A map known only by its action, so that no direct method applies."""
    return sx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


def test_gmres_solves_a_nonsymmetric_system():
    y = rng.standard_normal(n)
    x = sx.compute(sx.solve(action(general), y, method=sx.GMRES(rtol=1e-12)))
    assert x.ok and np.allclose(x.value, np.linalg.solve(general, y))


def test_lsmr_solves_least_squares():
    b = rng.standard_normal(60)
    x = sx.compute(lstsq(action(tall), b, method=sx.LSMR(rtol=1e-12, max_iterations=400)))
    assert x.ok and np.allclose(x.value, np.linalg.lstsq(tall, b, rcond=None)[0], atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("method", [sx.Lanczos(rtol=1e-10), sx.LOBPCG(rtol=1e-8)])
def test_extreme_eigenvalues(method):
    values = sx.compute(
        sx.eigvals(action(symmetric, sx.hermitian), k=3, method=method, key=jax.random.key(0))
    ).value
    assert np.allclose(np.sort(values), np.linalg.eigvalsh(symmetric)[-3:], rtol=1e-6)


def test_largest_singular_values_by_lanczos():
    values = sx.compute(
        svdvals(action(tall), k=2, method=sx.Lanczos(rtol=1e-10), key=jax.random.key(1))
    ).value
    assert np.allclose(values, np.linalg.svd(tall, compute_uv=False)[:2], rtol=1e-6)


def test_jacobian_gram_spectrum_uses_singular_values_and_lanczos_respects_the_form_limit():
    features = jnp.asarray(np.random.default_rng(85).normal(size=(7, 4)))
    point = jnp.linspace(-0.2, 0.2, 4)

    def residual(x, weights):
        return jnp.sin(weights @ x)

    j = sx.jacobian(residual, point, features)
    gram = j @ j.H
    singular = np.linalg.svd(jax.jacfwd(residual)(point, features), compute_uv=False)
    full = sx.eigvals(gram)
    exact = sx.plan(full, limits=sx.Limits(form=features.size))
    assert "eigvals_gram" in exact.explain()
    answer = exact(full)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.r_[np.zeros(3), singular[::-1] ** 2], rtol=1e-11)

    matrix_free = sx.Limits(form=0)
    for query in (full, sx.svdvals(j)):
        with pytest.raises(sx.PlanningError):
            sx.plan(query, limits=matrix_free)
    method = sx.Lanczos(rtol=1e-10)
    key = jax.random.key(5)
    queries = (
        sx.eigvals(gram, k=2, method=method, key=key),
        sx.svdvals(j, k=2, method=method, key=key),
    )
    plan = sx.plan(queries, limits=matrix_free)
    text = plan.explain()
    assert "lanczos_eigenvalues" in text and "lanczos_singular_values" in text
    eigenvalues, values = plan(queries)
    assert eigenvalues.ok and values.ok
    np.testing.assert_allclose(eigenvalues.value, singular[:2] ** 2, rtol=1e-10)
    np.testing.assert_allclose(values.value, singular[:2], rtol=1e-10)


def test_automatic_preconditioner_for_a_toeplitz_system():
    column = 1.0 / (1.0 + np.arange(64)) ** 2
    column[0] += 1.0
    T = toeplitz(column, sx.positive_definite)
    y = rng.standard_normal(64)
    query = sx.solve(T, y, method=sx.CG(rtol=1e-12))
    x = sx.compute(query)
    assert x.ok and np.allclose(x.value, np.linalg.solve(sla.toeplitz(column), y))
    assert "chan" in sx.explain(query)
    unpreconditioned = sx.compute(sx.solve(T, y, method=sx.CG(rtol=1e-12, preconditioner=None)))
    assert x.diagnostics.iterations.max() < unpreconditioned.diagnostics.iterations.max()


def test_gradient_through_gmres():
    y = rng.standard_normal(n)

    def loss(scale):
        operator = sx.dense(general) + scale * sx.identity(n)
        return y @ sx.compute(sx.solve(operator, y, method=sx.GMRES(rtol=1e-12))).value

    def dense_loss(scale):
        return y @ np.linalg.solve(general + scale * np.eye(n), y)

    gradient = jax.grad(loss)(0.5)
    step = 1e-6
    assert np.isclose(gradient, (dense_loss(0.5 + step) - dense_loss(0.5 - step)) / (2 * step))


@pytest.mark.parametrize(
    *representative_cases(("method", [sx.Lanczos(rtol=1e-10), sx.LOBPCG(rtol=1e-8)]))
)
def test_extreme_eigenvalues_smoke(method):
    test_extreme_eigenvalues(method)
