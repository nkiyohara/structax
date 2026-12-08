"""Phase 1, slice 2d: estimators whose products need a solve, by a method you name.

K is a sum of three Kronecker products, which has no direct solve within the default
limits, so every inverse here must be applied by the iteration named in `solve`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(7)

m, n = 5, 4

size = m * n


def spd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T + k * np.eye(k))


def psd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T)


a, b, c, d, e, f = spd(m), spd(n), psd(m), psd(n), psd(m), psd(n)

cg = sx.CG(rtol=1e-12)


def structured(a):
    A, B = sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite)
    C, D = sx.dense(c, sx.positive_semidefinite), sx.dense(d, sx.positive_semidefinite)
    E, F = sx.dense(e, sx.positive_semidefinite), sx.dense(f, sx.positive_semidefinite)
    return sx.kron(A, B) + sx.kron(C, D) + sx.kron(E, F)


def dense(a):
    return jnp.kron(a, b) + jnp.kron(c, d) + jnp.kron(e, f)


def within(answer, exact, errors=5):
    error = np.abs(np.asarray(answer.value) - exact)
    return answer.ok and np.all(error <= errors * np.asarray(answer.diagnostics.standard_error))


def test_trace_of_an_inverse_by_hutchinson_with_conjugate_gradients():
    query = sx.trace(
        sx.inv(structured(a)), method=sx.Hutchinson(200, solve=cg), key=jax.random.key(0)
    )
    assert within(sx.compute(query), jnp.trace(jnp.linalg.inv(dense(a))))


def test_diagonal_of_an_inverse_by_hutchinson_with_conjugate_gradients():
    query = sx.diagonal(
        sx.inv(structured(a)), method=sx.Hutchinson(400, solve=cg), key=jax.random.key(1)
    )
    assert within(sx.compute(query), jnp.diag(jnp.linalg.inv(dense(a))))


def test_trace_of_a_product_with_an_inverse():
    """The trace term of a likelihood gradient, tr(K⁻¹ dK), with the inverse applied by CG."""
    dK = sx.kron(sx.dense(jnp.eye(m)), sx.dense(b))
    query = sx.trace(
        sx.inv(structured(a)) @ dK, method=sx.Hutchinson(200, solve=cg), key=jax.random.key(2)
    )
    exact = jnp.trace(jnp.linalg.solve(dense(a), jnp.kron(jnp.eye(m), b)))
    assert within(sx.compute(query), exact)


def test_hutchpp_with_conjugate_gradients():
    query = sx.trace(sx.inv(structured(a)), method=sx.HutchPP(30, solve=cg), key=jax.random.key(3))
    assert within(sx.compute(query), jnp.trace(jnp.linalg.inv(dense(a))))


def test_an_estimator_without_a_solve_says_what_would_work():
    query = sx.trace(sx.inv(structured(a)), method=sx.Hutchinson(20), key=jax.random.key(4))
    with pytest.raises(sx.PlanningError, match=r"solve=sx\.CG\(\)"):
        sx.plan(query)


def test_slq_gradient_is_hutchinson_on_the_same_probes():
    """The logdet derivative mode estimates Jacobi's trace on the SLQ probes."""
    key, probes = jax.random.key(5), 30
    method = sx.SLQ(probes=probes, steps=size, solve=cg, derivative="logdet")

    def logdet(a):
        return sx.compute(sx.logdet(structured(a), method=method, key=key)).value

    v = spd(m) - m * jnp.eye(m)
    z = jax.random.rademacher(key, (size, probes), jnp.float64)
    expected = jnp.mean(jnp.sum(z * jnp.linalg.solve(dense(a), jnp.kron(v, b) @ z), axis=0))
    assert np.isclose(jnp.vdot(jax.grad(logdet)(a), v), expected, rtol=1e-8)
    assert np.isclose(jax.jit(lambda a: jnp.vdot(jax.grad(logdet)(a), v))(a), expected, rtol=1e-8)


def test_one_step_slq_gradient_needs_only_products_of_the_structured_coefficient():
    key, count = jax.random.key(6), 10
    method = sx.SLQ(probes=count, steps=1)

    def logdet(a):
        query = sx.logdet(structured(a), method=method, key=key)
        return sx.compute(query, limits=sx.Limits(form=0)).value

    # One Gauss node per probe, zᴴ K z / n. Its log slope needs no inverse of K.
    v = jnp.diag(jnp.arange(1.0, m + 1))
    z = jax.random.rademacher(key, (size, count), jnp.float64)
    numerator = jnp.sum(z * (jnp.kron(v, b) @ z), axis=0)
    denominator = jnp.sum(z * (dense(a) @ z), axis=0)
    exact = size * jnp.mean(numerator / denominator)
    np.testing.assert_allclose(jnp.vdot(jax.grad(logdet)(a), v), exact, rtol=1e-12)
    np.testing.assert_allclose(jax.jvp(logdet, (a,), (v,))[1], exact, rtol=1e-12)


def test_explain_and_cost_name_the_inner_method():
    query = sx.trace(
        sx.inv(structured(a)), method=sx.Hutchinson(10, solve=cg), key=jax.random.key(7)
    )
    text = sx.explain(query)
    assert "sx.Hutchinson(probes=10, solve=sx.CG(rtol=1e-12))" in text
    assert "conjugate_gradients" in text
    (row,) = sx.cost(query).queries.values()
    assert "k" in str(row.flops)
