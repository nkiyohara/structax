"""Estimators whose products need a solve, by a method you name.

K is a sum of three Kronecker products, which has no direct solve within the default
limits, so every inverse here must be applied by the iteration named in `solve`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.matrices import random_spd

import structax as stx
from structax.kernels import streams

rng = np.random.default_rng(7)

m, n = 5, 4

size = m * n


def psd(k):
    x = rng.standard_normal((k, k))
    return jnp.asarray(x @ x.T)


a, b, c, d, e, f = (
    jnp.asarray(random_spd(m, seed=rng)),
    jnp.asarray(random_spd(n, seed=rng)),
    psd(m),
    psd(n),
    psd(m),
    psd(n),
)

cg = stx.methods.CG(rtol=1e-12)


def structured(a):
    A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    C, D = stx.dense(c, stx.positive_semidefinite), stx.dense(d, stx.positive_semidefinite)
    E, F = stx.dense(e, stx.positive_semidefinite), stx.dense(f, stx.positive_semidefinite)
    return stx.kron(A, B) + stx.kron(C, D) + stx.kron(E, F)


def dense(a):
    return jnp.kron(a, b) + jnp.kron(c, d) + jnp.kron(e, f)


def within(answer, exact, errors=5):
    error = np.abs(np.asarray(answer.value) - exact)
    return answer.ok and np.all(error <= errors * np.asarray(answer.diagnostics.standard_error))


def test_trace_of_an_inverse_by_hutchinson_with_conjugate_gradients():
    query = stx.trace(
        stx.inv(structured(a)),
        method=stx.methods.Hutchinson(200, inner_method=cg),
        key=jax.random.key(0),
    )
    assert within(stx.results(query), jnp.trace(jnp.linalg.inv(dense(a))))


def test_diagonal_of_an_inverse_by_hutchinson_with_conjugate_gradients():
    query = stx.diagonal(
        stx.inv(structured(a)),
        method=stx.methods.Hutchinson(400, inner_method=cg),
        key=jax.random.key(1),
    )
    assert within(stx.results(query), jnp.diag(jnp.linalg.inv(dense(a))))


def test_trace_of_a_product_with_an_inverse():
    """The trace term of a likelihood gradient, tr(K⁻¹ dK), with the inverse applied by CG."""
    dK = stx.kron(stx.dense(jnp.eye(m)), stx.dense(b))
    query = stx.trace(
        stx.inv(structured(a)) @ dK,
        method=stx.methods.Hutchinson(200, inner_method=cg),
        key=jax.random.key(2),
    )
    exact = jnp.trace(jnp.linalg.solve(dense(a), jnp.kron(jnp.eye(m), b)))
    assert within(stx.results(query), exact)


def test_hutchpp_with_conjugate_gradients():
    query = stx.trace(
        stx.inv(structured(a)),
        method=stx.methods.HutchPP(30, inner_method=cg),
        key=jax.random.key(3),
    )
    assert within(stx.results(query), jnp.trace(jnp.linalg.inv(dense(a))))


def test_an_estimator_without_a_solve_says_what_would_work():
    query = stx.trace(
        stx.inv(structured(a)), method=stx.methods.Hutchinson(20), key=jax.random.key(4)
    )
    with pytest.raises(stx.PlanningError, match=r"inner_method=stx\.methods\.CG\(\)"):
        stx.plan(query)


def test_slq_gradient_is_hutchinson_on_the_same_probes():
    """The logdet derivative mode estimates Jacobi's trace on the SLQ probes."""
    key, probes = jax.random.key(5), 30
    method = stx.methods.SLQ(
        num_probes=probes, num_steps=size, inner_method=cg, derivative="logdet"
    )

    def logdet(a):
        return stx.compute(stx.logdet(structured(a), method=method, key=key))

    v = jnp.asarray(random_spd(m, seed=rng)) - m * jnp.eye(m)
    z = jax.random.rademacher(jax.random.fold_in(key, streams.SLQ), (size, probes), jnp.float64)
    expected = jnp.mean(jnp.sum(z * jnp.linalg.solve(dense(a), jnp.kron(v, b) @ z), axis=0))
    assert np.isclose(jnp.vdot(jax.grad(logdet)(a), v), expected, rtol=1e-8)
    assert np.isclose(jax.jit(lambda a: jnp.vdot(jax.grad(logdet)(a), v))(a), expected, rtol=1e-8)


def test_one_step_slq_gradient_needs_only_products_of_the_structured_coefficient():
    key, count = jax.random.key(6), 10
    method = stx.methods.SLQ(num_probes=count, num_steps=1)

    def logdet(a):
        query = stx.logdet(structured(a), method=method, key=key)
        return stx.compute(query, limits=stx.Limits(max_dense_entries=0))

    # One Gauss node per probe, zᴴ K z / n. Its log slope needs no inverse of K.
    v = jnp.diag(jnp.arange(1.0, m + 1))
    z = jax.random.rademacher(jax.random.fold_in(key, streams.SLQ), (size, count), jnp.float64)
    numerator = jnp.sum(z * (jnp.kron(v, b) @ z), axis=0)
    denominator = jnp.sum(z * (dense(a) @ z), axis=0)
    exact = size * jnp.mean(numerator / denominator)
    np.testing.assert_allclose(jnp.vdot(jax.grad(logdet)(a), v), exact, rtol=1e-12)
    np.testing.assert_allclose(jax.jvp(logdet, (a,), (v,))[1], exact, rtol=1e-12)


def test_explain_and_cost_name_the_inner_method():
    query = stx.trace(
        stx.inv(structured(a)),
        method=stx.methods.Hutchinson(10, inner_method=cg),
        key=jax.random.key(7),
    )
    text = stx.explain(query)
    assert "stx.methods.Hutchinson(num_probes=10, inner_method=stx.methods.CG(rtol=1e-12))" in text
    assert "conjugate_gradients" in text
    (row,) = stx.cost(query).queries.values()
    assert "iters" in str(row.flops)
