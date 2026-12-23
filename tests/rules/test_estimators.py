"""Samples and estimators, with randomness only from keys.

An estimate is checked against the exact value within a few of its own standard errors,
so these tests hold for any correct estimator, not for one sequence of draws.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.matrices import random_spd

import structax as stx

rng = np.random.default_rng(5)

n = 40


def decaying_spectrum(size, decay):
    x = rng.standard_normal((size, size))
    q, _ = np.linalg.qr(x)
    return (q * decay ** np.arange(size)) @ q.T


def action(matrix, *properties):
    """A map known only by its action, so that only products with it are available."""
    return stx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


def within(answer, exact, errors=5):
    error = np.abs(np.asarray(answer.value) - exact)
    return answer.ok and np.all(error <= errors * np.asarray(answer.diagnostics.standard_error))


symmetric = random_spd(n, seed=rng)

decaying = decaying_spectrum(n, decay=0.7)


def test_hutchinson_trace_within_its_standard_error():
    t = stx.results(
        stx.trace(action(symmetric), method=stx.methods.Hutchinson(200), key=jax.random.key(0)),
    )
    assert np.isfinite(t.diagnostics.standard_error) and t.diagnostics.standard_error > 0
    assert within(t, np.trace(symmetric))


def test_hutchinson_diagonal_within_its_standard_error():
    d = stx.results(
        stx.diagonal(action(symmetric), method=stx.methods.Hutchinson(400), key=jax.random.key(1)),
    )
    assert d.diagnostics.standard_error.shape == (n,)
    assert within(d, np.diag(symmetric))


def test_hutchpp_beats_hutchinson_on_a_decaying_spectrum():
    key = jax.random.key(2)
    plain = stx.results(stx.trace(action(decaying), method=stx.methods.Hutchinson(30), key=key))
    better = stx.results(stx.trace(action(decaying), method=stx.methods.HutchPP(30), key=key))
    assert within(better, np.trace(decaying))
    assert better.diagnostics.standard_error < plain.diagnostics.standard_error


def test_slq_log_determinant_within_its_standard_error():
    a = action(symmetric, stx.positive_definite)
    estimate = stx.results(
        stx.logdet(a, method=stx.methods.SLQ(num_probes=100, num_steps=n), key=jax.random.key(3)),
    )
    assert within(estimate, np.linalg.slogdet(symmetric)[1])


def test_the_same_key_gives_the_same_estimate():
    def estimate(seed):
        query = stx.trace(
            action(symmetric), method=stx.methods.Hutchinson(10), key=jax.random.key(seed)
        )
        return stx.compute(query)

    assert estimate(4) == estimate(4)
    assert estimate(4) != estimate(5)


def test_an_estimator_without_a_key_says_so():
    with pytest.raises(stx.PlanningError, match="pass key="):
        stx.plan(stx.trace(action(symmetric), method=stx.methods.Hutchinson(10)))


def test_an_estimate_is_costed_before_it_runs():
    small = stx.cost(
        stx.trace(action(symmetric), method=stx.methods.Hutchinson(10), key=jax.random.key(0))
    )
    large = stx.cost(
        stx.trace(action(symmetric), method=stx.methods.Hutchinson(100), key=jax.random.key(0))
    )

    def work(cost):
        (row,) = cost.queries.values()
        return row.flops.value

    assert work(large) > 5 * work(small)


def test_explain_names_the_estimator_and_its_source():
    text = stx.explain(
        stx.trace(action(symmetric), method=stx.methods.Hutchinson(10), key=jax.random.key(0))
    )
    assert "trace_hutchinson" in text and "Hutchinson" in text and "1989" in text


def test_sample_has_the_requested_covariance():
    a = random_spd(3, seed=rng)
    z = stx.results(
        stx.sample(stx.dense(a, stx.positive_definite), jax.random.key(6), num_samples=40000),
    )
    assert z.ok and z.value.shape == (3, 40000)
    assert np.allclose(np.cov(z.value), a, rtol=0.05, atol=0.05 * np.abs(a).max())


def test_sample_of_a_kronecker_product_never_forms_it():
    a, b = random_spd(3, seed=rng), random_spd(3, seed=rng)
    K = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    z = stx.compute(
        stx.sample(K, jax.random.key(7), num_samples=40000), limits=stx.Limits(max_dense_entries=9)
    )
    expected = np.kron(a, b)
    assert np.allclose(np.cov(z), expected, atol=0.05 * np.abs(expected).max())


def test_the_same_key_gives_the_same_sample():
    A = stx.dense(random_spd(4, seed=rng), stx.positive_definite)
    first = stx.compute(stx.sample(A, jax.random.key(8)))
    second = stx.compute(stx.sample(A, jax.random.key(8)))
    assert first.shape == (4,) and np.array_equal(first, second)


def test_sample_gradient_is_the_reparameterization_gradient():
    """For d > 0, a sample from diag(d) is sqrt(d) ⊙ z, whose derivative is z / (2 sqrt d)."""
    d = jnp.asarray(rng.uniform(1, 2, 5))
    key = jax.random.key(9)

    def total(d):
        return stx.compute(stx.sample(stx.diag(d, stx.positive_definite), key)).sum()

    x = stx.compute(stx.sample(stx.diag(d, stx.positive_definite), key))
    assert np.allclose(jax.grad(total)(d), x / (2 * d))


def test_hutchinson_gradient_is_the_derivative_of_the_estimate():
    """The estimate is linear in the matrix, so it equals ⟨its gradient, the matrix⟩."""
    m = jnp.asarray(symmetric)
    key = jax.random.key(10)

    def estimate(m):
        return stx.compute(stx.trace(stx.dense(m), method=stx.methods.Hutchinson(20), key=key))

    assert np.isclose(estimate(m), jnp.vdot(jax.grad(estimate)(m), m))


def test_hutchpp_has_a_held_basis_derivative():
    key = jax.random.key(11)

    def estimate(m):
        return stx.compute(stx.trace(stx.dense(m), method=stx.methods.HutchPP(9), key=key))

    matrix = jnp.asarray(symmetric)
    value, tangent = jax.jvp(estimate, (matrix,), (matrix,))
    gradient = jax.grad(estimate)(matrix)
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(tangent, value, rtol=1e-12)
    np.testing.assert_allclose(jnp.vdot(gradient, matrix), value, rtol=1e-12)


@pytest.mark.torch
def test_torch_sample_and_estimate_from_an_integer_key():
    torch = pytest.importorskip("torch")
    a = torch.tensor(random_spd(4, seed=rng), dtype=torch.float64)
    A = stx.dense(a, stx.positive_definite)
    key = torch.tensor(12)
    first = stx.compute(stx.sample(A, key))
    assert torch.equal(first, stx.compute(stx.sample(A, key)))
    t = stx.results(stx.trace(A, method=stx.methods.Hutchinson(400), key=key))
    assert within(t, float(torch.trace(a)))


def test_graph_probing_uses_public_operator_product():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    rows, columns = np.nonzero(matrix)
    method = stx.sparsity.GraphProbing(rows, columns)
    answer = stx.results(stx.diagonal(stx.dense(jnp.asarray(matrix)), method=method))
    np.testing.assert_array_equal(answer.unwrap(), np.diag(matrix))
