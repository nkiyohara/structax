"""Phase 1, slice 2b: samples and estimators, with randomness only from keys.

An estimate is checked against the exact value within a few of its own standard errors,
so these tests hold for any correct estimator, not for one sequence of draws.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(5)

n = 40


def spd(size, decay=None):
    x = rng.standard_normal((size, size))
    if decay is None:
        return x @ x.T + size * np.eye(size)
    q, _ = np.linalg.qr(x)
    return (q * decay ** np.arange(size)) @ q.T


def action(matrix, *properties):
    """A map known only by its action, so that only products with it are available."""
    return stx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


def within(answer, exact, errors=5):
    error = np.abs(np.asarray(answer.value) - exact)
    return answer.ok and np.all(error <= errors * np.asarray(answer.diagnostics.standard_error))


symmetric = spd(n)

decaying = spd(n, decay=0.7)


def test_hutchinson_trace_within_its_standard_error():
    t = stx.compute(
        stx.trace(action(symmetric), method=stx.Hutchinson(200), key=jax.random.key(0)),
        return_result=True,
    )
    assert np.isfinite(t.diagnostics.standard_error) and t.diagnostics.standard_error > 0
    assert within(t, np.trace(symmetric))


def test_hutchinson_diagonal_within_its_standard_error():
    d = stx.compute(
        stx.diagonal(action(symmetric), method=stx.Hutchinson(400), key=jax.random.key(1)),
        return_result=True,
    )
    assert d.diagnostics.standard_error.shape == (n,)
    assert within(d, np.diag(symmetric))


def test_hutchpp_beats_hutchinson_on_a_decaying_spectrum():
    key = jax.random.key(2)
    plain = stx.compute(
        stx.trace(action(decaying), method=stx.Hutchinson(30), key=key), return_result=True
    )
    better = stx.compute(
        stx.trace(action(decaying), method=stx.HutchPP(30), key=key), return_result=True
    )
    assert within(better, np.trace(decaying))
    assert better.diagnostics.standard_error < plain.diagnostics.standard_error


def test_slq_log_determinant_within_its_standard_error():
    a = action(symmetric, stx.positive_definite)
    estimate = stx.compute(
        stx.logdet(a, method=stx.SLQ(probes=100, steps=n), key=jax.random.key(3)),
        return_result=True,
    )
    assert within(estimate, np.linalg.slogdet(symmetric)[1])


def test_the_same_key_gives_the_same_estimate():
    def estimate(seed):
        query = stx.trace(action(symmetric), method=stx.Hutchinson(10), key=jax.random.key(seed))
        return stx.compute(query)

    assert estimate(4) == estimate(4)
    assert estimate(4) != estimate(5)


def test_an_estimator_without_a_key_says_so():
    with pytest.raises(stx.PlanningError, match="pass key="):
        stx.plan(stx.trace(action(symmetric), method=stx.Hutchinson(10)))


def test_an_estimate_is_costed_before_it_runs():
    small = stx.cost(stx.trace(action(symmetric), method=stx.Hutchinson(10), key=jax.random.key(0)))
    large = stx.cost(
        stx.trace(action(symmetric), method=stx.Hutchinson(100), key=jax.random.key(0))
    )

    def work(cost):
        (row,) = cost.queries.values()
        return row.flops.value

    assert work(large) > 5 * work(small)


def test_explain_names_the_estimator_and_its_source():
    text = stx.explain(
        stx.trace(action(symmetric), method=stx.Hutchinson(10), key=jax.random.key(0))
    )
    assert "trace_hutchinson" in text and "Hutchinson" in text and "1989" in text


def test_sample_has_the_requested_covariance():
    a = spd(3)
    z = stx.compute(
        stx.sample(stx.dense(a, stx.positive_definite), jax.random.key(6), count=40000),
        return_result=True,
    )
    assert z.ok and z.value.shape == (3, 40000)
    assert np.allclose(np.cov(z.value), a, rtol=0.05, atol=0.05 * np.abs(a).max())


def test_sample_of_a_kronecker_product_never_forms_it():
    a, b = spd(3), spd(3)
    K = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    z = stx.compute(stx.sample(K, jax.random.key(7), count=40000), limits=stx.Limits(form=9))
    expected = np.kron(a, b)
    assert np.allclose(np.cov(z), expected, atol=0.05 * np.abs(expected).max())


def test_the_same_key_gives_the_same_sample():
    A = stx.dense(spd(4), stx.positive_definite)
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
        return stx.compute(stx.trace(stx.dense(m), method=stx.Hutchinson(20), key=key))

    assert np.isclose(estimate(m), jnp.vdot(jax.grad(estimate)(m), m))


def test_hutchpp_has_a_held_basis_derivative():
    key = jax.random.key(11)

    def estimate(m):
        return stx.compute(stx.trace(stx.dense(m), method=stx.HutchPP(9), key=key))

    assert np.isfinite(jax.grad(estimate)(jnp.asarray(symmetric))).all()


def test_torch_sample_and_estimate_from_an_integer_key():
    torch = pytest.importorskip("torch")
    a = torch.tensor(spd(4), dtype=torch.float64)
    A = stx.dense(a, stx.positive_definite)
    key = torch.tensor(12)
    first = stx.compute(stx.sample(A, key))
    assert torch.equal(first, stx.compute(stx.sample(A, key)))
    t = stx.compute(stx.trace(A, method=stx.Hutchinson(400), key=key), return_result=True)
    assert within(t, float(torch.trace(a)))


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_graph_probing_uses_public_operator_product():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    rows, columns = np.nonzero(matrix)
    method = stx.GraphProbing(rows, columns)
    answer = stx.compute(
        stx.diagonal(stx.dense(jnp.asarray(matrix)), method=method), return_result=True
    )
    np.testing.assert_array_equal(answer.unwrap(), np.diag(matrix))
