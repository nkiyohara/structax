"""Phase 1, slice 2b: samples and estimators, with randomness only from keys.

An estimate is checked against the exact value within a few of its own standard errors,
so these tests hold for any correct estimator, not for one sequence of draws.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax import preconditioning as pc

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
    return sx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


def within(answer, exact, errors=5):
    error = np.abs(np.asarray(answer.value) - exact)
    return answer.ok and np.all(error <= errors * np.asarray(answer.diagnostics.standard_error))


symmetric = spd(n)

decaying = spd(n, decay=0.7)


def test_hutchinson_trace_within_its_standard_error():
    t = sx.compute(sx.trace(action(symmetric), method=sx.Hutchinson(200), key=jax.random.key(0)))
    assert np.isfinite(t.diagnostics.standard_error) and t.diagnostics.standard_error > 0
    assert within(t, np.trace(symmetric))


def test_hutchinson_diagonal_within_its_standard_error():
    d = sx.compute(sx.diagonal(action(symmetric), method=sx.Hutchinson(400), key=jax.random.key(1)))
    assert d.diagnostics.standard_error.shape == (n,)
    assert within(d, np.diag(symmetric))


def test_hutchpp_beats_hutchinson_on_a_decaying_spectrum():
    key = jax.random.key(2)
    plain = sx.compute(sx.trace(action(decaying), method=sx.Hutchinson(30), key=key))
    better = sx.compute(sx.trace(action(decaying), method=sx.HutchPP(30), key=key))
    assert within(better, np.trace(decaying))
    assert better.diagnostics.standard_error < plain.diagnostics.standard_error


def test_slq_log_determinant_within_its_standard_error():
    a = action(symmetric, sx.positive_definite)
    estimate = sx.compute(sx.logdet(a, method=sx.SLQ(probes=100, steps=n), key=jax.random.key(3)))
    assert within(estimate, np.linalg.slogdet(symmetric)[1])


def test_the_same_key_gives_the_same_estimate():
    def estimate(seed):
        query = sx.trace(action(symmetric), method=sx.Hutchinson(10), key=jax.random.key(seed))
        return sx.compute(query).value

    assert estimate(4) == estimate(4)
    assert estimate(4) != estimate(5)


def test_an_estimator_without_a_key_says_so():
    with pytest.raises(sx.PlanningError, match="pass key="):
        sx.plan(sx.trace(action(symmetric), method=sx.Hutchinson(10)))


def test_an_estimate_is_costed_before_it_runs():
    small = sx.cost(sx.trace(action(symmetric), method=sx.Hutchinson(10), key=jax.random.key(0)))
    large = sx.cost(sx.trace(action(symmetric), method=sx.Hutchinson(100), key=jax.random.key(0)))

    def work(cost):
        (row,) = cost.queries.values()
        return row.flops.value

    assert work(large) > 5 * work(small)


def test_explain_names_the_estimator_and_its_source():
    text = sx.explain(sx.trace(action(symmetric), method=sx.Hutchinson(10), key=jax.random.key(0)))
    assert "trace_hutchinson" in text and "Hutchinson" in text and "1989" in text


def test_sample_has_the_requested_covariance():
    a = spd(3)
    z = sx.compute(sx.sample(sx.dense(a, sx.positive_definite), jax.random.key(6), count=40000))
    assert z.ok and z.value.shape == (3, 40000)
    assert np.allclose(np.cov(z.value), a, rtol=0.05, atol=0.05 * np.abs(a).max())


def test_sample_of_a_kronecker_product_never_forms_it():
    a, b = spd(3), spd(3)
    K = sx.kron(sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite))
    z = sx.compute(sx.sample(K, jax.random.key(7), count=40000), limits=sx.Limits(form=9))
    expected = np.kron(a, b)
    assert np.allclose(np.cov(z.value), expected, atol=0.05 * np.abs(expected).max())


def test_the_same_key_gives_the_same_sample():
    A = sx.dense(spd(4), sx.positive_definite)
    first = sx.compute(sx.sample(A, jax.random.key(8))).value
    second = sx.compute(sx.sample(A, jax.random.key(8))).value
    assert first.shape == (4,) and np.array_equal(first, second)


def test_sample_gradient_is_the_reparameterization_gradient():
    """For d > 0, a sample from diag(d) is sqrt(d) ⊙ z, whose derivative is z / (2 sqrt d)."""
    d = jnp.asarray(rng.uniform(1, 2, 5))
    key = jax.random.key(9)

    def total(d):
        return sx.compute(sx.sample(sx.diag(d, sx.positive_definite), key)).value.sum()

    x = sx.compute(sx.sample(sx.diag(d, sx.positive_definite), key)).value
    assert np.allclose(jax.grad(total)(d), x / (2 * d))


def test_hutchinson_gradient_is_the_derivative_of_the_estimate():
    """The estimate is linear in the matrix, so it equals ⟨its gradient, the matrix⟩."""
    m = jnp.asarray(symmetric)
    key = jax.random.key(10)

    def estimate(m):
        return sx.compute(sx.trace(sx.dense(m), method=sx.Hutchinson(20), key=key)).value

    assert np.isclose(estimate(m), jnp.vdot(jax.grad(estimate)(m), m))


def test_hutchpp_has_a_held_basis_derivative():
    key = jax.random.key(11)

    def estimate(m):
        return sx.compute(sx.trace(sx.dense(m), method=sx.HutchPP(9), key=key)).value

    assert np.isfinite(jax.grad(estimate)(jnp.asarray(symmetric))).all()


def test_torch_sample_and_estimate_from_an_integer_key():
    torch = pytest.importorskip("torch")
    a = torch.tensor(spd(4), dtype=torch.float64)
    A = sx.dense(a, sx.positive_definite)
    key = torch.tensor(12)
    first = sx.compute(sx.sample(A, key)).value
    assert torch.equal(first, sx.compute(sx.sample(A, key)).value)
    t = sx.compute(sx.trace(A, method=sx.Hutchinson(400), key=key))
    assert within(t, float(torch.trace(a)))


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_graph_probing_uses_public_operator_product():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    rows, columns = np.nonzero(matrix)
    method = pc.GraphProbing(rows, columns)
    answer = sx.compute(sx.diagonal(sx.dense(jnp.asarray(matrix)), method=method))
    np.testing.assert_array_equal(answer.unwrap(), np.diag(matrix))
