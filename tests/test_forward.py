"""Phase 1, slice 2c: forward mode on JAX, composed with reverse mode, jit and vmap.

Each tangent is compared with `jax.jvp` of the same quantity computed densely with
`jnp.linalg`, which differentiates through the factorization; Structax must agree
without doing so.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(6)
m, n = 4, 3


def spd(size):
    x = rng.standard_normal((size, size))
    return jnp.asarray(x @ x.T + size * np.eye(size))


def direction(x):
    return jnp.asarray(rng.standard_normal(np.shape(x)))


a, b, c, d = spd(m), spd(n), spd(m), spd(n)
y = jnp.asarray(rng.standard_normal(m * n))


def jvp(f, *primals):
    tangents = tuple(direction(p) for p in primals)
    return jax.jvp(f, primals, tangents)[1], tangents


def dense_jvp(f, primals, tangents):
    return jax.jvp(f, primals, tangents)[1]


def kron_sum(a, b, c, d):
    A, B = sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite)
    C, D = sx.dense(c, sx.positive_semidefinite), sx.dense(d, sx.positive_semidefinite)
    return sx.kron(A, B) + sx.kron(C, D)


def kron_dense(a, b, c, d):
    return jnp.kron(a, b) + jnp.kron(c, d)


def test_tangent_of_a_dense_solve():
    def solve(k, v):
        return sx.compute(sx.solve(sx.dense(k, sx.positive_definite), v)).value

    k, v = spd(5), direction(jnp.zeros(5))
    tangent, tangents = jvp(solve, k, v)
    assert np.allclose(tangent, dense_jvp(jnp.linalg.solve, (k, v), tangents))


@pytest.mark.parametrize("quantity", ["solve", "logdet", "quad", "trace", "diagonal"])
def test_tangents_of_a_kronecker_sum(quantity):
    queries = {
        "solve": lambda K: sx.solve(K, y),
        "logdet": sx.logdet,
        "quad": lambda K: sx.quad(sx.inv(K), y),
        "trace": lambda K: sx.trace(sx.inv(K)),
        "diagonal": lambda K: sx.diagonal(sx.inv(K)),
    }
    dense = {
        "solve": lambda k: jnp.linalg.solve(k, y),
        "logdet": lambda k: jnp.linalg.slogdet(k)[1],
        "quad": lambda k: y @ jnp.linalg.solve(k, y),
        "trace": lambda k: jnp.trace(jnp.linalg.inv(k)),
        "diagonal": lambda k: jnp.diag(jnp.linalg.inv(k)),
    }

    def structured(*arrays):
        return sx.compute(queries[quantity](kron_sum(*arrays))).value

    tangent, tangents = jvp(structured, a, b, c, d)
    expected = dense_jvp(lambda *x: dense[quantity](kron_dense(*x)), (a, b, c, d), tangents)
    assert np.allclose(tangent, expected)


def test_tangent_of_conjugate_gradients_reruns_the_iteration():
    def solve(k):
        A = sx.linear(lambda x, m: m @ x, k.shape, k.dtype, sx.positive_definite, inputs=(k,))
        return sx.compute(sx.solve(A, y[:5], method=sx.CG(rtol=1e-12))).value

    k = spd(5)
    tangent, tangents = jvp(solve, k)
    expected = dense_jvp(lambda k: jnp.linalg.solve(k, y[:5]), (k,), tangents)
    assert np.allclose(tangent, expected, atol=1e-8)


def test_forward_mode_composes_with_jit_and_vmap():
    def logdet(*arrays):
        return sx.compute(sx.logdet(kron_sum(*arrays))).value

    def dense(*arrays):
        return jnp.linalg.slogdet(kron_dense(*arrays))[1]

    tangents = tuple(direction(x) for x in (a, b, c, d))
    batch = tuple(jnp.stack([x, 2 * x]) for x in (a, b, c, d))

    def along(f):
        return lambda *x: jax.jvp(f, x, tangents)[1]

    assert np.allclose(jax.jit(along(logdet))(a, b, c, d), along(dense)(a, b, c, d))
    assert np.allclose(jax.vmap(along(logdet))(*batch), jax.vmap(along(dense))(*batch))


def test_reverse_mode_is_unchanged_under_vmap():
    def logdet(*arrays):
        return sx.compute(sx.logdet(kron_sum(*arrays))).value

    def dense(*arrays):
        return jnp.linalg.slogdet(kron_dense(*arrays))[1]

    batch = tuple(jnp.stack([x, 2 * x]) for x in (a, b, c, d))
    structured = jax.vmap(jax.grad(logdet, argnums=(0, 1)))(*batch)
    expected = jax.vmap(jax.grad(dense, argnums=(0, 1)))(*batch)
    assert all(np.allclose(s, e) for s, e in zip(structured, expected, strict=True))


def test_tangents_of_spectra_least_squares_and_functions():
    k, tall = spd(5), direction(jnp.zeros((7, 5)))
    v = direction(jnp.zeros(7))

    def eigenvalues(k):
        return sx.compute(sx.eigvals(sx.dense(k, sx.hermitian))).value

    def singular_values(t):
        return sx.compute(sx.svdvals(sx.dense(t))).value

    def least_squares(t):
        return sx.compute(sx.lstsq(sx.dense(t), v)).value

    def square_root(k):
        return sx.compute(sx.apply(sx.sqrt(sx.dense(k, sx.positive_definite)), v[:5])).value

    def dense_root(k):
        values, vectors = jnp.linalg.eigh(k)
        return vectors @ (jnp.sqrt(values) * (vectors.T @ v[:5]))

    cases = [
        (eigenvalues, jnp.linalg.eigvalsh, k),
        (singular_values, lambda t: jnp.linalg.svd(t, compute_uv=False), tall),
        (least_squares, lambda t: jnp.linalg.lstsq(t, v)[0], tall),
        (square_root, dense_root, k),
    ]
    for structured, dense, x in cases:
        dx = direction(x)
        if x is k:  # jnp.linalg.eigh symmetrizes its tangent, so compare along a symmetric one
            dx = (dx + dx.T) / 2
        tangent = jax.jvp(structured, (x,), (dx,))[1]
        assert np.allclose(np.sort(tangent), np.sort(dense_jvp(dense, (x,), (dx,))))


def test_tangent_of_a_sample():
    """A sample from diag(d) is sqrt(d) ⊙ z, whose tangent along dd is z ⊙ dd / (2 sqrt d)."""
    values = jnp.asarray(rng.uniform(1, 2, 5))
    key = jax.random.key(0)

    def sample(values):
        return sx.compute(sx.sample(sx.diag(values, sx.positive_definite), key)).value

    tangent, (dd,) = jvp(sample, values)
    assert np.allclose(tangent, sample(values) * dd / (2 * values))


def test_tangent_of_an_estimate_is_the_estimate_of_the_tangent():
    key = jax.random.key(1)

    def estimate(k):
        return sx.compute(sx.trace(sx.dense(k), method=sx.Hutchinson(20), key=key)).value

    k = spd(6)
    tangent, (dk,) = jvp(estimate, k)
    assert np.isclose(tangent, estimate(dk))


def test_a_query_without_a_tangent_rule_still_has_a_gradient():
    rules = sx.rules.default_rules.without("logdet_tangent")

    def logdet(k):
        return sx.compute(sx.logdet(sx.dense(k, sx.positive_definite)), rules=rules).value

    k = spd(4)
    assert np.allclose(jax.grad(logdet)(k), jnp.linalg.inv(k))
    with pytest.raises(sx.Unsupported, match="tangent"):
        jax.jvp(logdet, (k,), (direction(k),))


def test_forward_mode_refuses_a_factorization_of_a_varied_input():
    """Without the held-basis tangent rule, varied QR remains forbidden."""
    key = jax.random.key(2)

    rules = sx.rules.default_rules.without("sketch_trace_tangent")

    def estimate(k):
        query = sx.trace(sx.dense(k), method=sx.HutchPP(9), key=key)
        return sx.compute(query, rules=rules).value

    k = spd(6)
    with pytest.raises(sx.Unsupported, match="qr"):
        jax.jvp(estimate, (k,), (direction(k),))


def test_joint_exact_and_floating_results_differentiate_only_the_floating_value():
    def values(x):
        a = sx.identity(2)
        floating, exact = sx.compute((a @ x, a @ x.astype(jnp.int32)))
        return floating.value, exact.value

    x, direction = jnp.array([1.5, -2.5]), jnp.array([-0.5, 3.0])
    (_, exact), (dx, di) = jax.jvp(values, (x,), (direction,))
    np.testing.assert_array_equal(exact, [1, -2])
    np.testing.assert_array_equal(dx, direction)
    assert di.dtype == jax.dtypes.float0
    np.testing.assert_array_equal(jax.grad(lambda x: values(x)[0].sum())(x), [1.0, 1.0])
