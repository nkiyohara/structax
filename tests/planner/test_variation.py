"""One real-linear declaration, including map conjugation and repeated input slots."""

import numpy as np
import pytest

import structax as stx
from structax.queries import Apply, TensorEntries
from structax.rules import variation


@variation(Apply)
def change(query, value, delta):
    """Variation of the adjoint action."""
    a, x = query.operator.matrix, query.vector
    da, dx = delta.operator.matrix, delta.vector
    return da.conj().T @ x + a.conj().T @ dx


@pytest.mark.parametrize("complex_values", [False, True])
def test_real_hilbert_pairing(complex_values):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rng = np.random.default_rng(1)

    def sample(shape):
        return jnp.asarray(
            rng.normal(size=shape) + (1j * rng.normal(size=shape) if complex_values else 0)
        )

    rules = stx.api.default_rules.extend(change)

    def f(a, x):
        return stx.compute(stx.dense(a).H @ x, rules=rules)

    a, x, da, dx, c = map(sample, [(3, 2), 3, (3, 2), 3, 2])
    with stx.use_backend("jax"):
        _, t = jax.jvp(f, (a, x), (da, dx))
        eps = 0.002
        numerical = (
            (a + eps * da).conj().T @ (x + eps * dx) - (a - eps * da).conj().T @ (x - eps * dx)
        ) / (2 * eps)
        np.testing.assert_allclose(t, numerical, rtol=1e-3, atol=2e-4)
        _, back = jax.vjp(f, a, x)
        u, v = back(c.conj())
        np.testing.assert_allclose(
            jnp.vdot(c, t).real, (jnp.sum(u * da) + jnp.sum(v * dx)).real, rtol=1e-5, atol=2e-5
        )


@variation(TensorEntries)
def repeated(query, value, delta):
    a, b = (n.value for n in query.operator.nodes)
    da, db = (n.value for n in delta.operator.nodes)
    return da @ b + a @ db


def test_repeated_slots():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rules = stx.api.default_rules.extend(repeated)

    def f(a):
        return stx.compute(stx.einsum("ij,jk->ik", a, a), rules=rules)

    a = jnp.arange(9, dtype=jnp.float32).reshape(3, 3)
    da = jnp.ones_like(a)
    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.jvp(f, (a,), (da,))[1], da @ a + a @ da)
        np.testing.assert_allclose(jax.vjp(f, a)[1](da)[0], da @ a.T + a.T @ da)


def test_inactive_failed_rhs_does_not_contaminate_active_columns():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rules = stx.api.default_rules.extend(change)
    a = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    x = jnp.ones((3, 2)).at[1, 1].set(jnp.nan)

    def loss(a):
        return stx.compute(stx.dense(a).H @ x, rules=rules)[:, 0].sum()

    with stx.use_backend("jax"):
        np.testing.assert_allclose(jax.grad(loss)(a), jnp.ones_like(a))
