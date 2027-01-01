"""Observable Potter verdicts in a mapped scan."""

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian


def test_mapped_scan_observes_underflow_before_recovery():
    prior = Gaussian.from_precision(stx.dense(1e200 * jnp.eye(2))).online()

    def run(rows):
        def step(state, row):
            trial = state.condition(
                stx.dense(row[None]), jnp.array([1e200]), noise_precision=jnp.array([1e200])
            )
            return stx.recover(trial, state), (trial.status, trial.mean())

        return jax.lax.scan(step, prior, rows)

    rows = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    bad = rows.at[0, 1].set(1e-160)
    final, (codes, means) = jax.jit(jax.vmap(run))(jnp.stack((rows, bad)))
    assert jax.tree.structure(final) == jax.tree.structure(prior)
    np.testing.assert_array_equal(codes, [[0, 0], [stx.Status.UNRESOLVED, 0]])
    np.testing.assert_array_equal(final.status, [0, 0])
    assert np.isnan(means[1, 0]).all()
    np.testing.assert_allclose(means[:, 1], [[5e199, 5e199], [0, 5e199]], rtol=1e-13)
