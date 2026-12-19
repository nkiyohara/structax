"""Resolution of observations with correlated noise on an affine support."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian


@pytest.mark.parametrize("structure", ["kron", "block"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("backend", ["numpy", "jax", "jit"])
def test_projected_noise(structure, dtype, backend):
    # R has eigenvalue 8 along (1, 1) and nearly zero along (1, -1).
    # An independent, unobserved third coordinate makes a genuine direct sum.
    xp = np if backend == "numpy" else jnp
    size = 2 if structure == "kron" else 3

    def moments(y, covariance, observation):
        a = stx.dense(covariance)
        unit = stx.dense(xp.ones((1, 1), dtype=dtype))
        noise = stx.kron(a, unit) if structure == "kron" else stx.block_diag(a, unit)
        law = Gaussian.from_low_rank(xp.eye(2, 1, dtype=dtype))
        posterior = law.condition(
            stx.dense(observation), y, noise=stx.assume(noise, stx.positive_definite)
        )
        mean, variance = posterior.mean.results(), posterior.variance.results()
        return mean.value.real.sum(), (mean.value, variance.value, mean.status, variance.status)

    run = moments if backend == "numpy" else jax.value_and_grad(moments, has_aux=True)
    if backend == "jit":
        run = jax.jit(run)
    with stx.use_backend("numpy" if backend == "numpy" else "jax"):
        pair = np.array([[1, -1], [-1, 1]], dtype=dtype)
        for scale, sign in ((1e14, 1), (1e10, -1)):
            covariance = 8 * np.eye(2, dtype=dtype) - 8 * scale / (2 * scale + 0.125) * pair
            y = np.zeros(size, dtype=dtype)
            y[:2] = [1, sign]
            h = np.outer(y, np.array([1.1, 0], dtype=dtype))
            answer = run(xp.asarray(y), xp.asarray(covariance), xp.asarray(h))
            if backend != "numpy":
                answer, gradient = answer
                if sign == 1:
                    assert np.isfinite(gradient).all()
            _, (mean, variance, mean_status, variance_status) = answer
            if sign == 1:
                assert mean_status == variance_status == stx.Status.OK
                np.testing.assert_allclose(mean, [0.275 / 1.3025, 0], rtol=1e-12)
                np.testing.assert_allclose(variance, [1 / 1.3025, 0], rtol=1e-12)
            else:
                assert mean_status == variance_status == stx.Status.UNRESOLVED
                assert np.isnan(mean).all() and np.isnan(variance).all()


@pytest.mark.parametrize("phase", [-1.0, 1j])
def test_noise_root_fits_per_axis(phase):
    # Neither axis is positive definite, but their phases cancel. Only the
    # individual 2 x 2 roots fit the formation limit.
    with stx.use_backend("numpy"):
        pair = np.array([[1.0, -1.0], [-1.0, 1.0]])
        covariance = 8 * np.eye(2) - (4 - 2.0**-49) * pair
        noise = stx.kron(stx.dense(phase * covariance), stx.dense(np.eye(2) / phase))
        law = Gaussian.from_low_rank(np.eye(2, 1), limits=stx.Limits(max_dense_entries=4))
        y = np.array([1.0, 0.0, 1.0, 0.0])
        observation = stx.dense(np.outer(y, [1.1, 0.0]))
        posterior = law.condition(observation, y, noise=stx.assume(noise, stx.positive_definite))
        result = posterior.mean.results()
        assert result.ok
        np.testing.assert_allclose(result.value, [0.275 / 1.3025, 0], rtol=1e-12)
