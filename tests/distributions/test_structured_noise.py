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


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("differentiate", [False, True])
def test_scaled_diagonal_complex(compiled, differentiate):
    def mean(scale):
        v = jnp.array([8.0, 2.0], dtype=jnp.complex128)
        law = Gaussian.from_low_rank(jnp.eye(2, 1, dtype=v.dtype))
        h = stx.dense(jnp.array([[1.1, 0], [1.1, 0]], dtype=v.dtype))
        posterior = law.condition(h, jnp.ones_like(v), noise=stx.diag(v) * scale)
        result = posterior.mean.results()
        return result.value[0].real, result.status

    run = jax.grad(mean, has_aux=True) if differentiate else mean
    if compiled:
        run = jax.jit(run)
    with stx.use_backend("jax"):
        value, status = run(jnp.array(2.0))
    assert status == stx.Status.OK
    # The observed coordinate has mean h s / (scale + h² s), s = 1/8 + 1/2.
    denominator = 2 + 1.1**2 * 0.625
    expected = 1.1 * 0.625 / denominator
    np.testing.assert_allclose(value, -expected / denominator if differentiate else expected)


@pytest.mark.parametrize("structure", ["identity", "diagonal", "dense", "kron", "block"])
@pytest.mark.parametrize("phase", [1.0, -1.0, 1j])
def test_scaled_noise(structure, phase):
    with stx.use_backend("numpy"):
        unit = stx.identity(1, dtype=np.float64)
        values = phase * np.ones(2)
        matrix = stx.dense(np.diag(values))
        noise = {
            "identity": stx.identity(2, dtype=np.float64),
            "diagonal": stx.diag(values),
            "dense": matrix,
            "kron": stx.kron(matrix, unit),
            "block": stx.block_diag(stx.diag(values[:1]), stx.dense(values[1:, None])),
        }[structure]
        law = Gaussian.from_low_rank(np.eye(2, 1))
        h = stx.dense(np.array([[1.1, 0], [1.1, 0]]))

        def mean(scale):
            return law.condition(h, np.ones(2), noise=noise * scale).mean.results()

        # Only the product needs to be positive definite.
        result = mean(2 / phase)
        if structure == "identity" and phase != 1:
            assert not result.ok
        else:
            assert result.ok
            np.testing.assert_allclose(result.value, [1.1 / 2.21, 0])
            assert not mean(-2 / phase).ok


@pytest.mark.parametrize("backend", ["numpy", "jax", "jit"])
@pytest.mark.parametrize("structure", ["dense", "block", "kron", "identity", "diagonal", "scaled"])
def test_empty_noise(structure, backend):
    xp = np if backend == "numpy" else jnp

    def moments(empty):
        zero = stx.dense(empty)
        pair = stx.dense(2 * xp.eye(2))
        noise = {
            "dense": zero,
            "block": stx.block_diag(pair, zero),
            "kron": stx.kron(pair, zero),
            "identity": stx.identity(0, dtype=empty.dtype),
            "diagonal": stx.diag(empty.reshape(0)),
            "scaled": zero * 2,
        }[structure]
        size = noise.shape[0]
        law = Gaussian.from_low_rank(xp.eye(2, 1))
        posterior = law.condition(
            stx.dense(xp.ones((size, 2))),
            xp.ones(size),
            noise=stx.assume(noise, stx.positive_definite),
        )
        return posterior.mean.results(), posterior.variance.results()

    with stx.use_backend("numpy" if backend == "numpy" else "jax"):
        run = jax.jit(moments) if backend == "jit" else moments
        mean, variance = run(xp.zeros((0, 0)))
    assert mean.status == variance.status == stx.Status.OK
    # Only the direct sum retains observations, each with precision 1/2.
    gain = 0.5 if structure == "block" else 0.0
    np.testing.assert_allclose(mean.value, [gain, 0])
    np.testing.assert_allclose(variance.value, [1 - gain, 0])
