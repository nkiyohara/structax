"""The numerical status of conditioning follows the posterior operator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, assert_ok_value, to_host_array

import structax as stx
from structax import Status
from structax.distributions import Gaussian
from structax.operators import Guarded


@pytest.mark.parametrize("invalid", ["prior", "noise", "noise_precision"])
def test_noisy_conditioning_covariance_carries_parameter_failures(invalid):
    with stx.use_backend("numpy"):
        variances = np.array([-2.0, 3.0] if invalid == "prior" else [2.0, 3.0])
        prior = Gaussian.from_covariance(stx.diag(variances))
        observation = stx.dense(np.array([[1.0, 0.0]]))
        options = (
            {"noise_precision": np.array(-1.0)}
            if invalid == "noise_precision"
            else {"noise": np.array(-1.0 if invalid == "noise" else 1.0)}
        )
        posterior = prior.condition(observation, np.array([0.5]), **options)
        answer = stx.results(stx.dense_entries(posterior.covariance))
        assert posterior.status == stx.Status.VIOLATED
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


def test_factored_prior_returns_a_guarded_posterior_covariance():
    with stx.use_backend("numpy"):
        matrix = np.array([[3.0, 1.0], [1.0, 2.0]])
        prior = Gaussian.from_covariance(stx.dense(matrix, stx.positive_definite)).factor()
        design = np.array([[1.0, 0.0]])
        posterior = prior.condition(stx.dense(design), np.array([2.0]), noise=1.0)
        assert isinstance(posterior.operator, Guarded)
        answer = stx.compute(stx.dense_entries(posterior.covariance))
        np.testing.assert_allclose(answer, np.linalg.inv(np.linalg.inv(matrix) + design.T @ design))


def combination(noise, y=1.0):
    """The posterior of a unit prior on R² that observes x₁ + x₂ = y with this noise."""
    h = np.ones(2)
    return h * y / (2 + noise), np.eye(2) - np.outer(h, h) / (2 + noise)


def observe_combination(array, noise, y=np.ones(1), prior=None):
    prior = Gaussian.from_covariance(stx.dense(array(np.eye(2)))) if prior is None else prior
    return prior.condition(stx.dense(array(np.ones((1, 2)))), array(y), noise=noise)


def answers(law, event):
    return (
        law.mean.results(),
        law.variance.results(),
        law.log_prob.results(event),
        law.sample.results(0),
        stx.results(stx.dense_entries(law.covariance)),
    )


@pytest.mark.parametrize("noise", [1.0, 1e-3, 1e-6, 1e-8])
def test_an_observed_combination_keeps_the_prior_along_its_free_direction(backend, noise):
    """Below the resolution limit, the variance of x₁ − x₂ stays near the prior's 1/2."""
    posterior = observe_combination(backend.array, noise)
    mean, covariance = combination(noise)
    # Rounding 1 + 1/noise changes the variance by about ε / noise relative to itself.
    rtol = 1e-14 + 10 * np.finfo(float).eps / noise
    assert_ok_value(posterior.mean.results(), mean, rtol=rtol, atol=0)
    assert_ok_value(posterior.variance.results(), np.diag(covariance), rtol=rtol, atol=0)
    assert_ok_value(
        stx.results(stx.dense_entries(posterior.covariance)), covariance, rtol=rtol, atol=0
    )
    event = backend.array(np.array([0.3, 0.2]))
    for answer in answers(posterior, event)[2:4]:
        assert answer.status == Status.OK


@pytest.mark.parametrize("compiled", [False, True])
def test_a_precise_observation_of_a_combination_is_unresolved(compiled):
    """Forming 1 + 1e18 loses the prior precision of x₁ − x₂, so no answer can be checked.

    Issue #120: the variance 1/2 of x₁ − x₂ was returned as 1/128 with status OK.
    """

    def evaluate(noise):
        return answers(observe_combination(jnp.asarray, noise), jnp.zeros(2))

    run = jax.jit(evaluate) if compiled else evaluate
    for noise in (1e-10, 1e-14, 1e-18):
        for answer in run(noise):
            assert int(np.max(to_host_array(answer.status))) == Status.UNRESOLVED
            assert np.isnan(to_host_array(answer.value)).all()


def test_each_channel_of_a_precise_observation_is_unresolved():
    channels = np.array([[1.0, -2.0, 0.5]])
    for noise, status in ((1e-3, Status.OK), (1e-18, Status.UNRESOLVED)):
        mean = observe_combination(jnp.asarray, noise, channels).mean.results()
        assert to_host_array(mean.status).tolist() == [status] * 3
        if status == Status.OK:
            expected = np.ones((2, 1)) * channels / (2 + noise)
            assert_close(mean.value, expected, rtol=1e-12, atol=0)
        else:
            assert np.isnan(to_host_array(mean.value)).all()


def structured(array):
    rng = np.random.default_rng(0)
    left, right, factor = rng.normal(size=(2, 2)), rng.normal(size=(2, 2)), rng.normal(size=(4, 2))
    off = array(np.full(3, 0.4))
    return {
        "dense": stx.dense(array(np.eye(4) + factor @ factor.T), stx.positive_definite),
        "diagonal": stx.diag(array(np.array([1.0, 2.0, 3.0, 4.0]))),
        "banded": stx.assume(
            stx.banded((off, array(np.full(4, 2.0)), off), (-1, 0, 1)), stx.positive_definite
        ),
        "kronecker": stx.kron(
            stx.dense(array(left @ left.T + np.eye(2)), stx.positive_definite),
            stx.dense(array(right @ right.T + np.eye(2)), stx.positive_definite),
        ),
        "low rank": stx.diag(array(np.full(4, 0.5))) + stx.low_rank(array(factor)),
    }


@pytest.mark.parametrize("structure", ["dense", "diagonal", "banded", "kronecker", "low rank"])
def test_structured_priors_refuse_only_a_precise_observation(backend, structure):
    covariance = structured(backend.array)[structure]
    matrix = to_host_array(stx.compute(stx.dense_entries(covariance)))
    design = np.array([[1.0, 1.0, 0.0, 0.0], [0.5, -1.0, 2.0, 1.0]])
    y = backend.array(np.array([0.4, -1.0]))
    prior = Gaussian.from_covariance(covariance)
    for noise in (1.0, 1e-3, 1e-6):
        posterior = prior.condition(stx.dense(backend.array(design)), y, noise=noise)
        expected = np.linalg.inv(np.linalg.inv(matrix) + design.T @ design / noise)
        assert_ok_value(posterior.variance.results(), np.diag(expected), rtol=1e-8, atol=0)
    posterior = prior.condition(stx.dense(backend.array(design)), y, noise=1e-18)
    # A factorization that breaks down in the rounded precision reports VIOLATED instead.
    for answer in (posterior.mean.results(), posterior.variance.results()):
        assert int(np.max(to_host_array(answer.status))) != Status.OK
        assert np.isnan(to_host_array(answer.value)).all()


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_the_resolution_limit_follows_the_working_precision(dtype):
    """Half of the digits of a float32 posterior survive noise 1e-2 but not 1e-6."""
    with stx.use_backend("numpy"):
        array = lambda value: np.asarray(value, dtype=dtype)  # noqa: E731
        scale = 1 + 1j if np.dtype(dtype).kind == "c" else 1
        precise = 1e-6 if dtype == np.float32 else 1e-18
        tolerance = 1e-4 if dtype == np.float32 else 1e-12
        healthy = observe_combination(array, 1e-2, scale * np.ones(1))
        mean, covariance = combination(1e-2, scale)
        assert_ok_value(healthy.mean.results(), mean, rtol=tolerance, atol=0)
        assert_ok_value(healthy.variance.results(), np.diag(covariance), rtol=tolerance, atol=0)
        unresolved = observe_combination(array, precise, scale * np.ones(1))
        for answer in (unresolved.mean.results(), unresolved.variance.results()):
            assert answer.status == Status.UNRESOLVED
            assert np.isnan(answer.value).all()


def gradient(backend, function, argument):
    if backend.name == "jax":
        return jax.grad(function)(argument)
    import torch

    return torch.func.grad(function)(argument)


def test_an_unresolved_posterior_has_nan_derivatives(autodiff_backend):
    """A zero derivative of a refused posterior would read as a stationary point."""
    array = autodiff_backend.array
    event = array(np.array([0.3, 0.2]))
    queries = {
        "mean": lambda law: law.mean().sum(),
        "variance": lambda law: law.variance().sum(),
        "log_prob": lambda law: law.log_prob(event),
        "sample": lambda law: law.sample(autodiff_backend.key(0)).sum(),
    }

    def law(y, noise):
        return observe_combination(array, stx.positive_scalar(noise), y)

    for noise in (1e-3, 1e-18):
        level, y = array(np.array(noise)), array(np.ones(1))
        for name, query in queries.items():
            derivatives = (
                gradient(autodiff_backend, lambda y: query(law(y, level)), y),
                gradient(autodiff_backend, lambda noise: query(law(y, noise)), level),
            )
            for derivative in map(to_host_array, derivatives):
                assert np.isfinite(derivative).all() == (noise == 1e-3), name
    slope = gradient(autodiff_backend, lambda y: law(y, array(np.array(1e-3))).mean().sum(), y)
    assert_close(slope, [2 / (2 + 1e-3)], rtol=1e-12, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
def test_an_unresolved_posterior_has_nan_tangents(compiled):
    def mean(y, noise):
        return observe_combination(jnp.asarray, stx.positive_scalar(noise), y).mean()

    wrap = jax.jit if compiled else lambda function: function
    y = jnp.ones(1)
    for noise in (1e-3, 1e-18):
        tangent = wrap(lambda y: jax.jvp(lambda y: mean(y, noise), (y,), (jnp.ones(1),))[1])(y)
        batched = wrap(jax.vmap(jax.grad(lambda y: mean(y, noise).sum())))(jnp.ones((2, 1)))
        if noise == 1e-3:
            assert_close(tangent, np.full(2, 1 / (2 + noise)), rtol=1e-12, atol=0)
            assert_close(batched, np.full((2, 1), 2 / (2 + noise)), rtol=1e-12, atol=0)
        else:
            assert np.isnan(tangent).all() and np.isnan(batched).all()


def test_a_precise_precision_update_is_unresolved():
    state = Gaussian.from_covariance(stx.dense(jnp.eye(2))).to_dense_precision()

    @jax.jit
    def update(noise):
        updated = state.precision_update(
            stx.dense(jnp.ones((1, 2))), jnp.ones(1), noise=stx.positive_scalar(noise)
        )
        assert jax.tree.structure(updated) == jax.tree.structure(state)
        return updated.mean.results()

    assert_ok_value(update(jnp.array(1e-3)), combination(1e-3)[0], rtol=1e-12, atol=0)
    answer = update(jnp.array(1e-18))
    assert answer.status == Status.UNRESOLVED and np.isnan(answer.value).all()
