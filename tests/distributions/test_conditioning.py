"""The numerical status of conditioning follows the posterior operator."""

import numpy as np
import pytest

import structax as stx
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
