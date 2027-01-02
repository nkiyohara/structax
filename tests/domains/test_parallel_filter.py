"""Failures of individual Gaussian prefix solves must survive reassociation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.state_space import LinearGaussianStateSpace, parallel


def test_parallel_composition_preserves_independent_solve_status(backend):
    array = backend.array
    matrix = array(np.ones((4, 1, 1)))
    vector = array(np.ones((4, 1)))
    # Only the first pair has a singular transfer system.
    precision = array(np.array([-1.0, 0.0, 0.0, 0.0])[:, None, None])
    first = array(np.array([0, 0, 1, 0], dtype=np.int32))
    second = array(np.array([0, 0, 0, 3], dtype=np.int32))
    left = matrix, vector, matrix, vector, matrix, first
    right = matrix, vector, matrix, vector, precision, second

    def compose(x, y):
        return parallel._combine(
            x,
            y,
            limits=stx.Limits(max_dense_entries=0),
            rules=stx.api.default_rules,
            verify_residuals=True,
        )

    run = jax.jit(compose) if backend.name == "jax" else compose
    *values, codes = parallel._masked(run(left, right))
    np.testing.assert_array_equal(to_host_array(codes), [2, 0, 1, 3])
    assert to_host_array(codes).dtype == np.int32
    for x, expected in zip(values, [1, 3, 2, 2, 1], strict=True):
        np.testing.assert_allclose(to_host_array(x).reshape(-1), [0, expected, 0, 0])


@pytest.mark.parametrize("code", [stx.Status.NOT_CONVERGED, stx.Status.VIOLATED])
def test_filter_propagates_a_finite_inner_failure(monkeypatch, code):
    original = parallel.execute_results
    seen = []

    def checked(query, **options):
        result = original(query, **options)
        seen.append(options)
        if len(seen) == 1:
            assert np.isfinite(result.value).all()
            codes = np.zeros_like(result.status)
            codes[-1, 0] = int(code)
            return stx.Result(result.value, codes, result.diagnostics)
        return result

    monkeypatch.setattr(parallel, "execute_results", checked)
    with stx.use_backend("numpy"):
        unit = np.eye(2)
        limits = stx.Limits(max_dense_entries=0)
        model = LinearGaussianStateSpace(
            unit, unit, unit, unit, limits=limits, verify_residuals=True
        )
        y = np.ones((5, 2))
        result = model.filter.results(y, parallel=True)
        assert seen and all(o["limits"] == limits and o["verify_residuals"] for o in seen)
        assert result.status == code
        assert np.isnan(result.value.means).all()
        assert np.isnan(result.value.covariances).all()
        assert np.isnan(result.value.log_likelihood)
        assert model.filter.results(y, parallel=False).ok


def test_parallel_filter_keeps_a_good_trajectory_under_vmap():
    unit = jnp.eye(2)
    model = LinearGaussianStateSpace(unit, unit, unit, unit)

    def run(y):
        return model.filter.results(y, parallel=True)

    observed = jnp.ones((5, 2))
    invalid = observed.at[2, 0].set(jnp.nan)
    answer = jax.jit(jax.vmap(run))(jnp.stack((observed, invalid)))
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    np.testing.assert_allclose(answer.value.means[0], model.filter(observed).means, atol=1e-12)
    assert np.isnan(answer.value.means[1]).all()


def test_parallel_messages_share_the_innovation_solve(monkeypatch):
    from structax.state_space import _numerics

    original = _numerics.execute_results
    widths = []

    def record(*args, **kwargs):
        solved, logdet = original(*args, **kwargs)
        widths.append(solved.value.shape[-1])
        return solved, logdet

    monkeypatch.setattr(_numerics, "execute_results", record)
    with stx.use_backend("numpy"):
        unit = np.eye(2)
        model = LinearGaussianStateSpace(unit, unit, unit, unit)
        assert model.filter.results(np.ones((5, 2)), parallel=True).ok
    # Initialization combines HP and HF. Likelihood combines HP and the residual.
    assert widths == [4, 3]
