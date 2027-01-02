"""Recovery from overflowing and unresolved innovations in both Kalman filters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.state_space import LinearGaussianStateSpace

OVERFLOWS = ("observation", "transition", "prior", "data")


def overflowing(kind, array):
    """Finite inputs whose covariance or innovation products leave float64."""
    f, h, p = np.eye(2) * 0.9, np.array([[1.0, 0.5]]), np.eye(2)
    y = np.ones((3, 1))
    if kind == "observation":
        h = np.full((1, 2), 1e200)
    elif kind == "transition":
        f = np.full((2, 2), 1e200)
    elif kind == "prior":
        h, p = h * 1e10, p * 1e300
    else:
        h, y = h * 1e-200, y * 1e200
    return tuple(map(array, (f, h, p, y)))


def evaluate(f, h, p, y, parallel):
    unit = jnp.eye(2)
    model = LinearGaussianStateSpace(
        f, 0.1 * unit, h, jnp.eye(1), initial_mean=jnp.ones(2), initial_covariance=p
    )
    return model.filter.results(y, parallel=parallel, return_predictions=True)


def total(state):
    return sum(jnp.sum(x) for x in jax.tree.leaves(state))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("magnitude", [1e160, 1e200])
def test_overflowing_observation_recovers_exact_gradients(magnitude, length, parallel):
    y = jnp.ones((length, 1))
    unit = jnp.eye(2)

    def run(h):
        return evaluate(0.9 * unit, h, unit, y, parallel)

    def fallback(scale):
        return run(scale * jnp.array([[1.0, 0.5]]))

    def recovered(h, scale):
        return total(stx.recover(run(h), fallback(scale)).value)

    h = jnp.full((1, 2), magnitude)
    assert run(h).status == stx.Status.UNRESOLVED
    expected = jax.grad(lambda s: total(fallback(s).value))(1.0)
    rejected, kept = jax.grad(recovered, argnums=(0, 1))(h, 1.0)
    np.testing.assert_array_equal(rejected, 0)
    np.testing.assert_array_equal(kept, expected)
    # One parameter feeds the failed trial and its replacement.
    shared = jax.grad(lambda s: recovered(s * h, s))(1.0)
    np.testing.assert_array_equal(shared, expected)
    # Without recovery, the same failure never reports a finite derivative.
    assert np.isnan(jax.grad(lambda h: run(h).value.log_likelihood)(h)).all()
    assert np.isnan(jax.grad(lambda h: run(h).value.means[-1, 0])(h)).all()


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("kind", OVERFLOWS)
def test_every_overflowing_product_is_isolated(kind, parallel):
    inputs = overflowing(kind, jnp.asarray)
    good = evaluate(0.9 * jnp.eye(2), jnp.ones((1, 2)), jnp.eye(2), jnp.ones((3, 1)), parallel)
    assert good.ok

    def run(args):
        return evaluate(*args, parallel)

    def recovered(args):
        return total(stx.recover(run(args), good).value)

    assert run(inputs).status == stx.Status.UNRESOLVED
    gradients = jax.grad(recovered)(inputs)
    for g in jax.tree.leaves(gradients):
        np.testing.assert_array_equal(g, 0)
    _, tangent = jax.jvp(recovered, (inputs,), (jax.tree.map(jnp.ones_like, inputs),))
    np.testing.assert_array_equal(tangent, 0)
    for g in jax.tree.leaves(jax.grad(lambda args: total(run(args).value))(inputs)):
        assert np.isnan(g).all()


@pytest.mark.parametrize("parallel", [False, True])
def test_rejected_innovation_solve_is_isolated(parallel):
    # The innovation is finite, but two equal sensors leave it numerically singular.
    unit, y = jnp.eye(2), jnp.ones((3, 2))

    def run(h):
        model = LinearGaussianStateSpace(
            unit, unit, h, unit, initial_covariance=1e20 * unit, errors="nan"
        )
        return model.filter.results(y, parallel=parallel)

    fallback = run(unit)
    h = jnp.ones((2, 2))
    assert fallback.ok and not run(h).ok
    gradient = jax.grad(lambda h: total(stx.recover(run(h), fallback).value))(h)
    np.testing.assert_array_equal(gradient, 0)
    assert np.isnan(jax.grad(lambda h: run(h).value.log_likelihood)(h)).all()


@pytest.mark.parametrize("parallel", [False, True])
def test_mapped_overflow_leaves_healthy_lanes_exact(parallel):
    unit, y = jnp.eye(2), jnp.ones((3, 1))

    def run(h):
        return evaluate(0.9 * unit, h, unit, y, parallel)

    fallback = run(jnp.array([[1.0, 0.5]]))

    def recovered(h):
        return total(stx.recover(run(h), fallback).value)

    good = jnp.array([[0.3, -0.7]])
    lanes = jnp.stack((good, jnp.full((1, 2), 1e200), good))
    gradients = jax.jit(jax.vmap(jax.grad(recovered)))(lanes)
    expected = jax.grad(lambda h: total(run(h).value))(good)
    np.testing.assert_allclose(gradients[0], expected, rtol=1e-13)
    np.testing.assert_allclose(gradients[2], expected, rtol=1e-13)
    np.testing.assert_array_equal(gradients[1], 0)


@pytest.mark.torch
@pytest.mark.parametrize("parallel", [False, True])
def test_torch_overflow_recovers_exact_gradients(parallel):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        unit = torch.eye(2, dtype=torch.float64)
        y = torch.ones((3, 1), dtype=torch.float64)

        def run(h):
            model = LinearGaussianStateSpace(0.9 * unit, 0.1 * unit, h, unit[:1, :1])
            return model.filter.results(y, parallel=parallel)

        fallback = run(0.5 * unit[:1])
        h = torch.full((1, 2), 1e200, dtype=torch.float64, requires_grad=True)
        trial = run(h)
        assert trial.status == stx.Status.UNRESOLVED
        value = stx.recover(trial, fallback).value
        loss = value.log_likelihood + value.means.sum() + value.covariances.sum()
        assert (torch.autograd.grad(loss, h, retain_graph=True)[0] == 0).all()
        assert torch.isnan(torch.autograd.grad(trial.value.log_likelihood, h)[0]).all()
