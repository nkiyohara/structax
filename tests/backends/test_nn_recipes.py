"""Exercise the published module and optimizer code against independent dense solves."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[2] / "notebooks" / "neural_network_recipes.py"


@pytest.fixture(scope="module")
def recipes():
    # The complete notebook runs in the integrations job with all extras installed.
    pytest.importorskip("flax")
    pytest.importorskip("equinox")
    pytest.importorskip("torch")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SOURCE.parent))
        return SimpleNamespace(**runpy.run_path(str(SOURCE)))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)


def check_layer(r, u, prediction, value, gradient, updated):
    def dense(column):
        return jnp.linalg.solve(jnp.diag(r.d) + column @ column.T, r.x)

    def objective(column):
        return jnp.sum((dense(column) - r.y) ** 2) / 2

    expected, derivative = jax.value_and_grad(objective)(jnp.asarray(u))
    close(prediction, dense(u))
    close(value, expected)
    close(gradient, derivative)
    assert np.isfinite(value) and np.linalg.norm(gradient) > 0
    assert not np.array_equal(updated, u)
    assert objective(updated) < expected


def test_flax_layer(recipes):
    r = recipes
    model = r.FlaxLayer()
    optimizer = r.nnx.Optimizer(model, r.sgd, wrt=r.nnx.Param)
    forward = r.nnx.jit(lambda model: model(r.d, r.x))
    for _ in range(4):
        u = model.u[...]
        prediction = forward(model)
        value, gradient = r.flax_step(model, optimizer)
        check_layer(r, u, prediction, value, gradient, model.u[...])


def test_equinox_layer(recipes):
    r = recipes
    model = r.EquinoxLayer(jnp.asarray(r.initial))
    state = r.sgd.init(model)
    forward = r.eqx.filter_jit(lambda model: model(r.d, r.x))
    for _ in range(4):
        u = model.u
        prediction = forward(model)
        model, state, value, gradient = r.equinox_step(model, state)
        check_layer(r, u, prediction, value, gradient, model.u)


@pytest.mark.parametrize("mode", ["eager", "fullgraph"])
def test_torch_layer(recipes, mode):
    r = recipes
    torch = r.torch
    model = r.TorchLayer()
    run = (
        torch.compile(model, fullgraph=True, backend="aot_eager") if mode == "fullgraph" else model
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    for _ in range(4):
        u = model.u.detach().numpy().copy()
        optimizer.zero_grad()
        prediction = run(r.dt, r.xt)
        value = r.squared_error(prediction, r.yt)
        value.backward()
        optimizer.step()
        check_layer(
            r,
            u,
            prediction.detach().numpy(),
            value.item(),
            model.u.grad.numpy(),
            model.u.detach().numpy(),
        )


@pytest.mark.parametrize("mode", ["jax", "torch", "fullgraph"])
def test_kfac_ema(recipes, mode):
    r = recipes
    if mode == "jax":
        step, array = r.jax_step, jnp.asarray
    else:
        step, array = r.kfac_step, r.torch.tensor
        if mode == "fullgraph":
            step = r.torch.compile(step, fullgraph=True, backend="aot_eager")

    def objective(w):
        return jnp.sum((r.x @ w - r.y) ** 2) / (2 * len(r.X))

    w = np.zeros((2, 2))
    a = g = np.eye(2)
    for _ in range(4):
        updated, next_a, next_g, gradient = map(np.asarray, step(*map(array, (w, a, g, r.X, r.Y))))
        value, expected = jax.value_and_grad(objective)(jnp.asarray(w))
        assert np.isfinite(value) and np.linalg.norm(gradient) > 0
        close(gradient, expected)
        residual = r.X @ w - r.Y
        a = 0.8 * a + 0.2 * np.mean([np.outer(x, x) for x in r.X], axis=0)
        g = 0.8 * g + 0.2 * np.mean([np.outer(y, y) for y in residual], axis=0)
        close(next_a, a)
        close(next_g, g)
        direction = np.linalg.solve(np.kron(a, g) + 0.5 * np.eye(w.size), expected.ravel())
        close((w - updated).ravel() / 0.3, direction)
        close(r.X @ updated, r.X @ (w - 0.3 * direction.reshape(w.shape)))
        assert not np.array_equal(w, updated)
        assert objective(updated) < value
        w, a, g = updated, next_a, next_g
