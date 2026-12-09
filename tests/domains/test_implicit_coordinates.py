"""Coordinate adapters preserve implicit equations, shapes and backend AD conventions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.implicit import find_root, minimize

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["jax", "torch"])
def arrays(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            yield torch, lambda x: torch.tensor(x, dtype=torch.float64)
    else:
        yield jnp, lambda x: jnp.asarray(x, dtype=jnp.float64)


def _numpy(x):
    return x.detach().numpy() if hasattr(x, "detach") else np.asarray(x)


def test_tree_root_derivatives(arrays):
    xp, array = arrays
    initial = {"matrix": array(np.ones((2, 2))), "scalar": (array(1.0),)}

    def residual(state, parameter):
        return jax.tree.map(lambda x: x**2 - parameter, state)

    def solve(p):
        return find_root(residual, initial, p, atol=1e-12, return_result=True)

    p = array(4.0)
    if xp is jnp:
        answer = jax.jit(solve)(p)
        dx = jax.jit(lambda p: jax.jvp(lambda p: solve(p).value, (p,), (jnp.ones_like(p),)))(p)[1]
        gradient = jax.jit(jax.grad(lambda p: solve(p).value["matrix"].sum()))(p)
        mapped = jax.jit(jax.vmap(solve))(array([4.0, 9.0]))
        np.testing.assert_allclose(mapped.value["matrix"][:, 0, 0], [2.0, 3.0])
    else:
        p.requires_grad_()
        answer = solve(p)
        dx = xp.func.jvp(lambda p: solve(p).value, (p,), (xp.ones_like(p),))[1]
        gradient = xp.autograd.grad(answer.value["matrix"].sum(), p)[0]
    assert answer.ok
    assert answer.value["matrix"].shape == (2, 2)
    assert answer.value["scalar"][0].shape == ()
    for leaf in jax.tree.leaves(answer.value):
        np.testing.assert_allclose(_numpy(leaf), 2.0, atol=1e-12)
    for leaf in jax.tree.leaves(dx):
        np.testing.assert_allclose(_numpy(leaf), 0.25, atol=1e-12)
    np.testing.assert_allclose(_numpy(gradient), 1.0, atol=1e-12)


@pytest.mark.parametrize("complex_state", [False, True])
def test_tree_minimize(arrays, complex_state):
    xp, array = arrays
    matrix = array(np.zeros((2, 2)))
    if complex_state:
        matrix = matrix + 0j
    initial = {"matrix": matrix, "scalar": array(0.0)}

    def objective(x, p):
        target = (1 + 2j) * p if complex_state else p
        error = x["matrix"] - target
        return (error.conj() * error).real.sum() / 2 + (x["scalar"] - 3 * p) ** 2 / 2

    def solve(p):
        return minimize(objective, initial, p, return_result=True)

    p = array(2.0)
    if xp is jnp:
        answer = jax.jit(solve)(p)
        dx = jax.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        grad = jax.grad(lambda p: solve(p).value["matrix"].real.sum())(p)
    else:
        p.requires_grad_()
        answer = solve(p)
        dx = xp.func.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        grad = xp.autograd.grad(answer.value["matrix"].real.sum(), p)[0]
    assert answer.ok
    np.testing.assert_allclose(_numpy(answer.value["matrix"]), 2 + 4j if complex_state else 2)
    np.testing.assert_allclose(_numpy(answer.value["scalar"]), 6)
    np.testing.assert_allclose(_numpy(dx["matrix"]), 1 + 2j if complex_state else 1)
    np.testing.assert_allclose(_numpy(dx["scalar"]), 3)
    np.testing.assert_allclose(_numpy(grad), 4)


@pytest.mark.parametrize("realify", [False, True])
def test_complex_nd_root(arrays, realify):
    xp, array = arrays
    p = array([[3.0, 6.0], [-3.0, 9.0]]) + 2j
    initial = array(np.zeros((2, 2))) + 0j
    seed = array(np.ones((2, 2))) + 2j

    def residual(x, p):
        return 2 * x + x.conj() - p if realify else (2 + 1j) * x - p

    def solve(p):
        return find_root(residual, initial, p, holomorphic=not realify)

    expected = _numpy(p).real / 3 + 1j * _numpy(p).imag if realify else _numpy(p) / (2 + 1j)
    tangent = _numpy(seed).real / 3 + 1j * _numpy(seed).imag if realify else _numpy(seed) / (2 + 1j)
    if xp is jnp:
        actual, dx = jax.jit(lambda p: jax.jvp(solve, (p,), (seed,)))(p)
        bar = jax.jit(lambda p: jax.vjp(solve, p)[1](seed)[0])(p)
        expected_bar = tangent
    else:
        p.requires_grad_()
        actual, dx = xp.func.jvp(solve, (p,), (seed,))
        bar = xp.autograd.grad(solve(p), p, seed)[0]
        expected_bar = tangent if realify else _numpy(seed) / (2 - 1j)
    np.testing.assert_allclose(_numpy(actual), expected, atol=1e-12)
    np.testing.assert_allclose(_numpy(dx), tangent, atol=1e-12)
    np.testing.assert_allclose(_numpy(bar), expected_bar, atol=1e-12)


def test_leading_batch_status_isolation(arrays):
    xp, array = arrays
    initial = {"x": array([[[2.0], [1.0]], [[3.0], [1.0]]])}
    p = array([[[4.0], [5.0]], [[9.0], [16.0]]])

    def solve(p):
        return find_root(
            lambda x, p, scale: {"x": scale * x["x"] ** 2 - p},
            initial,
            p,
            array(1.0),
            ndims=2,
            in_axes=(0, None),
            max_iterations=1,
            return_result=True,
        )

    if xp is jnp:
        answer = jax.jit(solve)(p)
        dx = jax.jit(lambda p: jax.jvp(lambda p: solve(p).value["x"], (p,), (jnp.ones_like(p),)))(
            p
        )[1]
        gradient = jax.grad(lambda p: solve(p).value["x"].sum())(p)
    else:
        p.requires_grad_()
        answer = solve(p)
        dx = xp.func.jvp(lambda p: solve(p).value["x"], (p,), (xp.ones_like(p),))[1]
        gradient = xp.autograd.grad(answer.value["x"].sum(), p)[0]
    np.testing.assert_array_equal(
        _numpy(answer.status), [[stx.Status.OK, stx.Status.NOT_CONVERGED]] * 2
    )
    np.testing.assert_array_equal(_numpy(answer.diagnostics.iterations), [[0, 1]] * 2)
    np.testing.assert_allclose(_numpy(answer.value["x"])[:, 0, 0], [2.0, 3.0])
    assert np.isnan(_numpy(answer.value["x"])[:, 1, 0]).all()
    for derivative in (dx, gradient):
        np.testing.assert_allclose(_numpy(derivative)[:, 0, 0], [1 / 4, 1 / 6])
        assert np.isnan(_numpy(derivative)[:, 1, 0]).all()


def test_leading_batch_minimize(arrays):
    xp, array = arrays
    p = array([[2.0, 3.0], [4.0, 5.0]])
    result = minimize(
        lambda x, p: ((x - p) ** 2).sum(),
        array(np.zeros((2, 2))),
        p,
        ndims=1,
        in_axes=0,
        return_result=True,
    )
    assert result.ok and result.status.shape == (2,)
    np.testing.assert_allclose(_numpy(result.value), _numpy(p))


def test_structured_jacobian_uses_flat_tree_coordinates(arrays):
    xp, array = arrays
    initial = {"a": array(np.zeros((1, 2))), "b": array(0.0)}
    p = array(3.0)

    def residual(x, p):
        return {"a": 2 * x["a"] - p, "b": 3 * x["b"] - p}

    def jacobian(x, p):
        assert x["a"].shape == (1, 2) and x["b"].shape == ()
        return stx.diag(array([2.0, 2.0, 3.0]))

    result = find_root(
        residual, initial, p, jacobian=jacobian, limits=stx.Limits(form=0), return_result=True
    )
    assert result.ok
    np.testing.assert_allclose(_numpy(result.value["a"]), 1.5)
    np.testing.assert_allclose(_numpy(result.value["b"]), 1)


def test_coordinate_validation(arrays):
    xp, array = arrays
    with pytest.raises(TypeError, match="inexact"):
        find_root(lambda x: x, {"x": xp.asarray([1], dtype=xp.int32)})
    with pytest.raises(TypeError, match="structure"):
        find_root(lambda x: (x["x"],), {"x": array([1.0])})
    with pytest.raises(TypeError, match="shape"):
        find_root(lambda x: x.reshape(-1), array([[1.0, 2.0]]))
    with pytest.raises(TypeError, match="holomorphic"):
        find_root(lambda x: x, {"r": array(0.0), "z": array(0.0) + 0j})
    with pytest.raises(ValueError, match="ndims"):
        find_root(lambda x: x, array([1.0]), in_axes=0)
    with pytest.raises(ValueError, match="batch"):
        find_root(lambda x: x, {"a": array(np.ones((2, 1))), "b": array(np.ones((3, 1)))}, ndims=1)


def test_mixed_complex_tree_realification(arrays):
    xp, array = arrays
    initial = {"r": array(0.0), "z": array(0.0) + 0j}

    def solve(p):
        return find_root(
            lambda x, p: {"r": x["r"] - p, "z": 2 * x["z"] + x["z"].conj() - (3 + 2j) * p},
            initial,
            p,
            holomorphic=False,
            return_result=True,
        )

    p = array(2.0)
    if xp is jnp:
        result = jax.jit(solve)(p)
        dx = jax.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        gradient = jax.grad(lambda p: solve(p).value["z"].real + solve(p).value["r"])(p)
    else:
        p.requires_grad_()
        result = solve(p)
        dx = xp.func.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        gradient = xp.autograd.grad(result.value["z"].real + result.value["r"], p)[0]
    assert result.ok
    np.testing.assert_allclose(_numpy(result.value["r"]), 2)
    np.testing.assert_allclose(_numpy(result.value["z"]), 2 + 4j)
    np.testing.assert_allclose(_numpy(dx["r"]), 1)
    np.testing.assert_allclose(_numpy(dx["z"]), 1 + 2j)
    np.testing.assert_allclose(_numpy(gradient), 2)
