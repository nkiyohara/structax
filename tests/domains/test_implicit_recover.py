"""A rejected solver contributes zero even when its fallback shares parameters."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from array_api_compat import array_namespace

import structax as stx
from structax.implicit import find_root, fixed_point, minimize
from structax.scaling import ScalingSolution, matrix_scaling


def _root(t, healthy):
    x = array_namespace(t).full_like(t, 4 if healthy else 0)
    return find_root.results(lambda x, p: x - 2 * p, x, t, max_iterations=0)


def _minimum(t, healthy):
    x = array_namespace(t).full_like(t, 4 if healthy else 0)
    return minimize.results(lambda x, p: (x - 2 * p) ** 2, x, t, max_iterations=0)


def _fixed(t, healthy):
    x = array_namespace(t).full_like(t, 4 if healthy else 0)
    return fixed_point.results(lambda x, p: x / 2 + p, x, t, max_iterations=0)


def _scaling(t, healthy):
    # The anchored log potential for the unit kernel is log(t).
    mass = t.reshape(1)
    return matrix_scaling.results(
        mass,
        mass,
        log_kernel=array_namespace(t).zeros_like(t).reshape(1, 1),
        max_iterations=int(healthy),
    )


CASES = [
    pytest.param(_root, 2, id="find_root"),
    pytest.param(_minimum, 2, id="minimize"),
    pytest.param(_fixed, 2, id="fixed_point"),
    pytest.param(_scaling, 0.5, id="matrix_scaling"),
]


def _value(result):
    value = result.value
    return (value.log_u if isinstance(value, ScalingSolution) else value).sum()


def _recovered(solve, t, u):
    candidate = solve(t, False)
    xp = array_namespace(t)
    value = candidate.value
    if isinstance(value, ScalingSolution):
        mass = xp.ones_like(value.log_u)
        fallback = matrix_scaling.results(mass, mass, log_kernel=(-3 * u).reshape(1, 1))
    else:
        value = 3 * u * xp.ones_like(value)
        fallback = replace(candidate, value=value, status=xp.zeros_like(candidate.status))
    return _value(stx.recover(candidate, fallback))


@pytest.mark.parametrize("solve,expected", CASES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
def test_jax_implicit_recover(solve, expected, dtype, compiled):
    def derivatives(t):
        def healthy(p):
            return _value(solve(p, True))

        def recovered(p, q):
            return _recovered(solve, p, q)

        active = jax.grad(lambda p: _value(solve(p, False)))(t)
        value, bars = jax.value_and_grad(recovered, (0, 1))(t, t)
        shared = jax.grad(lambda p: recovered(p, p))(t)
        _, tangent = jax.jvp(healthy, (t,), (jnp.ones_like(t),))
        return active, value, bars, shared, tangent, jax.grad(healthy)(t)

    t = jnp.array(2, dtype=dtype)
    assert not solve(t, False).ok
    assert solve(t, True).ok
    run = jax.jit(derivatives) if compiled else derivatives
    active, value, bars, shared, tangent, gradient = run(t)
    assert jnp.isnan(active)
    assert value == 6
    assert bars == (0, 3)
    assert shared == 3
    assert tangent.dtype == gradient.dtype == t.dtype
    np.testing.assert_allclose([tangent, gradient], expected, rtol=8 * float(np.finfo(dtype).eps))


@pytest.mark.torch
@pytest.mark.parametrize("solve,expected", CASES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_torch_implicit_recover(solve, expected, dtype):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        t, u = (
            torch.tensor(2.0, dtype=getattr(torch, dtype), requires_grad=True) for _ in range(2)
        )
        failed = solve(t, False)
        assert not failed.ok
        assert torch.isnan(torch.autograd.grad(_value(failed), t)[0])
        value = _recovered(solve, t, u)
        assert value == 6
        assert torch.autograd.grad(value, (t, u)) == (0, 3)
        assert torch.autograd.grad(_recovered(solve, t, t), t)[0] == 3
        healthy = solve(t, True)
        assert healthy.ok
        gradient = torch.autograd.grad(_value(healthy), t)[0]
        _, tangent = torch.func.jvp(lambda p: _value(solve(p, True)), (t,), (torch.ones_like(t),))
        assert tangent.dtype == gradient.dtype == t.dtype
        for derivative in (tangent, gradient):
            torch.testing.assert_close(
                derivative, torch.full_like(t, expected), rtol=8 * torch.finfo(t.dtype).eps, atol=0
            )


@pytest.mark.parametrize(
    "solver,callback",
    [
        (find_root, lambda x, p: x - 2 * p),
        (minimize, lambda x, p: (x - 2 * p) ** 2),
        (fixed_point, lambda x, p: x / 2 + p),
    ],
)
def test_mapped_root_isolates_failed_lanes(solver, callback):
    def loss(t):
        result = solver.results(
            callback, jnp.array([4.0, 0.0]), t, max_iterations=0, ndims=1, in_axes=0
        )
        fallback = replace(result, status=jnp.zeros_like(result.status), value=3 * t)
        return stx.recover(result, fallback).value.sum()

    value, grad = jax.jit(jax.value_and_grad(loss))(jnp.array([2.0, 2.0]))
    assert value == 10
    np.testing.assert_array_equal(grad, [2, 3])


def test_mapped_scaling_isolates_failed_lanes():
    # With no iterations, only unit mass is already balanced.
    grad = jax.jit(jax.vmap(jax.grad(lambda t: _recovered(_scaling, t, t))))
    np.testing.assert_array_equal(grad(jnp.array([1.0, 2.0])), [1, 3])


@pytest.mark.parametrize("logarithmic", [False, True])
def test_recovered_scaling_operator(logarithmic):
    def solve(p, mass, limit):
        kernel = p.reshape(1, 1)
        options = dict(log_kernel=kernel) if logarithmic else dict(kernel=stx.dense(kernel))
        return matrix_scaling.results(mass, mass, max_iterations=limit, **options)

    ones = jnp.ones(1)

    def action(p, q):
        failed = solve(p, ones, 0)
        fallback = solve(jnp.array(0.0 if logarithmic else 2.0), q * ones, 1)
        return stx.recover(failed, fallback).value.matvec(ones).sum()

    t = jnp.array(2.0)
    value, bars = jax.jit(jax.value_and_grad(action, (0, 1)))(t, t)
    assert value == 2
    assert bars == (0, 1)
    assert jax.grad(lambda p: action(p, p))(t) == 1
    assert jnp.isnan(jax.grad(lambda p: solve(p, ones, 0).value.matvec(ones).sum())(t))
