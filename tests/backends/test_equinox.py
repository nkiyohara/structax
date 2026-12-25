"""Equinox transformations on Structax operators and model parameters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import structax as stx

eqx = pytest.importorskip("equinox")
from structax.interop import equinox as sxe  # noqa: E402


class Model(eqx.Module):
    operator: stx.Operator

    def __call__(self, vector):
        return stx.compute(self.operator @ vector)


def model():
    diagonal = stx.diag(jnp.array([1.0, 2.0]))
    selection = stx.selection(jnp.array([1, 0]), 2)
    sparse = stx.sparse(jnp.array([0.3, 0.4]), jnp.array([0, 3]), jnp.array([1, 2]), (4, 4))
    return Model(stx.kron(diagonal, selection) + jnp.array(0.5) * sparse)


def test_operator_pytree_accepts_mask_and_sentinel_leaves():
    operator = model().operator
    leaves, tree = jax.tree.flatten(operator)
    marker = object()
    for value in (True, False, None, marker, 1.5):
        mapped = jax.tree.map(lambda _: value, operator)
        restored, structure = jax.tree.flatten(mapped, is_leaf=lambda x: x is None)
        assert structure == tree
        assert len(restored) == len(leaves)
        assert all(x is value for x in restored)
        assert type(mapped.weights[0]) is int

    float_weight = type(operator)((1.0, operator.weights[1]), operator.terms)
    assert jax.tree.structure(float_weight) != tree


def test_filtered_operator_transforms_and_updates():
    import optax

    module = model()
    vector = jnp.arange(1.0, 5.0)
    run = eqx.filter_jit(lambda m, x: m(x))
    np.testing.assert_allclose(run(module, vector), module(vector))

    def loss(m):
        return jnp.sum(m(vector) ** 2)

    value, grads = eqx.filter_value_and_grad(loss)(module)
    np.testing.assert_allclose(value, loss(module))
    trainable = eqx.filter(module, eqx.is_inexact_array)
    assert jax.tree.structure(grads) == jax.tree.structure(trainable)
    assert len(jax.tree.leaves(grads)) == 3
    optimizer = optax.sgd(0.001)
    updates, _ = optimizer.update(grads, optimizer.init(trainable), trainable)
    next_model = eqx.apply_updates(module, updates)
    assert loss(next_model) < value

    batch = eqx.filter_vmap(lambda m, x: m(x), in_axes=(None, 0))(
        module, jnp.stack((vector, 2 * vector))
    )
    np.testing.assert_allclose(batch, jnp.stack((module(vector), 2 * module(vector))))


def residual(model, x, target):
    return model(x) - target


def test_mlp_gauss_newton_step_and_plan_reuse():
    module = eqx.nn.MLP(2, 2, 2, 1, activation=jax.nn.tanh, key=jax.random.key(1))
    x, target = jnp.array([0.2, 0.8]), jnp.array([0.4, 0.1])

    def query(model, x, target):
        params = sxe.module_coordinates(model)
        error = residual(model, x, target)
        jac = params.jacobian(residual, x, target)
        gradient = stx.compute(jac.H @ error)
        precision = jac.H @ jac + stx.identity(params.size)
        return stx.solve(precision, -gradient, method=stx.methods.CG(preconditioner=None))

    def step(model, x, target):
        change = stx.compute(query(model, x, target))
        return eqx.apply_updates(model, sxe.module_coordinates(model).unravel(change))

    params = sxe.module_coordinates(module)
    np.testing.assert_array_equal(params.ravel(module), params.vector)
    trainable, frozen = eqx.partition(module, eqx.is_inexact_array)
    _, rebuild = ravel_pytree(trainable)
    jac = jax.jacfwd(lambda v: residual(eqx.combine(rebuild(v), frozen), x, target))(params.vector)
    gradient = eqx.filter_grad(lambda m: jnp.sum(residual(m, x, target) ** 2) / 2)(module)
    flat_gradient = params.ravel(gradient)
    np.testing.assert_allclose(flat_gradient, jac.T @ residual(module, x, target), atol=1e-6)
    updated = eqx.filter_jit(step)(module, x, target)
    expected = np.linalg.solve(jac.T @ jac + np.eye(params.size), -flat_gradient)
    np.testing.assert_allclose(params.ravel(updated) - params.vector, expected, atol=1e-6)
    assert stx.plan(query(module, x, target)) is stx.plan(query(updated, x, target))


class Affine(eqx.Module):
    weight: jax.Array
    bias: jax.Array

    def __call__(self, x):
        return self.weight * x + self.bias


def quadratic(model, scale, x):
    return scale * jnp.sum(model(x) ** 2) / 2


def test_filtered_hessian_sampling_and_outer_gradients():
    module = Affine(jnp.array([0.2, 0.5]), jnp.array([0.7, 0.1]))
    mask = Affine(True, False)
    params = sxe.module_coordinates(module, mask)
    jax_key = jax.random.key(5)
    x = jnp.array([2.0, 3.0])
    direction = jnp.array([1.0, -2.0])
    assert params.size == 2
    assert params.unravel(direction).bias is None
    np.testing.assert_array_equal(params.ravel(module), module.weight)

    def product(scale):
        return stx.compute(params.hessian(quadratic, scale, x) @ direction)

    np.testing.assert_allclose(eqx.filter_jit(product)(jnp.array(3.0)), 3 * x**2 * direction)
    scale_grad = eqx.filter_grad(lambda scale: jnp.sum(product(scale)))
    np.testing.assert_allclose(scale_grad(jnp.array(3.0)), jnp.sum(x**2 * direction))

    precision = stx.assume(params.hessian(quadratic, jnp.array(3.0), x), stx.positive_definite)
    draw = stx.results(
        stx.sample(stx.inv(precision), jax_key), limits=stx.Limits(max_dense_entries=4)
    )
    assert draw.ok
    updated = eqx.apply_updates(module, params.unravel(draw.value))
    np.testing.assert_allclose(updated.weight, module.weight + draw.value)
    np.testing.assert_array_equal(updated.bias, module.bias)


def test_linear_module_action_and_adjoint():
    module = eqx.nn.Linear(3, 2, use_bias=False, key=jax.random.key(4))
    x = jnp.array([1.0, 2.0, 4.0])
    y = jnp.array([0.1, 0.7])

    def apply(m, vector):
        return stx.compute(sxe.linear(m, x) @ vector)

    operator = sxe.linear(module, x)
    np.testing.assert_allclose(eqx.filter_jit(apply)(module, x), module(x), atol=1e-6)
    np.testing.assert_allclose(stx.compute(operator.H @ y), module.weight.T @ y, atol=1e-6)
    gradient = eqx.filter_grad(lambda m: jnp.vdot(y, apply(m, x)))(module)
    np.testing.assert_allclose(gradient.weight, jnp.outer(y, x), atol=1e-6)


class Scale(eqx.Module):
    weight: jax.Array

    @stx.compute(optimize="joint", argnums=0)
    def __call__(self, x):
        return stx.diag(self.weight * x) @ x


class OverreachingScale(eqx.Module):
    weight: jax.Array

    @stx.compute(optimize="joint", argnums=1)
    def __call__(self, x):
        return stx.diag(self.weight * x) @ x


CALLS = {
    "implicit": lambda module, x: module(x),
    "instance": lambda module, x: module.__call__(x),
    "class": lambda module, x: type(module).__call__(module, x),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_compute_call_follows_changing_weights_under_filter_jit(call):
    traces = []

    def traced(module, x):
        traces.append(None)
        return call(module, x)

    run = eqx.filter_jit(traced)
    gradient = eqx.filter_jit(eqx.filter_grad(lambda module, x: call(module, x).sum()))
    x = jnp.array([2.0, -3.0])
    for weight in (jnp.array([1.0, 2.0]), jnp.array([5.0, 7.0])):
        module = Scale(weight)
        np.testing.assert_allclose(run(module, x), weight * x * x)
        np.testing.assert_allclose(gradient(module, x).weight, x * x)
        np.testing.assert_allclose(jax.grad(lambda x: call(module, x).sum())(x), 2 * weight * x)
    assert len(traces) == 1
    module = Scale(jnp.array([1.0, 2.0]))
    assert module.__call__.plan(x) is Scale.__call__.plan(module, x)
    assert module.__call__.plan(x).objective.names == ("x",)
    with pytest.raises(ValueError, match="argnums index 1 is outside the bound signature"):
        eqx.filter_jit(call)(OverreachingScale(module.weight), x)


@stx.compute(optimize="joint", argnums=0)
def scale_by(weight, x):
    return stx.diag(weight) @ x


class Solver(eqx.Module):
    solve: object = scale_by


def test_compute_function_as_a_module_field_default_stays_a_function():
    weight, x = jnp.array([2.0, 3.0]), jnp.array([1.0, -1.0])
    for call in (scale_by, Solver().solve, eqx.filter_jit(Solver().solve)):
        np.testing.assert_allclose(call(weight, x), weight * x)
    assert scale_by.plan(weight, x).objective.names == ("weight", "x")
    assert Solver().solve.plan(weight, x).objective.argnums == (0,)


def test_linear_multiple_arguments():
    class Combine(eqx.Module):
        def __call__(self, x, y):
            return x * y

    x, y = jnp.array([1.0]), jnp.array([3.0])
    operator = sxe.linear(Combine(), x, y)
    np.testing.assert_array_equal(stx.compute(operator @ x), [3])
    np.testing.assert_array_equal(stx.compute(operator.H @ x), [3])
