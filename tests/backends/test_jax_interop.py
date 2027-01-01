"""Ordinary JAX PyTrees supply flat coordinates without Equinox."""

import subprocess
import sys
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.interop import jax as sxj


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Parameters:
    weight: jax.Array
    bias: jax.Array


class Pair(NamedTuple):
    first: object
    second: object


def test_import_has_no_equinox_dependency():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from structax.interop import jax; assert 'equinox' not in sys.modules",
        ],
        check=True,
    )
    assert sxj.__all__ == ["PyTreeCoordinates", "pytree_coordinates", "linear"]


def test_nested_trees_registered_dataclasses_and_frozen_leaves():
    tree = {
        "model": Parameters(jnp.array([1.0, 2.0]), jnp.array(3.0)),
        "nested": Pair([np.array([4.0], dtype=np.float32)], (jnp.array([5]), None)),
        "name": "example",
    }
    params = sxj.pytree_coordinates(tree)
    assert params.size == 4
    np.testing.assert_array_equal(params.vector, [1, 2, 3, 4])
    rebuilt = params.unravel(params.vector + 1)
    assert rebuilt["name"] == "example"
    assert isinstance(rebuilt["model"], Parameters) and isinstance(rebuilt["nested"], Pair)
    np.testing.assert_array_equal(rebuilt["nested"].second[0], [5])
    assert rebuilt["nested"].second[1] is None
    np.testing.assert_array_equal(params.ravel(rebuilt), params.vector + 1)
    np.testing.assert_array_equal(
        jax.jit(lambda p: p.ravel(p.unravel(p.vector)))(params), params.vector
    )
    gradient = jax.grad(lambda v: jnp.sum(params.ravel(params.unravel(v)) ** 2))(params.vector)
    np.testing.assert_array_equal(gradient, 2 * params.vector)


def test_masks_predicates_empty_spaces_and_validation():
    tree = Parameters(jnp.array([1.0, 2.0], dtype=jnp.float32), jnp.array(3.0, dtype=jnp.float32))
    params = sxj.pytree_coordinates(tree, Parameters(True, False))
    assert params.size == 2
    np.testing.assert_array_equal(params.unravel(jnp.zeros(2)).bias, tree.bias)
    assert sxj.pytree_coordinates(tree, lambda x: x.ndim == 1).size == 2
    empty = sxj.pytree_coordinates(tree, lambda x: False)
    assert empty.size == 0
    np.testing.assert_array_equal(empty.unravel(empty.vector).weight, tree.weight)
    with pytest.raises(ValueError, match="PyTree structure"):
        params.ravel({"weight": tree.weight})
    with pytest.raises(ValueError, match="shapes and dtypes"):
        params.ravel(Parameters(jnp.ones(3), tree.bias))
    with jax.enable_x64(True), pytest.raises(ValueError, match="shapes and dtypes"):
        params.ravel(Parameters(jnp.ones(2, dtype=jnp.float64), tree.bias))
    with pytest.raises(ValueError, match="parameter vector of shape"):
        params.unravel(jnp.ones((1, 2)))
    with pytest.raises(ValueError, match="PyTree structure"):
        sxj.pytree_coordinates(tree, {"weight": True})
    with pytest.raises(TypeError, match="Boolean"):
        sxj.pytree_coordinates(tree, Parameters(1, False))
    with pytest.raises(TypeError, match="inexact"):
        sxj.pytree_coordinates({"count": jnp.array(2)}, {"count": True})


def residual(tree, x, scale):
    return scale * jnp.sin(tree.weight * x + tree.bias)


def quadratic(tree, x, scale):
    return scale * jnp.sum((tree.weight * x + tree.bias) ** 2) / 2


def test_differentials_with_static_metadata_and_frozen_integer_arrays():
    def evaluate(tree):
        return tree["weight"][tree["indices"]] * (2 if tree["kind"] == "double" else 1)

    tree = {"weight": jnp.array([2.0, 3.0]), "indices": jnp.array([1, 0]), "kind": "double"}
    query = sxj.pytree_coordinates(tree).jacobian(evaluate) @ jnp.array([1.0, 2.0])
    np.testing.assert_array_equal(stx.compute(query, errors="raise"), [4, 2])
    changed = dict(tree, indices=jnp.array([0, 1]))
    next_query = sxj.pytree_coordinates(changed).jacobian(evaluate) @ jnp.array([1.0, 2.0])
    assert stx.plan(query) is stx.plan(next_query)
    np.testing.assert_array_equal(stx.compute(next_query, errors="raise"), [2, 4])


def test_differentials_keep_frozen_arrays_dynamic_and_reuse_plans():
    x, direction = jnp.array([2.0, 3.0]), jnp.array([0.3, -0.5])
    first = Parameters(jnp.array([0.2, 0.4]), jnp.array(0.7))
    second = Parameters(first.weight + 0.1, first.bias + 0.2)
    mask = Parameters(True, False)

    def query(tree, scale):
        return sxj.pytree_coordinates(tree, mask).jacobian(residual, x, scale) @ direction

    def product(tree, scale):
        return stx.compute(query(tree, scale))

    def expected(tree, scale):
        return scale * jnp.cos(tree.weight * x + tree.bias) * x * direction

    scale = jnp.array(1.5)
    assert stx.plan(query(first, scale)) is stx.plan(query(second, scale + 1))
    np.testing.assert_allclose(jax.jit(product)(first, scale), expected(first, scale), atol=1e-6)
    np.testing.assert_allclose(product(second, scale), expected(second, scale), atol=1e-6)
    tangent = Parameters(jnp.array([0.1, -0.2]), jnp.array(0.3))
    actual_jvp = jax.jit(lambda t: jax.jvp(product, (t, scale), (tangent, scale)))(first)
    expected_jvp = jax.jvp(expected, (first, scale), (tangent, scale))
    for actual, reference in zip(actual_jvp, expected_jvp, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-6)
    actual_grad = jax.jit(jax.grad(lambda t, s: product(t, s).sum(), argnums=(0, 1)))(first, scale)
    expected_grad = jax.grad(lambda t, s: expected(t, s).sum(), argnums=(0, 1))(first, scale)
    for actual, reference in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad)):
        np.testing.assert_allclose(actual, reference, atol=1e-6)
    batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), first, second)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(product, in_axes=(0, None)))(batch, scale),
        jax.vmap(expected, in_axes=(0, None))(batch, scale),
        atol=1e-6,
    )

    def hessian_product(s):
        return stx.compute(sxj.pytree_coordinates(first, mask).hessian(quadratic, x, s) @ direction)

    np.testing.assert_allclose(jax.jit(hessian_product)(scale), scale * x**2 * direction, atol=1e-6)
    np.testing.assert_allclose(
        jax.grad(lambda s: hessian_product(s).sum())(scale), jnp.sum(x**2 * direction), atol=1e-6
    )
    _, tangent = jax.jvp(hessian_product, (scale,), (jnp.array(1.0),))
    np.testing.assert_allclose(tangent, x**2 * direction, atol=1e-6)
    np.testing.assert_allclose(
        jax.vmap(hessian_product)(jnp.array([1.0, 2.0])),
        jnp.array([1.0, 2.0])[:, None] * x**2 * direction,
        atol=1e-6,
    )


def action(tree, matrix):
    return {"x": matrix @ tree["x"]}


@pytest.mark.parametrize("complex_values", [False, True])
def test_linear_actions_exact_transposes_and_parameter_gradients(complex_values):
    with jax.enable_x64(True):
        matrix = jnp.array([[2.0, 1, -1], [1, 3, 2]])
        if complex_values:
            matrix = matrix + 1j * jnp.array([[1, -2, 0], [0, 1, 2]])
        x = jnp.array([1.0, 2, -1], dtype=matrix.dtype)
        y = jnp.array([2.0, -1], dtype=matrix.dtype)
        operator = sxj.linear(action, {"x": x}, matrix)
        applied, transposed, adjoint = stx.results((operator @ x, operator.T @ y, operator.H @ y))
        np.testing.assert_allclose(applied.unwrap(), matrix @ x)
        np.testing.assert_allclose(transposed.unwrap(), matrix.T @ y)
        np.testing.assert_allclose(adjoint.unwrap(), matrix.conj().T @ y)

        def apply(a, v):
            return stx.compute(sxj.linear(action, {"x": x}, a) @ v)

        np.testing.assert_allclose(jax.jit(apply)(matrix, x), matrix @ x)
        np.testing.assert_allclose(
            jax.vmap(apply, in_axes=(None, 0))(matrix, jnp.stack((x, 2 * x))),
            jnp.stack((matrix @ x, 2 * matrix @ x)),
        )
        actual = jax.grad(lambda a: jnp.real(jnp.vdot(y, apply(a, x))))(matrix)
        expected = jax.grad(lambda a: jnp.real(jnp.vdot(y, a @ x)))(matrix)
        np.testing.assert_allclose(actual, expected)

        def adjoint_loss(a):
            return stx.compute(sxj.linear(action, {"x": x}, a).H @ y).real.sum()

        actual = jax.jit(jax.grad(adjoint_loss))(matrix)
        expected = jax.grad(lambda a: (a.conj().T @ y).real.sum())(matrix)
        np.testing.assert_allclose(actual, expected)
        _, tangent = jax.jvp(lambda a: apply(a, x), (matrix,), (matrix,))
        np.testing.assert_allclose(tangent, matrix @ x)
        assert stx.plan(operator @ x) is stx.plan(sxj.linear(action, {"x": x}, 2 * matrix) @ x)


@pytest.mark.parametrize("method", [stx.methods.CG, stx.methods.MINRES])
def test_linear_iterative_solves_and_gradients(method):
    with jax.enable_x64(True):
        matrix = jnp.array([[4.0, 1.0], [1.0, 3.0 if method is stx.methods.CG else -3.0]])
        rhs = jnp.array([1.0, 2.0])
        promise = stx.positive_definite if method is stx.methods.CG else stx.hermitian

        def solve(a, b):
            operator = stx.assume(sxj.linear(action, {"x": b}, a), promise)
            query = stx.solve(operator, b, method=method(rtol=1e-12, preconditioner=None))
            return stx.results(query, limits=stx.Limits(max_dense_entries=0))

        answer = jax.jit(solve)(matrix, rhs)
        assert answer.ok
        np.testing.assert_allclose(answer.value, jnp.linalg.solve(matrix, rhs), atol=1e-12)
        actual = jax.grad(lambda b: solve(matrix, b).value.sum())(rhs)
        np.testing.assert_allclose(actual, jnp.linalg.solve(matrix, jnp.ones(2)), atol=1e-12)


def test_real_linear_map_extends_to_complex_vectors_and_rejects_mixed_fields():
    matrix = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    real = jnp.ones(2)
    vector = jnp.array([1 + 2j, 3 - 1j])
    operator = sxj.linear(action, {"x": real}, matrix)
    np.testing.assert_allclose(stx.compute(operator @ vector, errors="raise"), matrix @ vector)
    np.testing.assert_allclose(stx.compute(operator.H @ vector, errors="raise"), matrix.T @ vector)
    with pytest.raises(TypeError, match="wholly real or wholly complex"):
        sxj.linear(lambda x: x.astype(jnp.complex64), real)
    with pytest.raises(TypeError, match="inexact array"):
        sxj.linear(lambda x: x, jnp.ones(2, dtype=jnp.int32))
    with pytest.raises(TypeError, match="inexact array"):
        sxj.linear(lambda x: x.astype(jnp.int32), real)


def test_linear_nested_pytree_inputs_and_outputs():
    tree = {"model": Parameters(jnp.array([1.0, 2.0]), jnp.array([3.0]))}

    def transform(x):
        return Pair([2 * x["model"].weight], (3 * x["model"].bias,))

    operator = sxj.linear(transform, tree)
    vector = sxj.pytree_coordinates(tree).vector
    expected = jnp.array([2.0, 4.0, 9.0])
    np.testing.assert_array_equal(stx.compute(operator @ vector, errors="raise"), expected)
    np.testing.assert_array_equal(stx.compute(operator.H @ jnp.ones(3), errors="raise"), [2, 2, 3])


def test_asarray_numpy_reference():
    from structax.backends import by_name

    result = by_name("jax").asarray([1, 2], like=np.array([0.0]), dtype=np.float32)
    assert isinstance(result, jax.Array)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [1, 2])
