"""NNX graphs supply parameter coordinates and matrix-free linear actions."""

import subprocess
import sys
from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest

flax = pytest.importorskip("flax")
from flax import nnx  # noqa: E402

import structax as stx  # noqa: E402
from structax.interop import flax as sxf  # noqa: E402


class Gain(nnx.Variable):
    pass


class Model(nnx.Module):
    def __init__(self, weight, offset, gain):
        self.weight = nnx.Param(weight)
        self.offset = nnx.BatchStat(offset)
        self.gain = Gain(gain)
        self.kind = "double"

    def __call__(self, x):
        return (
            (2 if self.kind == "double" else 1)
            * self.gain[...]
            * (self.weight[...] * x + self.offset[...])
        )


def model():
    return Model(jnp.array([0.2, 0.4]), jnp.array([0.1, 0.3]), jnp.array([0.7, 1.2]))


def residual(module, x, scale):
    return scale * jnp.sin(module(x))


def quadratic(module, x, scale):
    return scale * jnp.sum(module(x) ** 2) / 2


def test_public_api_and_core_import_without_flax():
    assert sxf.__all__ == ["ModuleCoordinates", "module_coordinates", "linear"]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import structax; from structax.interop import jax; "
            "assert 'flax' not in sys.modules; "
            "assert 'structax.interop.flax' not in sys.modules",
        ],
        check=True,
    )


def test_space_round_trips_selected_state_and_complete_model():
    original = model()
    coords = sxf.module_coordinates(original)
    assert isinstance(coords, sxf.ModuleCoordinates) and coords.size == 2
    np.testing.assert_array_equal(coords.vector, original.weight[...])
    with pytest.raises(FrozenInstanceError):
        coords.vector = jnp.zeros(2)
    vector = coords.vector + 1
    selected = coords.state(vector)
    assert isinstance(selected, nnx.State)
    assert set(selected) == {"weight"}
    np.testing.assert_array_equal(coords.ravel(selected), vector)
    rebuilt = coords.unravel(vector)
    assert isinstance(rebuilt, Model) and rebuilt.kind == original.kind
    np.testing.assert_array_equal(rebuilt.offset[...], original.offset[...])
    np.testing.assert_array_equal(rebuilt.gain[...], original.gain[...])
    np.testing.assert_array_equal(coords.ravel(rebuilt), vector)
    nnx.update(original, selected)
    np.testing.assert_array_equal(coords.ravel(original), vector)
    np.testing.assert_array_equal(coords.vector, jnp.array([0.2, 0.4]))
    rebuilt.offset[...] = jnp.zeros(2)
    np.testing.assert_array_equal(original.offset[...], jnp.array([0.1, 0.3]))
    original.offset[...] = jnp.ones(2)
    np.testing.assert_array_equal(coords.unravel(coords.vector).offset[...], jnp.array([0.1, 0.3]))


def test_space_is_a_dynamic_pytree_under_jit_grad_and_vmap():
    coords = sxf.module_coordinates(model())
    np.testing.assert_array_equal(
        jax.jit(lambda p: p.ravel(p.unravel(p.vector)))(coords), coords.vector
    )
    assert isinstance(jax.jit(lambda p: p)(coords), sxf.ModuleCoordinates)
    x = jnp.array([0.8, 1.1])

    def loss(p):
        return quadratic(p.unravel(p.vector), x, jnp.array(1.0))

    actual = jax.jit(jax.grad(loss))(coords)
    expected = jax.grad(lambda v: quadratic(coords.unravel(v), x, jnp.array(1.0)))(coords.vector)
    np.testing.assert_allclose(actual.vector, expected, atol=1e-6)
    frozen_grad = actual.unravel(actual.vector)
    base = model()
    np.testing.assert_allclose(frozen_grad.offset[...], 2 * base.gain[...] * base(x), atol=1e-6)
    np.testing.assert_allclose(
        frozen_grad.gain[...], 2 * (base.weight[...] * x + base.offset[...]) * base(x), atol=1e-6
    )
    vectors = jnp.stack((coords.vector, coords.vector + 1))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(lambda v: coords.unravel(v)(x)))(vectors),
        jnp.stack([coords.unravel(v)(x) for v in vectors]),
        atol=1e-6,
    )


def test_custom_filters_and_empty_spaces():
    original = model()
    for filter_spec in (
        Gain,
        nnx.Any(nnx.Param, nnx.BatchStat),
        lambda path, _: path == ("offset",),
    ):
        coords = sxf.module_coordinates(original, filter_spec)
        _, selected, _ = nnx.split(original, filter_spec, ...)
        np.testing.assert_array_equal(coords.ravel(selected), coords.vector)
        np.testing.assert_array_equal(coords.ravel(coords.unravel(coords.vector)), coords.vector)
        assert coords.size == (4 if isinstance(filter_spec, nnx.Any) else 2)
    coords = sxf.module_coordinates(original, False)
    assert coords.size == 0
    assert not coords.state(coords.vector)
    np.testing.assert_array_equal(coords.unravel(coords.vector)(jnp.ones(2)), original(jnp.ones(2)))
    np.testing.assert_array_equal(jax.jit(lambda p: p.ravel(p.unravel(p.vector)))(coords), [])


def test_nested_modules_and_shared_parameters_keep_graph_structure():
    class Shared(nnx.Module):
        def __init__(self):
            self.left = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
            self.right = self.left

    original = Shared()
    coords = sxf.module_coordinates(original)
    assert coords.size == 9
    rebuilt = coords.unravel(coords.vector + 1)
    assert rebuilt.left is rebuilt.right
    np.testing.assert_array_equal(coords.ravel(rebuilt), coords.vector + 1)
    np.testing.assert_array_equal(original.left.bias[...], jnp.zeros(3))


def test_numpy_parameters_mixed_dtypes_and_zero_sized_leaves():
    class Parameters(nnx.Module):
        def __init__(self):
            self.first = nnx.Param(np.array([1.0, 2.0], dtype=np.float32))
            self.second = nnx.Param(jnp.array([3.0], dtype=jnp.float16))
            self.empty = nnx.Param(jnp.zeros((0, 2), dtype=jnp.float32))

    coords = sxf.module_coordinates(Parameters())
    assert coords.size == 3 and coords.vector.dtype == jnp.float32
    rebuilt = coords.unravel(coords.vector + 1)
    assert rebuilt.first[...].dtype == jnp.float32
    assert rebuilt.second[...].dtype == jnp.float16
    assert rebuilt.empty[...].shape == (0, 2)
    np.testing.assert_array_equal(coords.ravel(rebuilt), [2, 3, 4])
    rebuilt.empty = nnx.Param(jnp.zeros((0, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="shapes and dtypes"):
        coords.ravel(rebuilt)


@pytest.mark.parametrize("derivative,function", [("jacobian", residual), ("hessian", quadratic)])
def test_differentials_match_dense_jax_and_reuse_plans(derivative, function):
    coords = sxf.module_coordinates(model())
    x, scale, direction = jnp.array([0.8, 1.1]), jnp.array(1.3), jnp.array([0.3, -0.5])
    operator = getattr(coords, derivative)(function, x, scale)
    dense = (jax.jacfwd if derivative == "jacobian" else jax.hessian)(
        lambda v: function(coords.unravel(v), x, scale)
    )(coords.vector)
    result, adjoint = stx.results(
        (operator @ direction, operator.H @ direction),
        limits=stx.Limits(max_dense_entries=0),
    )
    np.testing.assert_allclose(result.unwrap(), dense @ direction, atol=1e-6)
    np.testing.assert_allclose(adjoint.unwrap(), dense.T @ direction, atol=1e-6)
    changed = Model(coords.vector + 0.1, model().offset[...] + 0.2, model().gain[...] * 2)
    next_operator = getattr(sxf.module_coordinates(changed), derivative)(function, x + 1, scale + 1)
    assert stx.plan(operator @ direction) is stx.plan(next_operator @ direction)
    assert not np.allclose(stx.compute(next_operator @ direction, errors="raise"), result.value)


@pytest.mark.parametrize("derivative,function", [("jacobian", residual), ("hessian", quadratic)])
def test_differentials_thread_frozen_state_and_arguments_through_transforms(derivative, function):
    x, scale, direction = jnp.array([0.8, 1.1]), jnp.array(1.3), jnp.array([0.3, -0.5])
    original = model()
    values = original.weight[...], original.offset[...], original.gain[...], x, scale

    def product(w, b, g, x, s):
        operator = getattr(sxf.module_coordinates(Model(w, b, g)), derivative)(function, x, s)
        return stx.compute(operator @ direction, limits=stx.Limits(max_dense_entries=0))

    def expected(w, b, g, x, s):
        if derivative == "jacobian":
            return s * jnp.cos(2 * g * (w * x + b)) * 2 * g * x * direction
        return s * (2 * g * x) ** 2 * direction

    np.testing.assert_allclose(jax.jit(product)(*values), expected(*values), atol=2e-6)
    actual = jax.jit(jax.grad(lambda *a: product(*a).sum(), argnums=(0, 1, 2, 3, 4)))(*values)
    reference = jax.grad(lambda *a: expected(*a).sum(), argnums=(0, 1, 2, 3, 4))(*values)
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=3e-6)
    actual_jvp = jax.jvp(product, values, values)
    expected_jvp = jax.jvp(expected, values, values)
    for a, b in zip(actual_jvp, expected_jvp, strict=True):
        np.testing.assert_allclose(a, b, atol=5e-6)
    batch = jnp.stack((values[0], values[0] + 0.1))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(product, in_axes=(0, None, None, None, None)))(batch, *values[1:]),
        jax.vmap(expected, in_axes=(0, None, None, None, None))(batch, *values[1:]),
        atol=2e-6,
    )


def test_raw_arrays_and_frozen_integer_state_remain_dynamic():
    class Indexed(nnx.Module):
        def __init__(self, indices, scale):
            self.weight = nnx.Param(jnp.array([2.0, 3.0]))
            self.indices = nnx.Variable(indices)
            # Mark raw array data explicitly: on Python < 3.14, Flax's typing.Union
            # isinstance check treats JAX LinearizeTracer as static without nnx.data.
            self.scale = nnx.data(scale)
            self.name = "indexed"

    def evaluate(m):
        return m.scale * m.weight[...][m.indices[...]]

    def query(indices, scale):
        coords = sxf.module_coordinates(Indexed(indices, scale))
        return coords.jacobian(evaluate) @ jnp.array([1.0, 2.0])

    first = query(jnp.array([1, 0]), jnp.array(2.0))
    second = query(jnp.array([0, 1]), jnp.array(3.0))
    assert stx.plan(first) is stx.plan(second)
    np.testing.assert_array_equal(stx.compute(first, errors="raise"), [4, 2])
    np.testing.assert_array_equal(stx.compute(second, errors="raise"), [3, 6])
    np.testing.assert_array_equal(
        jax.jit(lambda i, s: stx.compute(query(i, s)))(jnp.array([0, 1]), jnp.array(4.0)),
        [4, 8],
    )
    np.testing.assert_array_equal(
        jax.grad(lambda s: stx.compute(query(jnp.array([1, 0]), s)).sum())(jnp.array(2.0)), 3
    )


def test_damped_gauss_newton_cg_without_forming_a_matrix():
    with jax.enable_x64(True):
        coords = sxf.module_coordinates(model())
        x, scale, rhs = jnp.array([0.8, 1.1]), jnp.array(1.3), jnp.array([1.0, -0.5])

        def solve(p, b):
            jacobian = p.jacobian(residual, x, scale)
            operator = stx.assume(
                jacobian.H @ jacobian + 0.5 * stx.identity(p.size), stx.positive_definite
            )
            return stx.results(
                stx.solve(operator, b, method=stx.methods.CG(rtol=1e-12, preconditioner=None)),
                limits=stx.Limits(max_dense_entries=0),
            )

        dense = jax.jacfwd(lambda v: residual(coords.unravel(v), x, scale))(coords.vector)
        matrix = dense.T @ dense + 0.5 * jnp.eye(coords.size)
        answer = jax.jit(solve)(coords, rhs)
        assert answer.ok
        np.testing.assert_allclose(answer.value, jnp.linalg.solve(matrix, rhs), atol=1e-12)
        np.testing.assert_allclose(
            jax.grad(lambda b: solve(coords, b).value.sum())(rhs),
            jnp.linalg.solve(matrix, jnp.ones(coords.size)),
            atol=1e-12,
        )


class DenseEntries(nnx.Module):
    def __init__(self, weight):
        self.weight = nnx.Param(weight)

    def __call__(self, x, scale=1):
        return scale * (self.weight[...] @ x)


@pytest.mark.parametrize("adapter", ["space", "linear"])
def test_adapters_inside_nnx_jit_and_value_and_grad(adapter):
    weight = jnp.array([[2.0, 1.0], [-1.0, 3.0]])
    x = jnp.array([0.5, 1.5])
    module = DenseEntries(weight)

    def loss(m, x):
        if adapter == "space":
            coords = sxf.module_coordinates(m)
            output = coords.unravel(coords.vector)(x)
        else:
            output = stx.compute(sxf.linear(m, x) @ x)
        return jnp.sum(output**2) / 2

    evaluate = nnx.jit(loss)
    differentiate = nnx.value_and_grad(loss)
    compiled_gradient = nnx.jit(differentiate)
    reference = jax.value_and_grad(lambda w: jnp.sum((w @ x) ** 2) / 2)
    for current in (weight, 2 * weight):
        nnx.update(module, nnx.state(DenseEntries(current), nnx.Param))
        expected_value, expected_gradient = reference(current)
        np.testing.assert_allclose(evaluate(module, x), expected_value, atol=1e-6)
        for transform in (differentiate, compiled_gradient):
            value, gradient = transform(module, x)
            np.testing.assert_allclose(value, expected_value, atol=1e-6)
            np.testing.assert_allclose(gradient.weight[...], expected_gradient, atol=1e-6)


@pytest.mark.parametrize("complex_values", [False, True])
def test_linear_forward_transpose_adjoint_gradients_and_plan_reuse(complex_values):
    with jax.enable_x64(True):
        matrix = jnp.array([[2.0, 1, -1], [1, 3, 2]])
        if complex_values:
            matrix = matrix + 1j * jnp.array([[1, -2, 0], [0, 1, 2]])
        x = jnp.array([1.0, 2, -1], dtype=matrix.dtype)
        y = jnp.array([2.0, -1], dtype=matrix.dtype)
        scale = jnp.array(1.5)
        module = DenseEntries(matrix)
        operator = sxf.linear(module, x, scale)
        applied, transposed, adjoint = stx.results((operator @ x, operator.T @ y, operator.H @ y))
        np.testing.assert_allclose(applied.unwrap(), scale * matrix @ x)
        np.testing.assert_allclose(transposed.unwrap(), scale * matrix.T @ y)
        np.testing.assert_allclose(adjoint.unwrap(), scale * matrix.conj().T @ y)
        module.weight[...] = 2 * matrix
        changed = sxf.linear(module, x, scale + 1)
        assert stx.plan(operator @ x) is stx.plan(changed @ x)
        np.testing.assert_allclose(
            stx.compute(changed @ x, errors="raise"), (scale + 1) * 2 * matrix @ x
        )
        np.testing.assert_allclose(stx.compute(operator @ x, errors="raise"), scale * matrix @ x)

        def apply(a, v, s):
            return stx.compute(sxf.linear(DenseEntries(a), x, s) @ v)

        np.testing.assert_allclose(jax.jit(apply)(matrix, x, scale), scale * matrix @ x)
        actual = jax.jit(
            jax.grad(lambda a, v, s: jnp.real(jnp.vdot(y, apply(a, v, s))), argnums=(0, 1, 2))
        )(matrix, x, scale)
        expected = jax.grad(lambda a, v, s: jnp.real(jnp.vdot(y, s * a @ v)), argnums=(0, 1, 2))(
            matrix, x, scale
        )
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(
            jax.jit(
                jax.grad(lambda a: stx.compute(sxf.linear(DenseEntries(a), x).H @ y).real.sum())
            )(matrix),
            jax.grad(lambda a: (a.conj().T @ y).real.sum())(matrix),
        )
        np.testing.assert_allclose(
            jax.vmap(apply, in_axes=(None, 0, None))(matrix, jnp.stack((x, 2 * x)), scale),
            jnp.stack((scale * matrix @ x, 2 * scale * matrix @ x)),
        )


def test_nnx_linear_and_real_maps_act_on_complex_vectors():
    module = nnx.Linear(2, 3, use_bias=False, rngs=nnx.Rngs(0))
    operator = sxf.linear(module, jnp.ones(2))
    vector = jnp.array([1 + 2j, 3 - 1j])
    output = jnp.array([2 - 1j, 1j, -2 + 1j])
    np.testing.assert_allclose(
        stx.compute(operator @ vector, errors="raise"), module.kernel[...].T @ vector
    )
    np.testing.assert_allclose(
        stx.compute(operator.H @ output, errors="raise"), module.kernel[...] @ output
    )


def test_linear_pytree_inputs_and_outputs_with_dynamic_nonparam_state():
    class TreeLinear(nnx.Module):
        def __init__(self, gain):
            self.weight = nnx.Param(jnp.array([2.0, 3.0]))
            self.gain = nnx.BatchStat(gain)
            self.label = "tree"

        def __call__(self, tree, scale):
            return ([scale * self.weight[...] * tree["x"]], {"y": self.gain[...] * tree["y"]})

    x = {"x": jnp.array([1.0, 2.0]), "y": jnp.array([3.0])}
    vector = jnp.array([1.0, 2.0, 3.0])
    operator = sxf.linear(TreeLinear(jnp.array(4.0)), x, jnp.array(2.0))
    np.testing.assert_array_equal(stx.compute(operator @ vector, errors="raise"), [4, 12, 12])
    np.testing.assert_array_equal(stx.compute(operator.H @ jnp.ones(3), errors="raise"), [4, 6, 4])
    np.testing.assert_array_equal(
        jax.jit(jax.grad(lambda g: stx.compute(sxf.linear(TreeLinear(g), x, 2) @ vector).sum()))(
            jnp.array(4.0)
        ),
        3,
    )


@pytest.mark.parametrize("method", [stx.methods.CG, stx.methods.GMRES])
def test_linear_iterative_solves_and_parameter_gradients(method):
    with jax.enable_x64(True):
        matrix = jnp.array([[4.0, 1.0], [1.0 if method is stx.methods.CG else -2.0, 3.0]])
        rhs = jnp.array([1.0, 2.0])

        def solve(a, b):
            operator = sxf.linear(DenseEntries(a), b)
            if method is stx.methods.CG:
                operator = stx.assume(operator, stx.positive_definite)
            return stx.results(
                stx.solve(operator, b, method=method(rtol=1e-12, preconditioner=None)),
                limits=stx.Limits(max_dense_entries=0),
            )

        answer = jax.jit(solve)(matrix, rhs)
        assert answer.ok
        np.testing.assert_allclose(answer.value, jnp.linalg.solve(matrix, rhs), atol=1e-12)
        actual = jax.grad(lambda a, b: solve(a, b).value.sum(), argnums=(0, 1))(matrix, rhs)
        expected = jax.grad(lambda a, b: jnp.linalg.solve(a, b).sum(), argnums=(0, 1))(matrix, rhs)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_space_errors_are_clear():
    coords = sxf.module_coordinates(model())
    for invalid in ({"params": jnp.ones(2)}, nnx.state(model()), object()):
        with pytest.raises(TypeError, match="structax.interop.jax.pytree_coordinates"):
            sxf.module_coordinates(invalid)
    with pytest.raises(TypeError, match="Module or selected State"):
        coords.ravel({"weight": jnp.ones(2)})
    for invalid in (jnp.ones(3), jnp.ones((1, 2))):
        with pytest.raises(ValueError, match="parameter vector of shape"):
            coords.state(invalid)
        with pytest.raises(ValueError, match="parameter vector of shape"):
            coords.unravel(invalid)
    with pytest.raises(ValueError, match="module structure"):
        coords.ravel(DenseEntries(jnp.ones((2, 2))))
    for invalid in (nnx.State({}), nnx.state(DenseEntries(jnp.ones(3)), nnx.Param)):
        with pytest.raises(ValueError, match="structure, shapes and dtypes"):
            coords.ravel(invalid)
    other_dtype = jnp.float32 if coords.vector.dtype == jnp.float64 else jnp.float64
    with jax.enable_x64(True), pytest.raises(ValueError, match="shapes and dtypes"):
        coords.ravel(nnx.state(DenseEntries(jnp.ones(2, dtype=other_dtype)), nnx.Param))
    for invalid in (jnp.array([1, 2]), jnp.array([True, False]), "text"):
        with pytest.raises(TypeError, match="inexact array parameters"):
            sxf.module_coordinates(DenseEntries(invalid))
        with pytest.raises(TypeError, match="inexact array parameters"):
            coords.ravel(nnx.state(DenseEntries(invalid), nnx.Param))


@pytest.mark.parametrize("kind", ["empty", "integer", "mixed", "scalar"])
def test_linear_rejects_invalid_outputs(kind):
    class Invalid(nnx.Module):
        def __call__(self, x):
            if kind == "empty":
                return {}
            if kind == "integer":
                return x.astype(jnp.int32)
            if kind == "mixed":
                return x.astype(jnp.complex64)
            return "text"

    with pytest.raises(TypeError, match="inexact array|wholly real|not a valid JAX type"):
        sxf.linear(Invalid(), jnp.ones(2))


def test_linear_rejects_invalid_modules_and_inputs():
    with pytest.raises(TypeError, match="structax.interop.jax.linear"):
        sxf.linear(lambda x: x, jnp.ones(2))
    for invalid in ({}, jnp.ones(2, dtype=jnp.int32), 1.0, {"x": "text"}):
        with pytest.raises(TypeError, match="inexact array"):
            sxf.linear(DenseEntries(jnp.eye(2)), invalid)


class Scale(nnx.Module):
    def __init__(self, weight):
        self.weight = nnx.Param(weight)

    @stx.compute(optimize="joint", argnums=0)
    def __call__(self, x):
        return stx.diag(self.weight[...] * x) @ x


class OverreachingScale(Scale):
    @stx.compute(optimize="joint", argnums=1)
    def __call__(self, x):
        return stx.diag(self.weight[...] * x) @ x


CALLS = {
    "implicit": lambda module, x: module(x),
    "instance": lambda module, x: module.__call__(x),
    "class": lambda module, x: type(module).__call__(module, x),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_compute_call_follows_changing_weights_under_nnx_jit(call):
    traces = []

    def traced(module, x):
        traces.append(None)
        return call(module, x)

    run = nnx.jit(traced)
    gradient = nnx.jit(nnx.grad(lambda module, x: call(module, x).sum()))
    x = jnp.array([2.0, -3.0])
    module = Scale(jnp.array([1.0, 2.0]))
    state = set(vars(module))
    for weight in (jnp.array([1.0, 2.0]), jnp.array([5.0, 7.0])):
        nnx.update(module, nnx.state(Scale(weight), nnx.Param))
        np.testing.assert_allclose(run(module, x), weight * x * x)
        np.testing.assert_allclose(gradient(module, x).weight[...], x * x)
        np.testing.assert_allclose(jax.grad(lambda x: call(module, x).sum())(x), 2 * weight * x)
    assert len(traces) == 1
    assert set(vars(module)) == state
    assert module.__call__.plan(x) is Scale.__call__.plan(module, x)
    assert module.__call__.plan(x).objective.names == ("x",)
    with pytest.raises(ValueError, match="argnums index 1 is outside the bound signature"):
        nnx.jit(call)(OverreachingScale(module.weight[...]), x)
