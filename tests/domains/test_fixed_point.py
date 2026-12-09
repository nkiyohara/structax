"""Accelerated fixed points checked against independent linear and nonlinear solutions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.implicit import fixed_point


@pytest.fixture(params=["jax", "torch"])
def arrays(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            yield torch, lambda x: torch.tensor(x, dtype=torch.float64)
    else:
        yield jnp, lambda x: jnp.asarray(x, dtype=jnp.float64)


@pytest.mark.parametrize("complex_state", [False, True])
def test_anderson_accelerates_contraction(arrays, complex_state):
    xp, array = arrays
    matrix = array([[0.95, 0.02], [0.0, 0.9]])
    initial, target = array([0.0, 0.0]), array([1.0, -0.5])
    seed, cotangent = array([0.4, -0.8]), array([-0.2, 0.3])
    if complex_state:
        matrix = matrix + 0.01j * array([[1.0, 0.2], [0.0, 1.0]])
        initial, target = initial + 0j, target + 0.2j
        seed, cotangent = seed + 0.1j, cotangent - 0.2j

    def function(x, p):
        return matrix @ x + p

    def solve(p, history_size=5):
        return fixed_point(
            function,
            initial,
            p,
            history_size=history_size,
            max_iterations=30,
            atol=1e-10,
            return_result=True,
        )

    if xp is jnp:
        answer = jax.jit(solve)(target)
        value, tangent = jax.jit(lambda p: jax.jvp(lambda p: solve(p).value, (p,), (seed,)))(target)
        gradient = jax.jit(lambda p: jax.vjp(lambda p: solve(p).value, p)[1](cotangent)[0])(target)
        adjoint = (np.eye(2) - to_host_array(matrix)).T
        mapped = jax.jit(jax.vmap(solve))(jnp.stack((target, 2 * target)))
        assert mapped.ok
    else:
        target.requires_grad_()
        answer = solve(target)
        value, tangent = xp.func.jvp(lambda p: solve(p).value, (target,), (seed,))
        gradient = xp.autograd.grad(answer.value, target, cotangent)[0]
        adjoint = (np.eye(2) - to_host_array(matrix)).conj().T
    plain = solve(target, history_size=0)
    assert answer.ok and not plain.ok
    assert answer.diagnostics.origin == "fixed_point"
    assert answer.diagnostics.iterations < plain.diagnostics.iterations
    expected = np.linalg.solve(np.eye(2) - to_host_array(matrix), to_host_array(target))
    np.testing.assert_allclose(to_host_array(value), expected, atol=2e-9)
    np.testing.assert_allclose(
        to_host_array(tangent),
        np.linalg.solve(np.eye(2) - to_host_array(matrix), to_host_array(seed)),
        atol=1e-11,
    )
    np.testing.assert_allclose(
        to_host_array(gradient), np.linalg.solve(adjoint, to_host_array(cotangent)), atol=1e-11
    )


def test_tree_nonlinear_fixed_point(arrays):
    xp, array = arrays
    initial = {"a": array(np.zeros((2, 2))), "b": (array(0.0),)}
    point = array(0.4)
    target = point - 0.7 * xp.tanh(point)

    def function(x, p):
        return jax.tree.map(lambda v: 0.7 * xp.tanh(v) + p, x)

    def solve(p):
        return fixed_point(function, initial, p, atol=1e-12, max_iterations=40, return_result=True)

    if xp is jnp:
        answer = jax.jit(solve)(target)
        tangent = jax.jvp(lambda p: solve(p).value, (target,), (array(1.0),))[1]
        gradient = jax.grad(lambda p: solve(p).value["a"].sum())(target)
    else:
        target.requires_grad_()
        answer = solve(target)
        tangent = xp.func.jvp(lambda p: solve(p).value, (target,), (array(1.0),))[1]
        gradient = xp.autograd.grad(answer.value["a"].sum(), target)[0]
    assert answer.ok
    derivative = 1 / (1 - 0.7 / np.cosh(0.4) ** 2)
    for value in jax.tree.leaves(answer.value):
        np.testing.assert_allclose(to_host_array(value), 0.4, atol=1e-11)
    for value in jax.tree.leaves(tangent):
        np.testing.assert_allclose(to_host_array(value), derivative, atol=1e-11)
    np.testing.assert_allclose(to_host_array(gradient), 4 * derivative, atol=1e-11)


def test_nonholomorphic_fixed_point(arrays):
    xp, array = arrays
    initial, target = array(np.zeros((2, 1))) + 0j, array(1.0) + 2j
    seed = array(0.3) - 0.4j

    def solve(p):
        return fixed_point(
            lambda x, p: 0.2 * x.conj() + p, initial, p, holomorphic=False, atol=1e-12
        )

    if xp is jnp:
        value, tangent = jax.jit(lambda p: jax.jvp(solve, (p,), (seed,)))(target)
    else:
        value, tangent = xp.func.jvp(solve, (target,), (seed,))
    np.testing.assert_allclose(to_host_array(value), 1 / 0.8 + 2j / 1.2, atol=1e-11)
    np.testing.assert_allclose(to_host_array(tangent), 0.3 / 0.8 - 0.4j / 1.2, atol=1e-11)


@pytest.mark.parametrize("nonfinite", [False, True])
def test_fixed_point_failure_derivatives(arrays, nonfinite):
    xp, array = arrays
    initial = array([0.0])
    p = array(1.0)

    def solve(p):
        return fixed_point(
            lambda x, p: x + p, initial, p, history_size=0, max_iterations=3, return_result=True
        )

    if nonfinite:
        p = array(float("inf"))
    if xp is jnp:
        answer = jax.jit(solve)(p)
        tangent = jax.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        gradient = jax.grad(lambda p: solve(p).value.sum())(p)
        diagnostic_grad = jax.grad(lambda p: solve(p).diagnostics.residual_norm)(p)
        assert diagnostic_grad == 0
    else:
        p.requires_grad_()
        answer = solve(p)
        tangent = xp.func.jvp(lambda p: solve(p).value, (p,), (array(1.0),))[1]
        gradient = xp.autograd.grad(answer.value.sum(), p)[0]
        assert not answer.diagnostics.residual_norm.requires_grad
    assert answer.status == (stx.Status.UNRESOLVED if nonfinite else stx.Status.NOT_CONVERGED)
    for value in (answer.value, tangent, gradient):
        assert np.isnan(to_host_array(value)).all()


def test_fixed_point_batch(arrays):
    xp, array = arrays
    p = array([[1.0], [2.0], [3.0]])
    result = fixed_point(
        lambda x, p: 0.8 * x + p,
        array(np.zeros((3, 1))),
        p,
        ndims=1,
        in_axes=0,
        damping=0.8,
        atol=1e-11,
        return_result=True,
    )
    assert result.ok and result.status.shape == (3,)
    np.testing.assert_allclose(to_host_array(result.value), 5 * to_host_array(p), atol=1e-10)


def test_fixed_point_matrix_free_derivatives(arrays):
    xp, array = arrays
    p = array([1.0, 2.0])

    def solve(p):
        return fixed_point(
            lambda x, p: 0.4 * x + p,
            array([0.0, 0.0]),
            p,
            derivative_method=stx.GMRES(preconditioner=None),
            derivative_rtol=1e-12,
            limits=stx.Limits(form=0),
        )

    if xp is jnp:
        value, tangent = jax.jit(lambda p: jax.jvp(solve, (p,), (jnp.ones_like(p),)))(p)
    else:
        value, tangent = xp.func.jvp(solve, (p,), (xp.ones_like(p),))
    np.testing.assert_allclose(to_host_array(value), to_host_array(p) / 0.6)
    np.testing.assert_allclose(to_host_array(tangent), 1 / 0.6)


@pytest.mark.parametrize(
    "options",
    [
        {"history_size": -1},
        {"damping": 0},
        {"damping": 2},
        {"regularization": 0},
        {"regularization": np.inf},
    ],
)
def test_anderson_options_are_validated(options):
    with pytest.raises(ValueError):
        fixed_point(lambda x: x, jnp.zeros(1), **options)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("complex_state", [False, True])
def test_anderson_single_precision_collinear_history(backend, complex_state):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        dtype = torch.complex64 if complex_state else torch.float32
        initial = torch.zeros(3, dtype=dtype)
    else:
        dtype = jnp.complex64 if complex_state else jnp.float32
        initial = jnp.zeros(3, dtype=dtype)
    result = fixed_point(
        lambda x: 0.9 * x + 1,
        initial,
        atol=1e-5,
        max_iterations=30,
        regularization=1e-20,
        return_result=True,
    )
    assert result.ok
    np.testing.assert_allclose(to_host_array(result.value), 10.0, atol=1e-4)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_anderson_scaled_histories(backend, scale):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        initial = torch.zeros(2, dtype=torch.float64)
    else:
        initial = jnp.zeros(2, dtype=jnp.float64)
    result = fixed_point(
        lambda x: 0.9 * x + scale,
        initial,
        atol=scale * 1e-10,
        max_iterations=30,
        return_result=True,
    )
    assert result.ok
    np.testing.assert_allclose(to_host_array(result.value) / scale, 10.0, atol=1e-9)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_fixed_point_preserves_state_precision(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        initial = torch.zeros(2, dtype=torch.float32)
        parameter = torch.ones(2, dtype=torch.float64)
        ones = torch.ones_like
        jvp = torch.func.jvp
    else:
        initial = jnp.zeros(2, dtype=jnp.float32)
        parameter = jnp.ones(2, dtype=jnp.float64)
        ones = jnp.ones_like
        jvp = jax.jvp

    def solve(p):
        return fixed_point(lambda x, p: 0.5 * x + p, initial, p, atol=1e-6)

    value, tangent = jvp(solve, (parameter,), (ones(parameter),))
    assert value.dtype == initial.dtype and tangent.dtype == initial.dtype
    np.testing.assert_allclose(to_host_array(value), 2.0, atol=2e-6)
    np.testing.assert_allclose(to_host_array(tangent), 2.0, atol=2e-6)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_residual_jacobian_callback(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        initial = torch.zeros((2, 1), dtype=torch.float64)
        p = torch.tensor([[1.0], [2.0]], dtype=initial.dtype, requires_grad=True)
    else:
        initial, p = jnp.zeros((2, 1)), jnp.array([[1.0], [2.0]])

    def solve(p):
        return fixed_point(
            lambda x, p: 0.25 * x + p,
            initial,
            p,
            residual_jacobian=lambda x, p: stx.identity(2) * 0.75,
            derivative_method="direct",
            limits=stx.Limits(form=0),
            return_result=True,
        )

    with stx.use_backend(backend):
        answer = solve(p)
        assert answer.ok
        if backend == "jax":
            derivative = jax.grad(lambda p: solve(p).value.sum())(p)
        else:
            derivative = torch.autograd.grad(answer.value.sum(), p)[0].numpy()
        np.testing.assert_allclose(derivative, np.full((2, 1), 4 / 3), atol=1e-10)
