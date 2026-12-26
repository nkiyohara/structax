"""Tustin discretization with independent input columns."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.state_space import bilinear_step

KINDS = ("identity", "diagonal", "dplr", "dense")


def _transition(kind, n, array):
    drift = -np.arange(1.0, n + 1)
    if kind == "identity":
        return stx.identity(n), np.eye(n)
    if kind == "diagonal":
        return stx.diag(array(drift)), np.diag(drift)
    u, v = drift[:, None] / 5, (1 + 0.2j * drift[:, None]) / 3
    matrix = np.diag(drift) - u @ v.conj().T
    if kind == "dplr":
        return stx.diag(array(drift)) - stx.low_rank(array(u), array(v)), matrix
    return stx.dense(array(matrix)), matrix


def _reference(matrix, b, dt):
    unit = np.eye(len(matrix))
    system = unit - dt * matrix / 2
    return np.linalg.solve(system, unit + dt * matrix / 2), np.linalg.solve(system, dt * b)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,p", [(2, 1), (2, 2), (2, 3), (4, 3), (2, 0), (0, 3), (0, 1), (0, 0)])
def test_bilinear_input_rank(backend, kind, n, p):
    transition, matrix = _transition(kind, n, backend.array)
    b = np.arange(1.0, n * p + 1).reshape(n, p)
    if p == 3:
        b = b + 0.5j
    for inputs in (b[:, 0], b) if p == 1 else (b,):
        actual, actual_b = bilinear_step(transition, backend.array(inputs), 0.25)
        assert actual.shape == (n, n)
        assert actual_b.shape == inputs.shape
        expected = _reference(matrix, inputs, 0.25)
        unit = backend.array(np.eye(n, dtype=expected[0].dtype))
        assert_close((actual.matvec(unit), actual_b), expected, rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize(
    "shape,message", [((3, 2), "match b"), ((), "vector"), ((2, 1, 1), "vector")]
)
def test_bilinear_invalid_inputs(shape, message):
    with stx.use_backend("numpy"), pytest.raises(ValueError, match=message):
        bilinear_step(stx.identity(2), np.ones(shape), 0.25)


def test_bilinear_scales_in_working_precision():
    with stx.use_backend("numpy"):
        drift = np.array([-1.0, -2.0], dtype=np.float64)
        b = np.full((2, 3), 40000, dtype=np.float16)
        _, inputs = bilinear_step(stx.diag(drift), b, np.array(2.0, dtype=np.float16))
        assert inputs.dtype == drift.dtype
        expected = _reference(np.diag(drift), b.astype(np.float64), 2.0)
        assert_close(inputs, expected[1], rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("p", [0, 3])
def test_bilinear_failed_transition(p):
    with stx.use_backend("numpy"):
        result = bilinear_step.results(stx.diag(np.array([1.0, -1.0])), np.ones((2, p)), 2.0)
        assert result.status.shape == ((p,) if p else ())
        assert np.all(result.status == stx.Status.UNRESOLVED)
        transition, inputs = result.value
        assert np.isnan(transition.values).all()
        assert np.isnan(inputs).all()


@pytest.mark.parametrize("kind", KINDS)
def test_bilinear_failed_input_column(backend, kind):
    transition, matrix = _transition(kind, 2, backend.array)
    b = np.array([[1.0, np.nan, 2.0], [3.0, 4.0, 5.0]])
    result = bilinear_step.results(transition, backend.array(b), 0.25)
    assert result.status_axes == ("column",)
    np.testing.assert_array_equal(
        to_host_array(result.status), [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
    )
    actual, actual_b = stx.values(result)
    expected = _reference(matrix, b[:, ::2], 0.25)
    unit = backend.array(np.eye(2, dtype=matrix.dtype))
    assert_close((actual.matvec(unit), actual_b[:, ::2]), expected, rtol=5e-13, atol=5e-13)
    assert np.isnan(to_host_array(actual_b)[:, 1]).all()


def test_bilinear_removable_pole():
    with stx.use_backend("numpy"), np.errstate(divide="raise", invalid="raise"):
        transition = stx.diag(np.array([1.0, -1.0])) - stx.low_rank(np.array([[1.0], [0.0]]))
        b = np.arange(1.0, 7.0).reshape(2, 3)
        actual, actual_b = bilinear_step(transition, b, 2.0)
        expected = _reference(np.diag([0.0, -1.0]), b, 2.0)
        assert_close((actual.matvec(np.eye(2)), actual_b), expected, rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("kind", ["diagonal", "dplr", "dense"])
def test_bilinear_matrix_derivatives(autodiff_backend, kind):
    array = autodiff_backend.array
    drift = array([-1.0, -2.0])
    b = array(np.arange(1.0, 7.0).reshape(2, 3))
    dt = array(0.25)
    unit = array(np.eye(2))
    u = array([[0.3], [-0.4]])
    update = u @ u.T if kind != "diagonal" else 0

    def actual(drift, b, dt):
        transition = stx.diag(drift)
        if kind == "dplr":
            transition = transition - stx.low_rank(u)
        elif kind == "dense":
            transition = stx.dense(unit * drift - update)
        a, inputs = bilinear_step(transition, b, dt)
        return a.matvec(unit).sum() + (inputs**2).sum()

    def expected(drift, b, dt):
        half = dt * (unit * drift - update) / 2
        a = solve(unit - half, unit + half)
        inputs = solve(unit - half, dt * b)
        return a.sum() + (inputs**2).sum()

    points = (drift, b, dt)
    if autodiff_backend.name == "jax":
        solve = jnp.linalg.solve
        directions = tuple(x * 0.3 for x in points)
        assert_close(
            jax.jvp(jax.jit(actual), points, directions),
            jax.jvp(expected, points, directions),
            rtol=5e-13,
            atol=5e-13,
        )
        gradients = jax.grad(actual, argnums=(0, 1, 2))(*points)
        reference = jax.grad(expected, argnums=(0, 1, 2))(*points)
    else:
        import torch

        solve = torch.linalg.solve
        for x in points:
            x.requires_grad_()
        actual(*points).backward()
        gradients = tuple(x.grad for x in points)
        reference = torch.autograd.grad(expected(*points), points)
    assert_close(gradients, reference, rtol=5e-13, atol=5e-13)
