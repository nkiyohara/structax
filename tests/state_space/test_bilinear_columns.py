"""A failed Tustin input column must not poison the shared drift or step."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.state_space import bilinear_step


def _transition(kind, drift, unit):
    if kind == "dense":
        return stx.dense(drift * unit)
    if kind == "dplr":
        return stx.diag(drift - 0.5) + stx.low_rank(unit, unit * 0.5)
    return stx.diag(drift)


@pytest.mark.parametrize("kind", ["diagonal", "dplr", "dense"])
@pytest.mark.parametrize("bad", [1e308, np.inf])
@pytest.mark.parametrize("healthy", [0, 1])
def test_bilinear_column_pullbacks(autodiff_backend, kind, bad, healthy):
    array = autodiff_backend.array
    unit = array([[1.0]])
    b = np.array([[bad, bad]])
    b[0, healthy] = 1
    args = array(([1.5], 1.0, b))
    failed = 1 - healthy

    def step(drift, dt, b):
        return bilinear_step.results(_transition(kind, drift, unit), b, dt)

    result = step(*args)
    transition, inputs = result.value
    assert result.status_axes == ("column",)
    np.testing.assert_array_equal(
        to_host_array(result.status)[[healthy, failed]], [stx.Status.OK, stx.Status.UNRESOLVED]
    )
    assert_close(transition.matvec(unit), [[7.0]], rtol=0, atol=0)
    np.testing.assert_array_equal(to_host_array(inputs)[0, [healthy, failed]], [4.0, np.nan])

    def outputs(*args):
        answer = step(*args)
        columns = replace(answer, value=answer.value[1])
        fallback = replace(columns, value=array(np.zeros_like(b)), status=columns.status * 0)
        recovered = stx.recover(columns, fallback)
        return columns.value[0, healthy], columns.value[0, failed], recovered.value[0, failed]

    if autodiff_backend.name == "jax":
        values, pullback = jax.vjp(outputs, *args)
        gradients = [pullback(tuple(array(row))) for row in np.eye(3)]
    else:
        import torch

        args = tuple(x.requires_grad_() for x in args)
        values = outputs(*args)
        gradients = [torch.autograd.grad(x, args, retain_graph=True) for x in values]

    assert to_host_array(values[2]) == 0
    expected = np.zeros_like(b)
    expected[0, healthy] = 4
    assert_close(gradients[0], ([8.0], 16.0, expected), rtol=0, atol=0)
    for gradient in gradients[1]:
        assert np.isnan(to_host_array(gradient)).all()
    assert_close(gradients[2], ([0.0], 0.0, np.zeros_like(b)), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["diagonal", "dplr", "dense"])
def test_bilinear_singular_transition_invalidates_all_columns(backend, kind):
    array = backend.array
    unit = array([[1.0]])
    transition = _transition(kind, array([2.0]), unit)
    result = bilinear_step.results(transition, array([[1.0, 2.0]]), 1.0)
    np.testing.assert_array_equal(to_host_array(result.status), [stx.Status.UNRESOLVED] * 2)
    discrete, inputs = result.value
    assert np.isnan(to_host_array(discrete.matvec(unit))).all()
    assert np.isnan(to_host_array(inputs)).all()


@pytest.mark.parametrize("kind", ["diagonal", "dplr", "dense"])
def test_bilinear_recovery_at_a_pole(kind):
    def loss(drift, dt, b):
        transition = _transition(kind, drift, jnp.ones((1, 1)))
        answer = bilinear_step.results(transition, b, dt)
        columns = replace(answer, value=answer.value[1])
        fallback = replace(columns, value=jnp.zeros_like(b), status=jnp.zeros_like(columns.status))
        return stx.recover(columns, fallback).value.sum()

    gradient = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
    b = jnp.array([[1.0, 2.0]])
    assert_close(gradient(jnp.array([1.5]), 1.0, b), ([24.0], 48.0, [[4.0, 4.0]]), rtol=0, atol=0)
    assert_close(gradient(jnp.array([2.0]), 1.0, b), ([0.0], 0.0, [[0.0, 0.0]]), rtol=0, atol=0)
