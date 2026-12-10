"""Positive tensor powers differentiate on the factor spectra."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _power(a, function):
    return (
        stx.fractional_matrix_power(a, -0.25) if function == "power" else getattr(stx, function)(a)
    )


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("function", ["power", "sqrtm", "inv_sqrtm"])
def test_positive_tensor_power(backend, function):
    convert = np.asarray if backend == "numpy" else jnp.asarray
    if backend == "torch":
        convert = pytest.importorskip("torch").as_tensor
    with stx.use_backend(backend):
        first = convert(np.array([[2.0, 0.2], [0.2, 3.0]]))
        second = convert(np.array([[4.0, 0.1], [0.1, 2.0]]))
        eye = convert(np.eye(2))
        rhs = convert(np.linspace(0.2, 1.0, 4))

        def action(t, distributed=False):
            a = stx.dense(first + t * eye, stx.positive_definite)
            b = stx.dense(second + 0.3 * t * eye, stx.positive_definite)
            operator = (
                stx.kron(_power(a, function), _power(b, function))
                if distributed
                else _power(stx.kron(a, b), function)
            )
            return stx.compute(operator @ rhs, limits=stx.Limits(max_dense_entries=4)).sum()

        def reference(t):
            a = np.array([[2.0, 0.2], [0.2, 3.0]]) + t * np.eye(2)
            b = np.array([[4.0, 0.1], [0.1, 2.0]]) + 0.3 * t * np.eye(2)
            values, basis = np.linalg.eigh(np.kron(a, b))
            exponent = {"power": -0.25, "sqrtm": 0.5, "inv_sqrtm": -0.5}[function]
            return np.sum((basis * values**exponent) @ basis.T @ np.linspace(0.2, 1.0, 4))

        t = convert(np.array(0.17))
        slope = (reference(0.17001) - reference(0.16999)) / 0.00002
        actual = action(t)
        np.testing.assert_allclose(np.asarray(actual), reference(0.17), atol=1e-10)
        if backend == "jax":
            np.testing.assert_allclose(jax.grad(action)(t), slope, rtol=2e-7)
            np.testing.assert_allclose(
                jax.jvp(action, (t,), (jnp.ones_like(t),))[1], slope, rtol=2e-7
            )
            np.testing.assert_allclose(
                jax.grad(action)(t), jax.grad(lambda t: action(t, True))(t), atol=1e-10
            )
        elif backend == "torch":
            torch = pytest.importorskip("torch")
            t.requires_grad_()
            gradient = torch.autograd.grad(action(t), t)[0]
            np.testing.assert_allclose(gradient.detach().numpy(), slope, rtol=2e-7)
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(t, torch.ones_like(t))
                tangent = torch.autograd.forward_ad.unpack_dual(action(dual)).tangent
            np.testing.assert_allclose(tangent.detach().numpy(), slope, rtol=2e-7)


def test_tensor_power_derivative_cost_scales_with_factor_cubes():
    costs = []
    with stx.use_backend("numpy"):
        for n in (8, 16):
            a = stx.dense(np.diag(np.arange(n) + 1.0) + 0.01, stx.positive_definite)
            b = stx.dense(np.diag(np.arange(n) + 2.0) + 0.02, stx.positive_definite)
            q = stx.fractional_matrix_power(stx.kron(a, b), -0.25) @ np.ones(n * n)
            cost = stx.cost(q, derivative="forward")
            costs.append(sum(float(work.flops) for work in cost.queries.values()))
        assert costs[1] / costs[0] < 9
