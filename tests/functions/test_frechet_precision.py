"""Finite differences at 80 digits resolve double-precision derivative accuracy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.high_precision import difference, matrix, matrix_function

import structax as stx
from structax import kernels

_NAMES = ("exp", "log", "sqrt", "power", "sin", "cos", "sinh", "cosh", "tanh", "scalar")


@pytest.mark.slow
@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("complex_input", [False, True])
def test_frechet_high_precision_finite_difference(name, complex_input, record_property):
    mp = pytest.importorskip("mpmath")
    a = np.array([[0.8, 0.4], [0.0, 0.8]])
    e = np.array([[0.2, -0.1], [0.3, -0.2]])
    if complex_input:
        a = a.astype(complex) + np.array([[0, 0.2j], [0, 0]])
        if name not in ("log", "sqrt", "power"):
            a += 0.2j * np.eye(2)
        e = e + 0.2j * e.T
    b = np.array([0.3, 0.7])
    with mp.workdps(80):
        ma, me, mb = (matrix(mp, x) for x in (a, e, b[:, None]))
        expected = difference(mp, lambda t: matrix_function(mp, name, ma + t * me) * mb)[:, 0]
    function = getattr(stx if name == "exp" else stx.linalg, name + "m", None)
    if name == "power":

        def function(a):
            return stx.linalg.fractional_matrix_power(a, 1.5)
    elif name == "scalar":
        function = stx.linalg.matrix_function(
            "cubic_precision",
            lambda x: x * x * x + x,
            derivative=lambda x: 3 * x * x + 1,
            taylor=lambda x, k: (
                x * x * x + x
                if k == 0
                else 3 * x * x + 1
                if k == 1
                else 3 * x
                if k == 2
                else kernels.ones(x.shape, dtype=x.dtype)
                if k == 3
                else kernels.zeros(x.shape, dtype=x.dtype)
            ),
        )
    with jax.enable_x64():
        a, e, b = map(jnp.asarray, (a, e, b))

        def evaluate(x):
            return stx.compute((function(stx.dense(x)) + stx.identity(2)) @ b)

        actual = np.asarray(jax.jit(lambda x: jax.jvp(evaluate, (x,), (e,))[1])(a))
    error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30)
    record_property("relative_error", float(error))
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-15)


def test_frechet_high_precision_smoke(record_property):
    test_frechet_high_precision_finite_difference("exp", True, record_property)
