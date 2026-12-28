"""Symbolic coefficients delegate to the same operator arithmetic on either side."""

import jax
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.calculus.weights import Weight
from structax.fields import map_leaves
from structax.ir import Builder, Value
from structax.operators import same


@pytest.mark.parametrize(
    "value, real, positive, literal",
    [
        (1, True, True, True),
        (2.5, True, True, True),
        (2 + 0j, False, True, True),
        (-1, True, False, False),
        (0, True, False, False),
        (np.inf, True, False, False),
        (2j, False, False, False),
        (np.array(2.0), True, False, False),
        (Value((), np.dtype("complex128")), False, False, False),
        (Value((), np.dtype("float64")), True, False, False),
        (stx.positive_scalar(Value((), np.dtype("float64"))), True, True, False),
    ],
)
def test_weight_evidence(value, real, positive, literal):
    w = Weight(value)
    assert (w.is_real, w.is_positive, w.is_positive_literal) == (real, positive, literal)


def test_traced_left_vector_builds_a_query():
    row = Value((2,), np.dtype("float64"))
    matrix = stx.dense(Value((2, 2), row.dtype))
    with Builder((row, matrix.matrix)) as trace:
        query = row @ matrix
    assert query.vector is row and same(query.operator, matrix.T)
    assert not trace.body


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda x: stx.dense(x), id="dense"),
        pytest.param(lambda x: stx.diag(x[0]), id="diagonal"),
        pytest.param(lambda x: stx.kron(stx.diag(x[0]), stx.dense(x)), id="kronecker"),
        pytest.param(lambda x: stx.toeplitz(x[0]), id="toeplitz"),
        pytest.param(lambda x: stx.banded((x[0], x[1, :1]), (0, 1)), id="banded"),
        pytest.param(lambda x: stx.block_diag(stx.diag(x[0]), stx.dense(x)), id="block"),
    ],
)
def test_traced_scaling_is_symmetric(backend, build):
    operator = build(backend.array([[3.0, 1.0], [2.0, 4.0]]))
    vector = backend.array(np.arange(1.0, operator.shape[1] + 1))
    scalar = Value((), np.dtype("float64"))
    with Builder((scalar,)) as trace:
        left, right = scalar * operator, operator * scalar
    assert not trace.body and same(left, right)
    assert left.weights[0] is right.weights[0] is scalar

    def query(expression, weight):
        return map_leaves(expression, lambda _, x: weight if x is scalar else x) @ vector

    weight = backend.array(-2.0)
    plans = [stx.plan(query(expr, weight)) for expr in (left, right)]
    assert plans[0].explain() == plans[1].explain()
    assert plans[0].cost() == plans[1].cost()
    assert plans[0].program(show_checks=True) == plans[1].program(show_checks=True)
    expected = to_host_array(stx.compute(operator @ vector))
    for expr, plan in zip((left, right), plans, strict=True):

        def evaluate(w):
            return plan(query(expr, w))

        np.testing.assert_allclose(to_host_array(evaluate(weight)), -2 * expected)
        if backend.name == "jax":
            gradient = jax.grad(lambda w: evaluate(w).sum())(weight)
        elif backend.name == "torch":
            w = weight.clone().requires_grad_()
            evaluate(w).sum().backward()
            gradient = w.grad
        else:
            gradient = (evaluate(weight + 1) - evaluate(weight - 1)).sum() / 2
        np.testing.assert_allclose(to_host_array(gradient), expected.sum())
