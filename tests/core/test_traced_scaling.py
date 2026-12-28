"""Symbolic coefficients delegate to the same operator arithmetic on either side."""

import jax
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax import kernels as k
from structax.backends import backend_of
from structax.calculus.weights import Weight
from structax.fields import map_leaves
from structax.ir import Builder, Value, run
from structax.operators import Sum, same
from structax.queries import Apply
from structax.rules import Rules, reduction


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


def test_traced_positive_scalar_comparisons_and_logic():
    x = Value((), np.dtype("float64"))
    weight = Value((), x.dtype)
    w = stx.positive_scalar(weight)
    with Builder((x, weight)) as trace:
        comparisons = (x < w, x <= w, x > w, x >= w, w < x, w <= x, w > x, w >= x)
        logical = (x & w, x | w, w & x)
        program = trace.finish((trace.result(comparisons + logical),))

    with stx.use_backend("numpy"):
        for value in (0.0, 2.0, 3.0):
            inputs = np.array(value), np.array(2.0)
            (result,) = run(program, inputs, backend_of(*inputs))
            forward = (value < 2, value <= 2, value > 2, value >= 2)
            reverse = (2 < value, 2 <= value, 2 > value, 2 >= value)
            assert result.status == stx.Status.OK
            assert result.value == forward + reverse + (bool(value), True, bool(value))
        inputs = np.array(3.0), np.array(-1.0)
        (invalid,) = run(program, inputs, backend_of(*inputs))
        assert invalid.status == stx.Status.VIOLATED


def test_reduction_can_branch_on_a_promised_weight(backend):
    @reduction(Apply)
    def scaled_identity(a: Sum, vector):
        w = a.weights[0]
        return k.where(vector > w, vector * w, w * vector)

    rules = Rules((scaled_identity,))
    x = backend.array([1.0, 2.0, 3.0])

    def query(weight):
        return (stx.positive_scalar(backend.array(weight)) * stx.identity(3)) @ x

    plan = stx.plan(query(2.0), rules=rules)
    np.testing.assert_array_equal(to_host_array(plan(query(2.0))), [2.0, 4.0, 6.0])
    invalid = plan.results(query(-1.0))
    assert invalid.status == stx.Status.VIOLATED
