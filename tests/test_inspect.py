"""Inspect executions at their Python call sites on both backends."""

from pathlib import Path
from sys import _getframe

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx


@pytest.fixture(params=["jax", "torch"])
def array(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        return lambda values: torch.tensor(values, dtype=torch.float32)
    return lambda values: jnp.array(values, dtype=jnp.float32)


def solve_at(operator, rhs):
    line = _getframe().f_lineno + 1
    result = sx.compute(sx.solve(operator, rhs))
    return f"{Path(__file__)}:{line}", result


def logdet_at(operator):
    line = _getframe().f_lineno + 1
    result = sx.compute(sx.logdet(operator))
    return f"{Path(__file__)}:{line}", result


def test_records_calls_plans_costs_and_promises(array):
    operator = sx.dense(array([[4, 1], [1, 2]]), sx.positive_definite)
    rhs = array([2, 1])
    solve_plan = sx.plan(sx.solve(operator, rhs))
    logdet_plan = sx.plan(sx.logdet(operator))

    with sx.inspect() as report:
        solve_site, solution = solve_at(operator, rhs)
        logdet_site, logdet = logdet_at(operator)
        solve_at(operator, rhs)

    assert solution.ok and logdet.ok
    assert isinstance(report, sx.InspectionReport)
    assert tuple(call.location for call in report.calls) == (solve_site, logdet_site, solve_site)
    assert report.plans == (solve_plan, logdet_plan)
    for call, plan in zip(report.calls, (solve_plan, logdet_plan, solve_plan), strict=True):
        assert call.plan is plan
        assert call.cost == plan.cost()
        assert call.verified == plan.verified == (("K", sx.positive_definite),)
        assert call.relied_on == plan.relied_on == (("K", sx.hermitian),)
    assert report.relied_on == (("K", sx.hermitian),)
    assert not report.has_form_matrix
    summary = str(report)
    for part in (solve_site, logdet_site, "flops", "stored entries", "K hermitian"):
        assert part in summary


def test_repeated_factorizations_use_array_identity_and_form_structure(array):
    matrix = array([[4, 1], [1, 2]])
    operator = sx.dense(matrix, sx.positive_definite)
    rhs = array([2, 1])

    with sx.inspect() as separate:
        solve_site, _ = solve_at(operator, rhs)
        logdet_site, _ = logdet_at(sx.dense(matrix, sx.positive_definite))
    (duplicate,) = separate.duplicate_factorizations
    assert duplicate.form == "root"
    assert duplicate.locations == (solve_site, logdet_site)
    assert duplicate.remedy in str(separate)
    assert "sx.compute((q1, q2))" in duplicate.remedy
    assert "F = sx.factor(K" in duplicate.remedy

    with sx.inspect() as combined:
        sx.compute((sx.solve(operator, rhs), sx.logdet(operator)))
    assert len(combined.calls) == 1
    assert not combined.duplicate_factorizations

    with sx.inspect() as reused:
        form = sx.factor(operator, serve=(sx.solve, sx.logdet))
        solve_at(form, rhs)
        logdet_at(form)
    assert len(reused.calls) == 3
    assert not reused.duplicate_factorizations

    with sx.inspect() as factor_and_compute:
        sx.factor(operator, serve=(sx.solve, sx.logdet))
        solve_at(operator, rhs)
    assert len(factor_and_compute.calls) == 2
    assert len(factor_and_compute.duplicate_factorizations) == 1

    with sx.inspect() as different:
        solve_at(operator, rhs)
        logdet_at(sx.dense(array([[4, 1], [1, 2]]), sx.positive_definite))
    assert not different.duplicate_factorizations

    with sx.inspect() as different_form:
        solve_at(sx.dense(matrix), rhs)
        logdet_at(operator)
    assert not different_form.duplicate_factorizations

    with sx.inspect() as different_slots:
        sx.compute((sx.trace(sx.diag(array([2, 3]))), sx.solve(operator, rhs)))
        logdet_at(operator)
    assert len(different_slots.duplicate_factorizations) == 1


def test_uses_the_identity_of_numpy_scalar_inputs():
    matrix = sx.dense(np.array([[4, 1], [1, 2]], dtype=np.float32))
    weight = np.float32(2)
    query = sx.logdet(sx.assume(matrix * weight, sx.positive_definite))
    with sx.inspect() as report:
        sx.compute(query, limits=sx.Limits(form=4))
        sx.compute(query, limits=sx.Limits(form=4))
    assert len(report.duplicate_factorizations) == 1


def test_detects_matrix_formation_and_preserves_limits(array):
    matrix = sx.dense(array([[4, 1], [1, 2]]))
    operator = sx.assume(matrix + sx.diag(array([1, 1])), sx.positive_definite)
    query = sx.logdet(operator)

    with sx.inspect() as report:
        answer = sx.compute(query, limits=sx.Limits(form=4))
        with pytest.raises(sx.PlanningError):
            sx.compute(query, limits=sx.Limits(form=0))

    assert answer.ok
    assert len(report.calls) == 1
    assert report.has_form_matrix


def test_nested_reports_restore_the_outer_scope_on_exception(array):
    operator = sx.diag(array([2, 3]))
    query = sx.trace(operator)
    with sx.inspect() as outer:
        sx.compute(query)
        with pytest.raises(RuntimeError, match="leave the inner block"):
            with sx.inspect() as inner:
                sx.compute(query)
                raise RuntimeError("leave the inner block")
        sx.compute(query)

    assert len(inner.calls) == 1
    assert len(outer.calls) == 2
    sx.compute(query)
    assert len(outer.calls) == 2


def test_preserves_plan_identity_and_results(array):
    operator = sx.dense(array([[4, 1], [1, 2]]), sx.positive_definite)
    query = sx.solve(operator, array([2, 1]))
    planned = sx.plan(query)
    expected = sx.compute(query)

    with sx.inspect() as report:
        assert sx.plan(query) is planned
        actual = sx.compute(query)
        direct = planned(query)

    assert sx.plan(query) is planned
    assert report.plans == (planned,)
    assert len(report.calls) == 2
    for result in (actual, direct):
        np.testing.assert_array_equal(result.value, expected.value)
        np.testing.assert_array_equal(result.status, expected.status)
        np.testing.assert_array_equal(
            result.diagnostics.backward_error, expected.diagnostics.backward_error
        )


def test_captures_first_jit_trace_and_preserves_cache():
    traces = []

    @jax.jit
    def evaluate(matrix, rhs):
        operator = sx.dense(matrix, sx.positive_definite)
        solve_site, solution = solve_at(operator, rhs)
        logdet_site, determinant = logdet_at(operator)
        traces.append((solve_site, logdet_site))
        return solution.value, determinant.value

    matrix = jnp.array([[4, 1], [1, 2]], dtype=jnp.float32)
    rhs = jnp.array([2, 1], dtype=jnp.float32)
    with jax.checking_leaks():
        with sx.inspect() as first:
            actual = evaluate(matrix, rhs)
        with sx.inspect() as warm:
            repeated = evaluate(matrix, rhs)

    ((solve_site, logdet_site),) = traces
    assert tuple(call.location for call in first.calls) == (solve_site, logdet_site)
    (duplicate,) = first.duplicate_factorizations
    assert duplicate.locations == (solve_site, logdet_site)
    assert not warm.calls
    for value, cached in zip(actual, repeated, strict=True):
        np.testing.assert_array_equal(value, cached)
    np.testing.assert_allclose(actual[0], jnp.linalg.solve(matrix, rhs), rtol=1e-6)
    np.testing.assert_allclose(actual[1], jnp.linalg.slogdet(matrix)[1], rtol=1e-6)
