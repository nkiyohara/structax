"""Inspect executions at their Python call sites on both backends."""

from pathlib import Path
from sys import _getframe

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


@pytest.fixture
def float32_array(autodiff_backend):
    return lambda values: autodiff_backend.array(np.asarray(values, dtype=np.float32))


def solve_at(operator, rhs):
    line = _getframe().f_lineno + 1
    result = stx.results(stx.solve(operator, rhs))
    return f"{Path(__file__)}:{line}", result


def logdet_at(operator):
    line = _getframe().f_lineno + 1
    result = stx.results(stx.logdet(operator))
    return f"{Path(__file__)}:{line}", result


def test_records_calls_plans_costs_and_promises(float32_array):
    operator = stx.dense(float32_array([[4, 1], [1, 2]]), stx.positive_definite)
    rhs = float32_array([2, 1])
    solve_plan = stx.plan(stx.solve(operator, rhs))
    logdet_plan = stx.plan(stx.logdet(operator))

    with stx.api.record_plans() as report:
        solve_site, solution = solve_at(operator, rhs)
        logdet_site, logdet = logdet_at(operator)
        solve_at(operator, rhs)

    assert solution.ok and logdet.ok
    assert isinstance(report, stx.api.PlanRecording)
    assert tuple(call.location for call in report.calls) == (solve_site, logdet_site, solve_site)
    assert report.plans == (solve_plan, logdet_plan)
    for call, plan in zip(report.calls, (solve_plan, logdet_plan, solve_plan), strict=True):
        assert call.plan is plan
        assert call.cost == plan.cost()
        expected = (("K", stx.hermitian), ("K", stx.positive_definite))
        assert call.verified == plan.verified == expected
        assert call.relied_on == plan.relied_on == ()
    assert report.relied_on == ()
    assert not report.formed_dense_matrix
    summary = str(report)
    assert "Relied on" not in summary
    for part in (solve_site, logdet_site, "flops", "stored entries"):
        assert part in summary


def test_repeated_factorizations_use_array_identity_and_form_structure(float32_array):
    matrix = float32_array([[4, 1], [1, 2]])
    operator = stx.dense(matrix, stx.positive_definite)
    rhs = float32_array([2, 1])

    with stx.api.record_plans() as separate:
        solve_site, _ = solve_at(operator, rhs)
        logdet_site, _ = logdet_at(stx.dense(matrix, stx.positive_definite))
    (duplicate,) = separate.duplicate_factorizations
    assert duplicate.form == "sqrt_factor"
    assert duplicate.locations == (solve_site, logdet_site)
    assert duplicate.remedy in str(separate)
    assert "stx.compute((q1, q2))" in duplicate.remedy
    assert "F = stx.factor(K" in duplicate.remedy

    with stx.api.record_plans() as combined:
        stx.compute((stx.solve(operator, rhs), stx.logdet(operator)))
    assert len(combined.calls) == 1
    assert not combined.duplicate_factorizations

    with stx.api.record_plans() as reused:
        form = stx.factor(operator, for_queries=(stx.solve, stx.logdet))
        solve_at(form, rhs)
        logdet_at(form)
    assert len(reused.calls) == 3
    assert not reused.duplicate_factorizations

    with stx.api.record_plans() as factor_and_compute:
        stx.factor(operator, for_queries=(stx.solve, stx.logdet))
        solve_at(operator, rhs)
    assert len(factor_and_compute.calls) == 2
    assert len(factor_and_compute.duplicate_factorizations) == 1

    with stx.api.record_plans() as different:
        solve_at(operator, rhs)
        logdet_at(stx.dense(float32_array([[4, 1], [1, 2]]), stx.positive_definite))
    assert not different.duplicate_factorizations

    with stx.api.record_plans() as different_form:
        solve_at(stx.dense(matrix), rhs)
        logdet_at(operator)
    assert not different_form.duplicate_factorizations

    with stx.api.record_plans() as different_slots:
        stx.compute((stx.trace(stx.diag(float32_array([2, 3]))), stx.solve(operator, rhs)))
        logdet_at(operator)
    assert len(different_slots.duplicate_factorizations) == 1


def test_uses_the_identity_of_numpy_scalar_inputs():
    matrix = stx.dense(np.array([[4, 1], [1, 2]], dtype=np.float32))
    weight = np.float32(2)
    query = stx.logdet(stx.assume(matrix * weight, stx.positive_definite))
    with stx.api.record_plans() as report:
        stx.compute(query, limits=stx.Limits(max_dense_entries=4))
        stx.compute(query, limits=stx.Limits(max_dense_entries=4))
    assert len(report.duplicate_factorizations) == 1


def test_detects_matrix_formation_and_preserves_limits(float32_array):
    matrix = stx.dense(float32_array([[4, 1], [1, 2]]))
    operator = stx.assume(matrix + stx.diag(float32_array([1, 1])), stx.positive_definite)
    query = stx.logdet(operator)

    with stx.api.record_plans() as report:
        answer = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        with pytest.raises(stx.PlanningError):
            stx.compute(query, limits=stx.Limits(max_dense_entries=0))

    assert answer.ok
    assert len(report.calls) == 1
    assert report.formed_dense_matrix


def test_nested_reports_restore_the_outer_scope_on_exception(float32_array):
    operator = stx.diag(float32_array([2, 3]))
    query = stx.trace(operator)
    with stx.api.record_plans() as outer:
        stx.compute(query)
        with pytest.raises(RuntimeError, match="leave the inner block"):
            with stx.api.record_plans() as inner:
                stx.compute(query)
                raise RuntimeError("leave the inner block")
        stx.compute(query)

    assert len(inner.calls) == 1
    assert len(outer.calls) == 2
    stx.compute(query)
    assert len(outer.calls) == 2


def test_preserves_plan_identity_and_results(float32_array):
    operator = stx.dense(float32_array([[4, 1], [1, 2]]), stx.positive_definite)
    query = stx.solve(operator, float32_array([2, 1]))
    planned = stx.plan(query)
    expected = stx.results(query)

    with stx.api.record_plans() as report:
        assert stx.plan(query) is planned
        actual = stx.results(query)
        direct = planned.results(query)

    assert stx.plan(query) is planned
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
        operator = stx.dense(matrix, stx.positive_definite)
        solve_site, solution = solve_at(operator, rhs)
        logdet_site, determinant = logdet_at(operator)
        traces.append((solve_site, logdet_site))
        return solution.value, determinant.value

    matrix = jnp.array([[4, 1], [1, 2]], dtype=jnp.float32)
    rhs = jnp.array([2, 1], dtype=jnp.float32)
    with jax.checking_leaks():
        with stx.api.record_plans() as first:
            actual = evaluate(matrix, rhs)
        with stx.api.record_plans() as warm:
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
