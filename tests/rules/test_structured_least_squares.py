"""Structured least squares under local formation and rank constraints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag

import structax as stx
from structax.api import default_rules

RULES = default_rules


@pytest.mark.parametrize("complex_values", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_stack_lstsq_matches_dense_with_a_local_formation_limit(complex_values):
    rng = np.random.default_rng(41)
    blocks = rng.normal(size=(8, 3, 2))
    rhs = rng.normal(size=(24, 3))
    if complex_values:
        blocks = blocks + 1j * rng.normal(size=blocks.shape)
        rhs = rhs + 1j * rng.normal(size=rhs.shape)
    a = stx.structures.mapped_direct_sum(
        lambda b: stx.dense(b, stx.properties.full_column_rank), jnp.asarray(blocks)
    )
    matrix = block_diag(*blocks)
    rhs = jnp.asarray(rhs)
    query = stx.lstsq(a, rhs)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=6))
    assert "lstsq_mapped_direct_sum" in plan.explain(brief=True)
    assert "qr" in plan.explain(brief=True)
    fit = jax.jit(lambda b: plan.results(stx.lstsq(a, b)))(rhs)
    assert fit.status.shape == (3,)
    expected = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    np.testing.assert_allclose(fit.unwrap(), expected, atol=3e-13, rtol=3e-13)
    residual = np.asarray(rhs) - matrix @ fit.value
    np.testing.assert_allclose(residual, rhs - matrix @ expected, atol=3e-13)
    np.testing.assert_allclose(matrix.conj().T @ residual, 0, atol=3e-13)
    # One bad right-hand side only affects its own column.
    invalid = plan.results(stx.lstsq(a, rhs.at[0, 1].set(jnp.nan)))
    np.testing.assert_array_equal(
        invalid.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
    )
    assert np.isnan(invalid.value[:, 1]).all()


@pytest.mark.parametrize("options", [{"rtol": 1e-3}, {"rank": 1}])
def test_stack_cutoff_and_rank_are_global(options):
    blocks = np.array([[[1.0], [0.0]], [[1e-6], [0.0]]])
    a = stx.structures.mapped_direct_sum(
        lambda b: stx.dense(b, stx.properties.full_column_rank), blocks
    )
    query = stx.lstsq(a, np.ones(4), **options)
    if "rank" in options:
        # Full rank contradicts this promise at a precision that resolves both singular values.
        assert not stx.results(query, rules=RULES, limits=stx.Limits(max_dense_entries=8)).ok
    else:
        np.testing.assert_allclose(
            stx.compute(query, rules=RULES, limits=stx.Limits(max_dense_entries=8), errors="raise"),
            [1.0, 0.0],
        )
    if "rank" in options:
        assert not stx.results(query, rules=RULES, limits=stx.Limits(max_dense_entries=2)).ok
    else:
        np.testing.assert_allclose(
            stx.compute(query, rules=RULES, limits=stx.Limits(max_dense_entries=2), errors="raise"),
            [1.0, 0.0],
        )


def _coupled_design(complex_values, stacked, deficient=None):
    rng = np.random.default_rng(13)
    local = rng.normal(size=(6, 5, 2))
    shared = rng.normal(size=(30, 2))
    rhs = rng.normal(size=(30, 2))
    if complex_values:
        local = local + 1j * rng.normal(size=local.shape)
        shared = shared + 1j * rng.normal(size=shared.shape)
        rhs = rhs + 1j * rng.normal(size=rhs.shape)
    local[:, :, 1] = local[:, :, 0] + 1e-6 * local[:, :, 1]
    shared[:, 1] = shared[:, 0] + 1e-6 * shared[:, 1]
    if deficient == "local":
        local[0, :, 1] = local[0, :, 0]
    if deficient == "shared":
        shared[:, 1] = shared[:, 0]
    parts = (
        stx.structures.mapped_direct_sum(stx.dense, jnp.asarray(local))
        if stacked
        else stx.block_diag(*(stx.dense(jnp.asarray(part)) for part in local))
    )
    return (
        stx.block([[stx.dense(jnp.asarray(shared)), parts]]),
        np.column_stack((shared, block_diag(*local))),
        jnp.asarray(rhs),
    )


@pytest.mark.parametrize("stacked", [False, pytest.param(True, marks=pytest.mark.slow)])
@pytest.mark.parametrize("complex_values", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_coupled_qr_eliminates_local_columns(complex_values, stacked):
    a, matrix, rhs = _coupled_design(complex_values, stacked)
    query = stx.lstsq(a, rhs)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=60))
    assert "lstsq_coupled_qr" in plan.explain(brief=True)
    assert "materialize_dense" not in plan.explain(brief=True)
    direct_query = stx.lstsq(stx.dense(jnp.asarray(matrix), stx.properties.full_column_rank), rhs)
    direct_plan = stx.plan(direct_query)
    assert "qr" in direct_plan.explain(brief=True)
    assert plan._program.work.flops < direct_plan._program.work.flops
    assert plan._program.work.stored_entries < direct_plan._program.work.stored_entries
    fit = plan.results(query)
    direct = direct_plan.results(direct_query)
    np.testing.assert_allclose(fit.unwrap(), direct.unwrap(), rtol=6e-8, atol=1e-6)
    residual = matrix @ fit.value - rhs
    expected_residual = matrix @ direct.value - rhs
    np.testing.assert_allclose(residual, expected_residual, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(matrix.conj().T @ residual, 0, atol=2e-8)
    assert np.max(fit.diagnostics.backward_error) < 1e-12


@pytest.mark.parametrize("deficient", ["local", "shared"])
def test_coupled_qr_refuses_unresolved_rank(deficient):
    a, _, rhs = _coupled_design(True, True, deficient)
    fit = stx.results(stx.lstsq(a, rhs), rules=RULES, limits=stx.Limits(max_dense_entries=60))
    np.testing.assert_array_equal(fit.status, stx.Status.UNRESOLVED)
    assert np.isnan(fit.value).all()


def test_block_least_squares_matches_dense_reference():
    blocks = np.array([[[1.0], [2.0]], [[3.0], [-1.0]]])
    matrix = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, -1.0]])
    operator = stx.structures.mapped_direct_sum(
        lambda block: stx.dense(block, stx.properties.full_column_rank), jnp.asarray(blocks)
    )
    rhs = jnp.arange(1.0, 5.0)
    query = stx.lstsq(operator, rhs)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=2))
    assert "lstsq_mapped_direct_sum" in plan.explain()
    np.testing.assert_allclose(
        plan(query, errors="raise"),
        np.linalg.lstsq(matrix, rhs, rcond=None)[0],
        atol=1e-12,
    )
