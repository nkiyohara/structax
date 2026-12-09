import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag
from support.cases import representative_cases

import structax as stx
from structax.rules import default_rules
from structax.structures.tensor_trains import TensorTrain

jax.config.update("jax_enable_x64", True)

RULES = default_rules


def test_default_positive_definite_factor_serves_later_queries():
    matrix = np.array([[4.0, 1.0], [1.0, 2.0]])
    p = stx.dense(jnp.asarray(matrix), stx.positive_definite)
    f = stx.factor(p)
    inverse = stx.inv(f)
    rhs = jnp.array([1.0, 3.0])
    key = jax.random.key(0)
    queries = stx.solve(f, rhs), stx.logdet(f), stx.diagonal(inverse), stx.sample(inverse, key)
    plan = stx.plan(queries, rules=RULES, limits=stx.Limits(form=0))
    assert all(ins.op not in {"cholesky", "lu", "eigh"} for ins in plan._program.body)
    solved, determinant, diagonal, sampled = (
        result.unwrap() for result in plan(queries, return_result=True)
    )
    np.testing.assert_allclose(solved, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(determinant, np.linalg.slogdet(matrix)[1])
    np.testing.assert_allclose(diagonal, np.diag(np.linalg.inv(matrix)))
    np.testing.assert_allclose(
        sampled,
        np.linalg.solve(np.linalg.cholesky(matrix).T, jax.random.normal(key, (2,), rhs.dtype)),
    )


@pytest.mark.slow
@pytest.mark.parametrize("method", [None, stx.CG(rtol=1e-12, max_iterations=16)])
def test_perturb_and_map_uses_the_same_key_and_original_precision(method):
    d = jnp.arange(2.0, 10.0)
    u = jnp.linspace(0.0, 1.0, 8)[:, None]
    p = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    matrix = np.diag(d) + np.asarray(u @ u.T)
    key = jax.random.key(5)
    query = stx.sample(stx.inv(p), key, count=3, method=method)
    selected = RULES.without("root_inverse", "sample_inverse_whitened_update")
    plan = stx.plan(query, rules=selected, limits=stx.Limits(form=2))
    assert "sample_precision" in plan.explain(brief=True)
    assert all(tuple(ins.outputs[0].shape) != p.shape for ins in plan._program.body if ins.outputs)
    rhs = stx.compute(stx.sample(p, key, count=3), rules=selected, return_result=True).unwrap()
    answer = plan(query, return_result=True).unwrap()
    np.testing.assert_allclose(matrix @ answer, rhs, atol=2e-12, rtol=2e-12)
    np.testing.assert_array_equal(answer, plan(query, return_result=True).unwrap())


def test_perturb_and_map_propagates_a_failed_precision_solve():
    d = jnp.array([1.0, 2.0, 4.0])
    p = stx.diag(d, stx.positive_definite) + stx.low_rank(jnp.ones((3, 1)))
    query = stx.sample(
        stx.inv(p),
        jax.random.key(1),
        method=stx.CG(rtol=1e-12, max_iterations=1),
    )
    result = stx.compute(query, rules=RULES, limits=stx.Limits(form=0), return_result=True)
    assert result.status == stx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
def test_stack_lstsq_matches_dense_with_a_local_formation_limit(complex_values):
    rng = np.random.default_rng(41)
    blocks = rng.normal(size=(8, 3, 2))
    rhs = rng.normal(size=(24, 3))
    if complex_values:
        blocks = blocks + 1j * rng.normal(size=blocks.shape)
        rhs = rhs + 1j * rng.normal(size=rhs.shape)
    a = stx.direct_sum(lambda b: stx.dense(b, stx.full_column_rank), jnp.asarray(blocks))
    matrix = block_diag(*blocks)
    rhs = jnp.asarray(rhs)
    query = stx.lstsq(a, rhs)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=6))
    assert "lstsq_stack" in plan.explain(brief=True)
    assert "qr" in plan.explain(brief=True)
    fit = jax.jit(lambda b: plan(stx.lstsq(a, b), return_result=True))(rhs)
    assert fit.status.shape == (3,)
    expected = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    np.testing.assert_allclose(fit.unwrap(), expected, atol=3e-13, rtol=3e-13)
    residual = np.asarray(rhs) - matrix @ fit.value
    np.testing.assert_allclose(residual, rhs - matrix @ expected, atol=3e-13)
    np.testing.assert_allclose(matrix.conj().T @ residual, 0, atol=3e-13)
    # One bad right-hand side only affects its own column.
    invalid = plan(stx.lstsq(a, rhs.at[0, 1].set(jnp.nan)), return_result=True)
    np.testing.assert_array_equal(
        invalid.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
    )
    assert np.isnan(invalid.value[:, 1]).all()


@pytest.mark.parametrize("options", [{"rtol": 1e-3}, {"rank": 1}])
def test_stack_cutoff_and_rank_are_global(options):
    blocks = np.array([[[1.0], [0.0]], [[1e-6], [0.0]]])
    a = stx.direct_sum(lambda b: stx.dense(b, stx.full_column_rank), blocks)
    query = stx.lstsq(a, np.ones(4), **options)
    if "rank" in options:
        # Full rank contradicts this promise at a precision that resolves both singular values.
        assert not stx.compute(query, rules=RULES, limits=stx.Limits(form=8), return_result=True).ok
    else:
        np.testing.assert_allclose(
            stx.compute(query, rules=RULES, limits=stx.Limits(form=8), return_result=True).unwrap(),
            [1.0, 0.0],
        )
    if "rank" in options:
        assert not stx.compute(query, rules=RULES, limits=stx.Limits(form=2), return_result=True).ok
    else:
        np.testing.assert_allclose(
            stx.compute(query, rules=RULES, limits=stx.Limits(form=2), return_result=True).unwrap(),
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
        stx.direct_sum(stx.dense, jnp.asarray(local))
        if stacked
        else stx.block_diag(*(stx.dense(jnp.asarray(part)) for part in local))
    )
    return (
        stx.block([[stx.dense(jnp.asarray(shared)), parts]]),
        np.column_stack((shared, block_diag(*local))),
        jnp.asarray(rhs),
    )


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("stacked", [False, True])
def test_coupled_qr_eliminates_local_columns(complex_values, stacked):
    a, matrix, rhs = _coupled_design(complex_values, stacked)
    query = stx.lstsq(a, rhs)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=60))
    assert "lstsq_coupled_qr" in plan.explain(brief=True)
    assert "form_matrix" not in plan.explain(brief=True)
    direct_query = stx.lstsq(stx.dense(jnp.asarray(matrix), stx.full_column_rank), rhs)
    direct_plan = stx.plan(direct_query)
    assert "qr" in direct_plan.explain(brief=True)
    assert plan._program.work.flops < direct_plan._program.work.flops
    assert plan._program.work.memory < direct_plan._program.work.memory
    fit = plan(query, return_result=True)
    direct = direct_plan(direct_query, return_result=True)
    np.testing.assert_allclose(fit.unwrap(), direct.unwrap(), rtol=6e-8, atol=1e-6)
    residual = matrix @ fit.value - rhs
    expected_residual = matrix @ direct.value - rhs
    np.testing.assert_allclose(residual, expected_residual, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(matrix.conj().T @ residual, 0, atol=2e-8)
    assert np.max(fit.diagnostics.backward_error) < 1e-12


@pytest.mark.parametrize("deficient", ["local", "shared"])
def test_coupled_qr_refuses_unresolved_rank(deficient):
    a, _, rhs = _coupled_design(True, True, deficient)
    fit = stx.compute(
        stx.lstsq(a, rhs), rules=RULES, limits=stx.Limits(form=60), return_result=True
    )
    np.testing.assert_array_equal(fit.status, stx.Status.UNRESOLVED)
    assert np.isnan(fit.value).all()


def test_tensor_train_vector_uses_the_existing_tensor_train_operator():
    first = jnp.arange(6.0).reshape(1, 3, 2)
    last = jnp.arange(4.0).reshape(2, 2, 1)
    column = stx.tensor_train_vector((first, last))
    assert isinstance(column, TensorTrain)
    assert column.shape == (6, 1)
    np.testing.assert_allclose(
        stx.compute(column @ jnp.ones(1), return_result=True).unwrap(),
        (first[0] @ last[..., 0]).reshape(-1),
    )


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_block_least_squares_matches_dense_reference():
    blocks = np.array([[[1.0], [2.0]], [[3.0], [-1.0]]])
    matrix = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, -1.0]])
    operator = stx.direct_sum(
        lambda block: stx.dense(block, stx.full_column_rank), jnp.asarray(blocks)
    )
    rhs = jnp.arange(1.0, 5.0)
    query = stx.lstsq(operator, rhs)
    plan = stx.plan(query, limits=stx.Limits(form=2))
    assert "lstsq_stack" in plan.explain()
    np.testing.assert_allclose(
        plan(query, return_result=True).unwrap(),
        np.linalg.lstsq(matrix, rhs, rcond=None)[0],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    *representative_cases(("stacked", [False, True]), ("complex_values", [False, True]))
)
def test_coupled_qr_eliminates_local_columns_smoke(complex_values, stacked):
    test_coupled_qr_eliminates_local_columns(complex_values, stacked)


@pytest.mark.parametrize(
    *representative_cases(("method", [None, stx.CG(rtol=1e-12, max_iterations=16)]))
)
def test_perturb_and_map_uses_the_same_key_and_original_precision_smoke(method):
    test_perturb_and_map_uses_the_same_key_and_original_precision(method)


@pytest.mark.parametrize(*representative_cases(("complex_values", [False, True])))
def test_stack_lstsq_matches_dense_with_a_local_formation_limit_smoke(complex_values):
    test_stack_lstsq_matches_dense_with_a_local_formation_limit(complex_values)
