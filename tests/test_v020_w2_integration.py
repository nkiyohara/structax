"""End-to-end integration tests for Wave 2 Batch A public APIs and planner hooks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.backends import use_backend


def test_top_level_wave2_batch_a_exports():
    for name in (
        "positive",
        "PositiveScalar",
        "cond",
        "rcond",
        "status",
        "ok",
        "save_plan",
        "load_plan",
        "BiCGSTAB",
        "Chebyshev",
        "FlexibleCG",
        "FlexibleGMRES",
        "BlockCG",
        "BlockGMRES",
        "block_jacobi_preconditioner",
        "kronecker_nearest_preconditioner",
        "ic0_preconditioner",
        "randomized_svd_operator",
        "nystrom_operator",
        "interpolative_decomposition",
        "cur_decomposition",
    ):
        assert hasattr(sx, name), name
        assert name in sx.__all__, name


def test_plan_disk_cache_roundtrip_without_search(tmp_path, monkeypatch):
    a = sx.dense(np.array([[4.0, 0.5], [0.5, 3.0]]), sx.positive_definite)
    b = np.array([1.0, 2.0])
    query = sx.solve(a, b)
    with use_backend("numpy"):
        first = sx.plan(query, cache=tmp_path)
        expected = first(query)
        monkeypatch.setattr(
            "structax.api.search",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should load from cache")),
        )
        second = sx.plan(query, cache=tmp_path)
        actual = second(query)
    assert expected.ok and actual.ok
    np.testing.assert_allclose(actual.value, expected.value, atol=1e-14)
    assert any(tmp_path.glob("*.json"))


def test_plan_compile_jax_and_numpy():
    a_np = np.array([[4.0, 0.5], [0.5, 3.0]])
    b_np = np.array([1.0, 2.0])
    with use_backend("numpy"):
        q = sx.solve(sx.dense(a_np, sx.positive_definite), b_np)
        compiled = sx.plan(q).compile()
        res = compiled(q)
        assert res.ok
        np.testing.assert_allclose(res.value, np.linalg.solve(a_np, b_np))

    with jax.enable_x64(), use_backend("jax"):
        q = sx.solve(sx.dense(jnp.asarray(a_np), sx.positive_definite), jnp.asarray(b_np))
        compiled = sx.plan(q).compile()
        res = compiled(q)
        assert res.ok
        np.testing.assert_allclose(res.value, np.linalg.solve(a_np, b_np))


def test_solve_exposes_residual_norm_and_rhs_norm_diagnostics():
    a = np.array([[5.0, 1.0], [1.0, 4.0]])
    b = np.array([3.0, -2.0])
    with use_backend("numpy"):
        res = sx.compute(sx.solve(sx.dense(a, sx.positive_definite), b))
    assert res.ok
    assert np.isfinite(res.diagnostics.backward_error)
    assert np.isfinite(res.diagnostics.residual_norm)
    assert np.isclose(res.diagnostics.rhs_norm, np.linalg.norm(b))
    assert res.diagnostics.residual_norm <= 1e-12


@pytest.mark.parametrize(
    "precond", [sx.Nystrom(rank=4, key=jax.random.key(0)), sx.PivotedCholesky(rank=4)]
)
def test_gmres_accepts_nystrom_and_pivoted_cholesky_end_to_end(precond):
    rng = np.random.default_rng(7)
    u = rng.standard_normal((12, 3))
    mat = u @ u.T + 0.5 * np.eye(12)
    b = rng.standard_normal(12)
    with jax.enable_x64(), use_backend("jax"):
        op = sx.low_rank(jnp.asarray(u)) + 0.5 * sx.identity(12)
        q = sx.solve(op, jnp.asarray(b), method=sx.GMRES(preconditioner=precond, rtol=1e-10))
        res = sx.compute(q, limits=sx.Limits(form=48))
    assert res.ok
    np.testing.assert_allclose(res.value, np.linalg.solve(mat, b), rtol=1e-9, atol=1e-9)
