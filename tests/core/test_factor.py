"""Retained positive-definite factors serve subsequent queries."""

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.backends import by_name
from structax.backends.table import KernelTable


def test_factor_cache_tracks_the_selected_kernel_table(monkeypatch):
    backend = by_name("numpy")
    original = backend.kernels
    calls = []

    def cholesky(*args, **kwargs):
        calls.append("cholesky")
        return original["cholesky"](*args, **kwargs)

    with stx.use_backend("numpy"), stx.api.record_plans() as recorded:
        op = stx.dense(np.array([[4.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
        assert stx.factor(op).ok
        updated = KernelTable(backend, {**original, "cholesky": cholesky})
        monkeypatch.setattr(backend, "kernels", updated)
        assert stx.factor(op).ok
        assert stx.factor(op).ok
    first, second, third = recorded.calls
    assert first.plan is not second.plan
    assert second.plan is third.plan
    assert calls == ["cholesky", "cholesky"]


def test_default_positive_definite_factor_serves_later_queries():
    matrix = np.array([[4.0, 1.0], [1.0, 2.0]])
    p = stx.dense(jnp.asarray(matrix), stx.positive_definite)
    f = stx.factor(p)
    inverse = stx.inv(f)
    rhs = jnp.array([1.0, 3.0])
    key = jax.random.key(0)
    queries = stx.solve(f, rhs), stx.logdet(f), stx.diagonal(inverse), stx.sample(inverse, key)
    plan = stx.plan(queries, rules=stx.api.default_rules, limits=stx.Limits(max_dense_entries=0))
    assert all(ins.op not in {"cholesky", "lu", "eigh"} for ins in plan._program.body)
    solved, determinant, diagonal, sampled = (result.unwrap() for result in plan.results(queries))
    np.testing.assert_allclose(solved, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(determinant, np.linalg.slogdet(matrix)[1])
    np.testing.assert_allclose(diagonal, np.diag(np.linalg.inv(matrix)))
    np.testing.assert_allclose(
        sampled,
        np.linalg.solve(np.linalg.cholesky(matrix).T, jax.random.normal(key, (2,), rhs.dtype)),
    )
