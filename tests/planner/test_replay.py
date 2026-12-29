"""Checkpoint validation retraces selected rules with the search policy."""

import numpy as np
import pytest

import structax as stx
from structax.families.sparse.direct import static_sparse
from structax.planner.replay import Replay
from structax.serialization import load_plan, save_plan


def test_replay_owns_only_declared_fields():
    with stx.use_backend("numpy"):
        a = stx.diag(np.array([2.0, 3.0]))
        plan = stx.plan((a @ np.ones(2), a @ np.zeros(2)), verify_residuals=False)
        graph = plan._graph
        replay = Replay(graph)
        with pytest.raises(AttributeError):
            replay.stray = []
        assert not replay.policy.verify_residuals and replay.policy.defer_rewrites
        assert replay.shared.values == frozenset({graph.inputs[0]})


def test_sparse_solve_checkpoint_replays(tmp_path):
    with stx.use_backend("numpy"):
        a = static_sparse(np.array([2.0, 1.0, 3.0]), (0, 1, 1), (0, 0, 1), (2, 2))
        query = stx.solve(a, np.array([4.0, 5.0]))
        path = tmp_path / "sparse.json"
        save_plan(stx.plan(query, limits=stx.Limits(max_dense_entries=0)), path)
        result = load_plan(path).results(query)
        assert result.ok
        np.testing.assert_allclose(result.value, [2.0, 1.0])


def test_packed_columns_checkpoint_replays(tmp_path):
    with stx.use_backend("numpy"):
        a = stx.dense(np.eye(9) + 0.1, stx.positive_definite)
        b = stx.dense(np.eye(8) + 0.2, stx.positive_definite)
        # The update and the right-hand side share the shifted grid solve.
        update = stx.low_rank(np.arange(72.0).reshape(72, 1) / 72)
        matrix = stx.kron(a, b) + 0.25 * stx.identity(72) + update
        queries = stx.solve(matrix, np.ones(72)), stx.logdet(matrix)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=81))
        assert plan._program.independent is not None
        path = tmp_path / "packed.json"
        save_plan(plan, path)
        restored = load_plan(path)
        assert restored._program.independent is not None
        for actual, expected in zip(restored(queries), plan(queries), strict=True):
            np.testing.assert_array_equal(actual, expected)
