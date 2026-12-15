"""Bound search for positive definite block grids with shared transpose inputs."""

import numpy as np
import pytest

import structax as stx


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("cap", [None, 4096])
@pytest.mark.parametrize("full", [False, True], ids=["tridiagonal", "full"])
@pytest.mark.parametrize("operation", ["diagonal", "solve", "logdet", "logabsdet", "slogdet"])
def test_block_grid_planning(backend, cap, full, operation):
    pd = stx.positive_definite
    blocks = [np.array([[d, 0.5], [0.5, d + 1]]) for d in (4.0, 5.0, 6.0)]
    a, b, c = (stx.dense(backend.array(part), pd) for part in blocks)
    x = np.array([[0.2, -0.3], [0.4, 0.1]])
    y = np.array([[0.3, 0.1], [-0.2, 0.5]])
    z = np.array([[-0.1, 0.2], [0.3, 0.4]]) if full else np.zeros_like(x)
    o, u = stx.dense(backend.array(x)), stx.dense(backend.array(y))
    v = stx.dense(backend.array(z)) if full else None
    grid = stx.block([[a, o.T, v.T if full else None], [o, b, u.T], [v, u, c]])
    matrix = stx.assume(grid, pd)
    reference = np.block([[blocks[0], x.T, z.T], [x, blocks[1], y.T], [z, y, blocks[2]]])
    rhs = np.arange(1.0, 7.0)
    signed = np.linalg.slogdet(reference)
    query, expected = {
        "logdet": (stx.logdet(matrix), signed[1]),
        "logabsdet": (stx.logabsdet(matrix), signed[1]),
        "slogdet": (stx.slogdet(matrix), signed),
        "diagonal": (stx.diagonal(stx.inv(matrix)), np.diag(np.linalg.inv(reference))),
        "solve": (stx.solve(matrix, backend.array(rhs)), np.linalg.solve(reference, rhs)),
    }[operation]
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=cap))
    assert len(plan._graph.candidates) < 1200
    result = plan.results(query)
    assert result.ok, plan.explain()
    np.testing.assert_allclose(result.value, expected, rtol=1e-10, atol=1e-12)
