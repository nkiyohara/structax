"""Bound search and preserve independent entries in positive definite block grids."""

import numpy as np
import pytest

import structax as stx
from structax.generic.identities import eliminate_block
from structax.ir import Builder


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


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("operation", ["solve", "logabsdet", "diagonal"])
def test_nested_arrowhead(backend, operation):
    pd = stx.positive_definite
    head = np.diag([4.0, 5.0, 6.0])
    links = np.random.default_rng(123).normal(scale=0.05, size=(3, 60))
    tail = np.linspace(1.0, 3.0, 60)
    a = stx.dense(backend.array(head), pd)
    b, c = (stx.dense(backend.array(x)) for x in np.split(links, 2, axis=1))
    d, e = (stx.diag(backend.array(x), pd) for x in np.split(tail, 2))
    trailing = stx.block([[d, None], [None, e]])
    grid = stx.block([[a, stx.block([[b, c]])], [stx.block([[b.T], [c.T]]), trailing]])
    matrix = stx.assume(grid, pd)
    # Both pivot orders must remain available when the trailing solve is diagonal.
    with Builder():
        assert len(tuple(eliminate_block.body(matrix))) == 2

    reference = np.block([[head, links], [links.T, np.diag(tail)]])
    rhs = np.arange(1.0, 64.0)
    query, expected = {
        "solve": (stx.solve(matrix, backend.array(rhs)), np.linalg.solve(reference, rhs)),
        "logabsdet": (stx.logabsdet(matrix), np.linalg.slogdet(reference)[1]),
        "diagonal": (stx.diagonal(stx.inv(matrix)), np.diag(np.linalg.inv(reference))),
    }[operation]
    plan = stx.plan(query)
    goals = len(plan._graph.candidates)
    assert goals < 2000
    np.testing.assert_allclose(plan.results(query).unwrap(), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("operation", ["logabsdet", "slogdet"])
@pytest.mark.parametrize("singular", [False, True], ids=["mismatch", "exact-null"])
def test_independent_blocks(backend, operation, singular):
    reference = np.kron([[4.0, -1, 0.5], [1, 5, 1], [0.5, 1, 6]], np.eye(2))
    if singular:
        # The first column is twice the third. Cholesky can round the zero pivot up.
        reference = np.diag([2.0, 3.0, 0.5, 4.0, 5.0, 6.0])
        reference[0, 2] = reference[2, 0] = 1.0
    rows = [
        [stx.dense(backend.array(part.copy())) for part in np.split(strip, 3, axis=1)]
        for strip in np.split(reference, 3)
    ]
    matrix = stx.assume(stx.block(rows), stx.positive_definite)
    query = stx.logabsdet(matrix) if operation == "logabsdet" else stx.slogdet(matrix)
    result = stx.results(query, limits=stx.Limits(max_dense_entries=4096))
    if singular:
        assert result.status == stx.Status.UNRESOLVED
    else:
        signed = np.linalg.slogdet(reference)
        expected = signed[1] if operation == "logabsdet" else signed
        np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-12)
