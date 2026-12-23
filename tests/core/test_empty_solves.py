import numpy as np
import pytest

import structax as stx


@pytest.mark.parametrize("adjoint", [False, True])
def test_empty_triangular_solve(adjoint):
    a = stx.triangular(np.empty((0, 0)), lower=True)
    result = stx.results(stx.solve(a.H if adjoint else a, np.empty((0, 2))))
    assert result.ok
    assert result.value.shape == (0, 2)


def test_empty_cg_solve_with_automatic_preconditioner():
    a = stx.diag(np.empty(0), stx.positive_definite)
    result = stx.results(stx.solve(a, np.empty(0), method=stx.methods.CG(preconditioner="auto")))
    assert result.ok
    assert result.value.shape == (0,)


def test_rank_zero_update_leaves_diagonal_solve_and_logdet_unchanged():
    diagonal = np.array([1.0, 2.0, 3.0])
    operator = stx.diag(diagonal, stx.positive_definite) + stx.low_rank(np.empty((3, 0)))
    solved, logdet = stx.results((stx.solve(operator, np.ones(3)), stx.logdet(operator)))
    assert solved.ok and logdet.ok
    np.testing.assert_allclose(solved.value, 1 / diagonal)
    np.testing.assert_allclose(logdet.value, np.log(diagonal).sum())
