"""Formation limits distinguish structured workspaces from dense coefficients."""

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.ir import Builder, Value, ask
from structax.operators import Diagonal
from structax.planner.formation import forms_coefficient
from structax.queries import Apply, DiagonalEntries
from structax.rules import Rules, reduction

ZERO = stx.Limits(max_dense_entries=0)


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def test_block_diagonal_weights_in_banded_product():
    eye = np.eye(2)
    transition = stx.structures.block_bidiagonal(
        np.tile(eye, (3, 1, 1)), np.tile(-0.2 * eye, (2, 1, 1))
    )
    weights = stx.block_diag(*(stx.diag(np.arange(2.0) + i + 1) for i in range(3)))
    precision = stx.assume(
        transition.T @ weights @ transition + stx.identity(6), stx.positive_definite
    )
    query = stx.solve(precision, np.ones(6))
    plan = stx.plan(query, limits=ZERO)
    assert "block_tridiagonal_cholesky" in {rule.name for rule in plan.rules_used}
    lower = np.eye(6) - 0.2 * np.eye(6, k=-2)
    expected = lower.T @ np.diag([1, 2, 2, 3, 3, 4]) @ lower + np.eye(6)
    np.testing.assert_allclose(plan(query), np.linalg.solve(expected, np.ones(6)))


def test_inverse_trace_pullback_rank_axis_reuses_symbol():
    # The inverse trace pullback for a shifted circulant with an update
    # multiplies U by a rank-space solve. The inner slot name can coincide
    # with the outer order even though the two dimensions are different.
    n, rank = k.Poly.symbol("$2.0", 12), k.Poly.symbol("$2.0", 3)
    u = Value((n, rank), np.dtype("float64"))
    with Builder((u,)) as builder:
        update = stx.low_rank(u)
        scaled = u @ k.eye(n=rank, dtype=u.dtype)
        assert not forms_coefficient(update, builder.body, (), 36)
        _ = scaled @ u.T
        assert forms_coefficient(update, builder.body, (), 36)


def _stencil(n, shift):
    return stx.structures.reflective_tridiagonal(n, diagonal=shift, off_diagonal=-0.2)


def test_reflective_kronecker_sum_sample():
    a = stx.kron_sum(_stencil(2, 2.0), _stencil(3, 3.0)) + 0.7 * stx.identity(6)
    query = stx.sample(stx.assume(a, stx.positive_definite), key=np.array(5), num_samples=3)
    result = stx.results(query, limits=ZERO)
    assert result.ok and result.value.shape == (6, 3)


def test_reflective_kronecker_solve():
    a = stx.kron(_stencil(3, 2.0), _stencil(4, 4.0))
    b = stx.kron(_stencil(3, 3.0), _stencil(4, 5.0))
    operator = a + 0.4 * b + 0.7 * stx.identity(12)
    rhs = np.arange(12.0)
    x = stx.compute(stx.solve(operator, rhs), limits=ZERO)
    np.testing.assert_allclose(operator.matvec(x), rhs, atol=1e-12)


def test_block_column_unfolds_into_kronecker_rhs():
    @reduction(DiagonalEntries)
    def entries(a: Diagonal, offset):
        d, n = a.values, a.shape[0]

        def column(j):
            unit = k.one_hot(j * int(n), n=2 * n * n, dtype=d.dtype)
            block = unit[: n * n].reshape((n, n))
            return k.sum(d[:, None] * block)

        return k.map(column, k.arange(d, n=n), count=n)

    d = np.arange(1.0, 4.0)
    query = stx.diagonal(stx.diag(d))
    np.testing.assert_array_equal(stx.compute(query, rules=Rules((entries,)), limits=ZERO), d)


@pytest.mark.parametrize("flops", [None, 0])
def test_cross_answer_formation_remedy_respects_other_limits(flops):
    @reduction(DiagonalEntries)
    def entries(a: Diagonal, offset):
        return a.values

    @reduction(Apply)
    def action(a: Diagonal, vector):
        i = k.arange(a.values, n=a.shape[0])
        return k.where(k.eq(i[:, None], i), ask(stx.diagonal(a)), 0.0) @ vector

    rules = Rules((entries, action))
    query = stx.apply(stx.diag(np.arange(4.0)), np.ones(4))
    with pytest.raises(stx.PlanningError, match="16 entries") as caught:
        stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=1, max_flops=flops))
    error = caught.value
    assert error.query != "plan"
    if flops is None:
        assert error.details()["required_limits"] == {"max_dense_entries": 16}
        assert "limits=stx.Limits(max_dense_entries=16)" in error.options
    else:
        assert not error.options
