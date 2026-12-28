"""Rule-local decisions at the dense entry boundary."""

import copy
import pickle

import numpy as np
import pytest

import structax as stx
from structax import factor_updates
from structax.calculus.cancellation import _axis_values
from structax.calculus.symmetry import _may_form
from structax.distributions.conditioning import _precision_root_lengths
from structax.families.dense.factor_updates import _budget
from structax.families.low_rank.lowrank import _stacked_r
from structax.families.semiseparable.algorithms import DiagonalLowRank, _expansion_fits, _full_steps
from structax.generic.scalar import logdet_ratio
from structax.ir import Builder, Value
from structax.ir.trace import FormationRefusal, can_form_dense, form_dense
from structax.queries import Apply, Eigenvalues


def _check_round_trips(exc):
    for restored in (copy.copy(exc), pickle.loads(pickle.dumps(exc))):
        assert type(restored) is type(exc)
        assert restored.entries == exc.entries
        assert restored.limit == exc.limit
        assert restored.reason == exc.reason
        assert str(restored) == str(exc)


def test_dense_formation_uses_active_limit_and_integer_entry_counts():
    with stx.use_backend("numpy"), Builder(dense_entry_limit=1200):
        form_dense((12, 10, 10))
        form_dense((0, 2000))
        with pytest.raises(FormationRefusal) as refused:
            form_dense((np.int64(2**32), np.int64(2**32)))
        assert refused.value.entries == 2**64
        assert refused.value.limit == 1200
        assert str(refused.value) == (
            "forming the matrix needs 18,446,744,073,709,551,616 entries; "
            "Limits.max_dense_entries is 1,200"
        )
        _check_round_trips(refused.value)
        with Builder(limits=stx.Limits(max_dense_entries=0)):
            with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries is 0"):
                form_dense((1, 1))
        form_dense((1200,))


def test_banded_qr_refusal_survives_copy_and_pickle():
    with stx.use_backend("numpy"):
        r = stx.banded((np.ones(3), np.ones(2)), (0, 1))
        qr = stx.orthonormal(np.eye(3)) @ r
        with pytest.raises(FormationRefusal) as refused:
            factor_updates.update_qr(
                qr, np.ones(3), np.ones(3), limits=stx.Limits(max_dense_entries=0)
            )
    exc = refused.value
    assert (exc.entries, exc.limit) == (9, 0)
    assert exc.reason == str(exc) == "The factor update exceeds Limits.max_dense_entries"
    _check_round_trips(exc)


def test_explicit_only_probe_ignores_the_effective_budget():
    with stx.use_backend("numpy"), Builder(dense_entry_limit=1):
        assert can_form_dense((2, 2), explicit_only=True)
        assert not can_form_dense((2, 2), explicit_only=False)
        with Builder(limits=stx.Limits(max_dense_entries=1)):
            assert not can_form_dense((2, 2), explicit_only=True)


@pytest.mark.parametrize(
    "limit, query, compare", [(None, Apply, True), (8, Apply, False), (9, Eigenvalues, True)]
)
def test_optional_comparisons_keep_their_fallbacks(limit, query, compare):
    column = Value((3,), np.dtype(float))
    with (
        stx.use_backend("numpy"),
        Builder((column,), limits=stx.Limits(max_dense_entries=limit)) as builder,
    ):
        a = stx.circulant(column, stx.hermitian)
        assert _may_form(a) is compare
        assert _may_form(stx.dense(np.eye(3)))
        _axis_values([a, a], separated=False, symmetric=False)
        assert len(builder.holes) == (2 if query is Apply else 1)
        assert all(isinstance(hole[0], query) for hole in builder.holes)


def test_transition_expansion_checks_the_whole_stack():
    diagonal = Value((3, 2), np.dtype(float))
    factor = Value((3, 2, 1), np.dtype(float))
    transitions = DiagonalLowRank(diagonal, factor, factor)
    with stx.use_backend("numpy"):
        with Builder((diagonal, factor), limits=stx.Limits(max_dense_entries=11)):
            assert not _expansion_fits(transitions)
            with pytest.raises(stx.Unsupported) as refused:
                _full_steps(transitions, 4, 2, diagonal, diagonal.dtype)
            assert str(refused.value) == "expanded transitions exceed Limits.max_dense_entries"
            with pytest.raises(FormationRefusal) as formed:
                _full_steps(transitions, 4, 2, diagonal, diagonal.dtype)
            assert (formed.value.entries, formed.value.limit) == (12, 11)
            assert str(formed.value) == "expanded transitions exceed Limits.max_dense_entries"
        with Builder((diagonal, factor), limits=stx.Limits(max_dense_entries=12)):
            assert _expansion_fits(transitions)
            assert (
                _full_steps(transitions, 4, 2, diagonal, diagonal.dtype).shape == transitions.shape
            )


def test_factor_workspace_preserves_eager_budget_and_reason():
    options = dict(flops=0, memory=0, formed=(3, 3), inputs=(np.eye(3),))
    _budget(stx.Limits(), **options)
    _budget(stx.Limits(max_dense_entries=9), **options)
    with pytest.raises(stx.Unsupported) as refused:
        _budget(stx.Limits(max_dense_entries=8), **options)
    assert str(refused.value) == "The factor update exceeds Limits.max_dense_entries"


@pytest.mark.parametrize("rank", [1, 3])
def test_stacked_qr_direct_trace_checks_limit_before_branch(rank):
    """Failing control: both narrow (rank=1) and wide (rank=3) panels check form_dense((n, n))."""
    n = 8
    upper = Value((rank, n), np.dtype(float))
    diagonal_root = Value((n,), np.dtype(float))
    with stx.use_backend("numpy"):
        with Builder((upper, diagonal_root), dense_entry_limit=63):
            with pytest.raises(FormationRefusal) as refused:
                _stacked_r(upper, diagonal_root)
            assert (refused.value.entries, refused.value.limit) == (64, 63)
            assert str(refused.value) == "the triangular QR root exceeds Limits.max_dense_entries"
        with Builder((upper, diagonal_root), dense_entry_limit=64):
            result = _stacked_r(upper, diagonal_root)
            assert result.shape == (n, n)


def test_conditioning_precision_root_lengths_cap_and_eager_fallback():
    """Failing control: 2x2 dense covariance respects cap=3 fallback, cap=4 direct, and None."""
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    expected = np.sqrt(np.diag(np.linalg.inv(matrix)))
    with stx.use_backend("numpy"):
        cov = stx.dense(matrix, stx.positive_definite)

        capped = stx.distributions.Gaussian.from_covariance(
            stx.identity(2), limits=stx.Limits(max_dense_entries=3)
        )
        assert _precision_root_lengths(capped, cov) is None

        allowed = stx.distributions.Gaussian.from_covariance(
            stx.identity(2), limits=stx.Limits(max_dense_entries=4)
        )
        direct = _precision_root_lengths(allowed, cov)
        assert direct is not None
        np.testing.assert_allclose(direct.value, expected, rtol=1e-12, atol=1e-12)

        # Eager default (limit=None) with NO active Builder must not raise.
        eager_state = stx.distributions.Gaussian.from_covariance(stx.identity(2))
        eager = _precision_root_lengths(eager_state, cov)
        assert eager is not None
        np.testing.assert_allclose(eager.value, expected, rtol=1e-12, atol=1e-12)


def test_logdet_ratio_uses_formation_refusal():
    d = Value((5,), np.dtype(float))
    u = Value((5, 3), np.dtype(float))
    with stx.use_backend("numpy"):
        base = stx.diag(d, stx.positive_definite)
        query = stx.logdet(base + stx.low_rank(u)) - stx.logdet(base)
        with Builder((d, u), dense_entry_limit=8):
            with pytest.raises(FormationRefusal) as refused:
                logdet_ratio.invoke(query, ())
            assert (refused.value.entries, refused.value.limit) == (9, 8)
            assert str(refused.value) == "the determinant ratio core exceeds the formation limit"
        with Builder((d, u), dense_entry_limit=9):
            result = logdet_ratio.invoke(query, ())
            assert result.shape == ()


@pytest.mark.parametrize("rank", [2, 3])
def test_unsquared_low_rank_solve_enforces_capacitance_limit(rank):
    """Public plan control: stability='unsquared' refuses max_dense_entries < r**2
    and accepts max_dense_entries == r**2 for diag(d) + U @ U.T."""
    rng = np.random.default_rng(7)
    n = 10
    d = np.arange(1.0, n + 1.0)
    u = rng.normal(size=(n, rank))
    b = np.ones(n)
    expected = np.linalg.solve(np.diag(d) + u @ u.T, b)
    with stx.use_backend("numpy"):
        op = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        query = stx.solve(op, b)
        with pytest.raises(stx.PlanningError):
            stx.plan(
                query,
                limits=stx.Limits(stability="unsquared", max_dense_entries=rank * rank - 1),
            )
        plan = stx.plan(
            query,
            limits=stx.Limits(stability="unsquared", max_dense_entries=rank * rank),
        )
        np.testing.assert_allclose(plan(query), expected, rtol=1e-11, atol=1e-11)
