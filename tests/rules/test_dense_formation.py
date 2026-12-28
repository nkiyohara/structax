"""Rule-local decisions at the dense entry boundary."""

import numpy as np
import pytest

import structax as stx
from structax.calculus.cancellation import _axis_values
from structax.calculus.symmetry import _may_form
from structax.families.dense.factor_updates import _budget
from structax.families.semiseparable.algorithms import DiagonalLowRank, _expansion_fits, _full_steps
from structax.ir import Builder, Value
from structax.ir.trace import FormationRefusal, form_dense
from structax.queries import Apply, Eigenvalues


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
        with Builder(limits=stx.Limits(max_dense_entries=0)):
            with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries is 0"):
                form_dense((1, 1))
        form_dense((1200,))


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
