"""Readout allowances belong to a goal or rewrite, even during expansion."""

import numpy as np
import pytest

import structax as stx
from structax.ir import Value, ask
from structax.ir.trace import current
from structax.operators import Diagonal, Product
from structax.planner.goals import answer_call
from structax.planner.saturate import saturate
from structax.planner.search import _Search, split_guards
from structax.planner.share import discover
from structax.queries import DenseEntries
from structax.rules import Rules, reduction, rewrite


@pytest.fixture
def readouts():
    with stx.use_backend("numpy"):
        slot = Value((3,), np.dtype("float64"))
        diagonal = stx.diag(slot)
        yield stx.linalg.dense_entries(Product((diagonal,))), stx.linalg.dense_entries(diagonal)


def _engine(readout, *rules):
    root = answer_call(readout, "numpy")
    engine = _Search(
        Rules(rules),
        stx.Limits(),
        root[1],
        "numpy",
        set(),
        np.dtype("float64"),
        verify_residuals=False,
        dense_entry_limit=3,
    )
    engine.shared = discover((root,))
    with engine.builder(engine.inputs):
        saturate(engine, (readout,), split_guards)
    return engine


def test_recursive_readout_does_not_inherit_parent_allowance(readouts):
    parent, child = readouts
    seen = []

    @reduction(DenseEntries)
    def delegate(a: Product):
        seen.append((current().dense_entry_limit, engine.builder().dense_entry_limit))
        return ask(stx.linalg.dense_entries(a.factors[0]))

    @reduction(DenseEntries)
    def form(a: Diagonal):
        seen.append((current().dense_entry_limit, engine.builder().dense_entry_limit))
        return stx.kernels.diag(a.values)

    engine = _engine(parent, delegate, form)
    with engine.builder(engine.inputs):
        assert not engine.expand(answer_call(parent, "numpy")[0])
    (refusal,) = engine.state.refusals[answer_call(child, "numpy")[0]]
    assert refusal.entries == 9 and "max_dense_entries is 3" in refusal.reason
    assert seen == [(9, 3), (3, 3)]


@pytest.mark.parametrize("interrupt", [False, True])
def test_rewritten_readout_keeps_outer_budget_during_trial(readouts, interrupt):
    delegated, requested = readouts
    seen = []

    @rewrite(equivalent_when=lambda _: False)
    def unwrap(a: Product):
        yield a.factors[0]

    @reduction(DenseEntries)
    def form(a: Diagonal):
        seen.append((current().dense_entry_limit, engine.builder().dense_entry_limit))
        if interrupt:
            raise RuntimeError("interrupted during readout")
        return stx.kernels.diag(a.values)

    engine = _engine(requested, unwrap, form)
    goal, _ = answer_call(delegated, "numpy")
    with engine.builder(engine.inputs):
        if interrupt:
            with pytest.raises(RuntimeError, match="interrupted during readout"):
                engine.expand(goal)
            assert goal not in engine.state.active
            assert goal not in engine.state.candidates
        else:
            (candidate,) = engine.expand(goal)
            assert candidate.rule is form
            assert [step.rule for step in candidate.rewrites] == [unwrap]
    assert engine.builder().dense_entry_limit == 3
    assert seen == [(9, 3)]


def test_rewritten_choices_share_refusals_and_readout_allowance(readouts):
    delegated, requested = readouts

    @rewrite(equivalent_when=lambda _: False)
    def unwrap(a: Product):
        yield a.factors[0]

    @reduction(DenseEntries, choices=lambda a: ((("unavailable", a), False), (("stored", a), True)))
    def form(a: Diagonal, *, choice):
        assert current().dense_entry_limit == 9
        if not choice:
            raise stx.Unsupported("missing representation")
        return stx.kernels.diag(a.values)

    engine = _engine(requested, unwrap, form)
    goal, _ = answer_call(delegated, "numpy")
    with engine.builder(engine.inputs):
        (candidate,) = engine.expand(goal)
    (refusal,) = engine.state.refusals[goal]
    assert refusal.reason == "missing representation"
    assert refusal.choice_label[0] == "unavailable"
    assert candidate.choice_label[0] == "stored"
    assert engine.builder().dense_entry_limit == 3
