"""Readout allowances belong to a goal or rewrite, even during expansion."""

import numpy as np
import pytest

import structax as stx
from structax.ir import Value, ask
from structax.ir.trace import current
from structax.operators import Diagonal, Product
from structax.planner.goals import answer_call
from structax.planner.saturate import saturate
from structax.planner.search import SearchPolicy, _Search, split_guards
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
        policy=SearchPolicy(verify_residuals=False, defer_rewrites=True),
        shared=discover((root,)),
        dense_entry_limit=3,
    )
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


def test_search_fields_and_attempt_inputs_are_fixed(readouts):
    from dataclasses import FrozenInstanceError

    engine = _engine(readouts[0])
    with pytest.raises(AttributeError):
        engine.stray = []
    with pytest.raises(AttributeError):
        engine.defer_rewrites = False
    with pytest.raises(FrozenInstanceError):
        engine.policy.defer_rewrites = False
    with pytest.raises(FrozenInstanceError):
        engine.shared.values = frozenset()
    assert isinstance(engine.shared.values, frozenset)


def test_formation_scopes_share_rewrite_charges_but_trials_fork(readouts):
    engine = _engine(readouts[0])
    parent = engine.state
    scoped = engine._with_budget(engine.budget.allowing(9))
    assert scoped is not engine and scoped.state is parent
    assert scoped.dense_entry_limit == 9 and engine.dense_entry_limit == 3
    scoped.state.charge_rewrite(None)
    assert parent.rewrite_budget == engine.limits.search_budget - 1

    trial = scoped._branch()
    assert trial.policy is engine.policy and trial.shared is engine.shared
    assert trial.state is not parent and trial.state.egraph is not parent.egraph
    trial._with_budget(engine.budget).state.charge_rewrite(None)
    assert trial.state.rewrite_budget == engine.limits.search_budget - 2
    assert parent.rewrite_budget == engine.limits.search_budget - 1


def test_missing_column_loop_retries_with_fresh_expansion(monkeypatch):
    from structax.planner.search import search
    from structax.planner.structure import separate_inputs

    attempts = []
    init = _Search.__init__

    def record(engine, *args, **kwargs):
        init(engine, *args, **kwargs)
        attempts.append(engine)

    monkeypatch.setattr(_Search, "__init__", record)
    with stx.use_backend("numpy"):
        values = np.arange(2.0, 7.0)
        operator = stx.linear(
            lambda x, d: d * x, (5, 5), values.dtype, stx.positive_definite, inputs=(values,)
        )
        layout, _ = separate_inputs(stx.diagonal(operator))
        graph = search(
            layout, stx.api.default_rules, stx.Limits(max_column_loops=0), verify_residuals=False
        )

    deferred, expanded = attempts
    assert deferred.policy.defer_rewrites and deferred.policy.prune_column_loops
    assert not expanded.policy.defer_rewrites and not expanded.policy.prune_column_loops
    assert expanded.shared is deferred.shared
    assert expanded.state.egraph is not deferred.state.egraph
    assert graph.operator_egraph is expanded.state.egraph
    (root,) = graph.roots
    assert not deferred.state.candidates[root[0]]
    assert graph.candidates[root[0]]
