"""Service behavior for structured and tensor contraction goals."""

import re
from dataclasses import replace

import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.algebra import TensorNetwork, TensorNode
from structax.api import Plan, clear_plan_caches
from structax.egraph import OperatorEGraph
from structax.ir import guard, verify_promise
from structax.operators import Diagonal, Guarded, guard_operator
from structax.planner import report
from structax.planner.diagnose import planning_error
from structax.planner.goals import GoalGraph, operand
from structax.queries import TensorEntries
from structax.rules import (
    Pullback,
    Rules,
    equivalence,
    factorization,
    pullback,
    reduction,
    tangent,
)
from structax.rules import (
    forms as factored_forms,
)
from structax.serialization import load_plan, save_plan


@equivalence(
    statement="A weighted equality wire represents a diagonal matrix.",
    proof="Test.WeightedWire.diagonalEntries",
    when=stx.symmetric,
    where=lambda a: len(a.wires) == 1 and a.wires[0].weight is not None,
)
def expose_diagonal_wire(a: TensorNetwork):
    yield stx.diag(a.wires[0].weight, *a.properties)


expose_diagonal_wire = replace(
    expose_diagonal_wire,
    reference="tests/planner/test_unified_plan_services.py::test_unified_plan_reporting_and_derivative_diagrams",
)


@reduction(TensorEntries, when=stx.positive_definite)
def contract_diagonal_wire(a: Diagonal):
    positive = verify_promise(stx.positive_definite, a, kernels.all(a.values > 0))
    return guard(kernels.diag(a.values), positive)


@pullback(TensorEntries, producers=(contract_diagonal_wire,))
def pull_back_diagonal_wire(query, value, cotangent):
    return Pullback(
        {}, lambda a: kernels.real(kernels.sum(kernels.conj(cotangent) * wire_entries(a)))
    )


@tangent(TensorEntries, producers=(contract_diagonal_wire,))
def tangent_diagonal_wire(query, value, d):
    return d(lambda q: wire_entries(q.operator))


def wire_entries(network):
    return kernels.diag(network.wires[0].weight)


def wire_rules():
    rules = stx.api.default_rules
    contract_rules = (
        *(
            rule
            for rule in rules.reductions_for(TensorEntries)
            if TensorEntries in rule.query_types
        ),
        *rules.differentials_for("pullback", TensorEntries),
        *rules.differentials_for("tangent", TensorEntries),
    )
    return replace(
        rules,
        rules=(
            expose_diagonal_wire,
            contract_diagonal_wire,
            pull_back_diagonal_wire,
            tangent_diagonal_wire,
            *rules.without(*(r.name for r in contract_rules)),
        ),
    )


def queries(kind, *, diagonal=None):
    weights = np.array([2.0, 3.0]) if diagonal is None else diagonal
    matrix = stx.dense(np.array([[4.0, 1.0], [1.0, 3.0]]), stx.positive_definite)
    network = stx.assume(TensorNetwork.from_diagonal(weights), stx.symmetric, stx.positive_definite)
    result = {}
    if kind != "contract":
        result["solution"] = stx.solve(matrix, np.array([1.0, 2.0]))
    if kind != "structured":
        result["entries"] = {4: TensorEntries(operator=network)}
    return result


@pytest.mark.parametrize("kind", ["structured", "contract", "mixed"])
def test_unified_plan_reporting_and_derivative_diagrams(kind):
    with stx.use_backend("numpy"):
        question = queries(kind)
        plan = stx.plan(question, rules=wire_rules())
        assert isinstance(plan, Plan)
        assert plan.exact and plan.methods == ()
        assert list(plan.results(question)) == list(question)
        primal = plan.explain()
        brief = plan.explain(brief=True)
        cost = plan.cost()
        assert str(cost) in primal
        assert "Rules" in primal and "Rules" not in brief
        assert "verified" in primal and ("relied on" in primal) == ("entries" in question)
        if "solution" in question:
            np.testing.assert_allclose(plan(question)["solution"], [1 / 11, 7 / 11])
            assert any(rule.name == "cholesky" for rule in plan.rules_used)
            assert "solution = solve(" in brief
        if "entries" in question:
            entries = plan.results(question)["entries"]
            assert list(entries) == [4] and entries[4].status_name == "OK"
            np.testing.assert_array_equal(entries[4].value, np.diag([2.0, 3.0]))
            assert "entries.4 = tensor_entries(" in brief
            assert {expose_diagonal_wire, contract_diagonal_wire} <= set(plan.rules_used)
            assert all(
                source in primal
                for source in (
                    expose_diagonal_wire.statement,
                    expose_diagonal_wire.reference,
                    expose_diagonal_wire.proof,
                )
            )
            network = question["entries"][4].operator
            named = stx.explain(question, names={network: "W"}, rules=wire_rules(), brief=True)
            assert "entries.4 = tensor_entries(W)" in named

        assert any(p == stx.positive_definite for _, p in plan.verified)
        if "solution" in question:
            assert any(p == stx.hermitian for _, p in plan.verified)
        expected_promises = {
            "structured": (),
            "contract": (("K", stx.symmetric),),
            "mixed": (("K[1]", stx.symmetric),),
        }[kind]
        assert plan.relied_on == expected_promises
        labels = tuple("entries.4" if key == "entries" else key for key in question)
        assert tuple(cost.queries) == labels
        assert all(f'"{label}"' in plan.diagram().source for label in labels)

        for mode, role, operation in (
            ("forward", "tangent", "forward-mode derivative"),
            ("reverse", "seed for", "reverse-mode derivative"),
        ):
            explained = plan.explain(derivative=mode)
            derivative_cost = plan.cost(derivative=mode)
            brief_derivative = plan.explain(brief=True, derivative=mode)
            assert brief in brief_derivative and f"{mode.capitalize()} mode" in brief_derivative
            assert str(derivative_cost) not in brief_derivative
            assert f"{mode.capitalize()} mode" in explained
            assert str(derivative_cost) in explained
            assert derivative_cost.factor == cost.factor
            assert f"{mode} derivative" in str(derivative_cost)
            diagram = plan.diagram(derivative=mode)
            assert operation in diagram.source
            first = report.input_labels(plan._assembled.graph)[0]
            assert f"{first}:" in diagram.source
            assert (
                f"tangent for {first}" if mode == "forward" else f"∂L/∂{first}"
            ) in diagram.source
            assert all(f"{role} {label}" in diagram.source for label in labels)
            if "solution" in question:
                assert "retained primal factor" in diagram.source
            shown = plan.diagram(derivative=mode, show_checks=True, format="dot")
            assert operation in shown.source and "subgraph cluster_" in shown.source


def test_unified_goal_graph_records_guarded_network_provenance():
    with stx.use_backend("numpy"):
        question = queries("contract")
        question["guarded"] = guarded_query()
        plan = stx.plan(question, rules=wire_rules())

        graph = plan._graph
        assert isinstance(graph, GoalGraph)
        assert isinstance(graph.operator_egraph, OperatorEGraph)
        contract, apply = (goal for goal, _ in graph.roots)
        assert contract.query is TensorEntries
        network = contract.operator.read()
        assert isinstance(network, TensorNetwork)
        guarded = apply.operator.read()
        assert isinstance(guarded, Guarded) and guarded.origin == "input factor"
        locations = report.locations(graph)
        assert any(isinstance(op, TensorNetwork) for op in locations.values())
        assert any(isinstance(op, Guarded) for op in locations.values())
        (step,) = tuple(s for s in plan.rewrite_steps if s.rule is expose_diagonal_wire)
        assert operand(step.source, graph.structure.backend) == contract.operator
        assert isinstance(step.result, Diagonal)
        assert step.rule.proof == expose_diagonal_wire.proof
        assert any(
            s.rule is expose_diagonal_wire
            for op, steps in graph.operator_egraph.equivalents(network)
            if isinstance(op, Diagonal)
            for s in steps
        )
        assert plan.results(question)["guarded"].status_name == "VIOLATED"
        assert np.isnan(plan(question)["guarded"]).all()
        assert plan.results(question)["entries"][4].status_name == "OK"

        forward = plan.diagram(derivative="forward", format="dot").source
        reverse = plan.diagram(derivative="reverse", format="dot").source
        assert "i64" in forward
        assert "tangent guarded" in forward and "seed for guarded" in reverse
        status_index = next(i for i, value in enumerate(graph.inputs) if value.dtype.kind == "i")
        label = report.input_labels(graph)[status_index]
        assert f"{label}:" in forward
        assert f"tangent for {label}:" not in forward
        assert f"∂L/∂{label}" not in reverse


def guarded_query():
    operator = stx.diag(np.array([2.0, 3.0]), stx.symmetric)
    checked = guard_operator(operator, np.array(stx.Status.VIOLATED), origin="input factor")
    return stx.apply(checked, np.ones(2))


@pytest.mark.parametrize("kind", ["structured", "contract", "mixed"])
@pytest.mark.parametrize(
    ("field", "metric"), [("max_flops", "flops"), ("max_stored_entries", "stored_entries")]
)
def test_unified_plan_limits_are_diagnostic(kind, field, metric):
    with stx.use_backend("numpy"):
        question = queries(kind)
        rules = wire_rules()
        with pytest.raises(stx.PlanningError) as failure:
            stx.plan(question, rules=rules, limits=stx.Limits(**{field: 1}))
        task = failure.value.details()
        assert task["exceeded"][metric]["limit"] == 1
        assert task["required_limits"][field] > 1
        assert any(field in option for option in failure.value.options)
        assert task["outputs"] == list(report.output_keys(question))

        with pytest.raises(stx.SearchBudgetExceeded, match="search budget 1"):
            stx.plan(question, rules=rules, limits=stx.Limits(search_budget=1))


@pytest.mark.parametrize("kind", ["structured", "contract", "mixed"])
def test_unified_plan_save_load_and_cache(kind, tmp_path, monkeypatch):
    with stx.use_backend("numpy"):
        question = queries(kind)
        repeated = queries(kind, diagonal=np.array([5.0, 7.0]))
        if kind == "mixed":
            question["guarded"] = guarded_query()
            repeated["guarded"] = guarded_query()
        rules = wire_rules()
        plan = stx.plan(question, rules=rules)
        assert stx.plan(repeated, rules=rules) is plan
        checkpoint = tmp_path / "plan.json"
        save_plan(plan, checkpoint)
        disk = tmp_path / "cache"
        stx.plan(question, rules=rules, cache=disk)
        clear_plan_caches()

        def no_search(*args, **kwargs):
            pytest.fail("restoring an executable plan repeated planner search")

        monkeypatch.setattr("structax.api.plans.search", no_search)
        loaded = load_plan(checkpoint, rules=rules)
        cached = stx.plan(repeated, rules=rules, cache=disk)
        assert len(list(disk.glob("*.json"))) == 1
        for restored in (loaded, cached):
            assert isinstance(restored, Plan)
            assert restored.explain() == plan.explain()
            assert restored.verified == plan.verified and restored.relied_on == plan.relied_on
            assert restored.rules_used == plan.rules_used
            assert [step.rule for step in restored.rewrite_steps] == [
                step.rule for step in plan.rewrite_steps
            ]
            actual = restored(repeated)
            if "entries" in question:
                (step,) = (s for s in restored.rewrite_steps if s.rule is expose_diagonal_wire)
                assert step.source.wires[0].weight is step.result.values
                assert step.rule.reference in restored.explain()
                np.testing.assert_array_equal(actual["entries"][4], np.diag([5.0, 7.0]))
            if "solution" in question:
                np.testing.assert_allclose(actual["solution"], [1 / 11, 7 / 11])
            if "guarded" in question:
                assert restored.results(repeated)["guarded"].status_name == "VIOLATED"
                assert np.isnan(actual["guarded"]).all()
                locations = report.locations(restored._graph)
                assert any(
                    isinstance(op, Guarded) and op.origin == "input factor"
                    for op in locations.values()
                )
            for mode in ("forward", "reverse"):
                assert restored.diagram(derivative=mode, format="dot") == plan.diagram(
                    derivative=mode, format="dot"
                )


def test_contract_formation_limit_identifies_tensor_generator_and_guarded_source():
    @factorization(factored_forms.dense)
    def form_stored_diagonal(a: TensorNetwork):
        operator = a.nodes[0].value
        diagonal = operator.operator if isinstance(operator, Guarded) else operator
        return stx.dense(kernels.diag(diagonal.values))

    @reduction(
        TensorEntries, forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),)
    )
    def read_formed_entries(a: TensorNetwork, forms):
        return forms[0].matrix

    with stx.use_backend("numpy"):
        diagonal = stx.diag(np.array([2.0, 3.0]))
        guarded = guard_operator(diagonal, np.array(stx.Status.VIOLATED), origin="tensor factor")
        question = {"matrix": TensorEntries(operator=TensorNetwork.from_array(guarded))}
        rules = Rules((form_stored_diagonal, read_formed_entries))

        with pytest.raises(stx.PlanningError) as failure:
            stx.plan(question, rules=rules, limits=stx.Limits(max_dense_entries=1))
        task = failure.value.details()
        assert task["output"] == "matrix"
        assert task["required_limits"] == {"max_dense_entries": 4}
        assert task["exceeded"]["dense_entries"] == {"formula": "4", "value": 4, "limit": 1}
        locations = {item["kind"]: item for item in task["operators"]}
        assert locations["TensorNetwork"]["tensor_shape"] == [2, 2]
        assert locations["TensorNode"]["path"] == "K.nodes[0]"
        assert locations["Guarded"]["path"] == "K.nodes[0].value"

        # A contraction path can refuse before it creates a dense form request.
        graph = failure.value.context.graph
        unmeasured = {
            goal: tuple(
                replace(r, entries=None, reason="no feasible contraction path")
                if r.entries is not None
                else r
                for r in refusals
            )
            for goal, refusals in graph.refusals.items()
        }
        diagnosed = planning_error(replace(graph, refusals=unmeasured))
        assert diagnosed.options == failure.value.options
        assert diagnosed.details()["required_limits"] == {"max_dense_entries": 4}

        plan = stx.plan(question, rules=rules, limits=stx.Limits(max_dense_entries=4))
        assert isinstance(report.locations(plan._graph)["K.nodes[0]"], TensorNode)
        assert plan.results(question)["matrix"].status_name == "VIOLATED"


def _dot_edge(source, start, end):
    def identifier(label):
        pattern = rf'^\s*(v\d+) \[label="{re.escape(label)}(?="|:|\\n)'
        return re.search(pattern, source, re.MULTILINE)[1]

    return f"{identifier(start)} -> {identifier(end)};" in source


def test_named_seeds_and_retained_factor_feed_the_unified_derivative():
    with stx.use_backend("numpy"):
        plan = stx.plan(queries("mixed"), rules=wire_rules())
        forward = plan.diagram(derivative="forward", format="dot").source
        reverse = plan.diagram(derivative="reverse", format="dot").source
        assert _dot_edge(forward, "tangent for K[0]", "tangent seed")
        assert _dot_edge(forward, "forward-mode derivative", "tangent solution")
        assert _dot_edge(reverse, "seed for solution", "cotangent seed")
        assert _dot_edge(reverse, "primal", "retained primal factor")


def test_derivative_diagram_preserves_nested_and_colliding_output_labels():
    with stx.use_backend("numpy"):
        operator = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
        solve = stx.solve(operator, np.ones(2))
        question = ({"same.label": solve, "same": {"label": solve}}, stx.logdet(operator))
        plan = stx.plan(question)
        labels = report.output_keys(question)
        assert labels == ("[0].same.label", "[0].same.label [2]", None)

        forward = plan.diagram(derivative="forward").source
        reverse = plan.diagram(derivative="reverse").source
        assert all(f'"tangent {label}"' in forward for label in (*labels[:2], "output 2"))
        assert all(f'"seed for {label}:' in reverse for label in (*labels[:2], "output 2"))


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_guarded_precision_boundary_keeps_derivative_diagram_compact(mode):
    with stx.use_backend("numpy"):
        entries = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float32)
        coefficient = stx.dense(entries, stx.positive_definite)
        guarded = guard_operator(coefficient, np.array(stx.Status.OK), origin="pretreatment")
        question = {
            "solution": stx.solve(guarded, np.ones(2, dtype=np.float32)),
            "determinant": stx.slogdet(guarded),
        }
        plan = stx.plan(question, limits=stx.Limits(working_dtype=np.float64))
        diagram = plan.diagram(derivative=mode)
        assert "K.operator: f32" in diagram.source
        assert "retained primal factor" in diagram.source
        assert ("tangent determinant[1]" if mode == "forward" else "seed for determinant[1]") in (
            diagram.source
        )
