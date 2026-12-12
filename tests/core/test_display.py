"""Notebook HTML preserves the information and the plain-text displays."""

from dataclasses import FrozenInstanceError, replace
from html import escape
from xml.etree import ElementTree as ET

import numpy as np
import pytest

import structax as stx
from structax.families import dense as dense_rules
from structax.kernels import Cost, Poly, Work
from structax.rules import Rules


def test_cost_table_shows_escaped_symbolic_work_and_sizes():
    label = "<stage&\"'>"
    size = "<size&\"'>"
    n = Poly.symbol(size, 3)
    factor, queries, checks, sizes = Work(2 * n, n), {label: Work(n**2)}, Work(1), {size: 3}
    cost = Cost(factor, queries, checks, sizes)
    rows = str(cost).splitlines()
    assert [row.index("|") for row in rows[:-1]] == [rows[0].index("|")] * 4
    assert rows[1].split("|")[-1].endswith("1")
    plain = "\n".join(" | ".join(cell.strip() for cell in row.split("|")) for row in rows)
    assert plain == (
        f"stage | flops | stored entries | depth\nfactor | 2 {size} | {size} | 1\n"
        f"{label} | {size}^2 | 0 | 1\nchecks | 1 | 0 | 1\n{size} = 3"
    )
    representation = (
        f"Cost(factor=2 {size} flops, queries={{{label!r}: {size}^2 flops}}, checks=1 flops)"
    )

    html = cost._repr_html_()
    view = ET.fromstring(html)
    assert [cell.text for cell in view.findall("table/thead/tr/th")] == [
        "Stage",
        "Flops",
        "Stored entries",
        "Depth",
    ]
    html_rows = [
        ["".join(cell.itertext()) for cell in row] for row in view.findall("table/tbody/tr")
    ]
    assert html_rows == [
        ["factor", f"2 {size}", size, "1"],
        [label, f"{size}^2", "0", "1"],
        ["checks", "1", "0", "1"],
    ]
    assert view.findtext("p/code") == f"{size} = 3"
    assert escape(label) in html and escape(size) in html
    assert repr(cost) == representation
    assert cost.dominant == (label, queries[label])
    assert cost._repr_html_() == html and str(cost).splitlines() == rows


def _query():
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    return stx.solve(stx.dense(matrix, stx.positive_definite), np.ones(2))


def test_plan_shows_escaped_tree_rule_sources_and_promises():
    rule = replace(
        dense_rules.cholesky,
        name="cholesky <name&\"'>",
        statement="P = L Lᴴ <statement>",
        proof="<proof>",
        reference="<reference>",
    )
    rules = Rules(tuple(rule if r is dense_rules.cholesky else r for r in stx.default_rules))
    plan = stx.plan(_query(), rules=rules)
    plain = plan.explain()
    html = plan._repr_html_()
    view = ET.fromstring(html)

    assert view.findtext("pre") == plain.split("\n\nRules\n", 1)[0]
    assert rule.name in view.findtext("pre")
    assert view.findtext("details/summary") == "Rule legend"
    legend = view.find("details/dl")
    assert rule.name in [element.text for element in legend.findall("dt/code")]
    assert rule.statement in [element.text for element in legend.findall("dd")]
    sources = {"".join(element.itertext()) for element in legend.findall("dd/div")}
    assert {f"Proof {rule.proof}", f"Reference {rule.reference}"} <= sources
    for value in (rule.name, rule.statement, rule.proof, rule.reference):
        assert escape(value) in html
    promises = view.find("section/dl")
    assert [label.text for label in promises.findall("dt")] == ["Verified", "Relied on"]
    assert [entry.text for entry in promises.findall("dd")] == [
        "K positive_definite",
        "K hermitian",
    ]
    assert plan.explain() == plain
    assert str(plan) == repr(plan) == f"Plan(1 query, {len(plan.rules_used)} rules, exact)"
    with pytest.raises(FrozenInstanceError):
        plan.limits = stx.Limits(max_dense_entries=0)


def test_inspection_shows_calls_costs_promises_and_escaped_duplicates():
    filename = "<cell&\"'>"
    query = _query()
    with stx.record_plans() as report:
        code = compile("stx.compute(query)\nstx.compute(query)", filename, "exec")
        exec(code, {"stx": stx, "query": query})

    call_cost = "\n".join(f"  {line}" for line in str(report.calls[0].cost).splitlines())
    (repeat,) = report.duplicate_factorizations
    plain = (
        f"Structax inspection (2 calls)\n{filename}:1\n{call_cost}\n  Relied on K hermitian\n"
        f"{filename}:2\n{call_cost}\n  Relied on K hermitian\n"
        f"Duplicate {repeat.form} factorization at {filename}:1, {filename}:2. {repeat.remedy}"
    )
    html = report._repr_html_()
    view = ET.fromstring(html)
    assert view.findtext("strong") == "Structax inspection (2 calls)"
    assert [cell.text for cell in view.findall("details/summary/code")] == [
        f"{filename}:1",
        f"{filename}:2",
    ]
    assert len(view.findall("details/div/table")) == 2
    assert [entry.text for entry in view.findall("details/section/dl/dd")] == [
        "K positive_definite",
        "K hermitian",
    ] * 2
    duplicate = view.findtext("ul/li")
    assert repeat.form in duplicate and f"{filename}:1, {filename}:2" in duplicate
    assert repeat.remedy in duplicate and escape(filename) in html
    assert str(report) == plain
    assert repr(report) == "PlanRecording(2 calls, 1 duplicate)"


def test_empty_plan_shows_empty_tree_legend_and_promises():
    plan = stx.plan(())
    view = ET.fromstring(plan._repr_html_())
    assert view.findtext("pre") == "No queries"
    assert view.findtext("details/p") == "None"
    assert [entry.text for entry in view.findall("section/dl/dd")] == ["None", "None"]
    assert repr(plan) == "Plan(0 queries, 0 rules, exact)"
    assert repr(stx.api.PlanRecording()) == "PlanRecording(0 calls)"


def test_plan_repr_names_approximate_methods():
    a = stx.dense(np.array([[4.0, 1.0], [1.0, 3.0]]), stx.positive_definite)
    queries = (
        stx.solve(a, np.ones(2), method=stx.CG(preconditioner=None)),
        stx.logdet(a, method=stx.SLQ(4), key=np.array(3)),
    )
    with stx.use_backend("numpy"):
        plan = stx.plan(queries)
    assert repr(plan) == f"Plan(2 queries, {len(plan.rules_used)} rules, methods=(CG, SLQ))"


def test_inspection_repr_counts_one_call_without_duplicates():
    with stx.record_plans() as report:
        stx.compute(_query())
    assert repr(report) == "PlanRecording(1 call)"


def test_compact_boundaries_operators_and_policies():
    from structax.algebra import Axis, Signature, TensorSpace
    from structax.operators import guard_operator

    with stx.use_backend("numpy"):
        network = stx.einsum("ijk->i|jk", np.zeros((2, 3, 4)))
        assert repr(network) == "TensorNetwork((2) ← (3, 4), float64)"
        assert repr(network.signature) == "Signature((2,) ← (3, 4))"
        named = Axis(3, "i")
        assert repr(named) == 'Axis(3, "i")'
        assert repr(Signature(inputs=TensorSpace((named,)))) == 'Signature(() ← (Axis(3, "i"),))'
        assert repr(stx.identity(3)) == "Identity(3×3)"
        assert repr(stx.selection(np.array([1, 2]), 6)) == "Selection(2×6)"
        assert repr(stx.permutation(np.array([1, 0, 2]))) == "Permutation(3×3)"
        guarded = guard_operator(stx.dense(np.eye(2)), stx.Status.OK)
        assert "Guarded(Dense(2×2, float64))" in repr(guarded)
        batch = stx.batch(lambda d: stx.logdet(stx.diag(d)), np.ones((5, 3)))
        assert repr(batch) == "Batch(shape=(5,), ndims=(1,), query=logdet(…))"
        assert repr(stx.Limits()) == "Limits()"
        assert repr(stx.Limits(max_dense_entries=0)) == "Limits(max_dense_entries=0)"
        cost = stx.cost(stx.trace(stx.diag(np.ones(3))))
        assert not any(row.startswith("factor ") for row in str(cost).splitlines())
        assert "Poly(" not in repr(cost) + repr(cost.checks)


def test_jacobian_names_the_differentiated_function():
    def transform(x):
        return x * x

    import jax.numpy as jnp

    assert repr(stx.jacobian(transform, jnp.ones(3))) == "jacobian(transform)(3×3, float64)"
