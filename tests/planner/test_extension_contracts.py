"""The smallest usable public declarations and their failure boundaries."""

from dataclasses import replace

import numpy as np
import pytest

import structax as stx
from structax.egraph import EGraph
from structax.errors import RuleDefinitionError, RuleError, Unsupported
from structax.generic.catalog import core_rules
from structax.ir import Builder, Value
from structax.operators import Dense, Diagonal, Product, Sum
from structax.queries import Apply
from structax.rules import (
    FactoredForm,
    Rules,
    equivalence,
    factorization,
    forms,
    preconditioner,
    recognition,
    reduction,
)
from structax.rules.patterns import Choice, Factors, Param, Scalar, Terms, Var, same, sum_of
from structax.tensors import topology


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def test_rule_contracts_and_recognition():
    form = FactoredForm(id="demo.stored", part_names=("matrix",))

    @recognition(Dense, gives=form)
    def read(a):
        return (a.matrix,)

    @factorization(Diagonal, gives=form, proof="sample.identity")
    def convert(a):
        return stx.dense(stx.kernels.diag(a.values))

    collection = Rules((read, convert)).finalize()
    assert convert.kind == "factorization" and convert.proof == "sample.identity"
    assert not convert.differentiates_forms and read.guarantee == "definitional"
    slot = Value((2, 2), np.dtype("float64"))
    with Builder((slot,)) as trace:
        matrix = stx.dense(slot)
        assert collection.recognize(form, matrix) == (slot,) and not trace.body

        @recognition(Dense, gives=form)
        def bad(a):
            return (a.matrix + a.matrix,)

        with pytest.raises(RuleError, match="numerical work"):
            Rules((bad,)).recognize(form, matrix)
    with pytest.raises(RuleDefinitionError, match="Duplicate"):
        collection.extend(replace(read)).finalize()
    with pytest.raises(RuleDefinitionError, match="Conflicting"):
        collection.extend(
            replace(read, name="again", gives=replace(form, part_names=("other",)))
        ).finalize()
    with pytest.raises(RuleDefinitionError):
        FactoredForm(id="not_namespaced")
    with pytest.raises(RuleError):
        replace(read, body=lambda a: a.missing).invoke(matrix)

    def decline(a):
        raise Unsupported("declined")

    with pytest.raises(Unsupported):
        replace(read, body=decline).invoke(matrix)


def test_scoped_preconditioner_and_retained_factor():
    @preconditioner(Dense)
    def proposal(a):
        return stx.identity(a.shape[0])

    a = stx.dense(np.eye(3))
    q = stx.solve(stx.assume(a, stx.positive_definite), np.ones(3), method=stx.methods.CG())
    rules = stx.api.default_rules.without("jacobi")
    assert "no preconditioner" in stx.plan(q, rules=rules).explain()
    selected = stx.plan(q, rules=rules.extend(proposal))
    assert "preconditioner: Identity (proposal)" in selected.explain()
    np.testing.assert_allclose(selected.results(q).unwrap(), np.ones(3))
    b = np.ones(3)
    trial = stx.plan((stx.solve(a, b), stx.solve(a, 2 * b)))
    lu = [w for w in trial.factorizations if w.producer and w.producer.name == "lu"]
    assert len(lu) == 1 and lu[0].form == forms.solvable
    assert lu[0].producer.body.__module__ == "structax.families.dense"
    assert lu[0].status and lu[0].parts
    assert lu[0].gauge == "partial-pivoting-unit-lower"


def test_pattern_on_a_real_reduction():
    m = Var("m", kind=Dense)

    @reduction(Apply, m, where=m.square)
    def direct(a, vector, *, bindings):
        return bindings["m"].matrix @ vector

    rules = Rules((direct,))
    q = stx.dense(np.eye(3)) @ np.arange(3.0)
    np.testing.assert_array_equal(stx.compute(q, rules=rules), np.arange(3.0))
    with pytest.raises(RuleDefinitionError, match="static"):
        reduction(Apply, m, where=lambda a: True)(direct.body)


def test_many_sorted_matching_and_bounded_product_gaps():
    a = stx.dense(np.eye(3), stx.invertible)
    b = stx.diag(np.ones(3))
    u, v = Var("u", stx.invertible, excluding=Diagonal), Var("v")
    chain = Product((a, b, b, a.H))
    (matches,) = tuple((u @ Factors("xs") @ v.H).match(chain, where=same(u, v) & u.square))
    assert matches["xs"] == (b, b)
    with pytest.raises(stx.SearchBudgetExceeded):
        list((Factors("left") @ Factors("right")).match(chain, budget=2))
    weights = (np.array(3.0), np.array(2.0))
    expr = Sum(weights, (a, b))
    p = sum_of(Terms("members", every=v, some=u, weights=Scalar("scales")))
    assert next(p.match(expr))["scales"] is weights
    assert not list(Param("n").match(weights[0]))
    assert len(list(Choice("i", lambda a: range(len(a.terms))).match(expr))) == 2


def test_strict_union_and_numerical_equivalence_are_refused():
    a = stx.dense(np.eye(2))
    graph = EGraph(core_rules)
    i = graph.add(a)
    with pytest.raises(ValueError, match="storage"):
        graph.union(i, graph.add(stx.dense(np.eye(2))))
    with pytest.raises(ValueError, match="dtype"):
        graph.union(i, graph.add(stx.dense(np.eye(2, dtype=np.float32))))
    with pytest.raises(ValueError, match="domain"):
        graph.union(i, graph.add(stx.inv(a)))
    with pytest.raises(ValueError, match="domain"):
        graph.union(graph.add(stx.inv(a)), graph.add(stx.pinv(a)))
    with pytest.raises(ValueError, match="storage"):
        graph.union(i, graph.add(stx.identity(2, dtype=a.dtype)))

    @equivalence(Var("m", kind=Dense), statement="Not storage preserving")
    def wrong(a):
        yield stx.dense(a.matrix + a.matrix)

    with pytest.raises(ValueError, match="structural"):
        graph.saturate(Rules((wrong,)), stx.Limits())


def test_metered_incidence_cuts():
    x = np.ones((5, 2))
    y = np.ones((2, 6))
    network = stx.einsum("ir,rj->i|j", x, y)
    with pytest.raises(stx.SearchBudgetExceeded):
        topology.components(network, meter=topology.Meter(1))
    (cut,) = topology.separating_bonds(network)
    assert isinstance(cut, topology.Cut) and cut.space.size == 2
    assert set(cut.left + cut.right) == {0, 1}
    assert topology.enclosed_centers(network) == ()
    meter = topology.Meter(100)
    certificate = topology.components(network, meter=meter)
    remaining = meter.remaining
    other = stx.einsum("ir,rj->i|j", x + 1, y + 2)
    assert topology.components(other, meter=meter) is certificate
    assert meter.remaining == remaining - 1
    assert topology.components(network.T, meter=meter) is not certificate


def test_symbolic_sum_uses_scalar_identity_and_emits_no_scalar_operations():
    a, b = stx.dense(np.eye(2)), stx.dense(np.ones((2, 2)))
    w = np.array(2.0)
    graph = EGraph(core_rules)
    grouped = Sum((w,), (Sum((1, 1), (a, b)),))
    flat = Sum((w, w), (b, a))
    other = Sum((w, w.copy()), (b, a))
    i, j, k = map(graph.add, (grouped, flat, other))
    assert graph.find(i) == graph.find(j) != graph.find(k)


def test_derivative_forms_and_theorem_spellings():
    from structax.rules import pullback, tangent

    for declare in (pullback, tangent):
        rule = declare(Apply, proof="Demo.change", differentiates_forms=True)(lambda *args: None)
        assert rule.differentiates_forms
        assert rule.proof == "Demo.change"
        with pytest.raises(RuleDefinitionError, match="differentiates_forms"):
            declare(Apply, differentiates_forms=1)(lambda *args: None)
        with pytest.raises(TypeError, match="holds_forms"):
            declare(Apply, holds_forms=True)


def test_distinct_portable_form_identities():
    from structax.serialization.plans import _PlanCodec

    left = FactoredForm(id="left.core", version=2, part_names=("matrix",))
    right = FactoredForm(id="right.core", part_names=("matrix",))

    @recognition(Dense, gives=left)
    def stored_left(a):
        return (a.matrix,)

    @recognition(Dense, gives=right)
    def stored_right(a):
        return (a.matrix,)

    rules = Rules((stored_left, stored_right)).finalize()
    writer, reader = _PlanCodec(rules), _PlanCodec(rules)
    assert reader.decode(writer.encode(left)) is left
    assert reader.decode(writer.encode(right)) is right


def test_nested_linearizations_are_unambiguous_and_immutable():
    def linearize(operator, fixed):
        return operator

    @reduction(Apply, linearize=linearize)
    def direct(a: Dense, vector):
        return a.matrix @ vector

    hooks = Rules((direct,)).finalize().nested_linearizations
    assert hooks == {Dense: linearize}
    with pytest.raises(TypeError):
        hooks[Dense] = None
    conflicting = replace(direct, name="other", linearize=lambda op, fixed: fixed)
    with pytest.raises(RuleDefinitionError, match="Conflicting linearizations"):
        Rules((direct, conflicting)).finalize()
    with pytest.raises(RuleDefinitionError, match="single operator type"):
        Rules((replace(direct, body=lambda a, vector: vector),)).finalize()
