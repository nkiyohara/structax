import json
import pickle

import jax
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace
from structax.calculus import facts
from structax.families.sparse.direct import selected_inverse_entries, static_sparse
from structax.generic import closure, factorizations, named
from structax.ir import ask
from structax.methods import Method
from structax.operators import Dense, Operator, Sum
from structax.planner import diagnose, report
from structax.queries import Apply, Trace
from structax.rules import Rules, reduction, rewrite
from structax.rules import forms as factored_forms


def test_brief_explain_labels_shared_krylov_and_right_hand_sides():
    a = stx.dense(np.diag([2.0, 3.0, 5.0]), stx.positive_definite)
    b = np.ones(3)
    cg = stx.methods.CG(rtol=1e-12, max_iterations=5, preconditioner=None)
    queries = (
        stx.solve(a, b, method=cg),
        stx.logdet(
            a, method=stx.methods.SLQ(5, num_steps=3, inner_method=cg), key=jax.random.key(1)
        ),
    )
    tree = stx.explain(queries, names=[(a, "P"), (b, "b")], brief=True)
    assert tree.startswith("solve(P, b, method=stx.methods.CG(")
    assert all(heading not in tree for heading in ("\nRules", "\nrelied on", "\nstage"))
    first, second = (line for line in tree.splitlines() if "shared_krylov" in line)
    assert "[shared by solve(P, b, method=stx.methods.CG(" in first
    assert second.endswith("[shared]")
    plan = stx.plan(queries)
    assert plan.explain(brief=True) == plan.explain().split("\n\nRules\n")[0]


def test_cost_names_array_right_hand_sides_without_naming_their_sizes():
    a = stx.dense(np.eye(3))
    x, y = np.ones(3), np.arange(3.0)
    queries = stx.apply(a, x), stx.apply(a, y)
    cost = stx.cost(queries, names=[(a, "n"), (x, "x"), (y, "v")])
    assert cost.sizes == {"n": 3}
    assert tuple(cost.queries) == ("apply(K, x)", "apply(K, v)")
    assert str(cost.queries["apply(K, v)"].flops) == "n^2"
    with pytest.raises(ValueError, match="named right-hand side"):
        stx.explain(queries, names=[(x.copy(), "x")])


def test_planning_error_names_operands_in_the_message_and_task():
    a = stx.linear(lambda x: 2 * x, (4, 4), np.float64)
    b = np.ones(4)
    query = stx.solve(a, b)
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(query, names=[(a, "P"), (b, "b")], limits=stx.Limits(max_dense_entries=0))
    error = failed.value
    assert (error.query, error.where) == ("solve(P, b)", "P")
    assert error.options[0] == "stx.solve(P, b, method=stx.methods.Auto())"
    assert "stx.solve(P, b, method=stx.methods.GMRES())" in error.options
    assert str(error).count("stx.solve(P, b, method=") == 2
    assert "BiCGSTAB" in str(error) and "FlexibleGMRES" in str(error)
    assert error.details()["query"] == "solve(P, b)"
    assert error.details()["operators"][0]["path"] == "P"


@pytest.mark.parametrize("stored", [3, 8])
def test_toeplitz_order_can_be_named_even_when_the_column_is_shorter(stored):
    a = stx.toeplitz(0.5 ** np.arange(stored), n=8)
    cost = stx.cost(stx.apply(a, np.ones(8)), names={a: "n"})
    assert cost.sizes == {"n": 8}
    assert "n" in str(cost.queries["apply(K, y)"].flops)


def test_selected_inverse_entries_label():
    a = static_sparse(np.array([2.0]), [0], [0], (1, 1), stx.positive_definite)
    assert stx.explain(selected_inverse_entries(a, [0], [0]), brief=True).splitlines()[0] == (
        "selected_inverse_entries(K)"
    )


def test_a_concrete_scalar_jax_status_has_a_readable_name():
    result = jax.jit(lambda x: stx.results(stx.trace(stx.dense(x))))(jax.numpy.eye(2))
    assert isinstance(result.status, jax.Array)
    assert result.status_name == "OK"
    assert "status=OK" in repr(result)


def test_failure_identifies_the_missing_promise_on_the_original_factor():
    @reduction(Apply, when=stx.hermitian)
    def hermitian_apply(a: Dense, vector):
        return a.matrix @ vector

    @reduction(Apply, method=stx.methods.CG)
    def declined_iteration(a: Dense, vector, method):
        raise stx.Unsupported("iteration unavailable")

    left = stx.dense(np.eye(3), stx.hermitian)
    right = stx.dense(np.eye(3))
    query = stx.apply(left @ right, np.ones(3))
    rules = Rules((closure.apply_product, hermitian_apply, declined_iteration))
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(query, rules=rules, verify_residuals=False)
    error = failure.value
    assert error.query == "apply(K, y)"
    assert error.where == "K.factors[1]"
    assert any("hermitian_apply" in reason and "hermitian" in reason for reason in error.missing)
    assert error.options == ("stx.assume(K.factors[1], stx.hermitian)",)
    task = json.loads(json.dumps(error.details()))
    assert task["where"] == error.where
    assert any(
        item["path"] == error.where and item["shape"] == [3, 3] for item in task["operators"]
    )
    assert task["attempts"]


def test_failure_addresses_an_equivalent_normalized_operand_by_its_original_path():
    @rewrite()
    def as_weighted(a: Dense):
        yield Sum((1,), (a,), properties=a.properties)

    @reduction(Trace, when=stx.hermitian)
    def weighted_trace(a: Sum):
        return kernels.sum(kernels.diagonal(a.terms[0].matrix))

    a = stx.dense(np.eye(3))
    rules = Rules((as_weighted, weighted_trace))
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(stx.trace(a), rules=rules)
    assert failure.value.where == "K"
    assert failure.value.options == ("stx.assume(K, stx.hermitian)",)
    assert stx.plan(stx.trace(stx.assume(a, stx.hermitian)), rules=rules)


def test_equal_sizes_on_distinct_inputs_keep_their_own_names():
    left = stx.dense(np.eye(3))
    right = stx.dense(np.eye(3))
    rhs = np.ones(3)
    queries = (stx.apply(left, rhs), stx.apply(right, rhs.copy()))
    rules = Rules((closure.apply_leaf,))
    plan = stx.plan(queries, rules=rules)
    assert set(report.locations(plan._graph)) == {"K[0]", "K[1]"}
    named = stx.cost(queries, names={left: "m", right: "n"}, rules=rules)
    for names in ({left: "m", right: "n"}, [(left, "m"), (right, "n")]):
        assert str(stx.cost(queries, names=names, rules=rules)) == str(named)
        with pytest.raises(TypeError, match="paths"):
            plan.cost(paths=names)
    with pytest.raises(ValueError, match="not part of these queries"):
        stx.cost(queries, names={stx.dense(np.eye(3)): "m"}, rules=rules)
    assert str(named.queries["apply(K[0], y[0])"].flops) == "m^2"
    assert str(named.queries["apply(K[1], y[1])"].flops) == "n^2"
    assert named.sizes == {"m": 3, "n": 3}
    total = sum((x for x in named.queries.values()), named.factor + named.checks)
    assert total == plan._program.work
    with pytest.raises(ValueError, match="Unknown operator path"):
        report.cost(plan._assembled, {"K[5]": "x"})
    product = stx.kron(left, right)
    with pytest.raises(ValueError, match=r"K\.factors\[0\], K\.factors\[1\]"):
        stx.cost(stx.apply(product, np.ones(9)), names=[(product, "N")])


def test_explain_places_an_unnamed_intermediate_within_its_source():
    @reduction(Trace)
    def trace_via_diagonal_matrix(a: Dense):
        middle = stx.diag(kernels.diagonal(a.matrix))
        return kernels.sum(ask(stx.diagonal(middle)))

    query = stx.trace(stx.dense(np.eye(3)))
    rules = Rules((trace_via_diagonal_matrix, closure.diagonal_stored))
    tree = stx.explain(query, rules=rules).partition("\nRules")[0]
    assert "trace_via_diagonal_matrix  (K)" in tree
    assert "diagonal_stored  (intermediate of K)" in tree


def test_nested_solve_remedy_tries_gmres_and_keeps_the_estimator_and_limits():
    operator = stx.linear(lambda x: 2 * x, (4, 4), np.float64)
    query = stx.trace(stx.inv(operator), method=stx.methods.HutchPP(12), key=jax.random.key(3))
    with pytest.raises(stx.PlanningError) as missing:
        stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert any(
        option in missing.value.options
        for option in (
            "method=stx.methods.HutchPP(num_probes=12, inner_method=stx.methods.GMRES())",
            "method=stx.methods.HutchPP(num_probes=12, inner_method=stx.methods.BiCGSTAB())",
        )
    )
    assert not any("inner_method=stx.methods.CG" in text for text in missing.value.options)
    with pytest.raises(stx.PlanningError) as over_limit:
        stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_flops=1))
    assert not any("inner_method=" in text for text in over_limit.value.options)


@pytest.mark.parametrize("operator", [stx.identity(2), stx.permutation(np.array([1, 0]))])
def test_an_already_exact_inverse_explains_why_a_named_solver_cannot_run(operator):
    query = stx.solve(operator, np.ones(2), method=stx.methods.CG())
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(query)
    assert failed.value.where == "K"
    assert (
        "the inverse is exact here; the named method has nothing to solve" in failed.value.missing
    )
    assert "leave out method=" in failed.value.options
    with pytest.raises(stx.PlanningError) as unavailable:
        stx.plan(query, rules=Rules(()))
    assert "leave out method=" not in unavailable.value.options


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_slq_solve_remedy_needs_a_plan_for_the_derivative_itself(mode):
    a = stx.linear(
        lambda x, scale: scale * x,
        (4, 4),
        np.float64,
        stx.positive_definite,
        inputs=(np.ones(4),),
    )
    query = stx.logdet(
        a,
        method=stx.methods.SLQ(num_probes=5, num_steps=2, derivative="logdet"),
        key=jax.random.key(3),
    )
    option = (
        "method=stx.methods.SLQ(num_probes=5, num_steps=2, "
        "inner_method=stx.methods.CG(), derivative='logdet')"
    )
    limits = stx.Limits(max_dense_entries=0)
    primal_flops = int(stx.plan(query, limits=limits)._program.work.flops)
    for rules, budget, viable in (
        (stx.api.default_rules, limits, True),
        (
            stx.api.default_rules.without("conjugate_gradients", "generalized_minimal_residual"),
            limits,
            False,
        ),
        (stx.api.default_rules, stx.Limits(max_dense_entries=0, max_flops=primal_flops), False),
    ):
        plan = stx.plan(query, rules=rules, limits=budget)
        with pytest.raises(stx.Unsupported) as failed:
            if mode == "forward":
                _ = plan._forward.program
            else:
                _ = plan._reverse.scalar_program
        assert (option in str(failed.value)) == viable


def test_raising_a_formation_limit_is_only_offered_if_it_supplies_the_answer():
    @reduction(Trace, forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),))
    def stored_trace(a: Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    query = stx.trace(stx.diag(np.ones(4)))
    rules = Rules((stored_trace, factorizations.materialize_dense, closure.apply_leaf))
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(query, rules=rules)
    assert failure.value.options == ("limits=stx.Limits(max_dense_entries=16)",)
    with pytest.raises(stx.PlanningError) as missing_action:
        stx.plan(query, rules=rules.without("apply_leaf"))
    assert missing_action.value.options == ()

    with pytest.raises(stx.PlanningError) as joint:
        stx.plan(
            (stx.trace(stx.diag(np.ones(2))), query),
            rules=rules,
            limits=stx.Limits(max_dense_entries=0),
        )
    assert joint.value.options == ("limits=stx.Limits(max_dense_entries=16)",)
    assert any("needs 4 entries" in reason for reason in joint.value.missing)


@pytest.mark.parametrize("size", [4, 10_001])
def test_missing_promise_can_reveal_a_formation_limit(size):
    @reduction(
        Trace,
        when=stx.hermitian,
        forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    )
    def stored_trace(a: Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    operator = stx.diag(np.ones(size))
    rules = Rules((stored_trace, factorizations.materialize_dense, closure.apply_leaf))
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(stx.trace(operator), rules=rules, limits=stx.Limits(max_dense_entries=0))
    error = failure.value
    if size == 4:
        assert error.options == (
            "stx.assume(K, stx.hermitian) and limits=stx.Limits(max_dense_entries=16)",
        )
        assert error.details()["required_limits"] == {"max_dense_entries": 16}
        assert stx.plan(
            stx.trace(stx.assume(operator, stx.hermitian)),
            rules=rules,
            limits=stx.Limits(**error.details()["required_limits"]),
        )
    else:
        assert error.options == (
            "if these properties hold, use stx.assume(K, stx.hermitian) and replan",
        )
        assert "required_limits" not in error.details()


def test_missing_key_remedy_keeps_the_estimator_settings():
    operator = stx.diag(np.arange(1.0, 5.0))
    method = stx.methods.Hutchinson(11)
    rules = Rules((named.trace_hutchinson, closure.apply_leaf))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.trace(operator, method=method), rules=rules)
    assert failed.value.options == (f"pass key=<backend key> and keep method={method.describe()}",)
    assert stx.plan(stx.trace(operator, method=method, key=jax.random.key(0)), rules=rules)


def test_key_remedy_also_fits_when_the_exact_route_exceeds_memory():
    @reduction(Trace)
    def trace_formed_diagonal(a: Operator):
        return kernels.sum(kernels.diag(a.values))

    operator = stx.diag(np.arange(1.0, 65.0))
    key = jax.random.key(0)
    rules = Rules((trace_formed_diagonal, named.trace_hutchinson, closure.apply_leaf))
    method = stx.methods.Auto(num_probes=2)
    approximate = stx.plan(
        stx.trace(operator, method=stx.methods.Hutchinson(2), key=key), rules=rules
    )
    limits = stx.Limits(max_stored_entries=int(approximate._program.work.stored_entries))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.trace(operator, method=method), limits=limits, rules=rules)
    assert failed.value.options[0] == f"pass key=<backend key> and keep method={method.describe()}"
    assert stx.plan(stx.trace(operator, method=method, key=key), limits=limits, rules=rules)


def test_report_includes_cancelled_generators_and_extra_promises():
    signature = Signature(outputs=TensorSpace((Axis(3),)), inputs=TensorSpace((Axis(2),)))
    generator = TensorNetwork.from_array(
        np.eye(3, 2),
        stx.properties.isometric,
        signature=signature,
    )
    plan = stx.plan(generator.H @ generator)
    explanation = report.explain(
        plan._assembled, cancellations=plan._cancellations, extra_relied_on=plan.relied_on
    )
    for path, prop in plan.relied_on:
        assert f"{path} {prop.name}" in explanation
    assert explanation.count("K (cancelled with its adjoint) isometric") == 1
    assert "isometric_cancel" in explanation
    assert "K (cancelled with its adjoint) isometric" in report.explain(
        plan._assembled, extra_relied_on=plan.relied_on
    )


def test_a_named_method_is_tried_alone_and_with_its_own_missing_promise():
    class StoredTrace(Method):
        pass

    @reduction(Trace, when=stx.hermitian, method=StoredTrace)
    def stored_trace(a: Dense, method):
        if a.shape[0] != 2:
            raise stx.Unsupported("this method needs two rows")
        return kernels.sum(kernels.diagonal(a.matrix))

    rules = Rules((stored_trace,))
    with pytest.raises(stx.PlanningError) as viable:
        stx.plan(stx.trace(stx.dense(np.eye(2), stx.hermitian)), rules=rules)
    assert len(viable.value.options) == 1
    assert "StoredTrace()" in viable.value.options[0]
    with pytest.raises(stx.PlanningError) as missing_property:
        stx.plan(stx.trace(stx.dense(np.eye(2))), rules=rules)
    assert missing_property.value.options == (
        "stx.assume(K, stx.hermitian) with method=StoredTrace()",
    )
    with pytest.raises(stx.PlanningError) as unavailable:
        stx.plan(stx.trace(stx.dense(np.eye(3))), rules=rules)
    assert unavailable.value.options == ()


def test_solve_offers_the_missing_factor_promise_a_named_iteration_and_a_form_limit(monkeypatch):
    monkeypatch.setattr(diagnose, "_MAX_REMEDY_TRIALS", 64)
    a = stx.dense(np.diag([1.0, 2.0, 3.0]))
    b = stx.dense(np.diag([1.0, 2.0]))
    c = stx.dense(np.eye(3), stx.positive_semidefinite)
    d = stx.dense(np.eye(2), stx.positive_semidefinite)
    operator = stx.kron(a, b) + stx.kron(c, d)
    rhs = np.ones(6)
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.solve(operator, rhs))
    assert failed.value.where == "K.terms[0].factors[0], K.terms[1].factors[0]"
    assert failed.value.missing == ("pencil: requires positive_definite on K.terms[0].factors[0]",)
    assert set(failed.value.options) == {
        "stx.solve(K, y, method=stx.methods.Auto())",
        "stx.assume(K.terms[0].factors[0], stx.positive_definite)",
        "stx.assume(K.terms[0].factors[1], stx.positive_definite)",
        "stx.assume(K, stx.positive_definite) with method=stx.methods.CG()",
        "stx.assume(K, stx.positive_definite) with method=stx.methods.Chebyshev()",
        "stx.assume(K, stx.positive_definite) with method=stx.methods.FlexibleCG()",
        "stx.assume(K, stx.positive_definite) with method=stx.methods.BlockCG()",
        "stx.assume(K, stx.hermitian) with method=stx.methods.MINRES()",
        "stx.solve(K, y, method=stx.methods.GMRES())",
        "stx.solve(K, y, method=stx.methods.BiCGSTAB())",
        "stx.solve(K, y, method=stx.methods.FlexibleGMRES())",
        "stx.solve(K, y, method=stx.methods.BlockGMRES())",
        "limits=stx.Limits(max_dense_entries=36)",
    }


@pytest.fixture
def remedy_trials(monkeypatch):
    requests = []
    original = diagnose.failed_trial

    def record(graph, structure, limits, **kwargs):
        requests.append((structure, limits, kwargs.get("default_dtype")))
        return original(graph, structure, limits, **kwargs)

    monkeypatch.setattr(diagnose, "failed_trial", record)
    return requests


def test_logdet_tries_slq_before_block_promises_exhaust_the_budget(remedy_trials):
    def block(n):
        a, b, c, d = (stx.dense(np.eye(k)) for k in (n, n + 1, n, n + 1))
        return stx.kron(a, b) + stx.kron(c, d)

    operator = stx.block_diag(*(block(n) for n in (60, 70, 80)))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.logdet(operator), limits=stx.Limits(max_dense_entries=1000))
    assert len(remedy_trials) == len(set(remedy_trials)) == 10
    assert failed.value.options == (
        "stx.assume(K, stx.positive_definite) with method=stx.methods.SLQ(num_probes=4), key=...",
    )
    assert "Remedy search truncated after 10 trials." in str(failed.value)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivative_remedy_notice_requires_a_refused_trial(mode, monkeypatch, remedy_trials):
    a = stx.linear(
        lambda x, scale: scale * x,
        (4, 4),
        np.float64,
        stx.positive_definite,
        inputs=(np.ones(4),),
    )
    query = stx.logdet(
        a,
        method=stx.methods.SLQ(num_probes=5, num_steps=2, derivative="logdet"),
        key=jax.random.key(3),
    )
    primal = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    limits = stx.Limits(max_dense_entries=0, max_flops=int(primal._program.work.flops))
    plan = stx.plan(query, limits=limits)

    def message():
        remedy_trials.clear()
        with pytest.raises(stx.Unsupported) as failed:
            if mode == "forward":
                _ = plan._forward.program
            else:
                _ = plan._reverse.scalar_program
        return str(failed.value)

    capped = message()
    assert len(remedy_trials) == 10
    monkeypatch.setattr(diagnose, "_MAX_REMEDY_TRIALS", 64)
    full = message()
    assert len(remedy_trials) > 10
    assert "truncated" not in full
    assert capped == full + "\n  note     Remedy search truncated after 10 trials."


@pytest.mark.parametrize(("m", "n"), [(3, 2), (40, 40)])
def test_structured_solve_caps_trials_and_reports_only_validated_options(m, n, remedy_trials):
    a, b = (stx.dense(np.diag(np.arange(1.0, k + 1))) for k in (m, n))
    c, d = (stx.dense(np.eye(k), stx.positive_semidefinite) for k in (m, n))
    operator = stx.kron(a, b) + stx.kron(c, d)
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.solve(operator, np.ones(m * n)))
    error = failed.value
    assert len(remedy_trials) == len(set(remedy_trials)) == 10
    assert error.options == (
        "stx.solve(K, y, method=stx.methods.Auto())",
        "stx.assume(K.terms[0].factors[0], stx.positive_definite)",
        "stx.assume(K.terms[0].factors[1], stx.positive_definite)",
        f"limits=stx.Limits(max_dense_entries={(m * n) ** 2})",
        "stx.solve(K, y, method=stx.methods.BiCGSTAB())",
        "stx.solve(K, y, method=stx.methods.FlexibleGMRES())",
        "stx.solve(K, y, method=stx.methods.GMRES())",
    )
    assert error.details()["options"] == list(error.options)
    assert error.details()["required_limits"] == {"max_dense_entries": (m * n) ** 2}
    assert error.details()["remedy_search_truncated"] is True
    assert "Remedy search truncated after 10 trials." in str(error)


def test_toeplitz_solve_keeps_the_full_report_at_the_exact_budget(monkeypatch, remedy_trials):
    # Auto, GMRES and CG fill this budget. Repeating CG must still be a cache hit.
    monkeypatch.setattr(diagnose, "_MAX_REMEDY_TRIALS", 3)
    probes = diagnose.method_probes

    def repeated(*args):
        yield from probes(*args)
        yield stx.methods.CG()

    monkeypatch.setattr(diagnose, "method_probes", repeated)
    a = stx.toeplitz(np.array([2.0, 0.5]), stx.positive_definite)
    rules = Rules(
        (named.conjugate_gradients, named.generalized_minimal_residual, closure.apply_leaf)
    )
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.solve(a, np.ones(2)), rules=rules, verify_residuals=False)
    error = failed.value
    assert [type(layout.tree.method) for layout, *_ in remedy_trials] == [
        stx.methods.Auto,
        stx.methods.GMRES,
        stx.methods.CG,
    ]
    options = (
        "stx.solve(K, y, method=stx.methods.Auto())",
        "stx.solve(K, y, method=stx.methods.CG())",
        "consider Chan circulant preconditioning with stx.methods.CG(preconditioner="
        "stx.preconditioning.circulant_preconditioner(K)); "
        "stx.preconditioning.circulant_preconditioner(K, kind='strang') is also an option "
        "when its positive definiteness is established",
        "stx.solve(K, y, method=stx.methods.GMRES())",
    )
    assert error.options == options
    assert str(error) == (
        "cannot answer  solve(K, y)\n  at       K\n  missing  no rule supplies apply\n"
        "  options  " + "\n           ".join(options)
    )
    assert error.details() == {
        "query": "solve(K, y)",
        "where": "K",
        "backend": "jax",
        "operators": [
            {
                "path": "K",
                "kind": "Toeplitz",
                "shape": [2, 2],
                "dtype": "float64",
                "promises": ["positive_definite"],
            }
        ],
        "attempts": [],
        "options": list(options),
    }


def test_toeplitz_spectrum_keeps_the_full_report_below_budget(remedy_trials):
    a = stx.toeplitz(np.exp(-np.arange(12.0)), stx.positive_definite)
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.eigvals(a), limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    error = failed.value
    assert len(remedy_trials) == 3
    options = (
        "limits=stx.Limits(max_dense_entries=144, max_column_loops=0)",
        "stx.eigvals(K, method=stx.methods.Lanczos(), key=..., k=1)",
        "stx.eigvals(K, method=stx.methods.LOBPCG(), key=..., k=1)",
    )
    reason = "forming the matrix needs 144 entries; Limits.max_dense_entries is 0"
    assert error.options == options
    assert str(error) == (
        f"cannot answer  eigvals(K)\n  at       K\n  missing  eigh: {reason}\n"
        "  options  " + "\n           ".join(options)
    )
    assert error.details() == {
        "query": "eigvals(K)",
        "where": "K",
        "backend": "jax",
        "operators": [
            {
                "path": "K",
                "kind": "Toeplitz",
                "shape": [12, 12],
                "dtype": "float64",
                "promises": ["positive_definite"],
            }
        ],
        "attempts": [
            {"at": "K", "rule": "eigvals_from_eigen", "reason": "needs an eigendecomposition of K"},
            {"at": "K", "rule": "eigvals_from_schur", "reason": "needs a Schur decomposition of K"},
            {"at": "K", "rule": "eigh", "reason": reason, "entries": 144},
            {"at": "K", "rule": None, "reason": "needs a diagonal matrix of K"},
            {"at": "K", "rule": "schur_factorization", "reason": reason, "entries": 144},
        ],
        "options": list(options),
        "required_limits": {"max_dense_entries": 144},
        "exceeded": {"dense_entries": {"formula": "144", "value": 144, "limit": 0}},
    }


def test_scalar_weight_remedies_use_the_active_builder():
    import jax.numpy as jnp

    a, b = stx.dense(jnp.eye(3)), stx.dense(jnp.eye(3))
    s = jnp.array(2.0)
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(
            stx.logdet(stx.kron(a, b) + s * stx.identity(9)),
            limits=stx.Limits(max_dense_entries=8),
        )
    assert failed.value.query == "logdet(K)"


def test_declining_solver_subclass_is_tried_independently(remedy_trials):
    class Picky(stx.methods.GMRES):
        pass

    @reduction(Apply, method=Picky)
    def picky_solve(a: Operator, vector, method):
        raise stx.Unsupported("this solver declines the system")

    rules = Rules((closure.apply_leaf, named.generalized_minimal_residual, picky_solve))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.solve(stx.dense(np.eye(3)), np.ones(3)), rules=rules, verify_residuals=False)
    assert any(type(layout.tree.method) is Picky for layout, *_ in remedy_trials)
    assert "stx.solve(K, y, method=stx.methods.GMRES())" in failed.value.options
    assert "Picky" not in str(failed.value)


def test_stored_dense_hermitian_remedy_survives_a_zero_formation_limit():
    @reduction(
        Trace,
        when=stx.hermitian,
        forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    )
    def stored_trace(a: Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    rules = Rules((stored_trace, factorizations.materialize_dense, closure.apply_leaf))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(
            stx.trace(stx.dense(np.eye(3))), rules=rules, limits=stx.Limits(max_dense_entries=0)
        )
    assert failed.value.options == ("stx.assume(K, stx.hermitian)",)


def test_composite_vector_length_remains_a_formula_in_the_checks_row():
    def checks(m, n):
        a = stx.diag(np.arange(1.0, m + 1))
        b = stx.diag(np.arange(1.0, n + 1))
        cost = stx.cost(stx.solve(stx.kron(a, b), np.ones(m * n)), names=[(a, "m"), (b, "n")])
        return cost.checks.flops

    first, second = checks(2, 3), checks(3, 5)
    assert first.terms == second.terms
    assert "m n" in str(first) and first.value != second.value


def test_factor_cost_and_verification_come_from_chosen_instructions():
    matrix = stx.dense(np.eye(3), stx.positive_definite)
    scalar = stx.logdet(matrix)
    plan = stx.plan((stx.solve(matrix, np.ones(3)), scalar))
    description = report.explain(plan._assembled)
    assert "cholesky" in description and "Golub & Van Loan" in description
    assert "apply_product  (K)" in description
    assert "solve_triangular  (the square-root factor of K)" in description
    assert "solve_triangular  (the square-root factor of K, adjoint)" in description
    assert "shared by" in description
    verified, relied = report.promises(plan._assembled)
    assert ("K", stx.positive_definite) in verified
    assert not set(verified).intersection(relied)
    stages = report.cost(plan._assembled, {"K": "n"})
    assert "n^3" in str(stages.factor.flops)
    assert stages.checks.flops.value > 0
    assert sum(stages.queries.values(), stages.factor + stages.checks) == plan._program.work
    rhs = (np.ones(3), np.arange(3.0))
    tree, legend = stx.explain(tuple(stx.solve(matrix, y) for y in rhs)).split("\nRules\n")
    shared = [line.strip() for line in tree.splitlines() if "cholesky" in line]
    assert len(shared) == 2 and "[shared by " in shared[0]
    assert shared[1] == "cholesky  (K)  [shared]"
    assert tree.count("through_a_form") == 2 and "Golub" not in tree
    (factor_entry,) = (line for line in legend.splitlines() if line.startswith("cholesky "))
    assert "Golub & Van Loan" in factor_entry
    assert sum(line.startswith("through_a_form  ") for line in legend.splitlines()) == 1


def test_a_stack_names_its_block_size_and_reports_promises_on_the_sliced_operator():
    blocks = np.broadcast_to(np.eye(3), (4, 3, 3))
    operator = stx.structures.mapped_direct_sum(
        lambda a: stx.dense(a, stx.positive_definite), blocks
    )
    plan = stx.plan(stx.solve(operator, np.ones(12)))
    assert ("K.operand", stx.positive_definite) in plan.verified
    assert ("K.operand", stx.hermitian) in plan.verified
    assert plan.relied_on == ()
    assert "cholesky  (K.operand)" in plan.explain()
    assert "solve_triangular  (the square-root factor of K.operand)" in plan.explain()
    named = plan._cost(paths={"K.operand": "m"})
    assert named.sizes == {"m": 3}
    assert "m^3" in str(named.queries["solve(K, y)"].flops)


def test_cg_explains_the_preconditioner_chosen_for_a_matrix_free_solve():
    operator = stx.linear(lambda x: 2 * x, (3, 3), np.float64, stx.positive_definite)
    rhs = np.ones(3)
    for preconditioner in (None, "auto"):
        query = stx.solve(operator, rhs, method=stx.methods.CG(preconditioner=preconditioner))
        assert "no preconditioner" in stx.explain(query)
    method = stx.methods.CG(preconditioner=stx.diag(np.arange(1.0, 4.0)))
    plan = stx.plan(stx.solve(operator, rhs, method=method))
    assert "preconditioner: Diagonal" in plan.explain()
    assert "method.preconditioner" in report.locations(plan._graph)


def test_explain_prints_a_one_term_sum_as_a_scaled_operator():
    matrix = stx.dense(np.eye(2))
    for weight, text in ((1, "A"), (-1, "-A"), (3, "3 * A"), (np.array(1.0), "c * A")):
        query = stx.apply(matrix * weight, np.ones(2))
        assert f"K = {text}" in stx.explain(query).splitlines()


@pytest.fixture
def factor_programs(monkeypatch):
    from importlib import import_module

    api = import_module("structax.api.factoring")
    programs = []
    run = api.run

    def record(program, *args):
        programs.append(program)
        return run(program, *args)

    monkeypatch.setattr(api, "run", record)
    return programs


def test_cg_reports_the_cached_preconditioner_factor_and_original_paths(factor_programs):
    def part(n, property):
        return stx.dense(np.diag(np.arange(1.0, n + 1)), property)

    a, b = (part(n, stx.positive_definite) for n in (3, 2))
    c, d, e, f = (part(n, stx.positive_semidefinite) for n in (3, 2, 3, 2))
    m = stx.kron(a, b)
    plan = stx.plan(
        stx.solve(m + stx.kron(c, d) + stx.kron(e, f), np.ones(6), method=stx.methods.CG()),
        rules=stx.api.default_rules.without("jacobi"),
    )
    tree = plan.explain().split("Rules")[0]
    assert "preconditioner: Kronecker (leading_terms)" in tree
    assert "cholesky  (K.terms[0].factors[0])" in tree

    saved = stx.factor(m, for_queries=(stx.solve,))
    (program,) = factor_programs
    cost = plan.cost()
    assert cost.factor.flops.value == program.work.flops.value
    assert cost.factor.stored_entries.value == program.work.stored_entries.value
    assert sum(cost.queries.values(), cost.checks + cost.factor) == plan._program.work
    locations = report.locations(stx.plan(stx.solve(saved, np.ones(6)))._graph)
    assert "K.operator.factors[0]" in locations
    assert not any("form" in path for path in locations)


def test_chan_factor_cost_includes_its_column_and_hermitian_verification(factor_programs):
    from structax.ir import Builder, Value
    from structax.ir.trace import live
    from structax.preconditioning.policy import chan

    column = 0.5 ** np.arange(32)
    a = stx.toeplitz(column, stx.positive_definite)
    rhs = np.ones(32)
    cg = stx.plan(
        stx.solve(a, rhs, method=stx.methods.CG()), rules=stx.api.default_rules.without("jacobi")
    )
    approximation = chan(a)
    stx.factor(approximation, for_queries=(stx.solve,))
    stx.factor(stx.assume(approximation, stx.positive_definite), for_queries=(stx.solve,))
    plain, verified = factor_programs
    symbolic = Value(column.shape, column.dtype)
    with Builder((symbolic,)) as b:
        m = chan(stx.toeplitz(symbolic, stx.positive_definite))
        column_program = b.finish(m.column)
        instructions, _ = live(column_program.body, (column_program.results[0].value,))
    preparation = sum((i.work for i in instructions), kernels.Work())
    n = len(column)
    # The tolerance uses abs/max over the full column and a scalar multiply.
    # The real column needs no conjugation. Off-diagonal verification subtracts
    # the reversed tail, takes absolute values, compares and reduces.
    # The tolerance constant replaces the plain factor's constant OK status.
    hermitian_check = kernels.Work(6 * n + 2, 5 * n + 4)
    real_spectrum = kernels.Work(n, n)
    expected = plain.work + hermitian_check + real_spectrum
    assert verified.work.flops == expected.flops
    assert verified.work.stored_entries == expected.stored_entries
    assert verified.work.depth > plain.work.depth
    assert dict(verified.work.kernel_flops)["fft"] == dict(plain.work.kernel_flops)["fft"]
    assert ("M", stx.hermitian) in cg.verified
    assert cg.cost().factor == preparation + verified.work
    assert "diagonalize_circulant  (M)" in cg.explain()


def test_cg_reports_the_promise_used_to_prove_its_sum_positive_definite():
    idx = np.array([0])
    leaf = stx.sparse(np.ones(1), idx, idx, (2, 2), stx.positive_semidefinite)
    matrix = leaf + stx.identity(2)
    limits = stx.Limits(max_dense_entries=0)

    def plan(a):
        return stx.plan(stx.solve(a, np.ones(2), method=stx.methods.CG()), limits=limits)

    derived = plan(matrix)
    assert derived.relied_on == (("K.terms[0]", stx.positive_semidefinite),)
    assert (
        "relied on  K.terms[0] positive_semidefinite  "
        "(K positive_definite by positive_definite_sum)" in derived.explain().splitlines()
    )

    direct = plan(stx.assume(matrix, stx.positive_definite))
    assert direct.relied_on == (("K", stx.positive_definite),)
    assert "relied on  K positive_definite" in direct.explain().splitlines()

    # The joint plan checks the sum's definiteness by Cholesky, given Hermitian symmetry.
    matrix = stx.assume(matrix, stx.hermitian)
    checked = stx.plan(
        (stx.solve(matrix, np.ones(2), method=stx.methods.CG()), stx.logdet(matrix)),
        limits=stx.Limits(max_dense_entries=4),
    )
    # Structural ordering selects the identity term as the preconditioner.
    assert checked.verified == (("K", stx.positive_definite),)
    assert checked.relied_on == (("K", stx.hermitian),)
    assert facts.positive_definite_sum not in checked.rules_used
    assert facts.identity_is_positive_definite not in checked.rules_used


def test_an_existential_fact_names_the_first_witness_in_either_term_order():
    psd, pd = stx.positive_semidefinite, stx.positive_definite
    a = stx.dense(np.eye(2), psd)
    b = stx.dense(2 * np.eye(2), psd, pd)
    c = stx.dense(3 * np.eye(2), psd, pd)
    for terms, first in (((a, b, c), 1), ((c, a, b), 0)):
        query = stx.solve(
            sum(terms[1:], terms[0]), np.ones(2), method=stx.methods.CG(preconditioner=None)
        )
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert {path for path, prop in plan.relied_on if prop == pd} == {f"K.terms[{first}]"}
        assert {path for path, prop in plan.relied_on if prop == psd} == {
            f"K.terms[{i}]" for i in range(3)
        }
        assert plan.explain() == plan.explain()


def test_a_gram_with_an_array_weight_needs_no_user_promise():
    column = np.ones((2, 1))
    x = stx.dense(column) * np.array(1.5) + stx.dense(2 * column)
    query = stx.solve(
        x @ x.T + stx.identity(2), np.ones(2), method=stx.methods.CG(preconditioner=None)
    )
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert plan.relied_on == ()
    assert "relied on" not in plan.explain()


def test_a_stack_fact_traces_the_promise_to_its_block_template():
    matrices = np.stack((2 * np.eye(2), 3 * np.eye(2)))
    stack = stx.structures.mapped_direct_sum(
        lambda a: stx.dense(a, stx.positive_definite), matrices
    )
    query = stx.solve(
        stack + stx.identity(4), np.ones(4), method=stx.methods.CG(preconditioner=None)
    )
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert plan.relied_on == (("K.terms[0].operand", stx.positive_definite),)


def test_key_remedy_uses_structured_refusal_and_method_contract():
    from structax.errors import MissingQueryKey

    class RandomTrace(Method):
        probe_arguments = ("key",)

    @reduction(Trace, method=RandomTrace)
    def estimate(a: Operator, key):
        if key is None:
            raise MissingQueryKey("A random input is required.")
        return kernels.sum(a.values)

    rules = Rules((estimate,))
    operator = stx.diag(np.arange(1.0, 5.0))
    method = RandomTrace()
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.trace(operator, method=method), rules=rules)
    assert failed.value.options == (f"pass key=<backend key> and keep method={method.describe()}",)
    with pytest.raises(stx.PlanningError) as exact:
        stx.plan(stx.trace(operator), rules=rules)
    assert any(f"method={method.describe()}, key=..." in s for s in exact.value.options)
    np.testing.assert_allclose(
        stx.compute(stx.trace(operator, method=method, key=jax.random.key(4)), rules=rules), 10
    )


@pytest.mark.parametrize("method", [None, stx.methods.CG()])
def test_method_remedies_keep_operand_names_and_output_keys(method):
    a = stx.linear(lambda x: 2 * x, (4, 4), np.float64)
    b = np.ones(4)
    names = [(a, "A, method=custom()"), (b, "rhs[0]")]
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(
            {"solve(K, y)": stx.solve(a, b, method=method)},
            names=names,
            limits=stx.Limits(max_dense_entries=0),
        )
    error = failed.value
    assert type(error) is stx.PlanningError
    assert not hasattr(error, "_graph") and not hasattr(error, "_work")
    if method is None:
        assert error.query == "solve(A, method=custom(), rhs[0])"
        assert (
            error.options[0] == "stx.solve(A, method=custom(), rhs[0], method=stx.methods.Auto())"
        )
    else:
        assert error.query == "solve(A, method=custom(), rhs[0], method=stx.methods.CG())"
        assert error.options[0] == "stx.assume(A, method=custom(), stx.positive_definite)"
    assert "stx.solve(A, method=custom(), rhs[0], method=stx.methods.GMRES())" in error.options
    task = json.loads(json.dumps(error.details()))
    assert task["output"] == "solve(K, y)"
    assert task["options"] == list(error.options)
    assert task["where"] == task["operators"][0]["path"] == "A, method=custom()"


def test_method_remedies_do_not_parse_the_query_label(monkeypatch):
    monkeypatch.setattr(report.QueryCall, "label", lambda call: "custom display")
    a = stx.linear(lambda x: 2 * x, (4, 4), np.float64)

    @stx.compute(limits=stx.Limits(max_dense_entries=0))
    def solve(matrix, rhs):
        return stx.solve(matrix, rhs)

    with pytest.raises(stx.PlanningError) as failed:
        solve.plan(a, np.ones(4))
    error = failed.value
    assert error.query == error.details()["query"] == "custom display"
    assert error.options[0] == "stx.solve(matrix, rhs, method=stx.methods.Auto())"
    assert "stx.solve(matrix, rhs, method=stx.methods.GMRES())" in error.options


@pytest.mark.parametrize("entry", ["named", "compute"])
def test_planning_error_pickle_preserves_public_diagnostics(entry):
    matrix = stx.diag(np.ones(4))
    rhs = np.ones(4)
    limits = stx.Limits(max_flops=0)

    @stx.compute(limits=limits)
    def apply(matrix, rhs):
        return matrix @ rhs

    with pytest.raises(stx.PlanningError) as failed:
        if entry == "named":
            stx.plan(matrix @ rhs, names=[(matrix, "matrix"), (rhs, "rhs")], limits=limits)
        else:
            apply(matrix, rhs)

    error = failed.value
    assert error.query == "apply(matrix, rhs)"
    assert error.details()["exceeded"]["flops"]["limit"] == 0
    context = error.context
    restored = pickle.loads(pickle.dumps(error))
    assert context is not None and error.context is context
    assert restored.context is None
    assert type(restored) is type(error)
    assert restored.args == error.args
    assert restored.details() == error.details()
    assert str(restored) == str(error)


def test_work_bindings_come_from_symbolic_cost_even_with_custom_format(monkeypatch):
    from structax.ir.pretty import ProgramPrinter

    monkeypatch.setattr(ProgramPrinter, "polynomial", lambda self, poly: "custom cost")
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.diag(np.ones(4)) @ np.ones(4), limits=stx.Limits(max_flops=0))
    error = failed.value
    value = error.details()["exceeded"]["flops"]["value"]
    assert error.missing == (
        f"the plan needs custom cost = {value} flops (n = 4); Limits.max_flops is 0",
    )


def test_method_remedies_use_public_query_and_property_paths():
    from structax.planner import diagnose

    call = report.QueryCall("cond", ("A",), None)
    assert call.remedy(stx.methods.HagerHigham().describe()) == (
        "stx.linalg.cond(A, method=stx.methods.HagerHigham())"
    )
    declarations = (("A", (stx.hermitian, stx.properties.positive_diagonal)),)
    assert diagnose._describe(declarations, {"A": "K"}) == (
        "stx.assume(K, stx.hermitian, stx.properties.positive_diagonal)"
    )


def test_method_remedies_translate_query_class_names_to_public_builders():
    a = stx.diag(np.ones(3))
    method = stx.methods.Arnoldi()
    projection = stx.linalg.krylov_projection(a, np.ones(3), method=method)
    for query, expected in (
        (projection, "stx.linalg.krylov_projection"),
        (stx.linalg.generalized_schur(a, a), "stx.linalg.generalized_schur"),
        (stx.singular_triplets(a), "stx.singular_triplets"),
    ):
        call = report.QueryCall(report.query_name(type(query)), ("A",), None)
        assert call.remedy(method.describe()).startswith(expected + "(")
