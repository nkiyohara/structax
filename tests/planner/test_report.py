import json

import jax
import numpy as np
import pytest

import structax as sx
from structax import kernels
from structax.ir import ask
from structax.methods import Method
from structax.operators import Dense, Operator
from structax.planner import report
from structax.queries import Apply, Trace
from structax.rules import Rules, closure, factorizations, reduction, shapes
from structax.structures.sparse_direct import selected_inverse_entries, static_sparse

jax.config.update("jax_enable_x64", True)


def test_brief_explain_labels_shared_krylov_and_right_hand_sides():
    a = sx.dense(np.diag([2.0, 3.0, 5.0]), sx.positive_definite)
    b = np.ones(3)
    cg = sx.CG(rtol=1e-12, max_iterations=5, preconditioner=None)
    queries = (
        sx.solve(a, b, method=cg),
        sx.logdet(a, method=sx.SLQ(5, steps=3, solve=cg), key=jax.random.key(1)),
    )
    tree = sx.explain(queries, names=[(a, "P"), (b, "b")], brief=True)
    assert tree.startswith("solve(P, b, method=sx.CG(")
    assert all(heading not in tree for heading in ("\nRules", "\nrelied on", "\nstage"))
    first, second = (line for line in tree.splitlines() if "shared_krylov" in line)
    assert "[shared by solve(P, b, method=sx.CG(" in first
    assert second.endswith("[shared]")
    plan = sx.plan(queries)
    assert plan.explain(brief=True) == plan.explain().split("\n\nRules\n")[0]


def test_cost_names_array_right_hand_sides_without_naming_their_sizes():
    a = sx.dense(np.eye(3))
    x, y = np.ones(3), np.arange(3.0)
    queries = sx.apply(a, x), sx.apply(a, y)
    cost = sx.cost(queries, names=[(a, "n"), (x, "x"), (y, "v")])
    assert cost.sizes == {"n": 3}
    assert tuple(cost.queries) == ("apply(K, x)", "apply(K, v)")
    assert str(cost.queries["apply(K, v)"].flops) == "n^2"
    with pytest.raises(ValueError, match="named right-hand side"):
        sx.explain(queries, names=[(x.copy(), "x")])


def test_planning_error_names_operands_in_the_message_and_task():
    a = sx.linear(lambda x: 2 * x, (4, 4), np.float64)
    b = np.ones(4)
    query = sx.solve(a, b)
    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(query, names=[(a, "P"), (b, "b")], limits=sx.Limits(form=0))
    error = failed.value
    assert (error.query, error.where) == ("solve(P, b)", "P")
    assert "sx.solve(P, b, method=sx.GMRES())" in error.options
    assert error.task()["query"] == "solve(P, b)"
    assert error.task()["operators"][0]["path"] == "P"


@pytest.mark.parametrize("stored", [3, 8])
def test_toeplitz_order_can_be_named_even_when_the_column_is_shorter(stored):
    a = sx.toeplitz(0.5 ** np.arange(stored), n=8)
    cost = sx.cost(sx.apply(a, np.ones(8)), names={a: "n"})
    assert cost.sizes == {"n": 8}
    assert "n" in str(cost.queries["apply(K, y)"].flops)


def test_selected_inverse_entries_label():
    a = static_sparse(np.array([2.0]), [0], [0], (1, 1), sx.positive_definite)
    assert sx.explain(selected_inverse_entries(a, [0], [0]), brief=True).splitlines()[0] == (
        "selected_inverse_entries(K)"
    )


def test_a_concrete_scalar_jax_status_has_a_readable_name():
    result = jax.jit(lambda x: sx.compute(sx.trace(sx.dense(x))))(jax.numpy.eye(2))
    assert isinstance(result.status, jax.Array)
    assert result.status_name == "OK"
    assert "status=OK" in repr(result)


def test_failure_identifies_the_missing_promise_on_the_original_factor():
    @reduction(Apply, when=sx.hermitian)
    def hermitian_apply(a: Dense, vector):
        return a.matrix @ vector

    @reduction(Apply, method=sx.CG)
    def declined_iteration(a: Dense, vector, method):
        raise sx.Unsupported("iteration unavailable")

    left = sx.dense(np.eye(3), sx.hermitian)
    right = sx.dense(np.eye(3))
    query = sx.apply(left @ right, np.ones(3))
    rules = Rules((closure.apply_product, hermitian_apply, declined_iteration))
    with pytest.raises(sx.PlanningError) as failure:
        sx.plan(query, rules=rules, check=False)
    error = failure.value
    assert error.query == "apply(K, y)"
    assert error.where == "K.factors[1]"
    assert any("hermitian_apply" in reason and "hermitian" in reason for reason in error.missing)
    assert error.options == ("sx.assume(K.factors[1], sx.hermitian)",)
    task = json.loads(json.dumps(error.task()))
    assert task["where"] == error.where
    assert any(
        item["path"] == error.where and item["shape"] == [3, 3] for item in task["operators"]
    )
    assert task["attempts"]


def test_equal_sizes_on_distinct_inputs_keep_their_own_names():
    left = sx.dense(np.eye(3))
    right = sx.dense(np.eye(3))
    rhs = np.ones(3)
    queries = (sx.apply(left, rhs), sx.apply(right, rhs.copy()))
    rules = Rules((closure.apply_leaf,))
    plan = sx.plan(queries, rules=rules)
    assert set(report.locations(plan.graph)) == {"K[0]", "K[1]"}
    named = plan.cost(paths={"K[0]": "m", "K[1]": "n"})
    for names in ({left: "m", right: "n"}, [(left, "m"), (right, "n")]):
        assert str(sx.cost(queries, names=names, rules=rules)) == str(named)
        with pytest.raises(TypeError, match=r"by path.*sx\.cost\(queries, names="):
            plan.cost(paths=names)
    with pytest.raises(ValueError, match="not part of these queries"):
        sx.cost(queries, names={sx.dense(np.eye(3)): "m"}, rules=rules)
    assert str(named.queries["apply(K[0], y)"].flops) == "m^2"
    assert str(named.queries["apply(K[1], y)"].flops) == "n^2"
    assert named.sizes == {"m": 3, "n": 3}
    total = sum((x for x in named.queries.values()), named.factor + named.checks)
    assert total == plan.program.work
    with pytest.raises(ValueError, match="Unknown operator path"):
        report.cost(plan.assembled, {"K[5]": "x"})
    product = sx.kron(left, right)
    with pytest.raises(ValueError, match=r"K\.factors\[0\], K\.factors\[1\]"):
        sx.cost(sx.apply(product, np.ones(9)), names=[(product, "N")])


def test_explain_places_an_unnamed_intermediate_within_its_source():
    @reduction(Trace)
    def trace_via_diagonal_matrix(a: Dense):
        middle = sx.diag(kernels.diagonal(a.matrix))
        return kernels.sum(ask(sx.diagonal(middle)))

    query = sx.trace(sx.dense(np.eye(3)))
    rules = Rules((trace_via_diagonal_matrix, closure.diagonal_stored))
    tree = sx.explain(query, rules=rules).partition("\nRules")[0]
    assert "trace_via_diagonal_matrix  (K)" in tree
    assert "diagonal_stored  (within K)" in tree


def test_nested_solve_remedy_tries_gmres_and_keeps_the_estimator_and_limits():
    operator = sx.linear(lambda x: 2 * x, (4, 4), np.float64)
    query = sx.trace(sx.inv(operator), method=sx.HutchPP(12), key=jax.random.key(3))
    with pytest.raises(sx.PlanningError) as missing:
        sx.plan(query, limits=sx.Limits(form=0))
    assert any(
        option in missing.value.options
        for option in (
            "method=sx.HutchPP(probes=12, solve=sx.GMRES())",
            "method=sx.HutchPP(probes=12, solve=sx.BiCGSTAB())",
        )
    )
    assert not any("solve=sx.CG" in text for text in missing.value.options)
    with pytest.raises(sx.PlanningError) as over_limit:
        sx.plan(query, limits=sx.Limits(form=0, flops=1))
    assert not any("solve=" in text for text in over_limit.value.options)


@pytest.mark.parametrize("operator", [sx.identity(2), sx.permutation(np.array([1, 0]))])
def test_an_already_exact_inverse_explains_why_a_named_solver_cannot_run(operator):
    query = sx.solve(operator, np.ones(2), method=sx.CG())
    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(query)
    assert failed.value.where == "K"
    assert (
        "the inverse is exact here; the named method has nothing to solve" in failed.value.missing
    )
    assert "leave out method=" in failed.value.options
    with pytest.raises(sx.PlanningError) as unavailable:
        sx.plan(query, rules=Rules(()))
    assert "leave out method=" not in unavailable.value.options


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_slq_solve_remedy_needs_a_plan_for_the_derivative_itself(mode):
    a = sx.linear(
        lambda x, scale: scale * x,
        (4, 4),
        np.float64,
        sx.positive_definite,
        inputs=(np.ones(4),),
    )
    query = sx.logdet(
        a, method=sx.SLQ(probes=5, steps=2, derivative="logdet"), key=jax.random.key(3)
    )
    option = "method=sx.SLQ(probes=5, steps=2, solve=sx.CG(), derivative='logdet')"
    limits = sx.Limits(form=0)
    primal_flops = int(sx.plan(query, limits=limits).program.work.flops)
    for rules, budget, viable in (
        (sx.rules.default_rules, limits, True),
        (
            sx.rules.default_rules.without("conjugate_gradients", "generalized_minimal_residual"),
            limits,
            False,
        ),
        (sx.rules.default_rules, sx.Limits(form=0, flops=primal_flops), False),
    ):
        plan = sx.plan(query, rules=rules, limits=budget)
        with pytest.raises(sx.Unsupported) as failed:
            if mode == "forward":
                _ = plan.forward.program
            else:
                _ = plan.reverse.scalar_program
        assert (option in str(failed.value)) == viable


def test_raising_a_formation_limit_is_only_offered_if_it_supplies_the_answer():
    @reduction(Trace, forms=lambda a: (shapes.Request(a, shapes.dense),))
    def stored_trace(a: Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    query = sx.trace(sx.diag(np.ones(4)))
    rules = Rules((stored_trace, factorizations.form_matrix, closure.apply_leaf))
    with pytest.raises(sx.PlanningError) as failure:
        sx.plan(query, rules=rules)
    assert failure.value.options == ("limits=sx.Limits(form=16)",)
    with pytest.raises(sx.PlanningError) as missing_action:
        sx.plan(query, rules=rules.without("apply_leaf"))
    assert missing_action.value.options == ()

    with pytest.raises(sx.PlanningError) as joint:
        sx.plan((sx.trace(sx.diag(np.ones(2))), query), rules=rules, limits=sx.Limits(form=0))
    assert joint.value.options == ("limits=sx.Limits(form=16)",)
    assert any("needs 4 entries" in reason for reason in joint.value.missing)


def test_a_named_method_is_tried_alone_and_with_its_own_missing_promise():
    class StoredTrace(Method):
        pass

    @reduction(Trace, when=sx.hermitian, method=StoredTrace)
    def stored_trace(a: Dense, method):
        if a.shape[0] != 2:
            raise sx.Unsupported("this method needs two rows")
        return kernels.sum(kernels.diagonal(a.matrix))

    rules = Rules((stored_trace,))
    with pytest.raises(sx.PlanningError) as viable:
        sx.plan(sx.trace(sx.dense(np.eye(2), sx.hermitian)), rules=rules)
    assert len(viable.value.options) == 1
    assert "StoredTrace()" in viable.value.options[0]
    with pytest.raises(sx.PlanningError) as missing_property:
        sx.plan(sx.trace(sx.dense(np.eye(2))), rules=rules)
    assert missing_property.value.options == (
        "sx.assume(K, sx.hermitian) with method=StoredTrace()",
    )
    with pytest.raises(sx.PlanningError) as unavailable:
        sx.plan(sx.trace(sx.dense(np.eye(3))), rules=rules)
    assert unavailable.value.options == ()


def test_solve_offers_the_missing_factor_promise_a_named_iteration_and_a_form_limit():
    a = sx.dense(np.diag([1.0, 2.0, 3.0]))
    b = sx.dense(np.diag([1.0, 2.0]))
    c = sx.dense(np.eye(3), sx.positive_semidefinite)
    d = sx.dense(np.eye(2), sx.positive_semidefinite)
    operator = sx.kron(a, b) + sx.kron(c, d)
    rhs = np.ones(6)
    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(sx.solve(operator, rhs))
    assert failed.value.where == "K.terms[0].factors[0], K.terms[1].factors[0]"
    assert failed.value.missing == ("pencil: requires positive_definite on K.terms[0].factors[0]",)
    assert set(failed.value.options) == {
        "sx.assume(K.terms[0].factors[0], sx.positive_definite)",
        "sx.assume(K.terms[0].factors[1], sx.positive_definite)",
        "sx.assume(K, sx.positive_definite) with method=sx.CG()",
        "sx.assume(K, sx.positive_definite) with method=sx.Chebyshev()",
        "sx.assume(K, sx.positive_definite) with method=sx.FlexibleCG()",
        "sx.assume(K, sx.positive_definite) with method=sx.BlockCG()",
        "sx.assume(K, sx.hermitian) with method=sx.MINRES()",
        "sx.solve(K, y, method=sx.GMRES())",
        "sx.solve(K, y, method=sx.BiCGSTAB())",
        "sx.solve(K, y, method=sx.FlexibleGMRES())",
        "sx.solve(K, y, method=sx.BlockGMRES())",
        "limits=sx.Limits(form=36)",
    }


def test_composite_vector_length_remains_a_formula_in_the_checks_row():
    def checks(m, n):
        a = sx.diag(np.arange(1.0, m + 1))
        b = sx.diag(np.arange(1.0, n + 1))
        cost = sx.cost(sx.solve(sx.kron(a, b), np.ones(m * n)), names=[(a, "m"), (b, "n")])
        return cost.checks.flops

    first, second = checks(2, 3), checks(3, 5)
    assert first.terms == second.terms
    assert "m n" in str(first) and first.value != second.value


def test_factor_cost_and_verification_come_from_chosen_instructions():
    matrix = sx.dense(np.eye(3), sx.positive_definite)
    scalar = sx.logdet(matrix)
    plan = sx.plan((sx.solve(matrix, np.ones(3)), scalar))
    description = report.explain(plan.assembled)
    assert "cholesky" in description and "Golub & Van Loan" in description
    assert "apply_product  (K)" in description
    assert "solve_triangular  (the root of K)" in description
    assert "solve_triangular  (the root of K, adjoint)" in description
    assert "shared by" in description
    verified, relied = report.promises(plan.assembled)
    assert ("K", sx.positive_definite) in verified
    assert not set(verified).intersection(relied)
    stages = report.cost(plan.assembled, {"K": "n"})
    assert "n^3" in str(stages.factor.flops)
    assert stages.checks.flops.value > 0
    assert sum(stages.queries.values(), stages.factor + stages.checks) == plan.program.work
    rhs = (np.ones(3), np.arange(3.0))
    tree, legend = sx.explain(tuple(sx.solve(matrix, y) for y in rhs)).split("\nRules\n")
    shared = [line.strip() for line in tree.splitlines() if "cholesky" in line]
    assert len(shared) == 2 and "[shared by " in shared[0]
    assert shared[1] == "cholesky  (K)  [shared]"
    assert tree.count("through_a_form") == 2 and "Golub" not in tree
    (factor_entry,) = (line for line in legend.splitlines() if line.startswith("cholesky "))
    assert "Golub & Van Loan" in factor_entry
    assert sum(line.startswith("through_a_form  ") for line in legend.splitlines()) == 1


def test_a_stack_names_its_block_size_and_reports_promises_on_the_sliced_operator():
    blocks = np.broadcast_to(np.eye(3), (4, 3, 3))
    operator = sx.direct_sum(lambda a: sx.dense(a, sx.positive_definite), blocks)
    plan = sx.plan(sx.solve(operator, np.ones(12)))
    assert ("K.operand", sx.positive_definite) in plan.verified
    assert ("K.operand", sx.hermitian) in plan.relied_on
    assert "cholesky  (K.operand)" in plan.explain()
    assert "solve_triangular  (the root of K.operand)" in plan.explain()
    named = plan.cost(paths={"K.operand": "m"})
    assert named.sizes == {"m": 3}
    assert "m^3" in str(named.queries["solve(K, y)"].flops)


def test_cg_explains_the_preconditioner_chosen_for_a_matrix_free_solve():
    operator = sx.linear(lambda x: 2 * x, (3, 3), np.float64, sx.positive_definite)
    rhs = np.ones(3)
    for preconditioner in (None, "auto"):
        query = sx.solve(operator, rhs, method=sx.CG(preconditioner=preconditioner))
        assert "no preconditioner" in sx.explain(query)
    method = sx.CG(preconditioner=sx.diag(np.arange(1.0, 4.0)))
    plan = sx.plan(sx.solve(operator, rhs, method=method))
    assert "preconditioner: Diagonal" in plan.explain()
    assert "method.preconditioner" in report.locations(plan.graph)


def test_explain_prints_a_one_term_sum_as_a_scaled_operator():
    matrix = sx.dense(np.eye(2))
    for weight, text in ((1, "A"), (-1, "-A"), (3, "3 * A"), (np.array(1.0), "c * A")):
        query = sx.apply(matrix * weight, np.ones(2))
        assert f"K = {text}" in sx.explain(query).splitlines()


@pytest.fixture
def factor_programs(monkeypatch):
    from structax import api

    programs = []
    run = api.run

    def record(program, *args):
        programs.append(program)
        return run(program, *args)

    monkeypatch.setattr(api, "run", record)
    return programs


def test_cg_reports_the_cached_preconditioner_factor_and_original_paths(factor_programs):
    def part(n, property):
        return sx.dense(np.diag(np.arange(1.0, n + 1)), property)

    a, b = (part(n, sx.positive_definite) for n in (3, 2))
    c, d, e, f = (part(n, sx.positive_semidefinite) for n in (3, 2, 3, 2))
    m = sx.kron(a, b)
    plan = sx.plan(sx.solve(m + sx.kron(c, d) + sx.kron(e, f), np.ones(6), method=sx.CG()))
    tree = plan.explain().split("Rules")[0]
    assert "preconditioner: Kronecker (leading_terms)" in tree
    assert "cholesky  (K.terms[0].factors[0])" in tree

    saved = sx.factor(m, serve=(sx.solve,))
    (program,) = factor_programs
    cost = plan.cost()
    assert cost.factor.flops.value == program.work.flops.value
    assert cost.factor.memory.value == program.work.memory.value
    assert sum(cost.queries.values(), cost.checks + cost.factor) == plan.program.work
    locations = report.locations(sx.plan(sx.solve(saved, np.ones(6))).graph)
    assert "K.original.factors[0]" in locations
    assert not any("form" in path for path in locations)


def test_chan_factor_cost_includes_its_column_and_hermitian_verification(factor_programs):
    from structax.ir import Builder, Value
    from structax.ir.trace import live
    from structax.planner.preconditioners import chan

    column = 0.5 ** np.arange(32)
    a = sx.toeplitz(column, sx.positive_definite)
    rhs = np.ones(32)
    cg = sx.plan(sx.solve(a, rhs, method=sx.CG()))
    approximation = chan(a)
    sx.factor(approximation, serve=(sx.solve,))
    sx.factor(sx.assume(approximation, sx.positive_definite), serve=(sx.solve,))
    plain, verified = factor_programs
    symbolic = Value(column.shape, column.dtype)
    with Builder((symbolic,)) as b:
        m = chan(sx.toeplitz(symbolic, sx.positive_definite))
        instructions, _ = live(b.body, (m.column,))
    preparation = sum((i.work for i in instructions), kernels.Work())
    n = len(column)
    # The tolerance uses abs/max over the full column and a scalar multiply.
    # Off-diagonal verification conjugates, subtracts, takes absolute values,
    # compares and reduces; the leading entry and combined guard are scalar.
    # The tolerance constant replaces the plain factor's constant OK status.
    hermitian_check = kernels.Work(7 * n + 1, 6 * n + 3)
    real_spectrum = kernels.Work(n, n)
    expected = plain.work + hermitian_check + real_spectrum
    assert verified.work.flops == expected.flops
    assert verified.work.memory == expected.memory
    assert verified.work.depth > plain.work.depth
    assert dict(verified.work.kernel_flops)["fft"] == dict(plain.work.kernel_flops)["fft"]
    assert ("M", sx.hermitian) in cg.verified
    assert cg.cost().factor == preparation + verified.work
    assert "diagonalize_circulant  (M)" in cg.explain()


def test_cg_reports_the_promise_used_to_prove_its_sum_positive_definite():
    idx = np.array([0])
    leaf = sx.sparse(np.ones(1), idx, idx, (2, 2), sx.positive_semidefinite)
    matrix = leaf + sx.identity(2)
    limits = sx.Limits(form=0)

    def plan(a):
        return sx.plan(sx.solve(a, np.ones(2), method=sx.CG()), limits=limits)

    derived = plan(matrix)
    assert derived.relied_on == (("K.terms[0]", sx.positive_semidefinite),)
    assert (
        "relied on  K.terms[0] positive_semidefinite  "
        "(K positive_definite by positive_definite_sum)" in derived.explain().splitlines()
    )

    direct = plan(sx.assume(matrix, sx.positive_definite))
    assert direct.relied_on == (("K", sx.positive_definite),)
    assert "relied on  K positive_definite" in direct.explain().splitlines()

    # The joint plan checks the sum's definiteness by Cholesky, given Hermitian symmetry.
    matrix = sx.assume(matrix, sx.hermitian)
    checked = sx.plan(
        (sx.solve(matrix, np.ones(2), method=sx.CG()), sx.logdet(matrix)), limits=sx.Limits(form=4)
    )
    # Structural ordering selects the identity term as the preconditioner.
    assert checked.verified == (("K", sx.positive_definite),)
    assert checked.relied_on == (("K", sx.hermitian),)
    assert sx.rules.facts.positive_definite_sum not in checked.rules_used
    assert sx.rules.facts.identity_is_positive_definite not in checked.rules_used


def test_an_existential_fact_names_the_first_witness_in_either_term_order():
    psd, pd = sx.positive_semidefinite, sx.positive_definite
    a = sx.dense(np.eye(2), psd)
    b = sx.dense(2 * np.eye(2), psd, pd)
    c = sx.dense(3 * np.eye(2), psd, pd)
    for terms, first in (((a, b, c), 1), ((c, a, b), 0)):
        query = sx.solve(sum(terms[1:], terms[0]), np.ones(2), method=sx.CG(preconditioner=None))
        plan = sx.plan(query, limits=sx.Limits(form=0))
        assert {path for path, prop in plan.relied_on if prop == pd} == {f"K.terms[{first}]"}
        assert {path for path, prop in plan.relied_on if prop == psd} == {
            f"K.terms[{i}]" for i in range(3)
        }
        assert plan.explain() == plan.explain()


def test_a_gram_with_an_array_weight_needs_no_user_promise():
    column = np.ones((2, 1))
    x = sx.dense(column) * np.array(1.5) + sx.dense(2 * column)
    query = sx.solve(x @ x.T + sx.identity(2), np.ones(2), method=sx.CG(preconditioner=None))
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert plan.relied_on == ()
    assert "relied on" not in plan.explain()


def test_a_stack_fact_traces_the_promise_to_its_block_template():
    matrices = np.stack((2 * np.eye(2), 3 * np.eye(2)))
    stack = sx.direct_sum(lambda a: sx.dense(a, sx.positive_definite), matrices)
    query = sx.solve(stack + sx.identity(4), np.ones(4), method=sx.CG(preconditioner=None))
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert plan.relied_on == (("K.terms[0].operand", sx.positive_definite),)
