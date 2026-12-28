"""Sharing, resource limits and derivative reports for structured plans."""

from collections import Counter
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.ir import Region
from structax.ir.program import column_loops
from structax.planner.diagnose import method_probes
from structax.planner.pullback import Reverse
from structax.preconditioning.policy import prefixes
from structax.queries import Apply, DiagonalEntries, Eigenvalues, LogDet, Trace


def instructions(program):
    for instruction in program.body:
        yield instruction
        for value in instruction.inputs:
            if isinstance(value, Region):
                yield from instructions(value)


def counts(program):
    return Counter(instruction.op for instruction in instructions(program))


def lowrank(backend, middle=False):
    rng = np.random.default_rng(17)
    d = 2 + rng.random(10)
    u = rng.normal(size=(10, 2)) + 0.1j * rng.normal(size=(10, 2))
    c = np.array([[2, 0.2j], [-0.2j, 1.5]]) if middle else np.eye(2)
    basis = stx.dense(backend.array(u))
    operator = stx.diag(backend.array(d), stx.positive_definite)
    update = (
        basis @ stx.dense(backend.array(c), stx.positive_definite) @ basis.H
        if middle
        else basis @ basis.H
    )
    return operator + update, np.diag(d) + u @ c @ u.conj().T, backend.array(rng.normal(size=10))


@pytest.mark.slow
@pytest.mark.parametrize("middle", [False, True])
def test_joint_woodbury_has_one_core_factorization(backend, middle):
    operator, dense, rhs = lowrank(backend, middle)
    queries = stx.diagonal(stx.inv(operator)), stx.solve(operator, rhs), stx.logdet(operator)
    plan = stx.plan(queries, limits=stx.Limits(max_column_loops=0))
    factors = [ins for ins in plan._program.body if ins.op in ("cholesky", "lu")]
    core = [ins for ins in factors if ins.inputs[0] not in plan._program.inputs]
    assert len(core) == 1
    assert len(factors) == 1 + int(middle)
    assert "[shared]" in plan.explain()
    assert column_loops(plan._program) == 0
    answers = plan(queries)
    expected = (
        np.diag(np.linalg.inv(dense)),
        np.linalg.solve(dense, to_host_array(rhs)),
        np.linalg.slogdet(dense)[1],
    )
    for answer, reference in zip(answers, expected, strict=True):
        np.testing.assert_allclose(to_host_array(answer), reference, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("orientation", ["T", "H"])
@pytest.mark.parametrize("positive", [False, True])
def test_orientations_share_one_factorization(backend, orientation, positive):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    a = a @ a.conj().T + np.eye(5) if positive else a + 5 * np.eye(5)
    operator = stx.dense(backend.array(a), *((stx.positive_definite,) if positive else ()))
    b, c = backend.array(rng.normal(size=5)), backend.array(rng.normal(size=5))
    queries = stx.solve(operator, b), stx.solve(getattr(operator, orientation), c)
    plan = stx.plan(queries)
    assert counts(plan._program)["cholesky"] + counts(plan._program)["lu"] == 1
    assert "[shared]" in plan.explain()
    result = plan(queries)
    np.testing.assert_allclose(
        to_host_array(result[0]), np.linalg.solve(a, to_host_array(b)), rtol=2e-5, atol=2e-5
    )
    oriented = a.T if orientation == "T" else a.conj().T
    np.testing.assert_allclose(
        to_host_array(result[1]),
        np.linalg.solve(oriented, to_host_array(c)),
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivative_reports_are_symbolic_and_uniform(backend, mode, monkeypatch):
    operator, _, rhs = lowrank(backend)
    queries = stx.quadratic_form(stx.inv(operator), rhs), stx.logdet(operator)
    plan = stx.plan(queries, limits=stx.Limits(max_column_loops=0))
    from importlib import import_module

    api = import_module("structax.api.plans")

    def numerical_execution(*args, **kwargs):
        pytest.fail("reporting executed a numerical program")

    monkeypatch.setattr(api, "run", numerical_execution)
    explanation = plan.explain(derivative=mode)
    assert "Primal" in explanation and f"{mode.capitalize()} mode" in explanation
    assert "Reused from the forward plan:" in explanation
    cost = plan.cost(derivative=mode)
    assert cost == stx.cost(queries, derivative=mode, limits=stx.Limits(max_column_loops=0))
    assert f"{mode.capitalize()} mode" in stx.explain(
        queries, derivative=mode, names={operator.terms[0]: "D"}
    )
    assert any("primal:" in label for label in cost.queries)
    assert str(
        stx.cost(queries, names={operator.terms[0]: "n"}, derivative=mode, limits=plan.limits)
    )
    derivative = plan._reverse.scalar_program if mode == "reverse" else plan._forward.program
    assert counts(derivative)["cholesky"] == counts(derivative)["lu"] == 0
    assert column_loops(derivative) == 0


def test_invalid_derivative_mode():
    query = stx.logdet(stx.diag(np.ones(3), stx.positive_definite))
    for report in (stx.explain, stx.cost, stx.plan(query).explain, stx.plan(query).cost):
        with pytest.raises(ValueError, match="derivative"):
            report(*((query,) if report in (stx.explain, stx.cost) else ()), derivative="other")


@pytest.mark.parametrize("value", [-1, True, 1.2, "0"])
def test_column_loop_limit_validation(value):
    with pytest.raises(ValueError, match="column_loops"):
        stx.Limits(max_column_loops=value)


def test_column_loop_limit_and_inspection(backend):
    scale = backend.array(np.array(4.0, dtype=np.float32))
    operator = stx.linear(lambda x, s: s * x, (8, 8), np.dtype("float32"), inputs=(scale,))
    query = stx.diagonal(operator)
    plan = stx.plan(query)
    assert column_loops(plan._program) == 1
    assert "O(n^2)" in plan.explain()
    with stx.api.record_plans() as report:
        answer = plan(query)
    assert np.all(np.isfinite(to_host_array(answer)))
    assert any("column loop" in message for message in report.warnings)
    assert "O(n^2)" in str(report)
    with pytest.raises(stx.PlanningError, match="column_loops requires 1, limit 0"):
        stx.plan(query, limits=stx.Limits(max_column_loops=0))
    assert stx.plan(query, limits=stx.Limits(max_column_loops=np.int64(1)))


@pytest.mark.parametrize("structure", ["diagonal", "triangular", "banded", "kronecker", "woodbury"])
def test_structured_query_coverage_has_no_column_loops(backend, structure):
    d = backend.array(np.arange(1.0, 7))
    if structure == "woodbury":
        operator, _, rhs = lowrank(backend)
    else:
        diagonal = stx.diag(d, stx.positive_definite)
        operator = {
            "diagonal": lambda: diagonal,
            "triangular": lambda: stx.triangular(backend.array(np.diag(np.arange(1.0, 7)))),
            "banded": lambda: stx.banded(
                (backend.array(-0.1 * np.ones(5)), d, backend.array(-0.1 * np.ones(5))),
                (-1, 0, 1),
                stx.positive_definite,
            ),
            "kronecker": lambda: stx.kron(diagonal, stx.diag(backend.array(np.array([1.0, 2.0])))),
        }[structure]()
        rhs = backend.array(np.ones(operator.shape[0]))
    queries = stx.solve(operator, rhs), stx.diagonal(operator)
    plan = stx.plan(queries, limits=stx.Limits(max_column_loops=0))
    assert column_loops(plan._program) == 0
    plan(queries)


def test_reverse_retains_contractions_and_shares_fixed_work(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.cases import woodbury_nll_grad

    built = woodbury_nll_grad(12, np.random.default_rng(8))
    plan = stx.plan(built.queries)
    without_products = tuple(
        {
            path: (candidate, {key: value for key, value in saved.items() if key != "product"})
            for path, (candidate, saved) in group.items()
        }
        for group in plan._assembled.held
    )
    uncached = Reverse(replace(plan._assembled, held=without_products), plan.backend)
    cached = counts(plan._reverse.scalar_program)
    repeated = counts(uncached.scalar_program)
    assert cached["matmul"] < repeated["matmul"]
    prelude, residual, _ = plan._reverse._partition((True, True))
    prelude_counts = counts(prelude)
    assert prelude_counts["matmul"] == 1
    assert prelude_counts["solve_triangular"] == 2
    assert [
        tuple(map(int, ins.outputs[0].shape)) for ins in prelude.body if ins.op == "matmul"
    ] == [(12, 3)]
    repeated_prelude, _, _ = uncached._partition((True, True))
    assert counts(repeated_prelude)["matmul"] == 3
    assert set(prelude.body).isdisjoint(residual.body)
    for actual, expected in zip(
        built.structured(*built.arrays), built.dense(*built.arrays), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.torch
def test_torch_woodbury_gradient_matches_dense():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(5)
    d = torch.tensor(2 + rng.random(10), requires_grad=True)
    u = torch.tensor(rng.normal(size=(10, 2)), requires_grad=True)
    y = torch.tensor(rng.normal(size=10))
    basis = stx.dense(u)
    operator = stx.diag(d, stx.positive_definite) + basis @ basis.H
    quadratic, determinant = stx.compute(
        (stx.quadratic_form(stx.inv(operator), y), stx.logdet(operator))
    )
    actual = torch.autograd.grad((quadratic + determinant) / 2, (d, u))
    matrix = torch.diag(d) + u @ u.T
    expected = torch.autograd.grad(
        (y @ torch.linalg.solve(matrix, y) + torch.logdet(matrix)) / 2, (d, u)
    )
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right)


def test_auto_preconditioning_is_term_order_independent():
    from structax.ir import Builder, Value

    d = Value((8,), np.dtype("float64"))
    t = Value((8,), np.dtype("float64"))
    terms = (
        stx.diag(d, stx.positive_definite),
        stx.toeplitz(t, stx.positive_definite),
        stx.identity(8),
    )
    results = []
    with Builder((d, t)):
        for order in permutations(terms):
            operator = order[0] + order[1] + order[2]
            candidates = tuple(prefixes(operator))
            assert len(candidates) == 2
            results.append(tuple(map(repr, candidates)))
    assert all(item == results[0] for item in results)


def test_required_parameter_methods_are_not_silently_skipped():
    methods = tuple(
        method_probes(stx.api.default_rules, Apply, Trace, DiagonalEntries, LogDet, Eigenvalues)
    )
    names = {type(method).__name__ for method in methods}
    assert {
        "CG",
        "MINRES",
        "GMRES",
        "Lanczos",
        "LOBPCG",
        "SLQ",
        "Hutchinson",
        "HutchPP",
        "XTrace",
        "XDiag",
    } <= names


@pytest.mark.parametrize(
    ("query_kind", "expected"),
    [
        (stx.solve, ("CG", "MINRES", "GMRES")),
        (stx.eigvals, ("Lanczos", "LOBPCG")),
        (stx.logdet, ("SLQ",)),
    ],
)
def test_planning_error_lists_iterative_remedies(query_kind, expected):
    left = stx.toeplitz(np.exp(-np.arange(12.0)), stx.positive_definite)
    operator = left + stx.diag(np.arange(1.0, 13), stx.positive_definite)
    query = query_kind(operator, np.ones(12)) if query_kind is stx.solve else query_kind(operator)
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    text = str(failure.value)
    for name in expected:
        assert name in text
    if query_kind is not stx.solve:
        assert "key=..." in text


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivative_column_loops_obey_limits_before_execution(mode):
    from structax.functions.matrix_functions import expm

    operator = expm(stx.dense(np.diag([1.0, 2.0, 3.0]), stx.hermitian))
    query = stx.apply(operator, np.ones(3))
    plan = stx.plan(query)
    assert column_loops(plan._program) == 0
    assert "derivative column loop" in plan.explain(derivative=mode)
    with pytest.raises(stx.PlanningError, match="column_loops requires 1, limit 0"):
        stx.cost(query, derivative=mode, limits=stx.Limits(max_column_loops=0))


def test_duplicate_factorization_warning_uses_assembled_ir(backend):
    a = stx.dense(backend.array(np.diag([1.0, 2.0, 4.0])), stx.positive_definite)
    queries = stx.solve(a, backend.array(np.ones(3))), stx.eigvals(a)
    plan = stx.plan(queries)
    assert counts(plan._program)["cholesky"] == counts(plan._program)["eigh"] == 1
    assert "duplicate factorization of the same core" in plan.explain()
    with stx.api.record_plans() as inspection:
        plan(queries)
    assert any("duplicate factorization" in warning for warning in inspection.warnings)
    assert "Warnings" in inspection._repr_html_()


def test_column_limit_can_select_an_alternative_policy():
    query = stx.diagonal(stx.inv(stx.toeplitz(np.exp(-np.arange(8.0)), stx.positive_definite)))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64, max_column_loops=0))
    assert column_loops(plan._program) == 0
    answer = plan(query)
    expected = np.linalg.inv(np.exp(-np.abs(np.arange(8)[:, None] - np.arange(8))))
    np.testing.assert_allclose(answer, np.diag(expected), rtol=1e-6)


@pytest.mark.parametrize(
    ("quantity", "methods"),
    [(stx.trace, ("Hutchinson", "HutchPP", "XTrace")), (stx.diagonal, ("Hutchinson", "XDiag"))],
)
def test_inverse_estimator_remedies_include_keys_and_inner_solvers(quantity, methods):
    a = stx.toeplitz(np.exp(-np.arange(12.0)), stx.positive_definite)
    a = a + stx.diag(np.arange(1.0, 13), stx.positive_definite)
    with pytest.raises(stx.PlanningError) as failure:
        stx.plan(quantity(stx.inv(a)), limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    for estimator in methods:
        method = f"methods.{estimator}"
        assert any(
            f"stx.{method}(" in option
            and "inner_method=stx.methods.CG(" in option
            and "key=..." in option
            for option in failure.value.options
        )


def test_structured_kronecker_entry_maps_are_not_column_fallbacks():
    a = stx.kron(stx.dense(np.arange(9.0).reshape(3, 3)), stx.diag(np.array([1.0, 2.0])))
    query = stx.diagonal(a, offset=2)
    plan = stx.plan(query, limits=stx.Limits(max_column_loops=0))
    assert counts(plan._program)["map"] == 1
    assert column_loops(plan._program) == 0
    np.testing.assert_allclose(
        plan(query), np.diag(np.kron(np.arange(9.0).reshape(3, 3), np.diag([1.0, 2.0])), 2)
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_retained_quad_actions_mask_unseeded_nan_columns(backend):
    data = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
    diagonal = np.array([2.0, 3.0, 4.0])
    expected = -((data[:, 0] / diagonal) ** 2)
    if backend == "jax":
        import jax
        import jax.numpy as jnp

        rhs = jnp.asarray(data)

        def loss(d):
            return stx.compute(
                stx.quadratic_form(stx.inv(stx.diag(d, stx.positive_definite)), rhs)
            )[0]

        actual = jax.grad(loss)(jnp.asarray(diagonal))
    else:
        torch = pytest.importorskip("torch")

        rhs = torch.as_tensor(data)
        d = torch.tensor(diagonal, requires_grad=True)
        value = stx.compute(stx.quadratic_form(stx.inv(stx.diag(d, stx.positive_definite)), rhs))[0]
        (actual,) = torch.autograd.grad(value, (d,))
    np.testing.assert_allclose(to_host_array(actual), expected, rtol=2e-6)


@pytest.mark.slow
@pytest.mark.parametrize("promised", [False, True])
@pytest.mark.parametrize("middle_values", [(1.0, -0.2), (1.0, 0.0)])
def test_signed_or_singular_middle_shares_the_hermitian_core(backend, promised, middle_values):
    rng = np.random.default_rng(33)
    u = 0.1 * rng.normal(size=(8, 2))
    c = np.diag(middle_values)
    basis = stx.dense(backend.array(u))
    a = stx.diag(backend.array(np.ones(8)), stx.positive_definite)
    a = a + basis @ stx.dense(backend.array(c), stx.hermitian) @ basis.H
    if promised:
        a = stx.assume(a, stx.positive_definite)
    rhs = backend.array(np.ones(8))
    queries = stx.diagonal(stx.inv(a)), stx.solve(a, rhs), stx.logdet(a)
    plan = stx.plan(queries, limits=stx.Limits(max_column_loops=0))
    ops = counts(plan._program)
    assert ops["lu"] == 0
    # One Gram square-root decomposition and one core decomposition.
    assert ops["eigh"] == (1 if promised else 2)
    assert ops["cholesky"] == int(promised)
    assert "[shared]" in plan.explain()
    dense = np.eye(8) + u @ c @ u.T
    expected = (
        np.diag(np.linalg.inv(dense)),
        np.linalg.solve(dense, np.ones(8)),
        np.linalg.slogdet(dense)[1],
    )
    for answer, reference in zip(plan(queries), expected, strict=True):
        np.testing.assert_allclose(to_host_array(answer), reference, rtol=3e-5, atol=3e-5)


def test_shared_signed_core_keeps_failed_logdet_local_to_its_query():
    u = np.zeros((8, 2))
    u[0, 0] = 1
    basis = stx.dense(u)
    a = stx.diag(np.ones(8), stx.positive_definite)
    a = a + basis @ stx.dense(np.diag([-5.0, 0.0]), stx.hermitian) @ basis.H
    solution, determinant = stx.results((stx.solve(a, np.ones(8)), stx.logdet(a)))
    np.testing.assert_allclose(solution.value, [-0.25, 1, 1, 1, 1, 1, 1, 1], atol=1e-6)
    assert solution.ok
    assert not determinant.ok


def test_signed_middle_nll_gradient_reuses_fixed_core():
    import jax
    import jax.numpy as jnp

    u = jnp.asarray(0.1 * np.random.default_rng(3).normal(size=(8, 2)))
    c = jnp.diag(jnp.array([1.0, -0.2]))
    d, y = jnp.ones(8), jnp.arange(8.0)

    def loss(d, u, c):
        basis = stx.dense(u)
        a = stx.diag(d, stx.positive_definite) + basis @ stx.dense(c, stx.hermitian) @ basis.H
        a = stx.assume(a, stx.positive_definite)
        fit, determinant = stx.compute((stx.quadratic_form(stx.inv(a), y), stx.logdet(a)))
        return (fit + determinant) / 2

    def dense(d, u, c):
        a = jnp.diag(d) + u @ c @ u.T
        return (y @ jnp.linalg.solve(a, y) + jnp.linalg.slogdet(a)[1]) / 2

    for actual, expected in zip(
        jax.grad(loss, argnums=(0, 1, 2))(d, u, c),
        jax.grad(dense, argnums=(0, 1, 2))(d, u, c),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_fixed_random_key_derivative_reports(mode):
    import jax
    import jax.numpy as jnp

    a = stx.diag(jnp.array([1.1, 2.1, 1.7]), stx.positive_definite)
    b = stx.diag(jnp.array([1.5, 3.0, 2.5]), stx.positive_definite)
    query = stx.logdet(
        stx.inv(a) + b, method=stx.methods.SLQ(4, num_steps=2), key=jax.random.key(13)
    )
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert f"{mode.capitalize()} mode" in plan.explain(derivative=mode)
    assert any(mode in label for label in plan.cost(derivative=mode).queries)


@pytest.mark.parametrize(*representative_cases(("middle", [False, True])))
def test_joint_woodbury_has_one_core_factorization_smoke(backend, middle):
    test_joint_woodbury_has_one_core_factorization(backend, middle)


@pytest.mark.parametrize(*representative_cases(("mode", ["reverse", "forward"])))
def test_derivative_reports_are_symbolic_and_uniform_smoke(backend, mode, monkeypatch):
    test_derivative_reports_are_symbolic_and_uniform(backend, mode, monkeypatch)


@pytest.mark.parametrize(
    *representative_cases(("middle_values", [(1.0, -0.2), (1.0, 0.0)]), ("promised", [False, True]))
)
def test_signed_or_singular_middle_shares_the_hermitian_core_smoke(
    backend, promised, middle_values
):
    test_signed_or_singular_middle_shares_the_hermitian_core(backend, promised, middle_values)


def test_derivative_lookup_is_independent_of_the_cached_forward_graph():
    from concurrent.futures import ThreadPoolExecutor
    from weakref import ref

    with stx.use_backend("numpy"):
        matrix = stx.dense(np.array([[3.0, 1.0], [1.0, 4.0]]), stx.positive_definite)
        plan = stx.plan(stx.solve(matrix, np.ones(2)))
        original = plan._assembled.graph.operator_egraph
        before = tuple(original._terms)
        reverse = Reverse(plan._assembled, plan.backend)
        saved = reverse.saved
        assert saved.forms and saved.egraph is not original
        operator = next(iter(saved.forms)).operators.read()

        def lookup(i):
            return saved._class_saved(operator if i % 2 else stx.inv(operator))

        with ThreadPoolExecutor(4) as pool:
            values = list(pool.map(lookup, range(16)))
        assert values[1] is not None and all(v == values[1] for v in values[1::2])
        assert tuple(original._terms) == before
        owner = ref(reverse)
        del reverse
        assert owner() is None


def _shifted_queries(count):
    a = stx.diag(np.linspace(1.0, 1e6, 20), stx.positive_definite)
    shifted = [a + float(2**s) * stx.identity(20) for s in range(count)]
    return (
        *(stx.solve(c, np.ones(20)) for c in shifted),
        *(stx.logdet(c) for c in shifted),
    )


def test_independent_choices_are_decided_apart(monkeypatch):
    # Each shifted operator offers its own forms to its solve and its log-determinant.
    # Deciding them jointly doubled the search with every operator, so twelve exhausted
    # the default budget.
    queries = _shifted_queries(12)
    shifted = [np.linspace(1.0, 1e6, 20) + 2**s for s in range(12)]
    expected = [*(1 / d for d in shifted), *(np.log(d).sum() for d in shifted)]
    for value, reference in zip(stx.compute(queries), expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-12)

    # Splitting the search proves the same optimum as the joint search.
    from structax.api import clear_plan_caches
    from structax.planner import extract

    small = _shifted_queries(4)
    clear_plan_caches()
    split = stx.plan(small)
    monkeypatch.setattr(extract._Selection, "_independent", lambda self: None)
    clear_plan_caches()
    whole = stx.plan(small)
    clear_plan_caches()
    assert split._program.work == whole._program.work
    assert counts(split._program) == counts(whole._program)


def test_selection_keeps_large_repeat_counts_compressed():
    # A root asks one subproblem 2**63 times. A list with one entry per use cannot exist.
    from structax.planner.extract import _Selection

    nothing, form = (0, 0, 0, 0), (5, 0, 0, 0)
    candidates = {  # name: (goal, cost, needs as (child, pin, times))
        "form": (0, form, []),
        "per use": (1, (1, 0, 0, 0), []),
        "through the form": (1, nothing, [(0, None, 1)]),
        "other form": (2, form, []),
        "other per use": (3, (1, 0, 0, 0), []),
        "other through the form": (3, nothing, [(2, None, 1)]),
        "root": (4, nothing, [(1, None, 2**63), (3, None, 1)]),
    }
    selection = object.__new__(_Selection)
    selection.limit, selection.assignments = 1000, 0
    selection.best = selection.score = selection.max_uses = None
    # Each goal is numbered after the goals it needs.
    selection.goals = ["form", "answer", "other form", "other answer", "root"]
    selection.indices = {goal: i for i, goal in enumerate(selection.goals)}
    selection.shared = [True, False, True, False, False]
    selection.groups = [
        tuple(name for name, (goal, _, _) in candidates.items() if goal == g) for g in range(5)
    ]
    selection.cost = {name: cost for name, (_, cost, _) in candidates.items()}
    selection.needs = {name: needs for name, (_, _, needs) in candidates.items()}
    selection.original = {name: name for name in candidates}
    selection.agreements = {}
    selection.roots = Counter({4: 1})
    assert selection.run() == {
        "root": "root",
        "answer": "through the form",
        "form": "form",
        "other answer": "other per use",
    }


def test_suspended_derivative_lookup_preserves_forms_and_forward_branches():
    from structax.operators import Diagonal
    from structax.rules import Rules, rewrite

    visited = []

    @rewrite()
    def alternatives(a: Diagonal):
        if a.shape != (3, 3):
            return
        for i in range(2):
            visited.append(i)
            yield a

    with stx.use_backend("numpy"):
        matrix = stx.dense(np.eye(2) + 0.1, stx.positive_definite)
        plan = stx.plan(stx.solve(matrix, np.ones(2)))
        parent = plan._assembled.graph.operator_egraph
        trial = parent.fork()
        trial.add(stx.diag(np.ones(3)))
        rules = Rules((alternatives,))
        trial.saturate(rules, stx.Limits(search_budget=1))
        assert not trial.complete
        before = tuple(parent._terms), tuple(trial._terms)
        graph = replace(plan._assembled.graph, operator_egraph=trial)
        saved = Reverse(replace(plan._assembled, graph=graph), plan.backend).saved
        form, expected = next(iter(saved.forms.items()))
        operator = form.operators.read()
        assert saved._class_saved(operator, form.shape) is expected
        assert saved._class_saved(stx.inv(operator), form.shape) is None
        view = stx.diag(np.ones(4))
        assert saved._class_saved(view, form.shape) is None
        assert view in saved.egraph._lookup.ids
        assert saved._class_saved(operator, form.shape) is expected
        assert saved.egraph is not trial and saved.egraph is not parent
        assert before == (tuple(parent._terms), tuple(trial._terms))
        assert visited == [0]
        trial.saturate(rules, stx.Limits(search_budget=5))
        assert visited == [0, 1]
        assert trial.complete
