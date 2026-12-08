"""Sharing, resource limits and derivative reports for structured plans."""

from collections import Counter
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from support.cases import representative_cases

import structax as sx
from structax.ir import Region
from structax.ir.program import column_loops
from structax.planner.diagnose import method_probes
from structax.planner.preconditioners import choose
from structax.planner.pullback import Reverse
from structax.queries import Apply, Diag, Eigvals, LogDet, Trace


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    if request.param == "jax":
        import jax.numpy as jnp

        return jnp.asarray
    if request.param == "torch":
        torch = pytest.importorskip("torch")

        return torch.as_tensor
    return np.asarray


def host(value):
    return value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)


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
    basis = sx.dense(backend(u))
    operator = sx.diag(backend(d), sx.positive_definite)
    update = (
        basis @ sx.dense(backend(c), sx.positive_definite) @ basis.H if middle else basis @ basis.H
    )
    return operator + update, np.diag(d) + u @ c @ u.conj().T, backend(rng.normal(size=10))


@pytest.mark.slow
@pytest.mark.parametrize("middle", [False, True])
def test_joint_woodbury_has_one_core_factorization(backend, middle):
    operator, dense, rhs = lowrank(backend, middle)
    queries = sx.diagonal(sx.inv(operator)), sx.solve(operator, rhs), sx.logdet(operator)
    plan = sx.plan(queries, limits=sx.Limits(column_loops=0))
    factors = [ins for ins in plan.program.body if ins.op in ("cholesky", "lu")]
    core = [ins for ins in factors if ins.inputs[0] not in plan.program.inputs]
    assert len(core) == 1
    assert len(factors) == 1 + int(middle)
    assert "[shared]" in plan.explain()
    assert column_loops(plan.program) == 0
    answers = plan(queries)
    expected = (
        np.diag(np.linalg.inv(dense)),
        np.linalg.solve(dense, host(rhs)),
        np.linalg.slogdet(dense)[1],
    )
    for answer, reference in zip(answers, expected, strict=True):
        np.testing.assert_allclose(host(answer.value), reference, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("orientation", ["T", "H"])
@pytest.mark.parametrize("positive", [False, True])
def test_orientations_share_one_factorization(backend, orientation, positive):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    a = a @ a.conj().T + np.eye(5) if positive else a + 5 * np.eye(5)
    operator = sx.dense(backend(a), *((sx.positive_definite,) if positive else ()))
    b, c = backend(rng.normal(size=5)), backend(rng.normal(size=5))
    queries = sx.solve(operator, b), sx.solve(getattr(operator, orientation), c)
    plan = sx.plan(queries)
    assert counts(plan.program)["cholesky"] + counts(plan.program)["lu"] == 1
    assert "[shared]" in plan.explain()
    result = plan(queries)
    np.testing.assert_allclose(
        host(result[0].value), np.linalg.solve(a, host(b)), rtol=2e-5, atol=2e-5
    )
    oriented = a.T if orientation == "T" else a.conj().T
    np.testing.assert_allclose(
        host(result[1].value), np.linalg.solve(oriented, host(c)), rtol=2e-5, atol=2e-5
    )


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivative_reports_are_symbolic_and_uniform(backend, mode, monkeypatch):
    operator, _, rhs = lowrank(backend)
    queries = sx.quad(sx.inv(operator), rhs), sx.logdet(operator)
    plan = sx.plan(queries, limits=sx.Limits(column_loops=0))
    import structax.api as api

    def numerical_execution(*args, **kwargs):
        pytest.fail("reporting executed a numerical program")

    monkeypatch.setattr(api, "run", numerical_execution)
    explanation = plan.explain(derivative=mode)
    assert "Primal" in explanation and f"Derivative ({mode})" in explanation
    assert "[shared]" in explanation
    cost = plan.cost(derivative=mode)
    assert cost == sx.cost(queries, derivative=mode, limits=sx.Limits(column_loops=0))
    assert "Derivative" in sx.explain(queries, derivative=mode, names={operator.terms[0]: "D"})
    assert any("primal:" in label for label in cost.queries)
    assert str(plan.cost(paths={"K.terms[0]": "n"}, derivative=mode))
    derivative = plan.reverse.scalar_program if mode == "reverse" else plan.forward.program
    assert counts(derivative)["cholesky"] == counts(derivative)["lu"] == 0
    assert column_loops(derivative) == 0


def test_invalid_derivative_mode():
    query = sx.logdet(sx.diag(np.ones(3), sx.positive_definite))
    for report in (sx.explain, sx.cost, sx.plan(query).explain, sx.plan(query).cost):
        with pytest.raises(ValueError, match="derivative"):
            report(*((query,) if report in (sx.explain, sx.cost) else ()), derivative="other")


@pytest.mark.parametrize("value", [-1, True, 1.2, "0"])
def test_column_loop_limit_validation(value):
    with pytest.raises(ValueError, match="column_loops"):
        sx.Limits(column_loops=value)


def test_column_loop_limit_and_inspection(backend):
    scale = backend(np.array(4.0, dtype=np.float32))
    operator = sx.linear(lambda x, s: s * x, (8, 8), np.dtype("float32"), inputs=(scale,))
    query = sx.diagonal(operator)
    plan = sx.plan(query)
    assert column_loops(plan.program) == 1
    assert "O(n^2)" in plan.explain()
    with sx.inspect() as report:
        answer = plan(query)
    assert np.all(np.isfinite(host(answer.value)))
    assert any("column loop" in message for message in report.warnings)
    assert "O(n^2)" in str(report)
    with pytest.raises(sx.PlanningError, match="column_loops requires 1, limit 0"):
        sx.plan(query, limits=sx.Limits(column_loops=0))
    assert sx.plan(query, limits=sx.Limits(column_loops=np.int64(1)))


@pytest.mark.parametrize("structure", ["diagonal", "triangular", "banded", "kronecker", "woodbury"])
def test_structured_query_coverage_has_no_column_loops(backend, structure):
    d = backend(np.arange(1.0, 7))
    if structure == "woodbury":
        operator, _, rhs = lowrank(backend)
    else:
        diagonal = sx.diag(d, sx.positive_definite)
        operator = {
            "diagonal": lambda: diagonal,
            "triangular": lambda: sx.triangular(backend(np.diag(np.arange(1.0, 7)))),
            "banded": lambda: sx.banded(
                (backend(-0.1 * np.ones(5)), d, backend(-0.1 * np.ones(5))),
                (-1, 0, 1),
                sx.positive_definite,
            ),
            "kronecker": lambda: sx.kron(diagonal, sx.diag(backend(np.array([1.0, 2.0])))),
        }[structure]()
        rhs = backend(np.ones(operator.shape[0]))
    queries = sx.solve(operator, rhs), sx.diagonal(operator)
    plan = sx.plan(queries, limits=sx.Limits(column_loops=0))
    assert column_loops(plan.program) == 0
    plan(queries)


def test_reverse_retains_contractions_and_shares_fixed_work(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.cases import woodbury_nll_grad

    built = woodbury_nll_grad(12, np.random.default_rng(8))
    plan = sx.plan(built.queries)
    without_products = tuple(
        {
            path: (candidate, {key: value for key, value in saved.items() if key != "product"})
            for path, (candidate, saved) in group.items()
        }
        for group in plan.assembled.held
    )
    uncached = Reverse(replace(plan.assembled, held=without_products), plan.backend)
    cached = counts(plan.reverse.scalar_program)
    repeated = counts(uncached.scalar_program)
    assert cached["matmul"] < repeated["matmul"]
    prelude, residual, _ = plan.reverse._partition((True, True))
    assert counts(prelude)["matmul"] > 0
    assert set(prelude.body).isdisjoint(residual.body)
    for actual, expected in zip(
        built.structured(*built.arrays), built.dense(*built.arrays), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_torch_woodbury_gradient_matches_dense():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(5)
    d = torch.tensor(2 + rng.random(10), requires_grad=True)
    u = torch.tensor(rng.normal(size=(10, 2)), requires_grad=True)
    y = torch.tensor(rng.normal(size=10))
    basis = sx.dense(u)
    operator = sx.diag(d, sx.positive_definite) + basis @ basis.H
    quadratic, determinant = sx.compute((sx.quad(sx.inv(operator), y), sx.logdet(operator)))
    actual = torch.autograd.grad((quadratic.value + determinant.value) / 2, (d, u))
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
    terms = (sx.diag(d, sx.positive_definite), sx.toeplitz(t, sx.positive_definite), sx.identity(8))
    results = []
    with Builder((d, t)):
        for order in permutations(terms):
            operator = order[0] + order[1] + order[2]
            factory, approximation = choose(operator, lambda factory, candidate: True)
            results.append((factory, repr(approximation)))
    assert all(item == results[0] for item in results)


def test_required_parameter_methods_are_not_silently_skipped():
    methods = tuple(method_probes(sx.rules.default_rules, Apply, Trace, Diag, LogDet, Eigvals))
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
        (sx.solve, ("CG", "MINRES", "GMRES")),
        (sx.eigvals, ("Lanczos", "LOBPCG")),
        (sx.logdet, ("SLQ",)),
    ],
)
def test_planning_error_lists_iterative_remedies(query_kind, expected):
    left = sx.toeplitz(np.exp(-np.arange(12.0)), sx.positive_definite)
    operator = left + sx.diag(np.arange(1.0, 13), sx.positive_definite)
    query = query_kind(operator, np.ones(12)) if query_kind is sx.solve else query_kind(operator)
    with pytest.raises(sx.PlanningError) as failure:
        sx.plan(query, limits=sx.Limits(form=0, column_loops=0))
    text = str(failure.value)
    for name in expected:
        assert name in text
    if query_kind is not sx.solve:
        assert "key=..." in text


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivative_column_loops_obey_limits_before_execution(mode):
    from structax.operators import exp

    operator = exp(sx.dense(np.diag([1.0, 2.0, 3.0]), sx.hermitian))
    query = sx.apply(operator, np.ones(3))
    plan = sx.plan(query)
    assert column_loops(plan.program) == 0
    assert "derivative column loop" in plan.explain(derivative=mode)
    with pytest.raises(sx.PlanningError, match="column_loops requires 1, limit 0"):
        sx.cost(query, derivative=mode, limits=sx.Limits(column_loops=0))


def test_duplicate_factorization_warning_uses_assembled_ir(backend):
    a = sx.dense(backend(np.diag([1.0, 2.0, 4.0])), sx.positive_definite)
    queries = sx.solve(a, backend(np.ones(3))), sx.eigvals(a)
    plan = sx.plan(queries)
    assert counts(plan.program)["cholesky"] == counts(plan.program)["eigh"] == 1
    assert "duplicate factorization of the same core" in plan.explain()
    with sx.inspect() as inspection:
        plan(queries)
    assert any("duplicate factorization" in warning for warning in inspection.warnings)
    assert "Warnings" in inspection._repr_html_()


def test_column_limit_can_select_an_alternative_policy():
    query = sx.diagonal(sx.inv(sx.toeplitz(np.exp(-np.arange(8.0)), sx.positive_definite)))
    plan = sx.plan(query, limits=sx.Limits(form=64, column_loops=0))
    assert column_loops(plan.program) == 0
    answer = plan(query)
    expected = np.linalg.inv(np.exp(-np.abs(np.arange(8)[:, None] - np.arange(8))))
    np.testing.assert_allclose(answer.value, np.diag(expected), rtol=1e-6)


@pytest.mark.parametrize(
    ("quantity", "methods"),
    [(sx.trace, ("Hutchinson", "HutchPP", "XTrace")), (sx.diagonal, ("Hutchinson", "XDiag"))],
)
def test_inverse_estimator_remedies_include_keys_and_inner_solvers(quantity, methods):
    a = sx.toeplitz(np.exp(-np.arange(12.0)), sx.positive_definite)
    a = a + sx.diag(np.arange(1.0, 13), sx.positive_definite)
    with pytest.raises(sx.PlanningError) as failure:
        sx.plan(quantity(sx.inv(a)), limits=sx.Limits(form=0, column_loops=0))
    for method in methods:
        assert any(
            f"sx.{method}(" in option and "solve=sx.CG(" in option and "key=..." in option
            for option in failure.value.options
        )


def test_structured_kronecker_entry_maps_are_not_column_fallbacks():
    a = sx.kron(sx.dense(np.arange(9.0).reshape(3, 3)), sx.diag(np.array([1.0, 2.0])))
    query = sx.diagonal(a, offset=2)
    plan = sx.plan(query, limits=sx.Limits(column_loops=0))
    assert counts(plan.program)["map"] == 1
    assert column_loops(plan.program) == 0
    np.testing.assert_allclose(
        plan(query).value, np.diag(np.kron(np.arange(9.0).reshape(3, 3), np.diag([1.0, 2.0])), 2)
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
            return sx.compute(sx.quad(sx.inv(sx.diag(d, sx.positive_definite)), rhs)).value[0]

        actual = jax.grad(loss)(jnp.asarray(diagonal))
    else:
        torch = pytest.importorskip("torch")

        rhs = torch.as_tensor(data)
        d = torch.tensor(diagonal, requires_grad=True)
        value = sx.compute(sx.quad(sx.inv(sx.diag(d, sx.positive_definite)), rhs)).value[0]
        (actual,) = torch.autograd.grad(value, (d,))
    np.testing.assert_allclose(host(actual), expected, rtol=2e-6)


@pytest.mark.slow
@pytest.mark.parametrize("promised", [False, True])
@pytest.mark.parametrize("middle_values", [(1.0, -0.2), (1.0, 0.0)])
def test_signed_or_singular_middle_shares_the_hermitian_core(backend, promised, middle_values):
    rng = np.random.default_rng(33)
    u = 0.1 * rng.normal(size=(8, 2))
    c = np.diag(middle_values)
    basis = sx.dense(backend(u))
    a = sx.diag(backend(np.ones(8)), sx.positive_definite)
    a = a + basis @ sx.dense(backend(c), sx.hermitian) @ basis.H
    if promised:
        a = sx.assume(a, sx.positive_definite)
    rhs = backend(np.ones(8))
    queries = sx.diagonal(sx.inv(a)), sx.solve(a, rhs), sx.logdet(a)
    plan = sx.plan(queries, limits=sx.Limits(column_loops=0))
    ops = counts(plan.program)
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
        np.testing.assert_allclose(host(answer.value), reference, rtol=3e-5, atol=3e-5)


def test_shared_signed_core_keeps_failed_logdet_local_to_its_query():
    u = np.zeros((8, 2))
    u[0, 0] = 1
    basis = sx.dense(u)
    a = sx.diag(np.ones(8), sx.positive_definite)
    a = a + basis @ sx.dense(np.diag([-5.0, 0.0]), sx.hermitian) @ basis.H
    solution, determinant = sx.compute((sx.solve(a, np.ones(8)), sx.logdet(a)))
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
        basis = sx.dense(u)
        a = sx.diag(d, sx.positive_definite) + basis @ sx.dense(c, sx.hermitian) @ basis.H
        a = sx.assume(a, sx.positive_definite)
        fit, determinant = sx.compute((sx.quad(sx.inv(a), y), sx.logdet(a)))
        return (fit.value + determinant.value) / 2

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

    a = sx.diag(jnp.array([1.1, 2.1, 1.7]), sx.positive_definite)
    b = sx.diag(jnp.array([1.5, 3.0, 2.5]), sx.positive_definite)
    query = sx.logdet(sx.inv(a) + b, method=sx.SLQ(4, steps=2), key=jax.random.key(13))
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert f"Derivative ({mode})" in plan.explain(derivative=mode)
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
