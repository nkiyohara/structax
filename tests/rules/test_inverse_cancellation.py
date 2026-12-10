"""Inverse cancellation preserves values, checks, derivatives and search size."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import default_rules
from structax.ir import Builder, Value
from structax.operators import Factored, Inverse, Product, same
from structax.planner.search import _Search
from structax.rules import cancellation
from structax.rules.core import infer

RULES = default_rules

KINDS = ("inverse_left", "inverse_right", "root_left", "root_right", "gram_left", "gram_right")


def arrays(complex_values=False):
    rng = np.random.default_rng(92)
    a = np.tril(rng.normal(size=(4, 4))) + 4 * np.eye(4)
    b = rng.normal(size=(4, 3))
    if complex_values:
        a = a + 0.2j * np.tril(rng.normal(size=a.shape))
        b = b + 0.2j * rng.normal(size=b.shape)
    return a, b


def expression(a, kind, inverse=stx.inv):
    return {
        "inverse_left": lambda: inverse(a) @ a,
        "inverse_right": lambda: a @ inverse(a),
        "root_left": lambda: inverse(a @ a.H) @ a,
        "root_right": lambda: a.H @ inverse(a @ a.H),
        "gram_left": lambda: inverse(a.H @ a) @ a.H,
        "gram_right": lambda: a @ inverse(a.H @ a),
    }[kind]()


def reference(a, b, kind, xp=np):
    ah = xp.conj(a.T)
    if kind == "inverse_left":
        return xp.linalg.solve(a, a @ b)
    if kind == "inverse_right":
        return a @ xp.linalg.solve(a, b)
    if kind == "root_left":
        return xp.linalg.solve(a @ ah, a @ b)
    if kind == "root_right":
        return ah @ xp.linalg.solve(a @ ah, b)
    if kind == "gram_left":
        return xp.linalg.solve(ah @ a, ah @ b)
    return a @ xp.linalg.solve(ah @ a, b)


def convert(backend, value):
    if backend == "torch":
        return pytest.importorskip("torch").as_tensor(value)
    return jnp.asarray(value) if backend == "jax" else value


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_dense_values_and_plan(backend, complex_values, kind):
    if backend == "torch":
        pytest.importorskip("torch")
    a, b = arrays(complex_values)
    with stx.use_backend(backend):
        operator = stx.dense(convert(backend, a), stx.invertible)
        query = stx.apply(expression(operator, kind), convert(backend, b))
        plan = stx.plan(query, rules=RULES)
        answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, reference(a, b, kind), atol=2e-13, rtol=2e-13)
    ops = [ins.op for ins in plan._program.body]
    assert ops.count("lu") == 1
    assert "cholesky" not in ops
    assert ops.count("solve_triangular") == (0 if kind.startswith("inverse") else 2)
    # No coefficient-sized multiplication can form either Gram matrix.
    assert not any(
        ins.op == "matmul" and tuple(ins.outputs[0].shape) == (4, 4) for ins in plan._program.body
    )
    rule = "cancel_inverse_product" if kind.startswith("inverse") else "cancel_inverse_root_factor"
    assert rule in plan.explain()


@pytest.mark.parametrize("kind", KINDS[2:])
@pytest.mark.parametrize("canonical", [False, True])
def test_triangular_root_uses_one_substitution(kind, canonical):
    a, b = arrays(True)
    with stx.use_backend("numpy"):
        operator = stx.assume(stx.triangular(a, lower=True), stx.invertible)
        inverse = stx.inv if canonical else Inverse
        query = stx.apply(expression(operator, kind, inverse), b)
        plan = stx.plan(query, rules=RULES)
        answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, reference(a, b, kind), atol=2e-13)
    assert sum(ins.op == "solve_triangular" for ins in plan._program.body) == 1
    assert "cancel_inverse_root_factor" in plan.explain()


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("promised", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_singular_factors_never_succeed(backend, complex_values, kind, promised, check):
    if backend == "torch":
        pytest.importorskip("torch")
    a, b = arrays(complex_values)
    a[-1] = 0
    with stx.use_backend(backend):
        operator = stx.dense(convert(backend, a), *((stx.invertible,) if promised else ()))
        query = stx.apply(expression(operator, kind), convert(backend, b))
        result = stx.results(query, rules=RULES, verify_residuals=check)
    assert np.all(np.isin(result.status, [stx.Status.UNRESOLVED, stx.Status.VIOLATED]))
    assert not result.ok


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_gradients(backend, complex_values, kind):
    a, b = arrays(complex_values)
    b = convert(backend, b)

    def structured(x):
        operator = stx.dense(x, stx.invertible)
        value = stx.compute(stx.apply(expression(operator, kind), b), rules=RULES)
        return (value.conj() * value).real.sum()

    if backend == "jax":
        x = jnp.asarray(a)

        def dense(x):
            value = reference(x, b, kind, jnp)
            return jnp.real(jnp.vdot(value, value))

        np.testing.assert_allclose(jax.grad(structured)(x), jax.grad(dense)(x), atol=2e-12)
        direction = jnp.asarray(np.cos(a))
        np.testing.assert_allclose(
            jax.jvp(structured, (x,), (direction,)),
            jax.jvp(dense, (x,), (direction,)),
            atol=2e-12,
        )
        np.testing.assert_allclose(jax.jit(structured)(x), dense(x), atol=2e-12)
    else:
        torch = pytest.importorskip("torch")
        x = torch.tensor(a, requires_grad=True)
        with stx.use_backend("torch"):
            result = structured(x)
        actual = torch.autograd.grad(result, x)[0]
        dense_value = reference(x, b, kind, torch)
        expected = torch.autograd.grad((dense_value.conj() * dense_value).real.sum(), x)[0]
        np.testing.assert_allclose(actual.detach(), expected.detach(), atol=2e-12)


def test_surrounding_factors_and_multiple_pairs():
    a, b = arrays(True)
    with stx.use_backend("numpy"):
        operator = stx.dense(a, stx.invertible)
        left, right = stx.diag(np.arange(1.0, 5)), stx.diag(np.arange(2.0, 6))
        product = left @ stx.inv(operator) @ operator @ operator @ stx.inv(operator) @ right
        query = stx.apply(product, b)
        plan = stx.plan(query, rules=RULES)
        answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(
        answer.value, np.arange(1.0, 5)[:, None] * np.arange(2.0, 6)[:, None] * b
    )
    assert not any(ins.op == "solve_triangular" for ins in plan._program.body)


def test_inferred_promise_and_general_operator():
    a, b = arrays()
    with stx.use_backend("numpy"):
        operator = stx.assume(stx.dense(a @ a.T) + stx.identity(4), stx.positive_definite)
        query = stx.apply(stx.inv(operator) @ operator, b)
        plan = stx.plan(query, rules=RULES)
        result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(result.value, b, atol=2e-13)
    assert "cancel_inverse_product_query" in plan.explain()


def test_factored_equality_matches_without_array_comparisons():
    matrix = Value((4, 4), np.dtype("complex128"))
    status = Value((), np.dtype("int32"))
    root = stx.dense(matrix, stx.invertible)
    original = stx.dense(Value((4, 4), np.dtype("complex128")), stx.positive_definite)
    factored = Factored(original, root @ root.H, status)
    product = Product((Inverse(factored), root))
    with Builder((matrix, status), properties=lambda a: infer(a, RULES)):
        rewritten = tuple(cancellation.cancel_inverse_root_factor.body(product))
    assert len(rewritten) == 1
    assert same(rewritten[0].terms[0], stx.inv(root).H)
    assert status in rewritten[0].weights[0].guards


@pytest.mark.slow
@pytest.mark.parametrize("k", [6, pytest.param(10, marks=pytest.mark.slow)])
def test_lowrank_expansions_do_not_increase(k, monkeypatch):
    from support.lowrank import low_rank_problem, operator

    from structax.api import clear_plan_caches

    counts = []
    expand = _Search.expand

    def counted(self, goal):
        counts[-1] += 1
        return expand(self, goal)

    monkeypatch.setattr(_Search, "expand", counted)
    diagonal, factors, rhs = low_rank_problem(30, k)
    with stx.use_backend("numpy"):
        a = operator(diagonal, factors)
        queries = stx.solve(a, rhs), stx.logdet(a)
        for limits in (stx.Limits(), stx.Limits(max_dense_entries=k * k)):
            for rules in (default_rules, RULES):
                clear_plan_caches()
                counts.append(0)
                plan = stx.plan(queries, rules=rules, limits=limits)
                solution, determinant = plan.results(queries)
                assert solution.ok and determinant.ok
            assert counts[-1] == counts[-2] > 0


def test_all_proofs_are_declared_and_have_no_placeholders():
    from structax.interop.lean import theorems

    lean = Path(__file__).resolve().parents[2] / "lean"
    source = (lean / "Structax" / "InverseCancellation.lean").read_text()
    declared = theorems(lean)
    for rule in cancellation.rules:
        if rule is cancellation.cancel_checked_wire_product:
            assert rule.proof == "Structax.Hypergraph.network_inverse_cancellation"
        else:
            assert rule.proof.startswith("Structax.InverseCancellation.")
        assert rule.proof in declared
    for name in (
        "inv_mul_self",
        "self_mul_inv",
        "inv_root_factor_left",
        "inv_root_factor_right",
        "inv_gram_factor_left",
        "inv_gram_factor_right",
        "root_whitened_posterior_covariance",
        "root_whitened_posterior_covariance_basis",
        "root_whitened_precision_determinant",
    ):
        assert f"Structax.InverseCancellation.{name}" in source
    assert not any(word in source.split() for word in ("sorry", "admit", "axiom"))


def test_retained_factored_root_cancels_in_plan():
    # Exact integration reproducer: the external root shares the form's array.
    # Search currently guards only the copy inside the Factored coefficient,
    # so same() cannot see the retained equality when cancellation rules run.
    a, b = arrays()
    with stx.use_backend("numpy"):
        coefficient = stx.dense(a @ a.T, stx.positive_definite)
        retained = stx.factor(coefficient)
        root = retained.factorization.factors[0]
        query = stx.apply(stx.inv(retained) @ root, b)
        plan = stx.plan(query, rules=RULES)
        answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(a.T, b), atol=2e-13)
    assert sum(ins.op == "solve_triangular" for ins in plan._program.body) == 1


@pytest.mark.parametrize("status", [stx.Status.OK, stx.Status.VIOLATED, stx.Status.UNRESOLVED])
def test_factored_status_survives_queries(status):
    a, b = arrays()
    with stx.use_backend("numpy"):
        root = stx.assume(stx.triangular(a, lower=True), stx.invertible)
        coefficient = stx.dense(a @ a.T, stx.positive_definite)
        retained = Factored(coefficient, root @ root.H, np.asarray(status, dtype=np.int32))
        query = stx.apply(stx.inv(retained) @ root, b)
        answer = stx.results(query, rules=RULES)
    np.testing.assert_array_equal(answer.status, status)
    if status == stx.Status.OK:
        np.testing.assert_allclose(answer.value, np.linalg.solve(a.T, b), atol=2e-13)


@pytest.mark.parametrize("kind", ["diagonal", "triangular", "permutation"])
def test_runtime_certificates_keep_leaf_checks(kind):
    with stx.use_backend("numpy"):
        if kind == "diagonal":
            operator = stx.diag(np.array([1.0, 0.0]), stx.invertible)
        elif kind == "triangular":
            operator = stx.assume(
                stx.triangular(np.array([[1.0, 0.0], [2.0, 0.0]])), stx.invertible
            )
        else:
            operator = stx.permutation(np.array([0, 0]))
        query = stx.apply(Product((Inverse(operator), operator)), np.ones(2))
        result = stx.results(query, rules=RULES, verify_residuals=False)
    assert not result.ok


@pytest.mark.parametrize("unit", [False, True])
def test_triangular_certificate_ignores_unused_storage(unit):
    with stx.use_backend("numpy"):
        a = np.array([[2.0, np.nan], [3.0, 4.0]])
        if unit:
            np.fill_diagonal(a, np.nan)
        operator = stx.assume(stx.triangular(a, lower=True, unit=unit), stx.invertible)
        query = stx.apply(stx.inv(operator) @ operator, np.ones(2))
        result = stx.results(query, rules=RULES, verify_residuals=False)
    assert result.ok
    np.testing.assert_allclose(result.value, np.ones(2))


def test_matching_uses_shared_sources_and_requires_square_roots():
    dtype = np.dtype("float64")
    left = stx.dense(Value((4, 4), dtype), stx.invertible)
    unrelated = stx.dense(Value((4, 4), dtype), stx.invertible)
    rectangular = stx.dense(Value((4, 2), dtype))
    expressions = (
        Product((Inverse(left), unrelated)),
        Product((Inverse(left @ left.H), unrelated)),
        Product((Inverse(rectangular @ rectangular.H), rectangular)),
    )
    with Builder(properties=lambda a: infer(a, RULES)) as builder:
        for expression in expressions:
            assert not tuple(cancellation.cancel_inverse_product.body(expression))
            assert not tuple(cancellation.cancel_inverse_root_factor.body(expression))
    assert not builder.body


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", KINDS), ("complex_values", [False, True]), ("backend", ["jax", "torch"])
    )
)
def test_gradients_smoke(backend, complex_values, kind):
    test_gradients(backend, complex_values, kind)


@pytest.mark.parametrize(
    *representative_cases(("k", [6, pytest.param(10, marks=pytest.mark.slow)]))
)
def test_lowrank_expansions_do_not_increase_smoke(k, monkeypatch):
    test_lowrank_expansions_do_not_increase(k, monkeypatch)
