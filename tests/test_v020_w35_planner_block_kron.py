"""Captured factory storage, independent blocks and axis-sized formation limits."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.planner.goals import Form
from structax.planner.structure import join, slots, split

_captured_diagonal = None


def global_preconditioner(_):
    return sx.diag(_captured_diagonal, sx.positive_definite)


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def factory_query(entries, rhs, kind):
    coefficient = sx.diag(entries, sx.positive_definite)
    if kind == "operator":

        def preconditioner(_):
            return coefficient
    elif kind == "array":

        def preconditioner(_):
            return sx.diag(entries, sx.positive_definite)
    elif kind == "default":

        def preconditioner(_, diagonal=entries):
            return sx.diag(diagonal, sx.positive_definite)
    else:

        def preconditioner(a):
            return a

    return sx.solve(
        coefficient,
        rhs,
        method=sx.CG(preconditioner=preconditioner, max_iterations=2, rtol=1e-12),
    )


@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_captured_preconditioners_compute_plan_jit_and_grad(kind):
    entries = jnp.linspace(2.0, 3.0, 12)
    rhs = jnp.linspace(0.5, 1.5, 12)
    query = factory_query(entries, rhs, kind)
    plan = sx.plan(query)
    structure, values = split(query)
    assert len(slots(structure)) == 2
    assert split(join(structure, values))[0] == structure
    expected = np.asarray(rhs) / np.asarray(entries)
    np.testing.assert_allclose(plan(query).value, expected, rtol=1e-12)
    np.testing.assert_allclose(sx.compute(query).value, expected, rtol=1e-12)

    def solve(diagonal, vector):
        return sx.compute(factory_query(diagonal, vector, kind)).value

    np.testing.assert_allclose(jax.jit(solve)(entries, rhs), expected, rtol=1e-12)
    gradient = jax.jit(jax.grad(lambda d: solve(d, rhs).sum()))(entries)
    np.testing.assert_allclose(gradient, -np.asarray(rhs) / np.asarray(entries) ** 2, rtol=1e-12)


def test_factory_plan_rebinds_changed_capture_without_replanning():
    entries = jnp.linspace(2.0, 3.0, 12)
    captured = sx.diag(entries, sx.positive_definite)
    coefficient = sx.diag(jnp.linspace(3.0, 4.0, 12), sx.positive_definite)
    method = sx.CG(preconditioner=lambda _: captured, rtol=1e-12)
    query = sx.solve(coefficient, jnp.ones(12), method=method)
    plan = sx.plan(query)
    captured = sx.diag(entries + 1, sx.positive_definite)
    assert split(query)[0] == plan.structure
    np.testing.assert_allclose(plan(query).value, 1 / np.linspace(3.0, 4.0, 12), rtol=1e-12)


def test_factory_globals_are_inputs_and_rebound(monkeypatch):
    entries = jnp.linspace(2.0, 3.0, 12)
    monkeypatch.setitem(globals(), "_captured_diagonal", entries)
    coefficient = sx.diag(entries + 1, sx.positive_definite)
    query = sx.solve(
        coefficient, jnp.ones(12), method=sx.CG(preconditioner=global_preconditioner, rtol=1e-12)
    )
    plan = sx.plan(query)
    assert len(slots(plan.structure)) == 3
    monkeypatch.setitem(globals(), "_captured_diagonal", entries + 1)
    assert split(query)[0] == plan.structure
    np.testing.assert_allclose(plan(query).value, 1 / np.asarray(entries + 1), rtol=1e-12)


def test_factory_array_namespace_is_static():
    # NumPy and JAX namespaces expose shape and dtype functions, but are not arrays.
    def preconditioner(a):
        assert np.dtype(a.dtype).kind == "f"
        assert jnp.float64 is not None
        return a

    entries = jnp.linspace(2.0, 3.0, 12)
    query = sx.solve(
        sx.diag(entries, sx.positive_definite),
        jnp.ones(12),
        method=sx.CG(preconditioner=preconditioner, max_iterations=1),
    )
    np.testing.assert_allclose(sx.compute(query).value, 1 / np.asarray(entries), rtol=1e-12)


@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_torch_captured_preconditioners(kind):
    torch = pytest.importorskip("torch")
    with sx.use_backend("torch"):
        entries = torch.linspace(2.0, 3.0, 12, dtype=torch.float64, requires_grad=True)
        rhs = torch.ones(12, dtype=torch.float64)
        query = factory_query(entries, rhs, kind)
        plan = sx.plan(query)
        answer = plan(query)
        np.testing.assert_allclose(answer.value.detach().numpy(), 1 / entries.detach().numpy())
        gradient = torch.autograd.grad(answer.value.sum(), entries)[0]
        np.testing.assert_allclose(gradient.numpy(), -1 / entries.detach().numpy() ** 2, rtol=1e-12)
        np.testing.assert_allclose(sx.compute(query).value.detach().numpy(), answer.value.detach())


def block_problem():
    rng = np.random.default_rng(408)
    matrices = []
    for _ in range(4):
        factor = rng.normal(size=(9, 9))
        matrices.append(factor @ factor.T + 2 * np.eye(9))
    block = sx.block_diag(*(sx.dense(jnp.asarray(a), sx.positive_definite) for a in matrices))
    dense = np.zeros((36, 36))
    for i, matrix in enumerate(matrices):
        dense[9 * i : 9 * (i + 1), 9 * i : 9 * (i + 1)] = matrix
    update = jnp.asarray(rng.normal(size=(36, 2)) * 0.1)
    return block, dense, update


@pytest.mark.parametrize("kind", ["diagonal", "update", "scale"])
def test_block_queries_match_dense_and_bound_search(kind):
    block, dense, update = block_problem()
    if kind == "diagonal":
        diagonal = jnp.linspace(0.2, 0.5, 36)
        query = sx.trace(sx.inv(block + sx.diag(diagonal, sx.positive_definite)))
        expected = np.trace(np.linalg.inv(dense + np.diag(diagonal)))
    elif kind == "update":
        matrix = block + sx.positive(jnp.array(0.3)) * sx.identity(36) + sx.low_rank(update)
        query = sx.trace(sx.inv(matrix))
        expected = np.trace(np.linalg.inv(dense + 0.3 * np.eye(36) + update @ update.T))
    else:
        query = sx.diagonal(sx.inv(sx.positive(jnp.array(0.3)) * block))
        expected = np.diag(np.linalg.inv(0.3 * dense))
    start = perf_counter()
    plan = sx.plan(query)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(plan(query).value, expected, rtol=2e-12, atol=2e-12)
    assert plan.graph.complete
    # Bound graph growth independently of CPU load and JAX compilation time.
    assert len(plan.graph.candidates) < 1200, (elapsed, len(plan.graph.candidates))
    if kind == "scale":
        independent = sx.plan(query, limits=sx.Limits(budget=10_001))
        assert independent.explain() == plan.explain()
        assert independent.program.work == plan.program.work


def test_block_shift_update_logdet_gradient_with_default_budget():
    block, dense, update = block_problem()

    def value(shift):
        matrix = block + sx.positive(shift) * sx.identity(36) + sx.low_rank(update)
        return sx.compute(sx.logdet(matrix)).value

    def reference(shift):
        return jnp.linalg.slogdet(jnp.asarray(dense) + shift * jnp.eye(36) + update @ update.T)[1]

    shift = jnp.array(0.3)
    np.testing.assert_allclose(value(shift), reference(shift), rtol=2e-13)
    np.testing.assert_allclose(jax.grad(value)(shift), jax.grad(reference)(shift), rtol=2e-13)


def kron_problem(kind):
    columns = [0.4 ** np.arange(6), 0.6 ** np.arange(6)]
    factors = [sx.toeplitz(jnp.asarray(c), sx.positive_definite) for c in columns]
    matrices = [c[np.abs(np.arange(6)[:, None] - np.arange(6))] for c in columns]
    if kind == "product":
        operator = sx.kron(*factors) + 0.1 * sx.identity(36)
        matrix = np.kron(*matrices) + 0.1 * np.eye(36)
    else:
        operator = sx.kron_sum(*factors)
        matrix = np.kron(matrices[0], np.eye(6)) + np.kron(np.eye(6), matrices[1])
        if kind == "shifted_sum":
            operator = operator + 0.1 * sx.identity(36)
            matrix = matrix + 0.1 * np.eye(36)
    return operator, matrix


@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("quantity", ["solve", "logdet", "diagonal", "trace", "sample"])
def test_kronecker_axis_factors_fit_default_limit(kind, quantity):
    operator, matrix = kron_problem(kind)
    if quantity == "solve":
        query = sx.solve(operator, jnp.ones(36))
        expected = np.linalg.solve(matrix, np.ones(36))
    elif quantity == "logdet":
        query = sx.logdet(operator)
        expected = np.linalg.slogdet(matrix)[1]
    elif quantity == "diagonal":
        query = sx.diagonal(sx.inv(operator))
        expected = np.diag(np.linalg.inv(matrix))
    elif quantity == "trace":
        query = sx.trace(sx.inv(operator))
        expected = np.trace(np.linalg.inv(matrix))
    else:
        query = sx.sample(operator, jax.random.key(22), count=3)
        expected = None
    plan = sx.plan(query)
    result = plan(query)
    assert np.all(result.ok)
    if expected is not None:
        np.testing.assert_allclose(result.value, expected, rtol=2e-12, atol=2e-12)
    else:
        assert result.value.shape == (36, 3)
        assert np.all(np.isfinite(result.value))
    assert not any(
        isinstance(goal, Form)
        and goal.shape.name == "dense"
        and tuple(map(int, goal.operators.structure.tree.shape)) == (36, 36)
        and candidates
        for goal, candidates in plan.graph.candidates.items()
    )


@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("limit", [0, 6, 35])
def test_explicit_kronecker_factor_limits_are_strict(kind, limit):
    operator, _ = kron_problem(kind)
    with pytest.raises(sx.PlanningError, match="limit"):
        sx.plan(sx.logdet(operator), limits=sx.Limits(form=limit))


@pytest.mark.parametrize("size", [2, 3, 6])
def test_default_limit_does_not_form_full_toeplitz(size):
    operator = sx.toeplitz(jnp.asarray(0.4 ** np.arange(size)), sx.positive_definite)
    with pytest.raises(sx.PlanningError, match="limit"):
        sx.plan(sx.matrix(operator))
