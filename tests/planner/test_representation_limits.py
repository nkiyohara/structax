"""Formation and work limits for equivalent operator representations."""

import numpy as np
import pytest

import structax as stx
from structax.algebra import TensorNetwork
from structax.families.tensor_network.tensor_network import (
    apply_wire_contraction,
    norm_star_wires,
    norm_tensor_network,
)
from structax.operators import BlockDiagonal, Dense, Diagonal, Product, guard_operator
from structax.queries import Trace
from structax.rules import Rules, reduction, rewrite


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def test_explicit_dense_readout_allows_its_output_only():
    d = np.arange(1.0, 10)
    readout = stx.linalg.dense_entries(stx.kron(stx.diag(d[:3]), stx.diag(d[:3])))
    np.testing.assert_array_equal(stx.compute(readout), np.diag(np.kron(d[:3], d[:3])))
    with pytest.raises(stx.PlanningError, match="limit"):
        stx.plan(readout, limits=stx.Limits(max_dense_entries=80))
    large = stx.linalg.dense_entries(stx.kron(stx.diag(np.ones(32)), stx.diag(np.ones(32))))
    with pytest.raises(stx.PlanningError, match=r"Limits\.max_dense_entries is 1,000,000"):
        stx.plan(large)
    solve = stx.solve(stx.tensor_ops.multiply(stx.toeplitz(d), stx.circulant(d)), d)
    for questions in ((readout, solve), (solve, readout)):
        with pytest.raises(stx.PlanningError, match="Limits.max_dense_entries is 9"):
            stx.plan(questions, verify_residuals=False)


def test_a_parent_can_request_a_named_child_rewrite():
    @rewrite(choices=lambda a: ((("factor", a.factors[0]), 0),))
    def select_factor(a: Product, *, choice):
        yield a.factors[choice]

    @reduction(Trace, where=lambda a: all(isinstance(b, Dense) for b in a.blocks))
    def scalar_blocks(a: BlockDiagonal):
        return sum(b.matrix[0, 0] for b in a.blocks)

    a, b = (stx.dense(np.array([[v]])) for v in (2.0, 3.0))
    query = stx.trace(BlockDiagonal((Product((a,)), b)))
    plan = stx.plan(query, rules=Rules((select_factor, scalar_blocks)))
    assert plan(query) == 5
    assert any(step.rule is select_factor for step in plan.rewrite_steps)


def test_unbounded_directed_rewrite_stops_at_search_budget():
    @rewrite(equivalent_when=lambda _: False)
    def repeated_negation(a: Diagonal):
        while True:
            yield stx.diag(-(-a.values))

    @reduction(Trace)
    def sum_diagonal(a: Diagonal):
        return stx.kernels.sum(a.values)

    with pytest.raises(stx.SearchBudgetExceeded, match="directed rewrite budget"):
        stx.plan(
            stx.trace(stx.diag(np.ones(3))),
            rules=Rules((repeated_negation, sum_diagonal)),
            limits=stx.Limits(search_budget=8),
        )


def test_wire_action_selects_a_memory_feasible_contraction():
    rng = np.random.default_rng(927)
    a, b, c, x = (rng.normal(size=shape) for shape in [(10, 3), (3, 7), (7, 4), (4, 2)])
    query = stx.apply(stx.einsum("ab,bc,cd->a|d", a, b, c), x)
    plan = stx.plan(
        query,
        rules=Rules((apply_wire_contraction,)),
        limits=stx.Limits(max_dense_entries=100, max_stored_entries=97),
        verify_residuals=False,
    )
    assert "contraction path 2" in plan.explain(brief=True)
    np.testing.assert_allclose(plan(query), a @ b @ c @ x)


def test_block_pivot_created_during_search_is_independent_of_other_roots():
    a = np.array([[2.0, 1.0], [0.0, 3.0]])
    b = np.array([[1.0, -0.1], [0.0, 4.0]])
    pivot = stx.einsum("ij,kl->ik|jl", a, b)
    row = np.arange(1.0, 5.0).reshape(1, 4)
    link = stx.dense(row)
    block = stx.block([[stx.assume(pivot, stx.invertible), link.T], [link, None]])
    query = stx.solve(block, np.ones(5))
    auxiliary = stx.solve(pivot, np.ones(4))
    limits = stx.Limits(max_dense_entries=4)
    reference = np.linalg.solve(
        np.block([[np.kron(a, b), row.T], [row, np.zeros((1, 1))]]), np.ones(5)
    )
    for roots, index in (((query,), 0), ((query, auxiliary), 0), ((auxiliary, query), 1)):
        plan = stx.plan(roots, limits=limits)
        assert "eliminate_block" in plan.explain(brief=True)
        np.testing.assert_allclose(plan(roots)[index], reference)


@pytest.mark.parametrize("rule", [norm_star_wires, norm_tensor_network])
@pytest.mark.parametrize("extreme", [True, False])
def test_wire_norm_extreme_scale_and_cancellation(rule, extreme):
    if extreme:
        left = np.array([[1e200, 1e-200], [1e200, 1e-200]])
        right = np.array([[1e-200, 1e200], [1e-200, 1e200]])
    else:
        left = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-9]])
        right = np.array([[1.0, -1.0], [1.0, -1.0]])
    query = stx.norm(stx.einsum("ir,jr->i|j", left, right))
    result = stx.results(query, rules=Rules((rule,)))
    if extreme and rule is norm_star_wires:
        np.testing.assert_allclose(result.unwrap(), 4.0, rtol=1e-14, atol=0)
    else:
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value)


@pytest.mark.parametrize("rule", [norm_star_wires, norm_tensor_network])
def test_wire_norm_resolves_well_conditioned_contraction(rule):
    left = np.array([[2.0, 1.0], [1.0, 4.0]])
    right = np.array([[1.0, -1.0], [2.0, 0.0]])
    query = stx.norm(stx.einsum("ir,jr->i|j", left, right))
    result = stx.results(query, rules=Rules((rule,)))
    np.testing.assert_allclose(result.unwrap(), np.linalg.norm(left @ right.T), rtol=1e-14)


def test_structured_and_tensor_norms_can_stream_columns():
    d = np.arange(1.0, 11)
    u = np.ones((10, 1))
    operator = stx.diag(d) + stx.low_rank(u)
    for source in (operator, stx.einsum("ij->i|j", operator)):
        query = stx.norm(source)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert "norm_by_actions" in plan.explain(brief=True)
        np.testing.assert_allclose(plan(query), np.linalg.norm(np.diag(d) + u @ u.T))


def test_wrapped_tucker_action_uses_registered_mode_equality():
    rng = np.random.default_rng(56)
    a, b = (rng.random((4, 7)) for _ in range(2))
    u, v = (rng.random((7, 2)) for _ in range(2))
    core = rng.random((2, 2))
    modes = stx.einsum("pi,qj->pq|ij", a, b)
    wrapped = TensorNetwork.from_array(modes, signature=modes.signature)
    rhs = stx.einsum("ab,ia,jb->ij|", core, u, v)
    query = stx.apply(wrapped, guard_operator(rhs, stx.Status.OK))
    limits = stx.Limits(max_dense_entries=28, max_column_loops=0)
    plan = stx.plan(query, limits=limits)
    assert "disconnected_kronecker" in plan.explain(brief=True)
    np.testing.assert_allclose(plan(query), (a @ u) @ core @ (b @ v).T)
    failed = stx.apply(wrapped, guard_operator(rhs, stx.Status.VIOLATED))
    assert plan.results(failed).status == stx.Status.VIOLATED
    with pytest.raises(stx.PlanningError, match="limit"):
        stx.plan(
            query, limits=limits, rules=stx.api.default_rules.without("disconnected_kronecker")
        )
