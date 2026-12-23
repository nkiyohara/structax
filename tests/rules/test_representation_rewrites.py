"""Storage-preserving tensor matrix forms and inverse Kronecker equivalence."""

import numpy as np
import pytest

import structax as stx
from structax.algebra import evaluate_dense
from structax.egraph import saturate_operators
from structax.families.tensor_network import tensor_network_rewrites as rewrites
from structax.operators import Diagonal, Inverse, Kronecker, Product, Sum, guard_operator, same


def test_small_batch_sum_exposes_one_compound_bond():
    rng = np.random.default_rng(42)
    left = rng.standard_normal((2, 4, 2)) + 1j
    right = rng.standard_normal((2, 6, 2)) - 2j
    graph = stx.einsum("bir,bjr->i|j", left, right)
    (candidate,) = tuple(rewrites.expose_batch_sum.body(graph))
    assert isinstance(candidate, Product)
    u, v = candidate.factors
    assert u.shape == (4, 4) and v.shape == (4, 6)
    assert u.nodes[0].value is left and v.nodes[0].value is right
    np.testing.assert_allclose(
        evaluate_dense(u).reshape(u.shape) @ evaluate_dense(v).reshape(v.shape),
        np.einsum("bir,bjr->ij", left, right),
    )


@pytest.mark.parametrize("left_extent, right_extent", [(1, 1), (2, 2), (4, 4), (4, 1), (1, 4)])
def test_small_shared_wire_exposes_storage_backed_kronecker_terms(left_extent, right_extent):
    rng = np.random.default_rng(43)
    left = rng.normal(size=(3, left_extent, 2)) + 1j
    right = rng.normal(size=(right_extent, 4, 5)) - 2j
    rhs = rng.normal(size=(8, 2))
    with stx.use_backend("numpy"):
        graph = stx.einsum("jei,ekl->ik|jl", left, right).H
        (candidate,) = tuple(rewrites.expose_kronecker_sum.body(graph))
        extent = max(left_extent, right_extent)
        assert isinstance(candidate, Sum) and len(candidate.terms) == extent
        for index, term in enumerate(candidate.terms):
            assert isinstance(term, Kronecker)
            first, second = term.factors
            assert first.tensor is left and second.tensor is right
            assert first.index == (0 if left_extent == 1 else index)
            assert second.index == (0 if right_extent == 1 else index)
        if left_extent > 1:
            assert not same(candidate.terms[0].factors[0], candidate.terms[1].factors[0])
        expected = np.einsum("jei,ekl->ikjl", left, right).reshape(8, 15).conj().T @ rhs
        np.testing.assert_allclose(candidate.matvec(rhs), expected)


def test_shared_wire_beyond_expansion_limit_stays_a_network():
    data = np.ones((5, 2, 2))
    graph = stx.einsum("eij,ekl->ik|jl", data, data)
    assert not list(rewrites.expose_kronecker_sum.body(graph))


def test_shifted_kronecker_solve_uses_the_stored_slices():
    rng = np.random.default_rng(44)
    left, right = (np.eye(n)[None] + rng.normal(size=(1, n, n)) * 0.1 for n in (3, 4))
    rhs = rng.normal(size=(12, 2))
    with stx.use_backend("numpy"):
        graph = stx.einsum("eij,ekl->ik|jl", left, right)
        query = stx.solve(stx.identity(12) + graph, rhs)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=16))
        assert plan.exact
        names = {rule.name for rule in plan.rules_used}
        assert {"expose_kronecker_sum", "solve_one_sided_schur", "stored_tensor_slice"} <= names
        result = plan.results(query)
        np.testing.assert_array_equal(result.status, stx.Status.OK)
        np.testing.assert_allclose(
            result.value, np.linalg.solve(np.eye(12) + np.kron(left[0], right[0]), rhs)
        )


def test_weighted_boundary_exposes_diagonal_and_solves_without_forming_product():
    data = np.array([[3.0, 1.0, -0.1], [0.5, 4.0, 0.3], [0.1, -0.2, 2.0]])
    weights = np.array([0.5, 2.0, 3.0])
    rhs = np.arange(6.0).reshape(3, 2)
    with stx.use_backend("numpy"):
        graph = stx.einsum("ij,jk->i|k", data, stx.diag(weights))
        (candidate,) = tuple(rewrites.peel_boundary_weights.body(graph))
        assert isinstance(candidate, Product)
        raw, diagonal = candidate.factors
        assert raw.matrix is data
        assert isinstance(diagonal, Diagonal) and diagonal.values is weights
        for op, expected in ((graph, data * weights), (graph.H, (data * weights).T)):
            query = stx.solve(op, rhs)
            plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
            assert plan.exact
            assert {"peel_boundary_weights", "solve_diagonal"} <= {
                rule.name for rule in plan.rules_used
            }
            result = plan.results(query)
            np.testing.assert_array_equal(result.status, stx.Status.OK)
            np.testing.assert_allclose(result.value, np.linalg.solve(expected, rhs))


def test_raw_rank_weights_enable_woodbury_solve():
    rng = np.random.default_rng(45)
    u, v = rng.normal(size=(2, 8, 2)) * 0.25
    weights = np.array([1.5, -2.0])
    diagonal = np.linspace(2.0, 3.0, 8)
    rhs = rng.normal(size=8)
    with stx.use_backend("numpy"):
        update = stx.einsum("ir,r,jr->i|j", u, weights, v)
        query = stx.solve(stx.diag(diagonal, stx.positive_definite) + update, rhs)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
        assert plan.exact
        assert {"expose_star_factors", "woodbury"} <= {rule.name for rule in plan.rules_used}
        result = plan.results(query)
        assert result.ok
        expected = np.diag(diagonal) + np.einsum("ir,r,jr->ij", u, weights, v)
        np.testing.assert_allclose(result.value, np.linalg.solve(expected, rhs))


@pytest.mark.parametrize("status", [stx.Status.OK, stx.Status.VIOLATED])
def test_cancelling_guarded_network_sums_preserve_status(status):
    with stx.use_backend("numpy"):
        matrix = stx.einsum("ij,jk->i|k", np.eye(3), stx.diag(np.ones(3)))
        guarded = stx.einsum("ij->ij", guard_operator(matrix, status))
        rhs = np.ones(3)
        for cancelled in (guarded - guarded, Sum((1, -1), (guarded, guarded))):
            result = stx.results(cancelled @ rhs, limits=stx.Limits(max_dense_entries=0))
            assert result.status == status
            if status == stx.Status.OK:
                np.testing.assert_array_equal(result.value, np.zeros(3))
            else:
                assert np.isnan(result.value).all()


def test_network_rules_dispatch_only_to_networks_and_inverse_kronecker_lifts():
    assert not set(rewrites.rules).intersection(stx.api.default_rules.saturation_rules_for(Sum))
    with stx.use_backend("numpy"):
        left, right = np.array([2.0, 3.0]), np.array([5.0, 4.0, 2.0])
        a, b = stx.diag(left), stx.diag(right)
        direct = Inverse(stx.kron(a, b))
        saturation = saturate_operators(
            direct, stx.api.default_rules, stx.Limits(), backend="numpy"
        )
        assert any(
            isinstance(candidate, Kronecker)
            and any(step.rule is rewrites.inverse_kronecker for step in path)
            for candidate, path in saturation.equivalents(direct)
        )
        graph = stx.einsum("ia,jb->ij|ab", a, b)
        rhs = np.arange(6.0)
        actual = stx.compute(stx.apply(Inverse(graph), rhs), limits=stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(actual, rhs / np.kron(left, right))


def test_inverse_kronecker_keeps_rectangular_factors_together():
    left = stx.dense(np.ones((2, 3)))
    right = stx.dense(np.ones((3, 2)))
    assert list(rewrites.inverse_kronecker.body(Inverse(stx.kron(left, right)))) == []
