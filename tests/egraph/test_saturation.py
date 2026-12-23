"""Structural witnesses for operator saturation and shared public planning."""

from functools import reduce
from itertools import permutations
from operator import add

import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx
from structax.algebra import Axis, TensorNetwork
from structax.calculus.lowrank import thin_parts
from structax.egraph import OperatorEGraph, saturate_operators
from structax.families.tensor_network.tensor_network_rewrites import (
    expose_batch_sum,
    peel_boundary_isometric,
    separating_bond_product,
    tensor_matrix_chain,
)
from structax.generic.identities import factor_out_product
from structax.ir import Builder
from structax.kernels.cost import Work
from structax.limits import HardwareProfile, Limits
from structax.operators import Dense, Kronecker, Product, Sum
from structax.planner.contraction import contraction_paths, optimize_contraction
from structax.queries import TensorEntries
from structax.rules import Rules, equivalence, forms


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def matrix(n, m=None):
    return TensorNetwork.from_array(stx.dense(np.ones((n, n if m is None else m))))


def test_typed_congruence_through_network_and_sum():
    graph = OperatorEGraph(stx.api.default_rules)
    a, b, c = matrix(3), matrix(3), matrix(3)
    products = a @ c, b @ c
    sums = tuple(product + 2 * c for product in products)
    product_ids = tuple(map(graph.add, products))
    sum_ids = tuple(map(graph.add, sums))
    assert product_ids[0] != product_ids[1]
    assert sum_ids[0] != sum_ids[1]
    graph.union(graph.add(a.nodes[0].value), graph.add(b.nodes[0].value))
    for left, right in (product_ids, sum_ids):
        assert graph.find(left) == graph.find(right)

    queries = tuple(stx.trace(total) for total in sums)
    np.testing.assert_allclose(stx.compute(queries), [15, 15])
    with pytest.raises(ValueError, match="shape"):
        graph.union(product_ids[0], graph.add(matrix(3, 2)))
    with pytest.raises(ValueError, match="square|endomorphism"):
        stx.inv(matrix(3, 2))


def test_property_union_is_order_independent_and_propagates_through_parents():
    entries = np.eye(8)
    x = stx.dense(entries.copy())
    proven = (
        stx.dense(entries, stx.positive_definite),
        stx.dense(entries.copy(), stx.properties.unitary),
        stx.dense(entries.copy(), stx.symmetric),
    )
    expected = stx.properties.implied(
        {stx.positive_definite, stx.properties.unitary, stx.symmetric}
    )
    y = stx.dense(2 * entries, stx.positive_definite)

    def parents(a):
        total = a + 2 * y
        inverse = stx.inv(total)
        function = stx.expm(inverse)
        return total, inverse, function, stx.block_diag(inverse, function)

    original = parents(x)
    alternative = parents(proven[0])
    for order in permutations(proven):
        graph = OperatorEGraph(stx.api.default_rules)
        for operator in (*original, *alternative):
            graph.add(operator)
        root = graph.add(x)
        for witness in order:
            result = graph.union(root, graph.add(witness))
            assert graph.union(result, root) == result
        assert graph.properties(x) == expected
        assert all(stx.positive_definite in graph.properties(a) for a in original)
        assert stx.hermitian not in graph.properties(1j * x + y)


def test_sum_normal_form_and_saturation_caps():
    a, b = stx.dense(np.ones((4, 4))), stx.dense(np.eye(4))
    value = a + 2 * b
    np.testing.assert_allclose(stx.compute(stx.linalg.dense_entries(value - 2 * b)), a.matrix)
    zero = stx.linalg.dense_entries(1j * a - 1j * a)
    np.testing.assert_array_equal(stx.compute(zero, limits=Limits(max_dense_entries=16)), 0)
    for _ in range(12):
        value = value + b
    graph = saturate_operators(value, stx.api.default_rules, Limits(), backend="numpy")
    assert graph.complete
    members = graph.equivalents(value)
    graph.saturate(stx.api.default_rules, Limits())
    assert graph.complete and graph.equivalents(value) == members

    @equivalence(statement="Left multiplication by identity preserves a map.", proof="Test.")
    def insert_identity(a: Dense | Product):
        yield Product((stx.identity(a.shape[0], dtype=a.dtype), a))

    rules = Rules((insert_identity,))
    for budget in (0, 2):
        graph = saturate_operators(a, rules, Limits(search_budget=budget), backend="numpy")
        assert not graph.complete
        assert len(graph.equivalents(a)) == budget + 1


def test_fourier_basis_fusion_and_inverse():
    a, b = (np.arange(8.0) / 30 + np.r_[v, np.zeros(7)] for v in (2, 1))
    total = 2 * stx.circulant(a) - stx.circulant(b)
    y = np.arange(8.0)
    queries = stx.solve(total, y), stx.apply(stx.inv(total), y)
    plan = stx.plan(queries, limits=Limits(max_dense_entries=0))
    assert any(ins.op == "fft" for ins in plan._program.body)
    assert all(out.shape != (8, 8) for ins in plan._program.body for out in ins.outputs)
    column = 2 * a - b
    expected = np.linalg.solve(np.column_stack([np.roll(column, i) for i in range(8)]), y)
    for result in plan.results(queries):
        assert_ok_value(result, expected, rtol=2e-12, atol=1e-12)


def test_shared_rectangular_basis_on_lifted_contractions():
    q = TensorNetwork.from_array(stx.orthonormal(np.eye(7, 3)))
    a = TensorNetwork.from_array(stx.dense(np.diag([1.0, 2.0, 3.0])))
    b = TensorNetwork.from_array(stx.dense(np.diag([4.0, 5.0, 6.0])))
    total = q @ a @ q.H + q @ b @ q.H
    rules = Rules(
        (*stx.api.default_rules.of_kind("fact"), peel_boundary_isometric, factor_out_product)
    )
    graph = saturate_operators(total, rules, Limits(search_budget=200), backend="numpy")
    assert graph.complete
    left, rest = next(
        op.factors
        for op, _ in graph.equivalents(total)
        if isinstance(op, Product) and isinstance(op.factors[1], Sum)
    )
    assert left.shape == (7, 3) and rest.shape == (3, 7)
    inner = saturate_operators(rest, rules, Limits(search_budget=200), backend="numpy")
    middle, right = next(op.factors for op, _ in inner.equivalents(rest) if isinstance(op, Product))
    assert middle.shape == (3, 3) and right.shape == (3, 7)
    assert forms.solvable.parts(left @ middle @ right) is None

    vector = np.arange(7.0) + 1
    queries = stx.apply(total, vector), stx.apply(left @ middle @ right, vector)
    for result in stx.results(queries, limits=Limits(max_dense_entries=9)):
        assert_ok_value(result, np.r_[5, 14, 27, 0, 0, 0, 0], rtol=2e-12, atol=1e-12)


def test_kron_parts_and_determinant_powers():
    a, b = (np.diag(np.arange(2.0, n + 2)) for n in (3, 5))
    left, right = (TensorNetwork.from_array(stx.dense(p, stx.positive_definite)) for p in (a, b))
    op = left.tensor_product(right)
    graph = saturate_operators(op, stx.api.default_rules, Limits(), backend="numpy")
    assert stx.positive_definite in graph.properties(op)
    (kron,) = [member for member, _ in graph.equivalents(op) if isinstance(member, Kronecker)]
    assert [p.shape for p in kron.factors] == [(3, 3), (5, 5)]
    queries = stx.logdet(op), stx.slogdet(op), stx.eigvals(op)
    plan = stx.plan(queries, limits=Limits(max_dense_entries=25))
    log, signed, spectrum = plan.results(queries)
    expected = 5 * np.linalg.slogdet(a)[1] + 3 * np.linalg.slogdet(b)[1]
    assert_ok_value(log, expected, rtol=2e-12, atol=1e-12)
    assert_ok_value(signed, (1, expected), rtol=2e-12, atol=1e-12)
    assert spectrum.ok
    np.testing.assert_allclose(np.sort(spectrum.value.ravel()), np.linalg.eigvalsh(np.kron(a, b)))


def test_kronecker_logdet_keeps_phase_checks_and_retained_precision(tmp_path):
    def query(left, right):
        # The closed identity disappears from the incidence table but fixes the dtype.
        unit = stx.identity(1, dtype=np.complex128)
        return stx.logdet(stx.einsum("ia,jb,kk->ij|ab", left, right, unit))

    left = 1j * np.diag(np.array([2, 3], dtype=np.float32))
    right = -1j * np.diag(np.array([4, 5, 6], dtype=np.float32))
    determinant = query(left, right)
    limits = Limits(max_dense_entries=0)
    graph = saturate_operators(determinant.operator, stx.api.default_rules, limits, backend="numpy")
    (factors,) = [
        member.factors
        for member, _ in graph.equivalents(determinant.operator)
        if isinstance(member, Kronecker)
    ]
    assert [part.shape for part in factors] == [(1, 1), (2, 2), (3, 3)]

    plan = stx.plan(determinant, limits=limits, verify_residuals=False)
    assert {"disconnected_kronecker", "logdet_checked_kron"} <= {
        rule.name for rule in plan.rules_used
    }
    path = tmp_path / "kron-logdet.json"
    stx.serialization.save_plan(plan, path)
    restored = stx.serialization.load_plan(path)
    assert stx.serialization.plan_summary(restored) == stx.serialization.plan_summary(plan)

    result = restored.results(query(2 * left, right))
    assert result.value.dtype == np.float64
    assert_ok_value(result, np.linalg.slogdet(np.kron(2 * left, right))[1], rtol=2e-7, atol=1e-12)
    for factor, status in (
        (-right, stx.Status.VIOLATED),
        (0 * right, stx.Status.VIOLATED),
        (np.nan * right, stx.Status.UNRESOLVED),
    ):
        result = restored.results(query(left, factor))
        assert result.status == status and np.isnan(result.value)


def test_interleaved_kronecker_logdet_checks_only_the_component_matrices():
    left = -np.diag(np.arange(2.0, 6.0)).reshape(2, 2, 2, 2)
    right = -np.diag(np.arange(1.0, 4.0))
    a = stx.einsum("ikac,jb->ijk|abc", left, right)
    q = stx.logdet(a)
    limits = Limits(max_dense_entries=left.size, max_column_loops=0)
    plan = stx.plan(q, limits=limits)
    assert {"disconnected_kronecker", "logdet_congruent_product", "logdet_checked_kron"} <= {
        rule.name for rule in plan.rules_used
    }
    reference = np.einsum("ikac,jb->ijkabc", left, right).reshape(a.shape)
    assert_ok_value(plan.results(q), np.linalg.slogdet(reference)[1], rtol=2e-12, atol=1e-12)
    with pytest.raises(stx.PlanningError, match="forming the matrix"):
        stx.plan(q, limits=Limits(max_dense_entries=left.size - 1, max_column_loops=0))


def test_structural_kronecker_logdet_retains_a_factor_status():
    from structax.operators import guard_operator

    left = -np.diag([2.0, 3.0])
    status = np.int32(stx.Status.UNRESOLVED)
    right = guard_operator(stx.dense(-np.eye(3)), status)
    product = stx.einsum("ia,jb->ij|ab", left, right)
    queries = stx.logdet(product), stx.trace(stx.dense(left))
    plan = stx.plan(queries, limits=Limits(max_dense_entries=9), verify_residuals=False)
    assert "logdet_checked_kron" in {rule.name for rule in plan.rules_used}
    determinant, sibling = plan.results(queries)
    assert determinant.status == status and np.isnan(determinant.value)
    assert_ok_value(sibling, -5.0, rtol=0, atol=0)


def test_checked_kronecker_logdet_keeps_analytical_derivatives():
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(), stx.use_backend("jax"):
        left = -jnp.array([[3.0, 0.2], [0.2, 4.0]])
        right = -jnp.array([[2.0, 0.1, 0.0], [0.1, 3.0, 0.3], [0.0, 0.3, 4.0]])
        direction = jnp.eye(2)

        def query(entries):
            return stx.logdet(stx.einsum("ia,jb->ij|ab", entries, right))

        plan = stx.plan(query(left), limits=Limits(max_dense_entries=right.size))
        assert "forward-mode derivative" in plan.diagram(format="dot", derivative="forward").source
        assert "reverse-mode derivative" in plan.diagram(format="dot", derivative="reverse").source

        def evaluate(entries):
            return plan(query(entries))

        gradient = right.shape[0] * np.linalg.inv(left).T
        _, tangent = jax.jvp(evaluate, (left,), (direction,))
        np.testing.assert_allclose(tangent, np.sum(gradient * direction), rtol=2e-12)
        np.testing.assert_allclose(jax.grad(evaluate)(left), gradient, rtol=2e-12)


def compound_update(n=64, b=2, r=3):
    rng = np.random.default_rng(28)
    a = rng.normal(size=(b, n, r)) + 1j * rng.normal(size=(b, n, r))
    u = stx.tensor_ops.as_operator(a, out_axes=(0, 1), in_axes=(2,)).expose_as_input()
    return (u @ u.H).diagonal(0, 0).sum(0), a


def test_compound_bond_woodbury_and_determinant_share_capacitance():
    n, rank = 64, 6
    update, a = compound_update(n)
    graph = saturate_operators(update, stx.api.default_rules, Limits(), backend="numpy")
    cuts = [
        thin_parts(op)
        for op, path in graph.equivalents(update)
        if path and path[0].rule in (expose_batch_sum, separating_bond_product)
    ]
    assert any(parts and parts[0].shape == (n, rank) for parts in cuts)

    diagonal = 1 + np.arange(n) / n
    op = stx.diag(diagonal, stx.positive_definite) + update
    rhs = np.cos(np.arange(n))
    queries = stx.solve(op, rhs), stx.slogdet(op)
    limits = Limits(max_dense_entries=n * rank)
    plan = stx.plan(queries, limits=limits)
    core_factors = [
        ins.inputs[0].shape for ins in plan._program.body if ins.op in {"lu", "cholesky"}
    ]
    assert core_factors == [(rank, rank)]
    assert "woodbury" in plan.explain(brief=True).lower()
    assert "shared" in plan.explain()
    assert (
        plan._program.work
        == plan.cost().factor + Work.sum(plan.cost().queries.values()) + plan.cost().checks
    )

    x, ld = plan.results(queries)
    reference = np.diag(diagonal) + np.einsum("bir,bjr->ij", a, a.conj())
    assert_ok_value(x, np.linalg.solve(reference, rhs), rtol=2e-12, atol=1e-12)
    assert_ok_value(ld, np.linalg.slogdet(reference), rtol=2e-12, atol=1e-12)


def test_interior_bridge_that_does_not_separate_outputs_is_not_a_rank_bound():
    a = stx.tensor_ops.as_operator(np.ones((7, 7, 2)), out_axes=(0, 1), in_axes=(2,))
    v = TensorNetwork.from_array(np.ones(2))
    h = stx.tensor_ops.as_operator(a @ v, out_axes=(0,), in_axes=(1,))
    graph = saturate_operators(h, stx.api.default_rules, Limits(), backend="numpy")
    assert h.connected_components().bonds
    assert all(thin_parts(op) is None for op, _ in graph.equivalents(h))


def test_multi_axis_schur_uses_only_small_axis_factors():
    dims = (3, 4, 5)
    rng = np.random.default_rng(29)
    arrays = [np.eye(n) + 0.1 * rng.normal(size=(n, n)) for n in dims]
    factors = tuple(stx.dense(a) for a in arrays)
    identity = tuple(stx.identity(n) for n in dims)
    weights = (2, -1, 3)
    terms = (
        weight * stx.kron(*(factors[j] if i == j else identity[j] for j in range(3)))
        for i, weight in enumerate(weights)
    )
    total = reduce(add, terms)
    reference = np.zeros((60, 60))
    for i, weight in enumerate(weights):
        a, b, c = [arrays[j] if i == j else np.eye(n) for j, n in enumerate(dims)]
        reference += weight * np.kron(a, np.kron(b, c))
    rhs = rng.normal(size=60)
    query = stx.solve(total, rhs)
    plan = stx.plan(query, limits=Limits(max_dense_entries=25))
    assert sorted(i.inputs[0].shape for i in plan._program.body if i.op == "schur") == [
        (3, 3),
        (4, 4),
        (5, 5),
    ]
    assert_ok_value(plan.results(query), np.linalg.solve(reference, rhs), rtol=2e-12, atol=1e-12)


def test_banded_product_preserves_bandwidth_and_thin_cut_preserves_rank():
    n = 16
    rng = np.random.default_rng(44)

    def banded(offsets):
        return stx.banded(tuple(rng.normal(size=n - abs(k)) for k in offsets), offsets)

    left, right = banded((-1, 0, 2)), banded((-3, 0, 1))
    matrix = stx.to_dense(left @ right)
    rows, cols = np.indices(matrix.shape)
    assert not matrix[(rows - cols > 4) | (cols - rows > 3)].any()
    u, v, w = (rng.normal(size=shape) for shape in ((n, 7), (7, 5), (5, n)))
    product = stx.dense(u) @ stx.dense(v) @ stx.dense(w)
    a, b = thin_parts(product)
    assert a.shape == (n, 5) and b.shape == (5, n)
    assert np.linalg.matrix_rank(stx.to_dense(product)) == 5


@pytest.mark.parametrize("positive", [False, True], ids=["general", "positive-definite"])
def test_matrix_free_iterative_solve_and_dense_rejection(positive):
    n = 12
    a = np.eye(n) + np.diag(np.arange(n - 1) / 50, 1) + 0.01
    b = np.eye(n) + np.diag(np.arange(n - 1) / 50, -1)
    left, right = (a.T, a) if positive else (a, b)
    op = stx.einsum("ia,aj->i|j", left, right)
    if positive:
        op = stx.assume(op, stx.positive_definite)
    rhs = np.arange(float(n))
    limits = Limits(max_dense_entries=0)
    method = stx.methods.CG(rtol=1e-12) if positive else stx.methods.GMRES(rtol=1e-12)
    query = stx.solve(op, rhs, method=method)
    plan = stx.plan(query, limits=limits)
    assert type(method) in plan.methods
    assert_ok_value(plan.results(query), np.linalg.solve(left @ right, rhs), rtol=2e-8, atol=1e-9)

    # Exercise the network's determinant route without exposing already stored square factors.
    rules = Rules(
        tuple(rule for rule in stx.api.default_rules.rules if rule is not tensor_matrix_chain)
    )
    with pytest.raises(stx.PlanningError, match="forming the matrix"):
        stx.plan(stx.logdet(op), rules=rules, limits=limits)


def test_joint_extraction_shares_dense_factorization_and_charges_once():
    a = stx.dense(2 * np.eye(10), stx.positive_definite)
    queries = stx.solve(a, np.ones(10)), stx.logdet(a)
    plan = stx.plan(queries)
    assert plan.diagram().to_mermaid().count('["cholesky') == 1

    def value_flops(cost):
        return cost.factor.flops + sum(work.flops for work in cost.queries.values())

    separate = sum(value_flops(stx.cost(query)) for query in queries)
    assert value_flops(plan.cost()) == separate - plan.cost().factor.flops
    with pytest.raises(stx.SearchBudgetExceeded):
        stx.plan(queries, limits=Limits(search_budget=0))


def test_greedy_and_target_cost():
    h = matrix(3)
    for _ in range(10):
        h = h @ matrix(3)
    target = HardwareProfile("bytes", flops_per_second=100, bytes_per_second=1, dtype="float32")
    tree = optimize_contraction(h, Limits(max_dense_entries=9, cost_model=target))
    assert tree.flops == 10 * 27 and len(tree.factors) == 11
    query = TensorEntries(operator=h)
    rules = Rules(
        tuple(rule for rule in stx.api.default_rules.rules if rule is not tensor_matrix_chain)
    )
    plan = stx.plan(query, rules=rules, limits=Limits(cost_model=target))
    assert sum(i.work.flops for i in plan._program.body if i.op == "einsum") == tree.flops
    assert_ok_value(plan.results(query), np.full((3, 3), 3.0**10), rtol=2e-12, atol=1e-12)


def test_congruence_after_factor_reordering_and_late_sum_definition():
    graph = OperatorEGraph(stx.api.default_rules)
    a, b, c = (stx.dense(np.ones((3, 3))) for _ in range(3))
    network = stx.einsum("ij,jk->i|k", a, b)
    reversed_order = stx.einsum("jk,ij->i|k", c, a)
    left, right = map(graph.add, (network, reversed_order))
    assert left != right
    graph.union(graph.add(b), graph.add(c))
    assert graph.find(left) == graph.find(right)

    alias = stx.dense(np.full((3, 3), 2.0))
    flat = 2 * a + 2 * b + 3 * c
    nested = 2 * alias + 3 * c
    flat_id, nested_id = map(graph.add, (flat, nested))
    assert graph.find(flat_id) != graph.find(nested_id)
    graph.union(graph.add(alias), graph.add(a + b))
    merged = graph.find(flat_id) == graph.find(nested_id)
    graph.union(graph.add(a), graph.add(a + b))
    first = graph.equivalents(flat)
    graph.rebuild()
    assert graph.equivalents(flat) == first
    assert merged


def test_circulant_product_fuses():
    a, b = (np.arange(8.0) + v for v in (1, 2))
    left, right = (TensorNetwork.from_array(stx.circulant(c)) for c in (a, b))
    rhs = np.arange(8.0)
    query = stx.solve(left @ right, rhs)
    plan = stx.plan(query, limits=Limits(max_dense_entries=0))
    assert any(ins.op == "fft" for ins in plan._program.body)
    assert all(out.shape != (8, 8) for ins in plan._program.body for out in ins.outputs)
    circ_a, circ_b = (np.column_stack([np.roll(c, i) for i in range(8)]) for c in (a, b))
    assert_ok_value(
        plan.results(query), np.linalg.solve(circ_a @ circ_b, rhs), rtol=2e-12, atol=1e-12
    )


@pytest.mark.parametrize("tensor", [False, True])
def test_singular_woodbury_base_preserves_the_nonsingular_update(tensor):
    update, factors = compound_update(n=8, b=1, r=2)
    if not tensor:
        update = stx.low_rank(factors[0])
    rhs = np.arange(8.0)
    diagonal = np.r_[0.0, np.ones(7)]
    query = stx.solve(stx.diag(diagonal) + update, rhs)
    plan = stx.plan(query, limits=Limits(max_dense_entries=diagonal.size**2))
    reference = np.diag(diagonal) + np.einsum("bir,bjr->ij", factors, factors.conj())
    assert_ok_value(plan.results(query), np.linalg.solve(reference, rhs), rtol=2e-12, atol=1e-12)
    assert all(rule.name != "woodbury" for rule in plan.rules_used)


def test_target_and_joint_memory_budget_keep_nondominated_trees():
    h = matrix(2, 3) @ matrix(3, 5) @ matrix(5, 3)
    target = HardwareProfile("bandwidth", flops_per_second=100, bytes_per_second=1)
    arithmetic = optimize_contraction(h)
    traffic = optimize_contraction(h, target=target)
    assert (arithmetic.flops, arithmetic.memory) == (60, 16)
    assert (traffic.flops, traffic.memory) == (63, 15)
    queries = TensorEntries(operator=h), stx.trace(stx.dense(np.eye(2)))
    unrestricted = stx.plan(queries)
    memory = int(unrestricted._program.work.stored_entries) - 1
    plan = stx.plan(queries, limits=Limits(max_stored_entries=memory))
    assert sum(i.work.flops for i in plan._program.body if i.op == "einsum") == 63
    assert plan._program.work.stored_entries <= memory
    tensor, trace = plan.results(queries)
    assert_ok_value(tensor, np.full((2, 3), 15), rtol=0, atol=0)
    assert_ok_value(trace, 2, rtol=0, atol=0)


def test_diagonal_of_inverse_shares_solve_and_determinant_factor():
    matrix = np.diag(np.arange(2.0, 8.0)) + 0.05
    a = stx.dense(matrix)
    y = np.arange(6.0)
    queries = stx.solve(a, y), stx.slogdet(a), stx.diagonal(stx.inv(a))
    plan = stx.plan(queries)
    assert plan.diagram().to_mermaid().count('["lu') == 1
    assert "shared" in plan.explain()
    for result, expected in zip(
        plan.results(queries),
        (np.linalg.solve(matrix, y), np.linalg.slogdet(matrix), np.linalg.inv(matrix).diagonal()),
        strict=True,
    ):
        assert_ok_value(result, expected, rtol=2e-12, atol=1e-12)


@pytest.mark.parametrize(
    "prop",
    [
        p
        for module in (stx, stx.properties)
        for name in module.__all__
        if isinstance(p := getattr(module, name), stx.properties.Property)
    ],
    ids=lambda p: p.name,
)
def test_exported_property_survives_interning(prop):
    op = stx.assume(stx.dense(np.eye(2)), prop)
    for operator in (op, TensorNetwork.from_array(op), stx.assume(matrix(2), prop)):
        graph = OperatorEGraph(stx.api.default_rules)
        assert stx.properties.implied({prop}) <= graph.properties(operator)


def test_unknown_ssa_operation_is_rejected_at_construction():
    with Builder(()) as builder, pytest.raises(stx.Unsupported, match="unknown"):
        builder.emit("unknown")


def test_exact_contraction_and_action_under_limits():
    a, b, c = matrix(30, 2), matrix(2, 40), matrix(40, 3)
    h = a @ b @ c
    tree = optimize_contraction(h, Limits(max_dense_entries=90))
    assert tree.flops == 2 * 40 * 3 + 30 * 2 * 3
    assert tree.peak == 90 and tree.work.stored_entries == 6 + 90
    with pytest.raises(stx.PlanningError):
        optimize_contraction(h, Limits(max_dense_entries=0))
    action = optimize_contraction(h, Limits(max_dense_entries=0), action=True)
    assert action.formed == 0 and action.action
    assert action.flops == 3 * 40 + 40 * 2 + 2 * 30
    with pytest.raises(stx.PlanningError):
        optimize_contraction(h, Limits(max_stored_entries=4), action=True)
    assert not contraction_paths(h, Limits(max_flops=1))


def test_structured_pairwise_action_uses_band_storage():
    band = TensorNetwork.from_array(stx.banded((np.ones(15), np.ones(16)), (-1, 0)))
    h = band @ band
    t = optimize_contraction(h, Limits(max_dense_entries=0), action=True)
    assert t.flops == 2 * 2 * 16 and t.formed == 0 and t.kernel == "factor action"
    with pytest.raises(stx.PlanningError):
        optimize_contraction(h, Limits(max_dense_entries=0))
    assert (
        optimize_contraction(
            TensorNetwork.from_wire(Axis(16)), Limits(max_dense_entries=0), action=True
        ).work
        == Work()
    )
    with pytest.raises(stx.PlanningError):
        optimize_contraction(
            TensorNetwork.from_diagonal(np.ones(16)), Limits(max_dense_entries=255)
        )
