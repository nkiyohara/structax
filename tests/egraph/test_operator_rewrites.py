"""Structural tensor-network alternatives for the operator and query e-graphs."""

import numpy as np
import pytest

import structax as stx
from structax.algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from structax.algebra.evaluate import evaluate_dense
from structax.api.plans import _compile_rule_plan
from structax.egraph import saturate_operators
from structax.operators import Circulant, Diagonal, Kronecker, Product, Sum, same
from structax.planner.search import search
from structax.planner.structure import separate_inputs
from structax.rules import Rules, infer, shapes
from structax.rules.identities import woodbury
from structax.rules.lowrank import lowrank
from structax.rules.tensor_network_rewrites import (
    disconnected_kronecker,
    expose_diagonal_wires,
    expose_permutation_wires,
    expose_rowwise_factors,
    expose_star_factors,
    expose_star_gram,
    expose_tucker_gram,
    expose_tucker_modes,
    expose_wire_gram,
    peel_boundary_isometry,
    separating_bond_product,
    single_tensor_generator,
    tensor_matrix_chain,
)
from structax.rules.tensor_network_rewrites import rules as tensor_network_rewrites


@pytest.mark.parametrize("coefficient", [1, -2.5, 1 + 0j])
def test_single_generator_keeps_storage_orientation_and_coefficient(coefficient):
    column = np.arange(1, 6, dtype=np.float32)
    matrix = stx.circulant(column)
    network = coefficient * stx.einsum("ij->ji", matrix)
    rules = stx.default_rules.extend(*tensor_network_rewrites)
    graph = saturate_operators(network, rules, stx.Limits(search_budget=500))
    assert graph.complete
    ((other, path),) = [(op, path) for op, path in graph.equivalents(network) if path]
    (step,) = path
    assert step.rule is single_tensor_generator
    assert step.source is network and step.result is other
    if coefficient != 1 or isinstance(coefficient, complex):
        assert isinstance(other, Sum)
        assert other.weights == (coefficient,)
        (leaf,) = other.terms
    else:
        leaf = other
    assert same(leaf, matrix.T)
    assert leaf.column is column
    assert other.dtype == network.dtype


def _goal_plan(query, limits):
    # Exercise the GoalGraph compiler directly while the public network planner awaits cutover.
    structure, _ = separate_inputs(query)
    return _compile_rule_plan(
        structure,
        stx.default_rules.extend(*tensor_network_rewrites),
        limits,
        False,
        np.dtype("float32"),
    )


def test_single_generator_exposes_fourier_solve():
    column = np.zeros(16, dtype=np.float32)
    column[:2] = [3, 1]
    rhs = np.arange(column.size, dtype=column.dtype)
    matrix = stx.circulant(column)
    network = stx.einsum("ij->ij", matrix)
    query = stx.solve(network, rhs)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        expected = np.linalg.solve(np.column_stack([np.roll(column, i) for i in range(16)]), rhs)
        np.testing.assert_allclose(plan(query), expected, atol=2e-6)
    assert single_tensor_generator in plan.rules_used
    assert any(rule.name == "diagonalize_circulant" for rule in plan.rules_used)


def test_matrix_chain_multiplication_retains_factor_order():
    rng = np.random.default_rng(145)
    arrays = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(3)]
    a, b, c = map(stx.TensorNetwork.from_array, map(stx.dense, arrays))
    network = a @ b.H @ c
    graph = saturate_operators(
        network, stx.default_rules.extend(*tensor_network_rewrites), stx.Limits(search_budget=500)
    )
    assert graph.complete
    ((op, (step,)),) = [
        (op, path)
        for op, path in graph.equivalents(network)
        if path and path[-1].rule is tensor_matrix_chain
    ]
    assert step.source is network and step.result is op
    expected = arrays[0] @ arrays[1].conj().T @ arrays[2]
    np.testing.assert_allclose(op.matvec(np.eye(4)), expected)
    query = stx.trace(network)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=16))
        np.testing.assert_allclose(plan(query), np.trace(expected))
    assert tensor_matrix_chain in plan.rules_used


@pytest.mark.parametrize("first, status", [(2.0, stx.Status.OK), (-2.0, stx.Status.VIOLATED)])
def test_stored_promise_is_checked_after_exposing_the_generator(first, status):
    values = np.array([first, 3], dtype=np.float32)
    network = stx.TensorNetwork.from_array(stx.diag(values, stx.positive_definite))
    query = stx.solve(network, np.ones_like(values))
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        assert plan.results(query).status == status
    assert plan.verified == (("K.nodes[0].value", stx.positive_definite),)
    assert plan.relied_on == ()
    assert tuple(step.rule for step in plan.rewrite_steps) == (single_tensor_generator,)


def test_congruence_lifts_the_child_proof_and_saturation_is_idempotent():
    leaf = stx.circulant(np.arange(4, dtype=np.float32))
    network = stx.TensorNetwork.from_array(leaf)
    base = stx.diag(np.arange(4, dtype=np.float32))
    total = base + network
    rules = Rules(tensor_network_rewrites)
    graph = saturate_operators(total, rules, stx.Limits(search_budget=1))
    assert not graph.complete
    limits = stx.Limits(search_budget=100)
    graph.saturate(rules, limits)
    assert graph.complete
    members = graph.equivalents(total)
    assert len(members) == 2
    ((other, (step,)),) = [(op, path) for op, path in members if path]
    assert same(other, base + leaf)
    assert step.rule is single_tensor_generator
    assert step.source is network
    assert same(step.result, leaf)
    graph.saturate(rules, limits)
    assert graph.complete and graph.equivalents(total) == members


def test_rule_statements_and_lean_declarations():
    from pathlib import Path

    from structax.interop.lean import theorems

    declarations = theorems(Path(__file__).resolve().parents[2] / "lean")
    for rule in tensor_network_rewrites:
        assert rule.kind in {"rewrite", "equivalence"}
        assert rule.statement and rule.proof in declarations


def test_many_network_summands_do_not_enumerate_subsets():
    networks = tuple(
        stx.TensorNetwork.from_array(stx.circulant(np.array([float(i), 1]))) for i in range(12)
    )
    total = Sum((1,) * len(networks), networks)
    graph = saturate_operators(total, Rules(tensor_network_rewrites), stx.Limits(search_budget=500))
    assert graph.complete
    variants = graph.equivalents(total)
    assert len(variants) == len(networks) + 1
    op, path = variants[-1]
    assert all(same(part, net.nodes[0].value) for part, net in zip(op.terms, networks, strict=True))
    assert tuple(step.rule for step in path) == (single_tensor_generator,) * len(networks)


def test_positive_diagonal_plus_network_gram_uses_rank_sized_woodbury():
    rng = np.random.default_rng(146)
    n, k = 20, 2
    values = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
    u = TensorNetwork.from_array(stx.dense(values))
    core = np.array([2.0, 1.0])
    update = u @ TensorNetwork.from_diagonal(core) @ u.H
    d = np.linspace(3.0, 4.0, n)
    rhs = rng.normal(size=n)
    query = stx.solve(stx.diag(d, stx.positive_definite) + update, rhs)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=n * k))
        expected = np.linalg.solve(np.diag(d) + (values * core) @ values.conj().T, rhs)
        np.testing.assert_allclose(plan(query), expected)
    assert woodbury in plan.rules_used
    assert plan.verified == (("K.terms[0]", stx.positive_definite),)
    assert plan.relied_on == ()
    assert any(step.rule is separating_bond_product for step in plan.rewrite_steps)


def test_uncut_einsum_is_a_tensor_state_and_explicit_matrix_cut_is_a_kronecker():
    a = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
    b = stx.diag(np.array([4.0, 5.0, 6.0]), stx.positive_definite)
    state = stx.einsum("ij,kl->ikjl", a, b)
    matrix = stx.einsum("ij,kl->ikjl", a, b, out_axes="ik")
    with stx.use_backend("numpy"):
        graph = saturate_operators((state, matrix), Rules(tensor_network_rewrites), stx.Limits())
        assert graph.complete
        assert graph.find(graph.add(matrix)) == graph.find(graph.add(stx.kron(a, b)))
        assert graph.find(graph.add(state)) != graph.find(graph.add(matrix))
        query = stx.solve(matrix, np.ones(6)), stx.logdet(matrix)
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        solved, logdet = plan(query)
    diagonal = np.kron(a.values, b.values)
    np.testing.assert_allclose(solved, 1 / diagonal)
    np.testing.assert_allclose(logdet, np.log(diagonal).sum())
    assert disconnected_kronecker in plan.rules_used


@pytest.mark.parametrize("coefficient", [1, -2.5, 1 + 0j, 1 + 2j])
def test_scaled_disconnected_kronecker_soundness(coefficient):
    a = np.array([[2.0, 0.5], [1.0, 3.0]], dtype=np.float32)
    b = np.array([[1.0, 4.0], [-2.0, 3.0]], dtype=np.float32)
    network = coefficient * stx.einsum("ia,jb->ij|ab", a, b)
    (witness,) = disconnected_kronecker.body(network)
    core = witness.terms[0] if isinstance(witness, Sum) else witness
    assert isinstance(core, Kronecker)
    assert core.factors[0].matrix is a and core.factors[1].matrix is b
    assert witness.dtype == network.dtype
    np.testing.assert_allclose(witness.matvec(np.eye(4)), coefficient * np.kron(a, b))


@pytest.mark.parametrize("order", ["ijlk|abdc", "ijlk|bcda"])
def test_disconnected_kronecker_arbitrary_components_soundness(order):
    rng = np.random.default_rng(814)
    a = rng.normal(size=(2, 4, 3)) + 1j * rng.normal(size=(2, 4, 3))
    b = rng.normal(size=(3, 2, 2))
    c = rng.normal(size=(2, 3, 3, 2))
    w = np.array([1.0, -2.0, 3.0])
    network = 2.5 * stx.einsum(f"ikr,rs,sac,jlbd->{order}", a, TensorNetwork.from_diagonal(w), b, c)
    expected = 2.5 * np.einsum(f"ikr,r,rac,jlbd->{order.replace('|', '')}", a, w, b, c)
    rules = stx.default_rules.extend(*tensor_network_rewrites)
    graph = saturate_operators(network, rules, stx.Limits(search_budget=500))
    assert graph.complete
    ((witness, path),) = [
        (op, path)
        for op, path in graph.equivalents(network)
        if len(path) == 1 and path[0].rule is disconnected_kronecker
    ]
    (step,) = path
    assert step.source is network and step.result is witness
    assert isinstance(witness, Product)
    left, core, right = witness.factors
    assert isinstance(core, Kronecker)
    assert left.as_axis_permutation() == (0, 2, 3, 1)
    assert right.as_axis_permutation() == ((0, 3, 1, 2) if order == "ijlk|abdc" else (1, 3, 0, 2))
    assert any(
        isinstance(part, TensorNetwork)
        and len(part.nodes) == 2
        and any(wire.weight is w for wire in part.wires)
        for factor in core.factors
        for part in (factor.terms if isinstance(factor, Sum) else (factor,))
    )
    np.testing.assert_allclose(
        witness.matvec(np.eye(network.shape[1])), expected.reshape(network.shape)
    )


@pytest.mark.parametrize("interleaved", [False, True])
def test_scaled_disconnected_kronecker_solve_and_positive_logdet(interleaved):
    space = TensorSpace((Axis(2), Axis(2)))
    a = stx.diag(np.array([2.0, 3.0, 4.0, 5.0]), stx.positive_definite)
    b = stx.diag(np.array([1.5, 2.0, 3.5]), stx.positive_definite)
    lhs = TensorNetwork.from_array(a, Signature(inputs=space, outputs=space))
    network = 2 * lhs.tensor_product(TensorNetwork.from_array(b))
    diagonal = 2 * np.kron(a.values, b.values)
    if interleaved:
        network = network.transpose((0, 2, 1, 3, 5, 4))
        diagonal = diagonal.reshape(2, 2, 3).transpose(0, 2, 1).ravel()
    rhs = np.arange(2 * diagonal.size, dtype=float).reshape(diagonal.size, 2)
    queries = stx.solve(network, rhs), stx.logdet(network)
    with stx.use_backend("numpy"):
        plan = _goal_plan(queries, stx.Limits(max_dense_entries=0))
        solved, logdet = plan(queries)
    assert disconnected_kronecker in plan.rules_used
    np.testing.assert_allclose(solved, rhs / diagonal[:, None])
    np.testing.assert_allclose(logdet, np.log(diagonal).sum())


def _cut_results(network):
    rules = Rules((*stx.default_rules.of_kind("fact"), separating_bond_product))
    graph = saturate_operators(network, rules, stx.Limits(), backend="numpy")
    assert graph.complete
    return tuple(
        op
        for op, path in graph.equivalents(network)
        if any(step.rule is separating_bond_product for step in path)
    )


@pytest.mark.parametrize("relation", ["adjoint", "transpose", "real-transpose", "copy"])
def test_separating_cut_only_recognizes_structural_gram(relation):
    values = np.arange(18, dtype=np.float64).reshape(6, 3)
    if relation != "real-transpose":
        values = values + 1j * np.eye(6, 3)
    basis = TensorNetwork.from_array(stx.dense(values))
    if relation == "adjoint":
        right = basis.H
    elif relation in {"transpose", "real-transpose"}:
        right = basis.T
    else:
        right = TensorNetwork.from_array(stx.dense(values.copy())).H
    network = basis @ right
    (product,) = _cut_results(network)
    assert isinstance(product, Product)
    assert lowrank.parts(product) == product.factors
    left, right_factor = product.factors
    gram = relation in {"adjoint", "real-transpose"}
    assert same(left.H, right_factor) == gram
    assert (shapes.gram_factor(product) is not None) == gram
    assert (stx.positive_semidefinite in infer(product, stx.default_rules)) == gram
    expected_right = values.T if relation == "transpose" else values.conj().T
    with stx.use_backend("numpy"):
        np.testing.assert_allclose(product.matvec(np.eye(6)), values @ expected_right)


@pytest.mark.parametrize("center_kind", ["generator", "weighted-wire"])
def test_separating_cuts_keep_flat_congruence_center(center_kind):
    values = np.arange(18, dtype=np.float64).reshape(6, 3) + 1j * np.eye(6, 3)
    basis = TensorNetwork.from_array(stx.dense(values))
    weights = np.array([2.0, -3.0, 4.0]) + 1j
    if center_kind == "generator":
        center = TensorNetwork.from_array(stx.dense(np.diag(weights)))
    else:
        center = TensorNetwork.from_diagonal(weights)
    network = basis @ center.H @ basis.H
    (product,) = (op for op in _cut_results(network) if len(op.factors) == 3)
    left, middle, right = product.factors
    assert same(left.H, right)
    assert same(left, stx.dense(values))
    assert lowrank.parts(product) is not None
    assert middle.shape == (3, 3)
    assert shapes.gram_factor(product) is None
    assert stx.hermitian not in infer(product, stx.default_rules)
    with stx.use_backend("numpy"):
        np.testing.assert_allclose(middle.matvec(np.eye(3)), np.diag(weights.conj()))
        np.testing.assert_allclose(
            product.matvec(np.eye(6)), (values * weights.conj()) @ values.conj().T
        )


@pytest.mark.parametrize("coefficient", [2 - 0.5j, np.complex64(1)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_separating_compound_cut_preserves_order_weights_and_coefficient(coefficient, adjoint):
    rng = np.random.default_rng(87)
    a, b, c, d, x, y = map(Axis, (3, 4, 4, 2, 2, 3))
    left = rng.normal(size=(3, 4, 2, 3)).astype(np.float32)
    right = rng.normal(size=(3, 2, 4, 2)).astype(np.float32)
    wx = np.array([2.0, -3.0], dtype=np.float32)
    wy = np.array([5.0, 0.0, -2.0], dtype=np.float32)
    nodes = (
        TensorNode(
            left, Signature(outputs=TensorSpace((a, b)), inputs=TensorSpace((x, y))), (0, 1, 4, 5)
        ),
        TensorNode(
            right, Signature(outputs=TensorSpace((y, x)), inputs=TensorSpace((c, d))), (5, 4, 2, 3)
        ),
    )
    network = TensorNetwork(
        nodes,
        (Wire(a), Wire(b), Wire(c), Wire(d), Wire(x, wx), Wire(y, wy)),
        (1, 0),
        (3, 2),
        coefficient,
    )
    expected = (coefficient * np.einsum("abxy,yxcd,x,y->badc", left, right, wx, wy)).reshape(12, 8)
    if adjoint:
        network, expected = network.H, expected.conj().T
    (product,) = _cut_results(network)
    assert product.dtype == network.dtype
    assert tuple(p.shape for p in product.factors) == (
        (expected.shape[0], 6),
        (6, expected.shape[1]),
    )
    with stx.use_backend("numpy"):
        np.testing.assert_allclose(
            product.matvec(np.eye(product.shape[1], dtype=product.dtype)),
            expected,
            atol=1e-5,
        )


def test_narrow_dangling_bond_and_full_rank_cut_do_not_supply_a_product():
    axes = TensorSpace(tuple(map(Axis, (7, 7, 2))))
    a = TensorNetwork.from_array(np.ones(axes.shape), Signature(outputs=axes))._recut((0, 1), (2,))
    v = TensorNetwork.from_array(np.ones(2))
    dangling = (a @ v)._recut((0,), (1,))
    assert dangling.connected_components().bonds
    assert not _cut_results(dangling)
    square = TensorNetwork.from_array(stx.dense(np.eye(7)))
    assert not _cut_results(square @ square)


def test_separating_gram_cut_plans_thin_spectrum():
    rng = np.random.default_rng(37)
    values = rng.normal(size=(24, 3)) + 1j * rng.normal(size=(24, 3))
    basis = TensorNetwork.from_array(stx.dense(values))
    query = stx.eigvals(basis @ basis.H)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=3))
        expected = np.linalg.eigvalsh(values @ values.conj().T)
        np.testing.assert_allclose(plan(query), expected, atol=2e-13)
    assert separating_bond_product in plan.rules_used
    assert any(rule.name == "eigvals_gram" for rule in plan.rules_used)


@pytest.mark.parametrize("adjoint", [False, True])
def test_separating_cut_plans_woodbury_under_a_weighted_sum(adjoint):
    rng = np.random.default_rng(38)
    n, rank = 36, 3
    diagonal = np.linspace(2, 4, n)
    left, right = (rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank)) for _ in range(2))
    u, v = (TensorNetwork.from_array(stx.dense(factor)) for factor in (left, right))
    weight = 0.03 + 0.02j
    coefficient = 0.75
    matrix = Sum((1, weight), (stx.diag(diagonal, stx.positive_diagonal), coefficient * (u @ v.H)))
    expected_matrix = np.diag(diagonal) + (weight * coefficient) * left @ right.conj().T
    if adjoint:
        matrix, expected_matrix = matrix.H, expected_matrix.conj().T
    rhs = rng.normal(size=(n, 2))
    query = stx.solve(matrix, rhs)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=n * rank))
        np.testing.assert_allclose(plan(query), np.linalg.solve(expected_matrix, rhs), atol=2e-13)
    assert woodbury in plan.rules_used
    assert any(ins.op == "lu" and ins.inputs[0].shape == (rank, rank) for ins in plan._program.body)


def _topology_alternatives(network, rule):
    rules = stx.default_rules.extend(rule)
    graph = saturate_operators(network, rules, stx.Limits(search_budget=2000))
    assert graph.complete
    return tuple(
        op
        for op, path in graph.equivalents(network)
        if path and path[0].rule is rule and not path[0].backwards
    )


def _check_topology(network, rule):
    form = _topology_alternatives(network, rule)[0]
    assert form.dtype == network.dtype
    vector = np.arange(network.shape[1] * 2, dtype=np.float32).reshape((-1, 2)) + 1
    query = stx.apply(network, vector)
    structure, _ = separate_inputs(query)
    goals = search(
        structure,
        stx.default_rules.extend(*tensor_network_rewrites),
        stx.Limits(),
        verify_residuals=False,
    )
    ((goal, _),) = goals.roots
    symbolic = goal.operator.read()
    graph = goals.operator_egraph
    witnesses = tuple(rule.body(symbolic))
    assert goals.complete and witnesses
    assert all(graph.find(graph.add(w)) == graph.find(graph.add(symbolic)) for w in witnesses)
    expected = np.asarray(evaluate_dense(network)).reshape(network.shape) @ vector
    np.testing.assert_allclose(form.matvec(vector), expected, atol=1e-5, rtol=1e-6)
    return form


def _topology_data(seed, shape):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


@pytest.mark.parametrize("coefficient", [1, 1 + 0j, -2.5])
def test_topology_diagonal_wires_preserve_weights_and_orientation(coefficient):
    weight = _topology_data(80, (3,))
    network = coefficient * TensorNetwork.from_diagonal(weight).H
    with stx.use_backend("numpy"):
        form = _check_topology(network, expose_diagonal_wires)
    diagonal = form.terms[0] if isinstance(form, Sum) else form
    assert isinstance(diagonal, Diagonal)
    assert diagonal.values is weight
    assert diagonal.orientation == "conjugate"


def test_topology_weighted_permutation_separates_the_ordered_weights():
    first = TensorNetwork.from_diagonal(_topology_data(81, (2,)))
    second = TensorNetwork.from_diagonal(_topology_data(82, (3,))).H
    network = (2 * first.tensor_product(second)).transpose((1, 0, 2, 3))
    with stx.use_backend("numpy"):
        form = _check_topology(network, expose_permutation_wires)
    assert isinstance(form, Sum)
    (product,) = form.terms
    diagonal, permutation = product.factors
    assert isinstance(diagonal, Kronecker)
    assert permutation.as_axis_permutation() == (1, 0)
    assert permutation.inputs.shape == (2, 3)
    assert permutation.outputs.shape == (3, 2)
    assert diagonal.factors[0].values is second.wires[0].weight


def test_topology_copy_wire_is_not_a_permutation_or_a_diagonal():
    repeated = TensorNetwork.from_wire(Axis(2), outputs=2, inputs=2)
    with stx.use_backend("numpy"):
        assert not _topology_alternatives(repeated, expose_diagonal_wires)
        assert not _topology_alternatives(repeated, expose_permutation_wires)


def test_topology_peels_complex_isometry_in_its_stored_orientation():
    values = np.linalg.qr(_topology_data(83, (7, 3)))[0]
    q = stx.orthonormal(values)
    core = stx.diag(np.array([1, 3, 2], dtype=np.float32))
    adjoint = q.H
    # Shared storage, expressed as incidence views so the adjoint toggles the stored node.
    lifted = TensorNetwork.from_array(q)
    matrix = TensorNetwork.from_array(core)
    network = lifted @ matrix @ lifted.H
    with stx.use_backend("numpy"):
        left, middle, right = _check_topology(network, peel_boundary_isometry).factors
        assert not _topology_alternatives(lifted @ matrix @ lifted.T, peel_boundary_isometry)
    assert same(left, q) and same(right, adjoint)
    assert same(middle, core)


@pytest.mark.parametrize("transposed", [False, True])
def test_topology_rowwise_factors_share_the_row_coordinate(transposed):
    first = _topology_data(84, (5, 2))
    second = _topology_data(85, (5, 3))
    network = stx.rowwise_kron(first, second)
    if transposed:
        network = network.H
    with stx.use_backend("numpy"):
        form = _check_topology(network, expose_rowwise_factors)
    merge, modes = (form.H if transposed else form).factors
    assert merge.output_ports == (0,) and merge.input_ports == (0, 0)
    assert isinstance(modes, Kronecker)
    assert modes.factors[0].matrix is first
    assert modes.factors[1].matrix is second


@pytest.mark.parametrize("adjoint_first", [False, True])
def test_topology_rowwise_gram_recovers_the_shared_factor(adjoint_first):
    rowwise = stx.rowwise_kron(_topology_data(86, (7, 2)), _topology_data(87, (7, 3)))
    factor = rowwise if adjoint_first else rowwise.H
    with stx.use_backend("numpy"):
        left, right = _check_topology(factor.H @ factor, expose_star_gram).factors
    assert same(left, right.H)
    assert right.shape == factor.shape


def test_topology_wire_gram_requires_an_unweighted_summed_wire():
    matrix = TensorNetwork.from_array(stx.dense(_topology_data(88, (7, 3))))
    diagonal = TensorNetwork.from_diagonal(_topology_data(89, (7,)))
    with stx.use_backend("numpy"):
        assert not _topology_alternatives(matrix.H @ diagonal @ matrix, expose_wire_gram)


def test_topology_cp_cut_and_rank_gram_keep_the_weights_and_both_mode_groups():
    values = tuple(_topology_data(86 + i, (n, 2)) for i, n in enumerate((5, 4, 3, 2)))
    weight = _topology_data(90, (2,))
    network = stx.cp_unfold(values, weight, row_modes=(2, 0))
    with stx.use_backend("numpy"):
        left, diagonal, right = _check_topology(network, expose_star_factors).factors
        gram = _check_topology(network.H @ network, expose_star_gram)
    assert left.shape == (15, 2)
    assert right.shape == (2, 8)
    assert diagonal.values is weight
    left, adjoint_weight, core, weight, right = gram.factors
    assert same(left, right.H)
    assert same(adjoint_weight, weight.H)
    assert core.shape == (2, 2)
    assert isinstance(core, Product)
    # The other witness takes the Hadamard product of the two rank-sized mode Grams.
    with stx.use_backend("numpy"):
        alternatives = _topology_alternatives(network.H @ network, expose_star_gram)
        (factored_core,) = (
            alt.factors[2]
            for alt in alternatives
            if isinstance(alt, Product) and isinstance(alt.factors[2], TensorNetwork)
        )
        np.testing.assert_allclose(evaluate_dense(factored_core), core.matvec(np.eye(2)), rtol=2e-6)
        assert all(part.shape == (2, 2) for part in factored_core.entrywise_operands)


def test_topology_wire_gram_exposes_circulant_storage_without_fft():
    column = _topology_data(91, (8,))
    circulant = stx.circulant(column).T
    tensor = TensorNetwork.from_array(circulant)
    with stx.use_backend("numpy"):
        left, right = _check_topology(tensor.H @ tensor, expose_wire_gram).factors
    assert isinstance(left, Circulant) and isinstance(right, Circulant)
    assert left.column is column and right.column is column
    assert same(right, circulant) and same(left, circulant.H)


def test_topology_tucker_unfolding_recuts_the_core_in_requested_mode_order():
    values = _topology_data(92, (2, 3, 4))
    modes = tuple(
        stx.dense(_topology_data(93 + i, (n, k)))
        for i, (n, k) in enumerate(zip((4, 5, 6), values.shape, strict=True))
    )
    network = stx.tucker_unfold(values, modes, row_modes=(2, 0))
    with stx.use_backend("numpy"):
        left, core, right = _check_topology(network, expose_tucker_modes).factors
    assert same(left.factors[0], modes[2])
    assert same(left.factors[1], modes[0])
    assert same(right, modes[1].T)
    assert core.shape == (8, 3)
    assert core.nodes[0].value is values


def test_topology_tucker_gram_retains_cancelled_complex_field():
    core = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 12
    row = tuple(
        stx.orthonormal(np.linalg.qr(_topology_data(96 + i, (n, k)))[0])
        for i, (n, k) in enumerate(((5, 2), (7, 3)))
    )
    col = stx.dense(np.arange(24, dtype=np.float32).reshape(6, 4) / 10)
    network = stx.tucker_unfold(core, (*row, col), row_modes=(0, 1))
    with stx.use_backend("numpy"):
        gram = network.H @ network
        form = _check_topology(gram, expose_tucker_gram)
    assert isinstance(form, Product)
    assert form.dtype == np.dtype("complex64")


def test_topology_goal_plan_applies_diagonal_wires():
    weights = _topology_data(104, (5,))
    rhs = _topology_data(105, (5,))
    network = TensorNetwork.from_diagonal(weights).H
    query = network @ rhs
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(plan(query), weights.conj() * rhs, atol=1e-6)
    assert expose_diagonal_wires in plan.rules_used


def test_topology_goal_plan_solves_circulant_gram_without_forming_the_matrix():
    column = np.array([4, 1, 0.2, 0, 0.1], dtype=np.float32)
    matrix = np.column_stack([np.roll(column, i) for i in range(column.size)])
    tensor = TensorNetwork.from_array(stx.circulant(column))
    rhs = np.arange(column.size, dtype=column.dtype)
    query = stx.solve(tensor.H @ tensor, rhs)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(plan(query), np.linalg.solve(matrix.T @ matrix, rhs), atol=1e-6)
    assert expose_wire_gram in plan.rules_used
    assert any(rule.name == "factor_transform_algebra" for rule in plan.rules_used)


def test_topology_goal_plan_applies_cp_gram_in_rank_coordinates():
    modes = tuple(_topology_data(108 + i, (n, 2)) for i, n in enumerate((5, 4, 3, 2)))
    weights = _topology_data(112, (2,))
    rhs = _topology_data(113, (6, 2))
    network = stx.cp_unfold(modes, weights, row_modes=(0, 1))
    query = (network.H @ network) @ rhs
    with stx.use_backend("numpy"):
        matrix = evaluate_dense(network).reshape(network.shape)
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(
            plan(query), matrix.conj().T @ (matrix @ rhs), atol=5e-5, rtol=1e-6
        )
    assert expose_star_gram in plan.rules_used


def test_topology_goal_plan_applies_a_recut_tucker_core():
    values = _topology_data(100, (2, 3, 4))
    modes = tuple(
        stx.dense(_topology_data(101 + i, (k + 2, k))) for i, k in enumerate(values.shape)
    )
    network = stx.tucker_unfold(values, modes, row_modes=(2, 0))
    vector = _topology_data(104, (5,))
    query = network @ vector
    with stx.use_backend("numpy"):
        expected = evaluate_dense(network).reshape(network.shape) @ vector
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(plan(query), expected, atol=2e-5, rtol=1e-6)


def test_typed_boundary_permutation_matches_the_axis_permutation_constructor():
    wire = TensorNetwork.from_wire
    network = wire(Axis(2, "row")).tensor_product(wire(Axis(3, "col"))).transpose((1, 0, 2, 3))
    expected = stx.axis_permutation((2, 3), (1, 0))
    graph = saturate_operators(
        network, Rules(tensor_network_rewrites), stx.Limits(search_budget=100)
    )
    assert graph.complete
    assert graph.find(graph.add(network)) == graph.find(graph.add(expected))
    (step,) = next(path for op, path in graph.equivalents(network) if same(op, expected))
    assert step.rule is expose_permutation_wires
    rhs = np.arange(6, dtype=np.float32)
    query = stx.apply(network, rhs)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_array_equal(plan(query), rhs.reshape(2, 3).T.ravel())


def test_unitary_congruence_reaches_the_diagonal_spectrum():
    q = stx.orthonormal(np.linalg.qr(_topology_data(114, (6, 6)))[0])
    eigenvalues = np.linspace(1, 2, 6, dtype=np.float32)
    core = stx.diag(eigenvalues, stx.positive_definite)
    basis = TensorNetwork.from_array(q)
    network = basis @ TensorNetwork.from_array(core) @ basis.H
    query = stx.eigvals(network)
    with stx.use_backend("numpy"):
        plan = _goal_plan(query, stx.Limits(max_dense_entries=0))
        np.testing.assert_allclose(np.sort(plan(query)), eigenvalues)
    assert any(rule.name == "eigvals_from_eigen" for rule in plan.rules_used)
    step = next(step for step in plan.rewrite_steps if step.rule is peel_boundary_isometry)
    left, middle, right = step.result.factors
    assert same(left.H, right)
    assert stx.positive_definite in middle.properties


def test_kronecker_logdet_derivatives_use_the_original_network_storage():
    import jax
    import jax.numpy as jnp

    x = jnp.array([2.0, 5.0])
    fixed = stx.diag(jnp.array([2.0, 3.0, 4.0]), stx.positive_definite)

    def query(values):
        varying = stx.diag(values, stx.positive_definite)
        return stx.logdet(stx.einsum("ij,kl->ik|jl", varying, fixed))

    plan = _goal_plan(query(x), stx.Limits(max_dense_entries=0))

    def logdet(values):
        return plan(query(values))

    direction = jnp.array([0.25, -1.0])
    expected = fixed.shape[0] / x
    np.testing.assert_allclose(jax.grad(logdet)(x), expected)
    np.testing.assert_allclose(jax.jvp(logdet, (x,), (direction,))[1], expected @ direction)
