"""Small structural witnesses for typed equality saturation and shared extraction."""

from itertools import permutations

import numpy as np
import pytest

import structax as stx
from structax import operators
from structax.algebra import (
    Axis,
    Signature,
    TensorNetwork,
    TensorNode,
    TensorSpace,
    Wire,
    evaluate_dense,
)
from structax.egraph import (
    DirectSumNode,
    EClassFacts,
    EGraph,
    FactorizationNode,
    FunctionNode,
    InverseNode,
    LeafNode,
    NetworkNode,
    OperationNode,
    QueryNode,
    SumNode,
    add_network,
    contraction_paths,
    extract,
    merge_facts,
    optimize_contraction,
    saturate,
)
from structax.errors import PlanningError, SearchBudgetExceeded
from structax.kernels.cost import Work
from structax.limits import HardwareProfile, Limits


def space(*sizes):
    return TensorSpace(tuple(Axis(n) for n in sizes))


def square(n):
    return Signature(inputs=space(n), outputs=space(n))


def leaf(g, s, key, kind="dense", **meta):
    return g.add(LeafNode(s, kind, key, tuple(sorted(meta.items()))))


def matrix(n, m=None, *, properties=()):
    s = Signature(inputs=space(m if m is not None else n), outputs=space(n))
    arrays = (
        np.eye(s.outputs.size, s.inputs.size)
        if properties
        else np.ones((s.outputs.size, s.inputs.size))
    )
    return TensorNetwork.from_array(arrays, s, properties=properties)


def forms(g, i, name):
    return [
        n
        for n in g[i].nodes
        if (
            (isinstance(n, OperationNode) and n.op == name)
            or (isinstance(n, FactorizationNode) and n.method == name)
        )
    ]


def test_typed_congruence_through_network_sum_and_query():
    g = EGraph()
    a, b, c = matrix(3), matrix(3), matrix(3)
    x, y = [add_network(g, t @ c) for t in (a, b)]
    assert x != y
    base = add_network(g, c)
    sums = [g.add(SumNode(square(3), ((1, i), (2, base)))) for i in (x, y)]
    roots = [g.add(QueryNode("trace", (i,))) for i in sums]
    g.union(add_network(g, a), add_network(g, b))
    g.rebuild()
    for pair in ((x, y), sums, roots):
        assert g.find(pair[0]) == g.find(pair[1])
    assert len({n for cls in g.classes.values() for n in cls.nodes}) == g.node_count
    with pytest.raises(ValueError, match="signature"):
        g.union(roots[0], x)
    with pytest.raises(ValueError, match="endomorphism"):
        s = Signature(inputs=space(2), outputs=space(3))
        g.add(InverseNode(s, leaf(g, s, "rect")))


def test_property_lattice_and_propagation_after_union():
    a, b, c = (
        EClassFacts(properties=frozenset({stx.positive_definite}), rank_bound=5, bandwidth=(2, 4)),
        EClassFacts(rank_bound=3, bandwidth=(1, 7), diagonal_axes=frozenset({0})),
        EClassFacts(triangular_axis=(0, "upper")),
    )
    for x, y, z in permutations((a, b, c)):
        assert merge_facts(merge_facts(x, y), z) == merge_facts(x, merge_facts(y, z))
        assert merge_facts(x, x) == x and merge_facts(x, y) == merge_facts(y, x)
    joined = merge_facts(merge_facts(a, b), c)
    assert joined.hermitian and joined.invertible and joined.positive_semidefinite
    assert joined.rank_bound == 3 and joined.bandwidth == (1, 4)
    g, s = EGraph(), square(8)
    x, y = leaf(g, s, "x"), leaf(g, s, "y", properties=frozenset({stx.positive_definite}))
    total = g.add(SumNode(s, ((1, x), (2, y))))
    inverse = g.add(InverseNode(s, total))
    func = g.add(FunctionNode(s, "exp", inverse))
    block = g.add(DirectSumNode(square(16), (inverse, func)))
    g.union(x, leaf(g, s, "proof", properties=frozenset({stx.positive_definite})))
    g.rebuild()
    assert all(g[j].facts.positive_definite for j in (total, inverse, func, block))
    complex_sum = g.add(SumNode(s, ((1j, x), (1, y))))
    assert not g[complex_sum].facts.hermitian


def test_sum_normal_form_and_saturation_caps():
    g, s = EGraph(), square(4)
    a, b = leaf(g, s, "a"), leaf(g, s, "b")
    value = g.add(SumNode(s, ((1, a), (2, b))))
    assert g.add(SumNode(s, ((1, value), (-2, b)))) == a
    assert g.add(SumNode(s, ((1j, a), (-1j, a)))) == g.add(SumNode(s, ()))
    for _ in range(12):
        value = g.add(SumNode(s, ((1, value), (1, b))))
    assert saturate(g, stx.default_rules.network_rewrites).reason == "fixed_point"
    size = g.node_count
    assert saturate(g, stx.default_rules.network_rewrites).iterations == 1 and g.node_count == size

    @stx.rules.network_rewrite(statement="Grow the graph.", proof="Test rule.")
    def grow(g, i, node):
        g.add(FunctionNode(s, "exp", i))

    assert saturate(g, (grow,), max_nodes=size + 2).reason == "max_nodes"
    assert g.node_count <= size + 2
    assert saturate(g, (grow,), max_iterations=0).reason == "max_iterations"


def test_fourier_basis_fusion_and_inverse():
    g, s = EGraph(), square(8)
    a, b = (leaf(g, s, k, "circulant") for k in ("a", "b"))
    total = g.add(SumNode(s, ((2, a), (-1, b))))
    inv = g.add(InverseNode(s, total))
    assert saturate(g, stx.default_rules.network_rewrites).reason == "fixed_point"
    (form,) = forms(g, total, "basis_congruence")
    for i in (a, b):
        assert forms(g, i, "fourier_diagonalization")[0].parts[0] == form.parts[0]
    assert g[form.parts[1]].facts.diagonal_axes == {0}
    assert forms(g, inv, "basis_congruence")[0].parts[0] == form.parts[0]
    assert (
        extract(g, inv, Limits(max_dense_entries=0)).strategies[g.find(inv)] == "basis_congruence"
    )


def test_shared_rectangular_basis_on_lifted_contractions():
    g = EGraph()
    q = matrix(7, 3, properties=(stx.isometry,))
    a, b = matrix(3), matrix(3)
    terms = [add_network(g, q @ t @ q.H) for t in (a, b)]
    total = g.add(SumNode(square(7), tuple((1, i) for i in terms)))
    inv = g.add(InverseNode(square(7), total))
    saturate(g, stx.default_rules.network_rewrites)
    (f,) = forms(g, total, "basis_congruence")
    assert g[f.parts[1]].signature == square(3)
    assert not forms(g, inv, "basis_congruence")


def test_kron_parts_and_determinant_powers():
    g = EGraph()
    h = matrix(3, properties=(stx.positive_definite,)).tensor_product(
        matrix(5, properties=(stx.positive_definite,))
    )
    k = add_network(g, h)
    assert g[k].facts.positive_definite
    inv = g.add(InverseNode(h.signature, k))
    ld, sd, ev = (g.add(QueryNode(q, (k,))) for q in ("logdet", "slogdet", "eigenvalues"))
    saturate(g, stx.default_rules.network_rewrites)
    parts = forms(g, inv, "kronecker")[0].parts
    assert [g[j].signature for j in parts] == [square(3), square(5)]
    weighted = next(n for n in g[ld].nodes if isinstance(n, SumNode))
    for w, j in weighted.terms:
        q = next(n for n in g[j].nodes if isinstance(n, QueryNode) and n.method is None)
        assert w * g[q.operands[0]].signature.outputs.size == 15
    assert forms(g, sd, "kronecker_slogdet") and forms(g, ev, "eigenvalue_products")


def compound_update(n=64, b=2, r=3):
    rng = np.random.default_rng(28)
    s = Signature(outputs=space(b, n, r))
    a = rng.normal(size=s.outputs.shape) + 1j * rng.normal(size=s.outputs.shape)
    u = TensorNetwork.from_array(a, s)._recut((0, 1), (2,)).expose_as_input()
    return (u @ u.H).diagonal(0, 0).sum(0)


def test_compound_bond_woodbury_and_determinant_share_capacitance():
    g, n = EGraph(), 64
    d = leaf(g, square(n), "d", "diagonal", properties=frozenset({stx.positive_definite}))
    h = compound_update(n)
    update = add_network(g, h)
    assert g[update].facts.rank_bound == 6
    op = g.add(SumNode(square(n), ((1, d), (1, update))))
    rhs = leaf(g, Signature(outputs=space(n)), "y")
    solve = g.add(QueryNode("solve", (op, rhs)))
    ld = g.add(QueryNode("slogdet", (op,)))
    assert saturate(g, stx.default_rules.network_rewrites).reason == "fixed_point"
    plan = extract(g, (solve, ld), Limits(max_dense_entries=n * 6))
    cores = [
        (j, v)
        for j, v in plan.chosen.items()
        if isinstance(v, FactorizationNode) and v.method == "lu"
    ]
    ((core, lu),) = cores
    assert g[core].signature == Signature(inputs=space(2, 3), outputs=space(2, 3))
    assert core in plan.shared_eclasses
    assert forms(g, lu.parts[0], "capacitance")
    assert "woodbury" in plan.strategies.values() and "slogdet_lemma" in plan.strategies.values()
    assert plan.total_work == Work.sum(plan.local_work.values())
    assert plan.peak_formation <= n * 6
    assert "shared" in plan.explain()

    def cut_matrix(j):
        h = plan.chosen[j]
        assert isinstance(h, NetworkNode) and len(h.ports) == 1
        a = g.storage[plan.chosen[h.children[0]].key]
        entries = a.conj() if h.conjugated[0] else a
        return np.einsum(entries, h.ports[0], h.output_ports + h.input_ports).reshape(
            h.signature.outputs.size, h.signature.inputs.size
        )

    cap = plan.chosen[lu.parts[0]]
    v, solved = cap.parts
    base, u = plan.chosen[solved].parts
    assert base == d
    left, right = cut_matrix(u), cut_matrix(v)
    diagonal = 1 + np.arange(n) / n
    x = left / diagonal[:, None]
    c = np.eye(6) + right @ x
    reference = np.diag(diagonal) + np.asarray(evaluate_dense(h))
    z = np.cos(np.arange(n)) / diagonal
    np.testing.assert_allclose(
        z - x @ np.linalg.solve(c, right @ z),
        np.linalg.solve(reference, np.cos(np.arange(n))),
        rtol=2e-5,
    )
    np.testing.assert_allclose(
        np.log(diagonal).sum() + np.linalg.slogdet(c)[1], np.linalg.slogdet(reference)[1], rtol=2e-5
    )


def test_interior_bridge_that_does_not_separate_outputs_is_not_a_rank_bound():
    # Hadamard coupling with a private vector terminates in a dangling factor.
    s = Signature(outputs=space(7, 7, 2))
    a = TensorNetwork.from_array(np.ones(s.outputs.shape), s)._recut((0, 1), (2,))
    v = TensorNetwork.from_array(np.ones(2))
    h = (a @ v)._recut((0,), (1,))
    g = EGraph()
    i = add_network(g, h)
    assert h.connected_components().bonds and g[i].facts.rank_bound is None


def test_multi_axis_schur_and_shifted_product():
    g = EGraph()
    eye = [TensorNetwork.from_wire(Axis(n)) for n in (3, 4, 5)]
    mats = [matrix(n) for n in (3, 4, 5)]

    def kron(items):
        return add_network(g, items[0].tensor_product(items[1]).tensor_product(items[2]))

    ids = [kron([a if j == i else eye[j] for j, a in enumerate(mats)]) for i in range(3)]
    sig = g[ids[0]].signature
    total = g.add(SumNode(sig, tuple((w, i) for w, i in zip((2, -1, 3), ids, strict=True))))
    shift = g.add(SumNode(sig, ((2, kron(eye)), (-3, kron(mats)))))
    y = leaf(g, Signature(outputs=sig.outputs), "rhs")
    solve = g.add(QueryNode("solve", (total, y)))
    saturate(g, stx.default_rules.network_rewrites)
    plan = extract(g, solve, Limits(max_dense_entries=25))
    assert "sylvester_schur" in plan.strategies.values()
    (f,) = forms(g, total, "sylvester_schur")
    assert [g[i].signature.outputs.size for i in f.parts[1:]] == [3, 4, 5]
    assert all(forms(g, i, "schur") for i in f.parts[1:])
    assert forms(g, shift, "shifted_kronecker_schur")


def test_bandwidth_and_rank_propagation():
    g = EGraph()
    h = matrix(16) @ matrix(16)
    op = add_network(g, h)
    (net,) = g[op].nodes
    for i, (lo, hi, r) in zip(net.children, ((1, 2, 7), (3, 1, 5)), strict=True):
        g.union(i, leaf(g, square(16), i, "banded", bandwidth=(lo, hi), rank_bound=r))
    g.rebuild()
    assert g[op].facts.bandwidth == (4, 3) and g[op].facts.rank_bound == 5


def test_exact_contraction_and_action_under_limits():
    a, b, c = matrix(30, 2), matrix(2, 40), matrix(40, 3)
    h = a @ b @ c
    tree = optimize_contraction(h, Limits(max_dense_entries=90))
    assert tree.flops == 2 * 40 * 3 + 30 * 2 * 3
    assert tree.peak == 90 and tree.work.memory == 6 + 90
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(max_dense_entries=0))
    action = optimize_contraction(h, Limits(max_dense_entries=0), action=True)
    assert action.formed == 0 and action.action
    assert action.flops == 3 * 40 + 40 * 2 + 2 * 30
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(max_memory_entries=4), action=True)
    assert not contraction_paths(h, Limits(max_flops=1))


def test_matrix_free_iterative_solve_and_dense_rejection():
    g = EGraph()
    h = matrix(12) @ matrix(12)
    k = add_network(g, h)
    rhs = leaf(g, Signature(outputs=space(12)), "y")
    solve, ld = g.add(QueryNode("solve", (k, rhs))), g.add(QueryNode("logdet", (k,)))
    saturate(g, stx.default_rules.network_rewrites)
    plan = extract(g, solve, Limits(max_dense_entries=0))
    assert plan.strategies[g.find(solve)] == "gmres"
    assert plan.contraction_trees[g.find(k)].action
    with pytest.raises(PlanningError):
        extract(g, ld, Limits(max_dense_entries=0))
    g.union(k, leaf(g, h.signature, "promise", properties=frozenset({stx.positive_definite})))
    g.rebuild()
    assert extract(g, solve, Limits(max_dense_entries=0)).strategies[g.find(solve)] == "cg"


def test_tucker_solve_pushes_inverse_modes_into_thin_factors():
    g = EGraph()
    n, r = 32, 3
    k = add_network(
        g,
        TensorNetwork.from_diagonal(np.arange(n) + 1).tensor_product(
            TensorNetwork.from_diagonal(np.arange(n) + 2)
        ),
    )
    core = np.ones((r, r))
    h = TensorNetwork(
        (
            TensorNode(core, Signature(outputs=space(r, r)), (2, 3)),
            TensorNode(np.ones((n, r)), Signature(inputs=space(r), outputs=space(n)), (0, 2)),
            TensorNode(np.ones((n, r)), Signature(inputs=space(r), outputs=space(n)), (1, 3)),
        ),
        tuple(Wire(Axis(t)) for t in (n, n, r, r)),
        (0, 1),
        (),
    )
    y = add_network(g, h)
    q = g.add(QueryNode("solve", (k, y)))
    saturate(g, stx.default_rules.network_rewrites)
    plan = extract(g, q, Limits(max_dense_entries=n * r), verify_residuals=False)
    t = plan.chosen[g.find(q)]
    assert isinstance(t, OperationNode) and t.op == "tucker"
    assert [g[j].signature for j in t.parts[1:]] == [
        Signature(inputs=space(r), outputs=space(n))
    ] * 2
    assert plan.total_work.flops == 2 * n * r + 2 * n**2
    assert plan.total_work.memory <= 2 * n * r + n**2
    assert plan.peak_formation <= n * r


def test_joint_extraction_shares_dense_factorization_and_charges_once():
    g = EGraph()
    a = leaf(g, square(10), "A", properties=frozenset({stx.positive_definite}))
    rhs = leaf(g, Signature(outputs=space(10)), "b")
    solve, ld = g.add(QueryNode("solve", (a, rhs))), g.add(QueryNode("logdet", (a,)))
    saturate(g, stx.default_rules.network_rewrites)
    p = extract(g, (solve, ld))
    (chol,) = [i for i in p.shared_eclasses if p.strategies[i] == "cholesky"]
    assert (
        p.total_work.flops
        == sum(extract(g, q).total_work.flops for q in (solve, ld)) - p.local_work[chol].flops
    )
    with pytest.raises(SearchBudgetExceeded):
        extract(g, (solve, ld), Limits(search_budget=0))


def test_greedy_and_target_cost():
    h = matrix(3)
    for _ in range(10):
        h = h @ matrix(3)
    target = HardwareProfile("bytes", flops_per_second=100, bytes_per_second=1, dtype="float32")
    tree = optimize_contraction(h, Limits(max_dense_entries=9, cost_model=target))
    assert tree.flops == 10 * 27 and len(tree.factors) == 11
    g = EGraph()
    k = add_network(g, h)
    goal = g.add(QueryNode("contract", (k,)))
    plan = extract(g, goal, Limits(cost_model=target))
    assert plan.estimated_cost == target.estimate(
        tree.flops + 18, (tree.traffic + 18) * 4, tree.depth + 1, depth=tree.depth + 1
    )


def test_congruence_after_factor_reordering_and_late_sum_definition():
    g = EGraph()
    h = matrix(3) @ matrix(3)
    op = add_network(g, h)
    (net,) = g[op].nodes
    other = leaf(g, square(3), "alias")
    ids = (other, net.children[0])
    perm = NetworkNode(
        net.signature,
        1,
        net.ports[::-1],
        net.conjugated[::-1],
        ids,
        net.wire_axes,
        net.wire_weights,
        net.output_ports,
        net.input_ports,
    )
    parent = g.add(perm)
    assert parent != op
    g.union(other, net.children[1])
    g.rebuild()
    assert g.find(parent) == g.find(op)

    s = square(3)
    a, b, c, x = (leaf(g, s, k) for k in "abcx")
    flat = g.add(SumNode(s, ((2, a), (2, b), (3, c))))
    nested = g.add(SumNode(s, ((2, x), (3, c))))
    g.union(x, g.add(SumNode(s, ((1, a), (1, b)))))
    g.rebuild()
    assert g.find(flat) == g.find(nested)
    # A recursive sum witness cannot keep growing on subsequent rebuilds.
    g.union(a, g.add(SumNode(s, ((1, a), (1, b)))))
    g.rebuild()
    first = set(g[flat].nodes)
    g.rebuild()
    assert g[flat].nodes == first


def test_circulant_product_fuses_and_negative_example_stays_separate():
    g = EGraph()
    a, b = [TensorNetwork.from_array(operators.Circulant(np.arange(8) + v)) for v in (1, 2)]
    op = add_network(g, a @ b)
    saturate(g, stx.default_rules.network_rewrites)
    (basis,) = forms(g, op, "basis_congruence")
    assert forms(g, basis.parts[1], "product") and g[basis.parts[1]].facts.bandwidth == (0, 0)
    singular = leaf(g, square(8), "possibly singular", "diagonal")
    update = add_network(g, compound_update(n=8, b=1, r=2))
    summed = g.add(SumNode(square(8), ((1, singular), (1, update))))
    inv = g.add(InverseNode(square(8), summed))
    saturate(g, stx.default_rules.network_rewrites)
    assert not forms(g, inv, "woodbury")


def test_structured_pairwise_action_uses_band_storage():
    band = TensorNetwork.from_array(operators.Banded((np.ones(15), np.ones(16)), (-1, 0)))
    h = band @ band
    t = optimize_contraction(h, Limits(max_dense_entries=0), action=True)
    assert t.flops == 2 * 2 * 16 and t.formed == 0 and t.kernel == "factor action"
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(max_dense_entries=0))
    assert (
        optimize_contraction(
            TensorNetwork.from_wire(Axis(16)), Limits(max_dense_entries=0), action=True
        ).work
        == Work()
    )
    with pytest.raises(PlanningError):
        optimize_contraction(
            TensorNetwork.from_diagonal(np.ones(16)), Limits(max_dense_entries=255)
        )


def test_target_and_joint_memory_budget_keep_nondominated_trees():
    h = matrix(2, 3) @ matrix(3, 5) @ matrix(5, 3)
    target = HardwareProfile("bandwidth", flops_per_second=100, bytes_per_second=1)
    arithmetic = optimize_contraction(h)
    traffic = optimize_contraction(h, target=target)
    assert (arithmetic.flops, arithmetic.memory) == (60, 16)
    assert (traffic.flops, traffic.memory) == (63, 15)
    g = EGraph()
    i = add_network(g, h)
    roots = (
        g.add(QueryNode("contract", (i,))),
        g.add(QueryNode("trace", (leaf(g, square(2), "z"),))),
    )
    plan = extract(g, roots, Limits(max_memory_entries=23))
    assert plan.contraction_trees[g.find(i)].flops == 63 and plan.total_work.memory == 23


def test_diagonal_of_inverse_shares_solve_and_determinant_factor():
    g = EGraph()
    s = square(6)
    a = leaf(g, s, "A")
    y = leaf(g, Signature(outputs=s.outputs), "y")
    inv = g.add(InverseNode(s, a))
    roots = (
        g.add(QueryNode("solve", (a, y))),
        g.add(QueryNode("slogdet", (a,))),
        g.add(QueryNode("diagonal", (inv,))),
    )
    saturate(g, stx.default_rules.network_rewrites)
    p = extract(g, roots)
    (decomp,) = [i for i in p.shared_eclasses if p.strategies[i] == "lu"]
    assert p.chosen[g.find(roots[2])] == OperationNode(
        Signature(outputs=s.outputs), "inverse_diagonal", (decomp,)
    )


@pytest.mark.parametrize(
    "prop",
    [p for name in stx.__all__ if isinstance(p := getattr(stx, name), stx.properties.Property)],
    ids=lambda p: p.name,
)
def test_exported_property_survives_lowering(prop):
    from structax.egraph.lower import lower_operator

    op = stx.assume(stx.dense(np.eye(2)), prop)
    for operator in (op, TensorNetwork.from_array(op), stx.assume(matrix(2), prop)):
        graph = EGraph()
        root = lower_operator(graph, operator)
        graph.rebuild()
        assert stx.properties.implied({prop}) <= graph[root].facts.properties


@pytest.mark.parametrize(
    "construct",
    [
        lambda: LeafNode(square(2), "unknown", 0),
        lambda: QueryNode("unknown", (0,)),
        lambda: OperationNode(square(2), "unknown", (0,)),
        lambda: FactorizationNode(square(2), "unknown", (0,)),
    ],
)
def test_unknown_ir_kind_is_rejected_at_construction(construct):
    with pytest.raises(ValueError, match="unknown"):
        construct()
