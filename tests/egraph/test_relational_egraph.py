"""Small structural witnesses for typed equality saturation and shared extraction."""

from itertools import permutations

import numpy as np
import pytest

from structax import operators
from structax.algebra import (
    Axis,
    Factor,
    OpenHypergraph,
    Signature,
    Space,
    Spider,
    diag,
    evaluate_dense,
    spider,
)
from structax.egraph import (
    AtomNode,
    ClassFacts,
    DirectSumNode,
    EGraph,
    FactoredNode,
    FunctionNode,
    HypergraphNode,
    InverseNode,
    QueryNode,
    SumNode,
    add_hypergraph,
    contraction_paths,
    extract,
    merge,
    optimize_contraction,
    saturate,
)
from structax.errors import PlanningError, SearchBudgetExceeded
from structax.kernels.cost import Work
from structax.limits import Limits, TargetProfile


def space(*sizes):
    return Space(tuple(Axis(n) for n in sizes))


def square(n):
    return Signature(space(n), space(n))


def leaf(g, s, key, kind="dense", **meta):
    return g.add(AtomNode(s, kind, key, tuple(sorted(meta.items()))))


def matrix(n, m=None, *, properties=()):
    s = Signature(space(m if m is not None else n), space(n))
    arrays = np.eye(s.cod.size, s.dom.size) if properties else np.ones((s.cod.size, s.dom.size))
    return OpenHypergraph.atom(arrays, s, properties=properties)


def forms(g, i, name):
    return [n for n in g[i].nodes if isinstance(n, FactoredNode) and n.form == name]


def test_typed_congruence_through_network_sum_and_query():
    g = EGraph()
    a, b, c = matrix(3), matrix(3), matrix(3)
    x, y = [add_hypergraph(g, t @ c) for t in (a, b)]
    assert x != y
    base = add_hypergraph(g, c)
    sums = [g.add(SumNode(square(3), ((1, i), (2, base)))) for i in (x, y)]
    roots = [g.add(QueryNode("trace", (i,))) for i in sums]
    g.union(add_hypergraph(g, a), add_hypergraph(g, b))
    g.rebuild()
    for pair in ((x, y), sums, roots):
        assert g.find(pair[0]) == g.find(pair[1])
    assert len({n for cls in g.classes.values() for n in cls.nodes}) == g.node_count
    with pytest.raises(ValueError, match="signature"):
        g.union(roots[0], x)
    with pytest.raises(ValueError, match="endomorphism"):
        s = Signature(space(2), space(3))
        g.add(InverseNode(s, leaf(g, s, "rect")))


def test_property_lattice_and_propagation_after_union():
    a, b, c = (
        ClassFacts(positive_definite=True, rank_bound=5, bandwidth=(2, 4)),
        ClassFacts(rank_bound=3, bandwidth=(1, 7), diagonal_axes=frozenset({0})),
        ClassFacts(triangular_axis=(0, "upper")),
    )
    for x, y, z in permutations((a, b, c)):
        assert merge(merge(x, y), z) == merge(x, merge(y, z))
        assert merge(x, x) == x and merge(x, y) == merge(y, x)
    joined = merge(merge(a, b), c)
    assert joined.hermitian and joined.invertible and joined.positive_semidefinite
    assert joined.rank_bound == 3 and joined.bandwidth == (1, 4)
    g, s = EGraph(), square(8)
    x, y = leaf(g, s, "x"), leaf(g, s, "y", positive_definite=True)
    total = g.add(SumNode(s, ((1, x), (2, y))))
    inverse = g.add(InverseNode(s, total))
    func = g.add(FunctionNode(s, "exp", inverse))
    block = g.add(DirectSumNode(square(16), (inverse, func)))
    g.union(x, leaf(g, s, "proof", positive_definite=True))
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
    assert saturate(g).reason == "fixed_point"
    size = g.node_count
    assert saturate(g).iterations == 1 and g.node_count == size

    def grow(g, i, node):
        g.add(FunctionNode(s, "exp", i))

    assert saturate(g, (grow,), max_nodes=size + 2).reason == "max_nodes"
    assert g.node_count <= size + 2
    assert saturate(g, (grow,), max_iters=0).reason == "max_iters"


def test_fourier_basis_fusion_and_inverse():
    g, s = EGraph(), square(8)
    a, b = (leaf(g, s, k, "circulant") for k in ("a", "b"))
    total = g.add(SumNode(s, ((2, a), (-1, b))))
    inv = g.add(InverseNode(s, total))
    assert saturate(g).reason == "fixed_point"
    (form,) = forms(g, total, "basis")
    for i in (a, b):
        assert forms(g, i, "fft_diag")[0].parts[0] == form.parts[0]
    assert g[form.parts[1]].facts.diagonal_axes == {0}
    assert forms(g, inv, "basis")[0].parts[0] == form.parts[0]
    assert extract(g, inv, Limits(form=0)).strategies[g.find(inv)] == "basis"


def test_shared_rectangular_basis_on_lifted_contractions():
    g = EGraph()
    q = matrix(7, 3, properties=("isometry",))
    a, b = matrix(3), matrix(3)
    terms = [add_hypergraph(g, q @ t @ q.H) for t in (a, b)]
    total = g.add(SumNode(square(7), tuple((1, i) for i in terms)))
    inv = g.add(InverseNode(square(7), total))
    saturate(g)
    (f,) = forms(g, total, "basis")
    assert g[f.parts[1]].signature == square(3)
    assert not forms(g, inv, "basis")


def test_kron_parts_and_determinant_powers():
    g = EGraph()
    h = matrix(3, properties=("positive_definite",)).tensor(
        matrix(5, properties=("positive_definite",))
    )
    k = add_hypergraph(g, h)
    assert g[k].facts.positive_definite
    inv = g.add(InverseNode(h.signature, k))
    ld, sd, ev = (g.add(QueryNode(q, (k,))) for q in ("logdet", "slogdet", "eigvals"))
    saturate(g)
    parts = forms(g, inv, "kron_parts")[0].parts
    assert [g[j].signature for j in parts] == [square(3), square(5)]
    weighted = next(n for n in g[ld].nodes if isinstance(n, SumNode))
    for w, j in weighted.terms:
        q = next(n for n in g[j].nodes if isinstance(n, QueryNode) and n.method is None)
        assert w * g[q.operands[0]].signature.cod.size == 15
    assert forms(g, sd, "kron_slogdet") and forms(g, ev, "eigenvalue_products")


def compound_update(n=64, b=2, r=3):
    rng = np.random.default_rng(28)
    s = Signature(cod=space(b, n, r))
    a = rng.normal(size=s.cod.shape) + 1j * rng.normal(size=s.cod.shape)
    u = OpenHypergraph.atom(a, s).repartition((0, 1), (2,)).batch_diagonal()
    return (u @ u.H).diagonal(0, 0).axis_sum(0)


def test_compound_bond_woodbury_and_determinant_share_capacitance():
    g, n = EGraph(), 64
    d = leaf(g, square(n), "d", "diagonal", positive_definite=True)
    h = compound_update(n)
    update = add_hypergraph(g, h)
    assert g[update].facts.rank_bound == 6
    op = g.add(SumNode(square(n), ((1, d), (1, update))))
    rhs = leaf(g, Signature(cod=space(n)), "y")
    solve = g.add(QueryNode("solve", (op, rhs)))
    ld = g.add(QueryNode("slogdet", (op,)))
    assert saturate(g).reason == "fixed_point"
    plan = extract(g, (solve, ld), Limits(form=n * 6))
    cores = [
        (j, v) for j, v in plan.chosen.items() if isinstance(v, FactoredNode) and v.form == "lu"
    ]
    ((core, lu),) = cores
    assert g[core].signature == Signature(space(2, 3), space(2, 3))
    assert core in plan.shared_eclasses
    assert forms(g, lu.parts[0], "capacitance")
    assert "woodbury" in plan.strategies.values() and "slogdet_lemma" in plan.strategies.values()
    assert plan.total_work == Work.sum(plan.local_work.values())
    assert plan.peak_formation <= n * 6
    assert "shared" in plan.explain()

    def cut_matrix(j):
        h = plan.chosen[j]
        assert isinstance(h, HypergraphNode) and len(h.ports) == 1
        a = g.storage[plan.chosen[h.child_eclasses[0]].key]
        entries = a.conj() if h.conjugated[0] else a
        return np.einsum(entries, h.ports[0], h.cod_ports + h.dom_ports).reshape(
            h.signature.cod.size, h.signature.dom.size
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
    s = Signature(cod=space(7, 7, 2))
    a = OpenHypergraph.atom(np.ones(s.cod.shape), s).repartition((0, 1), (2,))
    v = OpenHypergraph.atom(np.ones(2))
    h = (a @ v).repartition((0,), (1,))
    g = EGraph()
    i = add_hypergraph(g, h)
    assert h.connected_components().bonds and g[i].facts.rank_bound is None


def test_multi_axis_schur_and_shifted_product():
    g = EGraph()
    eye = [spider(Axis(n)) for n in (3, 4, 5)]
    mats = [matrix(n) for n in (3, 4, 5)]

    def kron(items):
        return add_hypergraph(g, items[0].tensor(items[1]).tensor(items[2]))

    ids = [kron([a if j == i else eye[j] for j, a in enumerate(mats)]) for i in range(3)]
    sig = g[ids[0]].signature
    total = g.add(SumNode(sig, tuple((w, i) for w, i in zip((2, -1, 3), ids, strict=True))))
    shift = g.add(SumNode(sig, ((2, kron(eye)), (-3, kron(mats)))))
    y = leaf(g, Signature(cod=sig.cod), "rhs")
    solve = g.add(QueryNode("solve", (total, y)))
    saturate(g)
    plan = extract(g, solve, Limits(form=25))
    assert "sylvester_schur" in plan.strategies.values()
    (f,) = forms(g, total, "sylvester_schur")
    assert [g[i].signature.cod.size for i in f.parts[1:]] == [3, 4, 5]
    assert all(forms(g, i, "schur") for i in f.parts[1:])
    assert forms(g, shift, "shifted_kron_schur")


def test_bandwidth_and_rank_propagation():
    g = EGraph()
    h = matrix(16) @ matrix(16)
    op = add_hypergraph(g, h)
    (net,) = g[op].nodes
    for i, (lo, hi, r) in zip(net.child_eclasses, ((1, 2, 7), (3, 1, 5)), strict=True):
        g.union(i, leaf(g, square(16), i, "banded", bandwidth=(lo, hi), rank_bound=r))
    g.rebuild()
    assert g[op].facts.bandwidth == (4, 3) and g[op].facts.rank_bound == 5


def test_exact_contraction_and_action_under_limits():
    a, b, c = matrix(30, 2), matrix(2, 40), matrix(40, 3)
    h = a @ b @ c
    tree = optimize_contraction(h, Limits(form=90))
    assert tree.flops == 2 * 40 * 3 + 30 * 2 * 3
    assert tree.peak == 90 and tree.work.memory == 6 + 90
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(form=0))
    action = optimize_contraction(h, Limits(form=0), action=True)
    assert action.formed == 0 and action.action
    assert action.flops == 3 * 40 + 40 * 2 + 2 * 30
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(memory=4), action=True)
    assert not contraction_paths(h, Limits(flops=1))


def test_matrix_free_iterative_solve_and_dense_rejection():
    g = EGraph()
    h = matrix(12) @ matrix(12)
    k = add_hypergraph(g, h)
    rhs = leaf(g, Signature(cod=space(12)), "y")
    solve, ld = g.add(QueryNode("solve", (k, rhs))), g.add(QueryNode("logdet", (k,)))
    saturate(g)
    plan = extract(g, solve, Limits(form=0))
    assert plan.strategies[g.find(solve)] == "gmres"
    assert plan.contraction_trees[g.find(k)].action
    with pytest.raises(PlanningError):
        extract(g, ld, Limits(form=0))
    g.union(k, leaf(g, h.signature, "promise", "positive_definite"))
    g.rebuild()
    assert extract(g, solve, Limits(form=0)).strategies[g.find(solve)] == "cg"


def test_tucker_solve_pushes_inverse_modes_into_thin_factors():
    g = EGraph()
    n, r = 32, 3
    k = add_hypergraph(g, diag(np.arange(n) + 1).tensor(diag(np.arange(n) + 2)))
    core = np.ones((r, r))
    h = OpenHypergraph(
        (
            Factor(core, Signature(cod=space(r, r)), (2, 3)),
            Factor(np.ones((n, r)), Signature(space(r), space(n)), (0, 2)),
            Factor(np.ones((n, r)), Signature(space(r), space(n)), (1, 3)),
        ),
        tuple(Spider(Axis(t)) for t in (n, n, r, r)),
        (0, 1),
        (),
    )
    y = add_hypergraph(g, h)
    q = g.add(QueryNode("solve", (k, y)))
    saturate(g)
    plan = extract(g, q, Limits(form=n * r), check=False)
    t = plan.chosen[g.find(q)]
    assert isinstance(t, FactoredNode) and t.form == "tucker"
    assert [g[j].signature for j in t.parts[1:]] == [Signature(space(r), space(n))] * 2
    assert plan.total_work.flops == 2 * n * r + 2 * n**2
    assert plan.total_work.memory <= 2 * n * r + n**2
    assert plan.peak_formation <= n * r


def test_joint_extraction_shares_dense_factorization_and_charges_once():
    g = EGraph()
    a = leaf(g, square(10), "A", positive_definite=True)
    rhs = leaf(g, Signature(cod=space(10)), "b")
    solve, ld = g.add(QueryNode("solve", (a, rhs))), g.add(QueryNode("logdet", (a,)))
    saturate(g)
    p = extract(g, (solve, ld))
    (chol,) = [i for i in p.shared_eclasses if p.strategies[i] == "cholesky"]
    assert (
        p.total_work.flops
        == sum(extract(g, q).total_work.flops for q in (solve, ld)) - p.local_work[chol].flops
    )
    with pytest.raises(SearchBudgetExceeded):
        extract(g, (solve, ld), Limits(budget=0))


def test_greedy_and_target_cost():
    h = matrix(3)
    for _ in range(10):
        h = h @ matrix(3)
    target = TargetProfile("bytes", flops_per_second=100, bytes_per_second=1, dtype="float32")
    tree = optimize_contraction(h, Limits(form=9, target=target))
    assert tree.flops == 10 * 27 and len(tree.factors) == 11
    g = EGraph()
    k = add_hypergraph(g, h)
    goal = g.add(QueryNode("contract", (k,)))
    plan = extract(g, goal, Limits(target=target))
    assert plan.estimated_cost == target.estimate(
        tree.flops + 18, (tree.traffic + 18) * 4, tree.depth + 1, depth=tree.depth + 1
    )


def test_congruence_after_factor_reordering_and_late_sum_definition():
    g = EGraph()
    h = matrix(3) @ matrix(3)
    op = add_hypergraph(g, h)
    (net,) = g[op].nodes
    other = leaf(g, square(3), "alias")
    ids = (other, net.child_eclasses[0])
    perm = HypergraphNode(
        net.signature,
        (1, net.ports[::-1], net.conjugated[::-1]),
        ids,
        net.wire_axes,
        net.wire_weights,
        net.cod_ports,
        net.dom_ports,
    )
    parent = g.add(perm)
    assert parent != op
    g.union(other, net.child_eclasses[1])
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
    a, b = [OpenHypergraph.atom(operators.Circulant(np.arange(8) + v)) for v in (1, 2)]
    op = add_hypergraph(g, a @ b)
    saturate(g)
    (basis,) = forms(g, op, "basis")
    assert forms(g, basis.parts[1], "product") and g[basis.parts[1]].facts.bandwidth == (0, 0)
    singular = leaf(g, square(8), "possibly singular", "diagonal")
    update = add_hypergraph(g, compound_update(n=8, b=1, r=2))
    summed = g.add(SumNode(square(8), ((1, singular), (1, update))))
    inv = g.add(InverseNode(square(8), summed))
    saturate(g)
    assert not forms(g, inv, "woodbury")


def test_structured_pairwise_action_uses_band_storage():
    band = OpenHypergraph.atom(operators.Banded((np.ones(15), np.ones(16)), (-1, 0)))
    h = band @ band
    t = optimize_contraction(h, Limits(form=0), action=True)
    assert t.flops == 2 * 2 * 16 and t.formed == 0 and t.kernel == "factor action"
    with pytest.raises(PlanningError):
        optimize_contraction(h, Limits(form=0))
    assert optimize_contraction(spider(Axis(16)), Limits(form=0), action=True).work == Work()
    with pytest.raises(PlanningError):
        optimize_contraction(diag(np.ones(16)), Limits(form=255))


def test_target_and_joint_memory_budget_keep_nondominated_trees():
    h = matrix(2, 3) @ matrix(3, 5) @ matrix(5, 3)
    target = TargetProfile("bandwidth", flops_per_second=100, bytes_per_second=1)
    arithmetic = optimize_contraction(h)
    traffic = optimize_contraction(h, target=target)
    assert (arithmetic.flops, arithmetic.memory) == (60, 16)
    assert (traffic.flops, traffic.memory) == (63, 15)
    g = EGraph()
    i = add_hypergraph(g, h)
    roots = (
        g.add(QueryNode("contract", (i,))),
        g.add(QueryNode("trace", (leaf(g, square(2), "z"),))),
    )
    plan = extract(g, roots, Limits(memory=23))
    assert plan.contraction_trees[g.find(i)].flops == 63 and plan.total_work.memory == 23


def test_diagonal_of_inverse_shares_solve_and_determinant_factor():
    g = EGraph()
    s = square(6)
    a = leaf(g, s, "A")
    y = leaf(g, Signature(cod=s.cod), "y")
    inv = g.add(InverseNode(s, a))
    roots = (
        g.add(QueryNode("solve", (a, y))),
        g.add(QueryNode("slogdet", (a,))),
        g.add(QueryNode("diagonal", (inv,))),
    )
    saturate(g)
    p = extract(g, roots)
    (decomp,) = [i for i in p.shared_eclasses if p.strategies[i] == "lu"]
    assert p.chosen[g.find(roots[2])] == FactoredNode(
        Signature(cod=s.cod), "inverse_diagonal", (decomp,)
    )
