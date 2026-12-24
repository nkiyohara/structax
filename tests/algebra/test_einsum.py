"""Dense references, storage sharing, and canonical laws for the einsum frontend."""

import jax
import numpy as np
import pytest

import structax as stx
from structax.algebra import (
    Axis,
    Signature,
    TensorNetwork,
    TensorSpace,
    as_operator,
    einsum,
    evaluate_dense,
)
from structax.algebra import (
    sum as tensor_sum,
)
from structax.families.lti_state_space import lti_state_space

# Each result is in codomain-first order, including when the cut is explicit.
CASES = [
    ("ia,ab,jb->ij", [(3, 2), (2, 4), (5, 4)]),
    ("ij,jk->ik", [(2, 3), (3, 4)]),
    ("bi,ij,bj->b", [(3, 2), (2, 4), (3, 4)]),
    ("ii->i", [(3, 3)]),
    ("ii->", [(3, 3)]),
    ("ij,ji->", [(2, 3), (3, 2)]),
    ("ij,ij->ij", [(2, 3), (2, 3)]),
    ("ir,jr->ij|r", [(2, 4), (3, 4)]),
    ("ia,jb->ij|ab", [(2, 3), (4, 2)]),
    ("bir,bjr->ij", [(2, 3, 4), (2, 5, 4)]),
    ("bir->ir", [(2, 3, 4)]),
    ("ij->i", [(2, 3)]),
    ("zA,Ay", [(2, 3), (3, 4)]),
    ("bA", [(3, 2)]),
    ("iii", [(3, 3, 3)]),
    ("...ij,...jk->...ik", [(2, 1, 3, 4), (5, 4, 2)]),
    ("...i,...j->...ij", [(1, 3), (4, 5)]),
    ("i...k,k...j", [(2, 3, 1, 4), (4, 5, 2)]),
    ("i...,...j->i...j", [(2,), (3, 4)]),
    ("ii,i->i", [(1, 1), (3,)]),
    (",ij->ji", [(), (2, 3)]),
    ("->", [()]),
]


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_dense_reference(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    rng = np.random.default_rng(27)
    # Map two independent leading dimensions over the same static equations.
    batched = backend == "jax"
    batch = (2, 2) if batched else ()
    inputs = tuple(
        tuple(rng.standard_normal(batch + shape).astype(np.float32) for shape in shapes)
        for _, shapes in CASES
    )

    def build(values):
        return tuple(einsum(eq, *args) for (eq, _), args in zip(CASES, values, strict=True))

    def evaluate(graphs):
        return tuple(map(evaluate_dense, graphs))

    with stx.use_backend(backend):
        if batched:
            graphs = jax.jit(jax.vmap(jax.vmap(build)))(inputs)
            leaves, tree = jax.tree.flatten(graphs)
            rebuilt = tree.unflatten(leaves)
            assert [g.structural_key for g in rebuilt] == [g.structural_key for g in graphs]
            results = jax.jit(jax.vmap(jax.vmap(evaluate)))(rebuilt)
        else:
            if backend == "torch":
                inputs_native = tuple(tuple(map(torch.as_tensor, args)) for args in inputs)
            else:
                inputs_native = inputs
            graphs = build(inputs_native)
            results = evaluate(graphs)
        for (eq, _), g in zip(CASES, graphs, strict=True):
            assert isinstance(g, TensorNetwork)
            if "|" in eq:
                assert len(g.input_ports) == len(eq.partition("|")[2])
    for (equation, _), args, actual in zip(CASES, inputs, results, strict=True):
        oracle = equation.replace("|", "")
        for pos in np.ndindex(batch):
            expected = np.einsum(oracle, *(x[pos] for x in args))
            np.testing.assert_allclose(np.asarray(actual)[pos], expected, rtol=5e-6, atol=2e-6)


def test_cuts_and_views_share_storage():
    x = np.arange(24).reshape(2, 3, 4)
    tensor = einsum("abc->abc", x)
    assert tensor.outputs.shape == x.shape and tensor.inputs.shape == ()
    assert einsum("abc->c", x).outputs.shape == (4,)
    assert einsum("abc->", x).signature == Signature()
    mat = einsum("abc->ac", x)
    assert mat.outputs.shape == (2,) and mat.inputs.shape == (4,)
    ref = einsum("abc->ca|b", x)
    for g in (
        as_operator(x, out_axes=(2, 0), in_axes=(1,)),
        as_operator(tensor, out_axes=(2, 0), in_axes=(1,)),
        einsum("abc->abc", x, out_axes="ca", in_axes="b"),
        einsum("abc", x, out_axes=(2, 0)),
        einsum("abc->cab", x, in_axes=(-1,)),
        einsum("...c->c...", x, out_axes=("c",), in_axes="...")._recut((0, 1), (2,)),
    ):
        assert g.nodes[0].value is x and g.structural_key == ref.structural_key
        np.testing.assert_array_equal(evaluate_dense(g), x.transpose(2, 0, 1))
    np.testing.assert_array_equal(evaluate_dense(tensor_sum(x, (0, -1))), x.sum((0, 2)))
    with stx.use_backend("numpy"):
        np.testing.assert_array_equal(evaluate_dense(tensor_sum(stx.dense(x[0]), 1)), x[0].sum(1))
        copied = as_operator(stx.diag(x[0, 0]), out_axes=(0, 1), in_axes=())
        np.testing.assert_array_equal(evaluate_dense(tensor_sum(copied, 0)), x[0, 0])


def test_repeated_output_labels_copy_coordinates_across_the_cut():
    data = np.arange(6.0).reshape(2, 3)
    expected = np.zeros((2, 3, 2))
    expected[0, :, 0], expected[1, :, 1] = data
    for graph in (
        einsum("ij->ij|i", data),
        einsum("ij->iji", data, out_axes=(0, 1)),
        einsum("...j->...j|...", data),
    ):
        assert graph.output_ports[0] == graph.input_ports[0]
        assert graph.nodes[0].value is data
        np.testing.assert_array_equal(evaluate_dense(graph), expected)
        with stx.use_backend("numpy"):
            np.testing.assert_array_equal(stx.compute(graph), expected)


def test_dense_orientations_keep_raw_storage_and_star_incidence():
    data = np.arange(6.0).reshape(2, 3) + 1j
    modes = np.arange(12.0).reshape(4, 3) - 2j
    with stx.use_backend("numpy"):
        dense = stx.dense(data)
        for operator, expected in (
            (dense, data),
            (dense.T, data.T),
            (dense.H, data.conj().T),
            (dense.conj(), data.conj()),
        ):
            graph = einsum("ij->ij", operator)
            assert graph.nodes[0].value is dense.matrix
            np.testing.assert_array_equal(evaluate_dense(graph), expected)
        rhs = np.arange(4.0)
        for operand in (dense.H, TensorNetwork.from_array(dense.H)):
            graph = einsum("ri,jr->i|j", operand, modes)
            assert graph.star_incidence() is not None
            np.testing.assert_allclose(graph.matvec(rhs), data.conj() @ modes.T @ rhs)
            np.testing.assert_allclose(stx.compute(stx.apply(graph, rhs)), graph.matvec(rhs))


def test_typed_signatures_for_sums_kronecker_products_and_inverses():
    left = TensorSpace((Axis(2, "left"),))
    right = TensorSpace((Axis(2, "right", (1, 1)),))
    mode = Signature(outputs=left, inputs=right)
    with stx.use_backend("numpy"):
        typed = TensorNetwork.from_array(np.diag([2.0, 3.0]), signature=mode)
        plain = stx.dense(np.eye(2))
        summed = plain + typed
        assert as_operator(summed, out_axes=(0,), in_axes=(1,)).signature == mode
        assert einsum("ji->j|i", stx.inv(summed)).signature == mode.T
        product = stx.kron(typed, summed)
        assert as_operator(product, out_axes=(0, 1), in_axes=(2, 3)).signature == Signature(
            outputs=left * left, inputs=right * right
        )
        np.testing.assert_array_equal(
            evaluate_dense(einsum("ij->ij", product)),
            np.kron(np.diag([2.0, 3.0]), np.diag([3.0, 4.0])),
        )


@pytest.mark.parametrize("transpose", [False, True])
def test_sum_rejects_distinct_tensor_shapes_with_equal_flat_size(transpose):
    a = einsum("ijr->ij|r", np.ones((2, 6, 5)))
    b = einsum("ijr->ij|r", np.ones((3, 4, 5)))
    assert a.shape == b.shape == (12, 5)
    with pytest.raises(ValueError, match=r"incompatible tensor shapes \(2, 6\) and \(3, 4\)"):
        _ = a.T + b.T if transpose else a + b


def test_addition_checks_tensor_axis_names_and_partitions():
    def state(row):
        return TensorNetwork.from_array(
            np.ones(4), signature=Signature(outputs=TensorSpace((row,)))
        )

    named = state(Axis(4, "row"))
    partitioned = state(Axis(4, blocks=(1, 3)))
    merged = as_operator(named + partitioned, out_axes=(0,), in_axes=())
    assert merged.outputs == TensorSpace((Axis(4, "row", (1, 3)),))
    with pytest.raises(ValueError, match="incompatible typed axes"):
        _ = named + state(Axis(4, "column"))
    with pytest.raises(ValueError, match="incompatible typed axes"):
        _ = state(Axis(4, blocks=(2, 2))) + partitioned


def test_batch_sum_has_the_same_compound_bond():
    b, i, j, r = (Axis(n, s) for n, s in ((2, "b"), (3, "i"), (4, "j"), (5, "r")))
    rng = np.random.default_rng(27)
    u, v = rng.normal(size=(2, 3, 5)), rng.normal(size=(2, 4, 5))
    U = TensorNetwork.from_array(u, signature=Signature(outputs=TensorSpace((b, i, r))))
    V = TensorNetwork.from_array(v, signature=Signature(outputs=TensorSpace((b, j, r))))
    direct = einsum("bir,bjr->ij", U, V)
    U, V = (as_operator(g, out_axes=(0, 1), in_axes=(2,)).expose_as_input() for g in (U, V))
    batched = U @ V.T
    assert batched.output_ports[0] == batched.input_ports[0]
    for axis in (0, 2):
        np.testing.assert_allclose(
            evaluate_dense(tensor_sum(batched, axis)), evaluate_dense(batched).sum(axis)
        )
    assert direct.structural_key == tensor_sum(batched, (0, 2)).structural_key
    (bond,) = direct.connected_components().bonds
    assert bond.space == TensorSpace((b, r)) and len(bond.wires) == 2
    np.testing.assert_allclose(evaluate_dense(direct), np.einsum("bir,bjr->ij", u, v))


def test_fusing_across_graph_boundaries():
    rng = np.random.default_rng(27)
    core, u, v, a, b = (rng.normal(size=s) for s in ((2, 3, 4), (5, 2), (4, 3), (2, 5), (3, 4)))
    t = einsum("abc,ia,jb->ijc", core, u, v)
    chained = einsum("pi,qj,ijc->pqc", a, b, t)
    direct = einsum("abc,ia,jb,pi,qj->pqc", core, u, v, a, b)
    assert chained.structural_key == direct.structural_key
    assert {id(f.value) for f in chained.nodes} == set(map(id, (core, u, v, a, b)))
    np.testing.assert_allclose(
        evaluate_dense(chained), np.einsum("abc,ia,jb,pi,qj->pqc", core, u, v, a, b)
    )


def test_operator_lowering_and_isometric_cancellation():
    with stx.use_backend("numpy"):
        q = stx.orthonormal(np.array([[0, 1j], [1, 0], [0, 0]]))
        d = np.array([3j, 4])
        a = np.arange(6).reshape(2, 3)
        Q = einsum("ij->ij", q)
        eye = TensorNetwork.from_wire(Axis(2))
        for adjoint in (Q.H, q.H):
            assert einsum("ij,jk->ik", adjoint, Q).structural_key == eye.structural_key
        assert len(einsum("ij,jk->ik", q.T, Q).nodes) == 2
        # The Q^H in the second contraction reaches Q inside the first contraction.
        qa = einsum("ij,jk->ik", q, a)
        cancelled = einsum("ji,ik->jk", Q.H, qa)
        assert cancelled.structural_key == einsum("jk->jk", a).structural_key
        for subscript in ("ii,ij->ij", "ik,kj->ij"):
            for op, weight in ((stx.diag(d), d), (stx.diag(d).H, d.conj()), (stx.identity(2), 1)):
                g = einsum(subscript, op, a)
                assert len(g.nodes) == 1 and g.nodes[0].value is a
                if isinstance(weight, np.ndarray):
                    (wire,) = (w for w in g.wires if w.weight is not None)
                    assert wire.weight is d
                np.testing.assert_allclose(evaluate_dense(g), a * np.asarray(weight).reshape(-1, 1))


def test_operator_expressions_remain_lazy():
    with stx.use_backend("numpy"):
        d = np.array([2.0, 3.0, 4.0])
        a = stx.dense(np.diag(d))
        for op in (
            stx.inv(a),
            a + a,
            stx.toeplitz(d),
            stx.banded((d,), (0,)),
            stx.circulant(d),
            lti_state_space(stx.diag(d[:1]), d[1:2], d[2:], length=3),
        ):
            g = as_operator(op, out_axes=(1,), in_axes=(0,))
            contracted = einsum("ij,j->i", g, d)
            assert any(f.value is op for f in contracted.nodes)
        np.testing.assert_allclose(evaluate_dense(einsum("ij,j->i", a + a, d)), 2 * d**2)


def test_typed_graph_with_raw_array_and_broadcast():
    i = Axis(3, "i", (1, 2))
    x = np.arange(3)
    typed = TensorNetwork.from_array(x, signature=Signature(outputs=TensorSpace((i,))))
    g = einsum("i,i->i", typed, x)
    assert g.outputs == typed.outputs
    np.testing.assert_array_equal(evaluate_dense(g), x * x)
    other = TensorNetwork.from_array(
        x, signature=Signature(outputs=TensorSpace((Axis(3, "other"),)))
    )
    with pytest.raises(ValueError, match="typed axes"):
        einsum("i,i->i", typed, other)
    singleton = einsum("ik->ik", x[None])
    broadcast = einsum("...k,...k->...", singleton, np.ones((0, 3)))
    assert broadcast.outputs.shape == (0,) and evaluate_dense(broadcast).shape == (0,)


def test_scaled_bound():
    with stx.use_backend("numpy"):
        a, b, c = (np.full((1, 1), n, np.float32) for n in (1e30, 1e20, 1e-30))
        g = einsum("ij,jk,kl->il", a, b, c)
        bound = g.norm_bound()
        assert bound.dtype == np.float32
        np.testing.assert_allclose(bound, 1e20, rtol=3e-6)


@pytest.mark.parametrize(
    ("eq", "shapes", "kwargs", "error"),
    [
        ("i,j", [(2,)], {}, "operands"),
        ("ij->i", [(2,)], {}, "rank"),
        ("...ij", [(2,)], {}, "rank"),
        ("i,i", [(2,), (3,)], {}, "incompatible axis sizes"),
        ("...i,...i", [(2, 4), (3, 4)], {}, "incompatible axis sizes"),
        ("ii", [(1, 2)], {}, "repeated index"),
        ("i->ii", [(2,)], {"out_axes": "i"}, "output cut"),
        ("i->j", [(2,)], {}, "absent"),
        ("i!->i", [(2, 3)], {}, "invalid subscript"),
        ("i..->i", [(2,)], {}, "invalid subscript"),
        ("...i...", [(2,)], {}, "invalid subscript"),
        ("ij->i||j", [(2, 3)], {}, "invalid output"),
        ("i->i|", [(2,)], {"in_axes": ()}, "only once"),
        ("ij", [(2, 3)], {"out_axes": (1,), "in_axes": (1,)}, "partition"),
        ("ij", [(2, 3)], {"out_axes": "k"}, "output cut"),
        ("ij", [(2, 3)], {"in_axes": (2,)}, "output cut"),
    ],
)
def test_invalid_equations(eq, shapes, kwargs, error):
    with pytest.raises(ValueError, match=error):
        einsum(eq, *(np.empty(s) for s in shapes), **kwargs)


def test_invalid_axis_positions():
    x = np.empty((2, 3))
    with pytest.raises(ValueError, match="partition"):
        as_operator(x, out_axes=(0, 1), in_axes=(0,))
    with pytest.raises(ValueError, match="distinct"):
        tensor_sum(x, (0, -2))
    with pytest.raises(ValueError, match="rank 2"):
        tensor_sum(x, 2)


@pytest.mark.parametrize("reduce", [stx.tensor_ops.sum, stx.tensor_ops.mean])
def test_tensorized_reductions_do_not_form_the_kronecker_matrix(reduce):
    a, b = np.arange(6.0).reshape(2, 3), np.arange(20.0).reshape(4, 5)
    with stx.use_backend("numpy"):
        op = stx.kron(stx.dense(a), stx.dense(b))
        query = reduce(op, axis=(2, 3))
        value = stx.compute(query, limits=stx.Limits(max_dense_entries=8))
        reference = np.kron(a, b).reshape(2, 4, 3, 5)
        expected = (np.sum if reduce is stx.tensor_ops.sum else np.mean)(reference, axis=(2, 3))
        np.testing.assert_allclose(value, expected)
