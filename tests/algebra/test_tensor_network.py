"""Differential and quotient tests for open, typed tensor contractions."""

from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close

import structax as stx
from structax.algebra import (
    Axis,
    Signature,
    TensorNetwork,
    TensorNode,
    TensorSpace,
    Wire,
    evaluate_dense,
)
from structax.families.lti_state_space import lti_state_space

atom = TensorNetwork.from_array


def space(*sizes):
    return TensorSpace(tuple(Axis(n) for n in sizes))


def matrix(x, *properties):
    m, n = x.shape
    return atom(x, *properties, signature=Signature(inputs=space(n), outputs=space(m)))


def test_generator_dtype_tracks_storage_in_both_orientations():
    stored = np.array([[1 + 2j, 3]], dtype=np.complex64)
    network = matrix(stored)
    for view in (network, network.H):
        (generator,) = view.generators
        assert generator.value is stored
        assert generator.dtype == np.dtype(np.complex64)


def test_tensor_space_size_is_the_product_of_axis_sizes():
    assert TensorSpace().size == 1
    assert space(2, 3).size == 6


def test_tensor_space_indexing_preserves_axis_metadata():
    i, j = Axis(2, "i", (1, 1)), Axis(3, "j")
    assert TensorSpace((i, j))[0] == i
    assert TensorSpace((i, j))[1:] == TensorSpace((j,))


def test_tensor_space_product_preserves_the_order_of_axes():
    i, j = Axis(2, "i", (1, 1)), Axis(3, "j")
    assert TensorSpace((i,)) * TensorSpace((j,)) == TensorSpace((i, j)).dual()


def test_transposed_split_exchanges_inputs_and_outputs():
    i, j = Axis(2, "i", (1, 1)), Axis(3, "j")
    assert TensorSpace((i, j)).split((1,), (0,)).T == Signature(
        inputs=TensorSpace((j,)), outputs=TensorSpace((i,))
    )


def test_axis_identity_includes_names_and_blocks():
    assert len({Axis(2), Axis(2, "i"), Axis(2, "i", (1, 1)), Axis(2, "i", (1, 1))}) == 3


@pytest.fixture
def recut_matrix():
    x = np.arange(6).reshape(2, 3)
    axes = TensorSpace((Axis(2, "i", (1, 1)), Axis(3, "j")))
    return x, axes, atom(x, signature=Signature(outputs=axes))._recut((1,), (0,))


def test_recut_uses_the_requested_boundary_signature(recut_matrix):
    _, axes, view = recut_matrix
    assert view.signature == axes.split((1,), (0,))


def test_adjoint_shares_the_stored_array(recut_matrix):
    x, _, view = recut_matrix
    assert view.nodes[0].value is view.H.nodes[0].value is x


def test_recut_reorders_dense_coordinates(recut_matrix):
    x, _, view = recut_matrix
    np.testing.assert_array_equal(evaluate_dense(view), x.T)


def test_double_adjoint_preserves_the_transposed_structural_key(recut_matrix):
    _, _, view = recut_matrix
    assert view.T.structural_key == view.H.H.T.structural_key


def test_split_rejects_repeated_positions():
    with pytest.raises(ValueError):
        space(2, 3).split((0,), (0,))


def test_axis_rejects_blocks_with_the_wrong_total_size():
    with pytest.raises(ValueError):
        Axis(3, blocks=(1, 1))


def test_composition_requires_matching_boundaries():
    g = atom(np.arange(6).reshape(2, 3), signature=Signature(outputs=space(2, 3)))
    with pytest.raises(ValueError):
        g @ g


def test_composition_rejects_wires_with_different_axis_metadata():
    with pytest.raises(ValueError):
        TensorNetwork.from_wire(Axis(2, "i", (1, 1))) @ TensorNetwork.from_wire(Axis(2))


def test_wire_weights_must_match_the_axis_size():
    with pytest.raises(ValueError):
        Wire(Axis(2), np.ones(3))


def test_operator_generator_requires_an_operator_signature():
    with pytest.raises(ValueError, match="operator generator"):
        atom(stx.orthonormal(np.eye(2)), signature=Signature(outputs=space(2, 2)))


def _network(tensors, legs, rows, cols):
    """Explicit factor incidence; letters are just local wire names for the fixture."""
    names = tuple(dict.fromkeys("".join(legs)))
    sizes = {
        w: n
        for array, ports in zip(tensors, legs, strict=True)
        for w, n in zip(ports, array.shape, strict=True)
    }
    wires = tuple(Wire(Axis(sizes[w], w)) for w in names)

    def ports(s):
        return tuple(names.index(w) for w in s)

    factors = tuple(
        TensorNode(
            x, Signature(outputs=TensorSpace(tuple(wires[w].axis for w in ports(s)))), ports(s)
        )
        for x, s in zip(tensors, legs, strict=True)
    )
    return TensorNetwork(factors, wires, ports(rows), ports(cols))


# Independent dense references for each contraction.
CONTRACTIONS = [
    pytest.param(
        lambda a, b, c, d: matrix(a) @ matrix(b), lambda a, b, c, d: a @ b, id="composition"
    ),
    pytest.param(
        lambda a, b, c, d: matrix(a).tensor_product(matrix(b)),
        lambda a, b, c, d: np.einsum("ij,kl->ikjl", a, b),
        id="tensor-product",
    ),
    pytest.param(
        lambda a, b, c, d: matrix(a).multiply(matrix(b)),
        lambda a, b, c, d: a * b,
        id="elementwise-product",
    ),
    pytest.param(
        lambda a, b, c, d: matrix(a).rowwise_kron(matrix(b)),
        lambda a, b, c, d: np.einsum("ij,ik->ijk", a, b),
        id="rowwise-product",
    ),
    pytest.param(
        lambda a, b, c, d: matrix(a).diagonal(), lambda a, b, c, d: a.diagonal(), id="diagonal"
    ),
    pytest.param(lambda a, b, c, d: matrix(a).trace(), lambda a, b, c, d: a.trace(), id="trace"),
    pytest.param(
        lambda a, b, c, d: matrix(a).tensor_product(matrix(b)).partial_trace((1,)),
        lambda a, b, c, d: a * b.trace(),
        id="partial-trace",
    ),
    pytest.param(
        lambda a, b, c, d: atom(c)._recut((0, 1), (2,)).sum(0),
        lambda a, b, c, d: c.sum(0),
        id="sum",
    ),
    pytest.param(
        lambda a, b, c, d: atom(c)._recut((0, 1), (2,)).expose_as_input(),
        lambda a, b, c, d: np.einsum("bij,bt->bitj", c, np.eye(2)),
        id="exposed-input",
    ),
    pytest.param(
        lambda a, b, c, d: TensorNetwork.from_diagonal(d),
        lambda a, b, c, d: np.diag(d),
        id="diagonal-network",
    ),
    pytest.param(lambda a, b, c, d: matrix(a).H, lambda a, b, c, d: a.conj().T, id="adjoint"),
    pytest.param(lambda a, b, c, d: matrix(a).T, lambda a, b, c, d: a.T, id="transpose"),
    pytest.param(
        lambda a, b, c, d: matrix(a) @ TensorNetwork.from_diagonal(d),
        lambda a, b, c, d: a * d,
        id="column-scaling",
    ),
    pytest.param(
        lambda a, b, c, d: _network((a, b, a, d), ("ir", "jr", "kr", "r"), "ijk", ""),
        lambda a, b, c, d: np.einsum("ir,jr,kr,r->ijk", a, b, a, d),
        id="shared-index",
    ),
    pytest.param(
        lambda a, b, c, d: _network((c, a, b, a), ("abc", "ia", "jb", "kc"), "ij", "k"),
        lambda a, b, c, d: np.einsum("abc,ia,jb,kc->ijk", c, a, b, a),
        id="tucker",
    ),
    pytest.param(
        lambda a, b, c, d: _network((a, c, b), ("iu", "ujv", "vk"), "ijk", ""),
        lambda a, b, c, d: np.einsum("iu,ujv,vk->ijk", a, c, b),
        id="tensor-train",
    ),
]


@pytest.fixture
def contraction_inputs():
    rng = np.random.default_rng(42)
    return tuple(
        (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        for shape in ((2, 2), (2, 2), (2, 2, 2), (2,))
    )


@pytest.mark.parametrize("build,reference", CONTRACTIONS)
def test_contraction_matches_dense_coordinates(backend, contraction_inputs, build, reference):
    graph = build(*map(backend.array, contraction_inputs))
    expected = reference(*contraction_inputs)
    assert_close(evaluate_dense(graph), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("backend", ["jax", "torch"], indirect=True)
@pytest.mark.parametrize("build,reference", CONTRACTIONS)
def test_nested_vectorization_contracts_each_storage_batch_independently(
    backend,
    contraction_inputs,
    build,
    reference,
):
    graph = build(*map(backend.array, contraction_inputs))
    if backend.name == "jax":
        leaves, spec = jax.tree.flatten(graph)
        run = jax.jit(jax.vmap(jax.vmap(evaluate_dense)))
    else:
        import torch

        leaves, spec = torch.utils._pytree.tree_flatten(graph)
        run = torch.vmap(torch.vmap(evaluate_dense))
    scales = np.array([[1, 2], [3, 4]], np.float32)
    batched = spec.unflatten(
        [leaf * backend.array(scales.reshape(2, 2, *(1,) * leaf.ndim)) for leaf in leaves]
    )
    expected = np.stack(
        [reference(*(x * scale for x in contraction_inputs)) for scale in scales.flat]
    )
    assert_close(run(batched), expected.reshape(2, 2, *expected.shape[1:]), rtol=2e-5, atol=2e-5)


def test_canonical_composition_and_interchange():
    arrays = [np.arange(4, dtype=np.float32).reshape(2, 2) + i for i in range(4)]
    a, b, c, d = map(matrix, arrays)
    for left, right in (
        ((a @ b) @ c, a @ (b @ c)),
        ((a @ b).tensor_product(c @ d), a.tensor_product(c) @ b.tensor_product(d)),
    ):
        assert left.structural_key == right.structural_key
        assert [id(f.value) for f in left.nodes] == [id(f.value) for f in right.nodes]
        np.testing.assert_allclose(evaluate_dense(left), evaluate_dense(right))
    assert matrix(arrays[0] * 7).structural_key == a.structural_key
    # Identical closed components have no distinguished boundary. The same
    # operands still flatten in the same order under a component permutation.
    ab, ba = a.trace().tensor_product(b.trace()), b.trace().tensor_product(a.trace())
    assert ab.structural_key == ba.structural_key
    assert [id(f.value) for f in ab.nodes] == [id(f.value) for f in ba.nodes]


def test_nested_operator_twins_follow_definition_order():
    from structax import ir, kernels

    with stx.use_backend("numpy"):
        n = kernels.Poly.symbol("n", 3)
        x, y = (ir.Value((n,), np.dtype("float64")) for _ in range(2))
        left, right = stx.inv(stx.diag(x)), stx.inv(stx.diag(y))
        # Keep the objects fixed. Reversing the input slots must reverse the
        # canonical order of indistinguishable nodes, regardless of allocator order.
        for first, second in ((left, right), (right, left)):
            slots = (first.operand.values, second.operand.values)
            with ir.Builder(slots):
                for a, b in ((left, right), (right, left)):
                    graph = atom(a).multiply(atom(b))
                    assert tuple(f.value.operand.values for f in graph.nodes) == slots


def test_nested_operator_orientation_breaks_storage_ties():
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 5.0]))
        direct, transposed = stx.inv(d), stx.inv(d.T)
        for left, right in ((direct, transposed), (transposed, direct)):
            graph = atom(left).multiply(atom(right))
            assert [f.value.operand.orientation for f in graph.nodes] == ["plain", "transpose"]
            np.testing.assert_array_equal(
                stx.compute(graph @ np.eye(2)), np.diag((1 / d.values) ** 2)
            )


def test_fused_weights_use_the_contraction_precision():
    with stx.use_backend("numpy"):
        d = np.array([1e30, 2e30], dtype=np.float32)
        e = np.array([1e20, 2e20], dtype=np.float32)
        data = np.array([1e-20, -1e-20], dtype=np.float64)
        left, right = map(TensorNetwork.from_diagonal, (d, e))
        state = TensorNetwork.from_array(data)
        expected = d.astype(data.dtype) * e * data
        for graph in ((left @ right) @ state, left @ (right @ state)):
            actual = evaluate_dense(graph)
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected)
            np.testing.assert_allclose(stx.compute(graph), expected)


def test_spider_reduction():
    with stx.use_backend("numpy"):
        ax = Axis(2)
        d, e = np.array([2, 3j]), np.array([3j, 4])
        fusion = TensorNetwork.from_diagonal(d).H @ TensorNetwork.from_diagonal(e)
        assert len(fusion.wires) == len(fusion.nodes) == 1
        assert {id(fusion.wires[0].weight), id(fusion.nodes[0].value)} == {id(d), id(e)}
        np.testing.assert_allclose(evaluate_dense(fusion), np.diag(d.conj() * e))
        np.testing.assert_allclose(evaluate_dense(fusion.trace()), d.conj() @ e)
        for left, right in (
            (
                TensorNetwork.from_wire(ax, outputs=2, inputs=1)
                @ TensorNetwork.from_wire(ax, outputs=1, inputs=3),
                TensorNetwork.from_wire(ax, outputs=2, inputs=3),
            ),
            (atom(stx.identity(2)), TensorNetwork.from_wire(ax)),
        ):
            assert left.structural_key == right.structural_key
        eye = atom(stx.identity(2))
        assert eye.trace().coefficient == 2
        assert (
            TensorNetwork.from_wire(ax, outputs=0, inputs=1)
            @ TensorNetwork.from_wire(ax, outputs=1, inputs=0)
        ).coefficient == 2
        assert (eye @ TensorNetwork.from_diagonal(d)).structural_key == TensorNetwork.from_diagonal(
            d
        ).structural_key
        np.testing.assert_array_equal(
            evaluate_dense(TensorNetwork.from_wire(ax, outputs=1, inputs=0)), np.ones(2)
        )
        zero = atom(stx.operators.Zero((2, 2)))
        assert (
            TensorNetwork.from_diagonal(d) @ zero @ TensorNetwork.from_diagonal(e)
        ).structural_key == zero.structural_key
        np.testing.assert_array_equal(evaluate_dense(zero), np.zeros((2, 2)))


def test_cancellation_requires_same_generator_and_private_wires():
    q = np.array([[0, 1j], [1, 0], [0, 0]], np.complex64)
    Q = matrix(q, stx.properties.isometric)
    assert (Q.H @ Q).structural_key == TensorNetwork.from_wire(Axis(2)).structural_key
    assert len((Q @ Q.H).nodes) == 2
    assert len((Q.H @ matrix(q.copy(), stx.properties.isometric)).nodes) == 2
    assert len((Q.H @ TensorNetwork.from_diagonal(np.arange(3)) @ Q).nodes) == 2
    assert len(Q.multiply(Q.H.T).nodes) == 2
    u = matrix(q[:2], stx.properties.unitary)
    assert (
        (u @ u.H).structural_key
        == (u.H @ u).structural_key
        == TensorNetwork.from_wire(Axis(2)).structural_key
    )
    assert (Q.T @ Q).nodes


def test_regular_graphs_and_relabeling():
    # Two connected 3-regular graphs with equal local refinement colors:
    # K3,3 and the triangular prism, with consistent edge port colors.
    cube = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 7, 5), (3, 1, 8), (6, 4, 2))
    prism = ((0, 1, 2), (0, 3, 4), (5, 1, 4), (6, 7, 2), (6, 3, 8), (5, 7, 8))
    x = np.arange(8).reshape(2, 2, 2)
    wires = (Wire(Axis(2)),) * 9
    sig = Signature(outputs=space(2, 2, 2))

    def graph(legs):
        return TensorNetwork(tuple(TensorNode(x, sig, p) for p in legs), wires, (), ())

    assert graph(cube).structural_key != graph(prism).structural_key
    rng = np.random.default_rng(67)
    for legs in (cube, prism):
        expected = graph(legs).structural_key
        for _ in range(12):
            perm = rng.permutation(9)
            assert (
                graph([tuple(perm[w] for w in legs[i]) for i in rng.permutation(6)]).structural_key
                == expected
            )


def test_components_and_compound_bond():
    batch, rank, i, j = (Axis(n, name) for n, name in ((2, "b"), (3, "r"), (4, "i"), (5, "j")))

    def state(x, axes):
        return atom(x, signature=Signature(outputs=TensorSpace(axes)))

    u = np.arange(24).reshape(2, 4, 3) + 1j
    v = np.arange(30).reshape(2, 5, 3) - 2j
    U = state(u, (batch, i, rank))._recut((0, 1), (2,))
    V = state(v, (batch, j, rank))._recut((0, 1), (2,))
    outer = U.expose_as_input() @ V.expose_as_input().H
    product = outer.diagonal(0, 0).sum(0)
    np.testing.assert_allclose(evaluate_dense(product), np.einsum("bir,bjr->ij", u, v.conj()))
    analysis = product.connected_components()
    assert len(analysis.components) == len(analysis.bonds) == 1
    bond = analysis.bonds[0]
    assert bond.space == TensorSpace((batch, rank)) and len(bond.wires) == 2
    assert set(bond.sides) == {(0,), (1,)}
    kron = U.tensor_product(V).connected_components()
    assert {(c.output_ports, c.input_ports) for c in kron.components} == {
        ((0, 1), (0,)),
        ((2, 3), (1,)),
    }
    assert not kron.bonds


def test_structured_generators():
    with stx.use_backend("numpy"):
        x = np.array([2.0, 1.0, 4.0])
        ops = (
            (stx.dense(np.outer(x, x)), np.outer(x, x)),
            (stx.toeplitz(x), x[np.abs(np.arange(3)[:, None] - np.arange(3))]),
            (stx.banded((x, x[:2]), (0, 1)), np.diag(x) + np.diag(x[:2], 1)),
            (stx.circulant(x), x[(np.arange(3)[:, None] - np.arange(3)) % 3]),
            (stx.orthonormal(np.eye(3)[:, :2]), np.eye(3)[:, :2]),
            (
                lti_state_space(stx.diag(x[:1]), x[1:2], x[2:], length=3),
                np.array([[4.0, 0.0, 0.0], [8.0, 4.0, 0.0], [16.0, 8.0, 4.0]]),
            ),
        )
        for operator, expected in ops:
            g = atom(operator)
            assert g.nodes[0].value is operator
            assert g.signature == Signature(
                inputs=space(expected.shape[1]), outputs=space(expected.shape[0])
            )
            np.testing.assert_allclose(evaluate_dense(g), expected, atol=1e-12)
            np.testing.assert_allclose(evaluate_dense(g.T), expected.T, atol=1e-12)
        Q = atom(ops[4][0])
        assert (Q.H @ Q).structural_key == TensorNetwork.from_wire(Axis(2)).structural_key


@pytest.mark.parametrize(
    "values", [(1e20, 1e-20), (1e30, 1e-10), (1e30, 1e20, 1e-30), (0, 1), (np.inf, 1), (np.nan, 1)]
)
def test_norm_scaling(values):
    with stx.use_backend("numpy"):
        arrays = [np.array([[x]], np.float32) for x in values]
        for order in permutations(arrays):
            g = matrix(order[0])
            for x in order[1:]:
                g = g @ matrix(x)
            got = g.norm_bound()
            np.testing.assert_allclose(got, np.prod(values, dtype=np.float64), rtol=4e-6, atol=0)
            assert got.dtype == np.float32


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_storage_roundtrip(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        flatten, asarray = torch.utils._pytree.tree_flatten, torch.as_tensor
    else:
        flatten, asarray = jax.tree.flatten, jnp.asarray
    with stx.use_backend(backend):
        g = matrix(asarray(np.eye(2, dtype=np.float32))) @ TensorNetwork.from_diagonal(
            asarray([1.0, 2.0])
        )
        leaves, spec = flatten(g)
        assert len(leaves) == 2
        tied = matrix(leaves[0]).tensor_product(matrix(leaves[0]))
        assert len(flatten(tied)[0]) == 1
        rebuilt = spec.unflatten(leaves)
        assert flatten(rebuilt)[1] == spec and rebuilt.structural_key == g.structural_key
        for placeholder in (0, None):
            axes = [placeholder] * len(leaves)
            assert spec.flatten_up_to(spec.unflatten(axes)) == axes
        if backend == "torch":
            run = torch.compile(evaluate_dense, backend="eager", fullgraph=True)
            np.testing.assert_allclose(run(rebuilt), np.diag([1.0, 2.0]))


def test_transformed_isometries_and_consumed_premises():
    with stx.use_backend("numpy"):
        q = stx.assume(matrix(np.eye(3, 2)), stx.properties.isometric)
        for transpose in (q.T, q.H):
            assert stx.properties.full_row_rank in transpose.properties
            assert stx.properties.isometric not in transpose.properties
        u = stx.assume(matrix(np.eye(2)), stx.properties.unitary)
        assert all(stx.properties.unitary in transposed.properties for transposed in (u.T, u.H))
        operand = matrix(np.eye(3, 2), stx.properties.isometric)
        product = operand.H @ operand
        plan = stx.plan(product)
        np.testing.assert_allclose(plan(product), np.eye(2))
        assert any(prop == stx.properties.isometric for _, prop in plan.relied_on)
        assert any(
            step.rule.proof == "Structax.Hypergraph.isometry_cancel" for step in plan.rewrite_steps
        )
