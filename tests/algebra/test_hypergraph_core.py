"""Differential and quotient tests for open, typed tensor contractions."""

from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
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
from structax.structures.lti_ssm import lti_ssm

atom = OpenHypergraph.atom


def space(*sizes):
    return Space(tuple(Axis(n) for n in sizes))


def matrix(x, **kwargs):
    m, n = x.shape
    return atom(x, Signature(space(n), space(m)), **kwargs)


def test_types_and_views():
    i, j = Axis(2, "i", (1, 1)), Axis(3, "j")
    ij = Space((i, j))
    assert ij.size == 6 and ij[0] == i and ij[1:] == Space((j,))
    assert Space().size == 1 and Space((i,)) * Space((j,)) == ij.dual()
    assert ij.split_cut((1,), (0,)).T == Signature(Space((j,)), Space((i,)))
    assert len({Axis(2), i, Axis(2, "i"), Axis(2, "i", (1, 1))}) == 3
    x = np.arange(6).reshape(2, 3)
    g = atom(x, Signature(cod=ij))
    view = g.repartition((1,), (0,))
    assert view.signature == ij.split_cut((1,), (0,))
    assert view.factors[0].value is view.H.factors[0].value is x
    np.testing.assert_array_equal(evaluate_dense(view), x.T)
    assert view.T.structural_key == view.H.H.T.structural_key
    with pytest.raises(ValueError):
        ij.split_cut((0,), (0,))
    with pytest.raises(ValueError):
        Axis(3, blocks=(1, 1))
    with pytest.raises(ValueError):
        g @ g
    with pytest.raises(ValueError):
        spider(i) @ spider(Axis(2))
    with pytest.raises(ValueError):
        Spider(i, np.ones(3))
    with pytest.raises(ValueError, match="operator generator"):
        atom(stx.orthonormal(np.eye(2)), Signature(cod=space(2, 2)))


def _network(tensors, legs, rows, cols):
    """Explicit factor incidence; letters are just local wire names for the fixture."""
    names = tuple(dict.fromkeys("".join(legs)))
    sizes = {
        w: n
        for array, ports in zip(tensors, legs, strict=True)
        for w, n in zip(ports, array.shape, strict=True)
    }
    wires = tuple(Spider(Axis(sizes[w], w)) for w in names)

    def ports(s):
        return tuple(names.index(w) for w in s)

    factors = tuple(
        Factor(x, Signature(cod=Space(tuple(wires[w].axis for w in ports(s)))), ports(s))
        for x, s in zip(tensors, legs, strict=True)
    )
    return OpenHypergraph(factors, wires, ports(rows), ports(cols))


def _cases(a, b, c, d):
    A, B = matrix(a), matrix(b)
    bank = atom(c).repartition((0, 1), (2,))
    kron = A.tensor(B)
    return (
        A @ B,
        kron,
        A.hadamard(B),
        A.rowwise_kron(B),
        A.diagonal(),
        A.trace(),
        kron.partial_trace((1,)),
        bank.axis_sum(0),
        bank.batch_diagonal(),
        diag(d),
        A.H,
        A.T,
        A @ diag(d),
        _network((a, b, a, d), ("ir", "jr", "kr", "r"), "ijk", ""),
        _network((c, a, b, a), ("abc", "ia", "jb", "kc"), "ij", "k"),
        _network((a, c, b), ("iu", "ujv", "vk"), "ijk", ""),
    )


def _reference(a, b, c, d):
    def contract(s, *operands):
        return np.einsum(s, *operands)

    return (
        contract("ik,kj->ij", a, b),
        contract("ij,kl->ikjl", a, b),
        a * b,
        contract("ij,ik->ijk", a, b),
        contract("ii->i", a),
        contract("ii->", a),
        contract("ij,kk->ij", a, b),
        contract("bij->ij", c),
        contract("bij,bt->bitj", c, np.eye(2)),
        np.diag(d),
        a.conj().T,
        a.T,
        contract("ij,j->ij", a, d),
        contract("ir,jr,kr,r->ijk", a, b, a, d),
        contract("abc,ia,jb,kc->ijk", c, a, b, a),
        contract("iu,ujv,vk->ijk", a, c, b),
    )


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_contractions(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    inputs = tuple(
        (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        for shape in ((2, 2), (2, 2), (2, 2, 2), (2,))
    )
    with stx.use_backend(backend):
        convert = {"numpy": np.asarray, "jax": jnp.asarray}.get(backend)
        if backend == "torch":
            convert = torch.as_tensor
        graphs = _cases(*map(convert, inputs))

        def run(items):
            return tuple(evaluate_dense(g) for g in items)

        expected = _reference(*inputs)
        if backend == "numpy":
            actual = run(graphs)
        else:
            # Map graph storage through two distinct batches. Each leaf in each
            # batch has independently scaled data; the topology stays static.
            flatten = jax.tree.flatten if backend == "jax" else torch.utils._pytree.tree_flatten
            leaves, spec = flatten(graphs)
            scale = np.array([[1, 2], [3, 4]], np.float32)
            batched = spec.unflatten(
                [convert(np.asarray(x) * scale.reshape(2, 2, *(1,) * x.ndim)) for x in leaves]
            )
            vmap = jax.vmap if backend == "jax" else torch.vmap
            run = vmap(vmap(run))
            actual = (jax.jit(run) if backend == "jax" else run)(batched)
            batches = [_reference(*(x * s for x in inputs)) for s in scale.flat]
            expected = tuple(
                np.stack(batch).reshape(2, 2, *batch[0].shape)
                for batch in zip(*batches, strict=True)
            )
        for got, want in zip(actual, expected, strict=True):
            if backend == "torch":
                got = got.resolve_conj().numpy()
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)


def test_canonical_composition_and_interchange():
    arrays = [np.arange(4, dtype=np.float32).reshape(2, 2) + i for i in range(4)]
    a, b, c, d = map(matrix, arrays)
    for left, right in (
        ((a @ b) @ c, a @ (b @ c)),
        ((a @ b).tensor(c @ d), a.tensor(c) @ b.tensor(d)),
    ):
        assert left.structural_key == right.structural_key
        assert [id(f.value) for f in left.factors] == [id(f.value) for f in right.factors]
        np.testing.assert_allclose(evaluate_dense(left), evaluate_dense(right))
    assert matrix(arrays[0] * 7).structural_key == a.structural_key
    # Identical closed components have no distinguished boundary. The same
    # operands still flatten in the same order under a component permutation.
    ab, ba = a.trace().tensor(b.trace()), b.trace().tensor(a.trace())
    assert ab.structural_key == ba.structural_key
    assert [id(f.value) for f in ab.factors] == [id(f.value) for f in ba.factors]


def test_spider_reduction():
    with stx.use_backend("numpy"):
        ax = Axis(2)
        d, e = np.array([2, 3j]), np.array([3j, 4])
        fusion = diag(d).H @ diag(e)
        assert len(fusion.wires) == 1 and not fusion.factors
        np.testing.assert_allclose(fusion.wires[0].weight, d.conj() * e)
        assert fusion.trace().factors[0].value is fusion.wires[0].weight
        np.testing.assert_allclose(evaluate_dense(fusion.trace()), d.conj() @ e)
        for left, right in (
            (spider(ax, 2, 1) @ spider(ax, 1, 3), spider(ax, 2, 3)),
            (atom(stx.identity(2)), spider(ax)),
        ):
            assert left.structural_key == right.structural_key
        eye = atom(stx.identity(2))
        assert eye.trace().scalar == 2
        assert (spider(ax, 0, 1) @ spider(ax, 1, 0)).scalar == 2
        assert (eye @ diag(d)).structural_key == diag(d).structural_key
        np.testing.assert_array_equal(evaluate_dense(spider(ax, 1, 0)), np.ones(2))
        zero = atom(stx.operators.Zero((2, 2)))
        assert (diag(d) @ zero @ diag(e)).structural_key == zero.structural_key
        np.testing.assert_array_equal(evaluate_dense(zero), np.zeros((2, 2)))


def test_cancellation_requires_same_generator_and_private_wires():
    q = np.array([[0, 1j], [1, 0], [0, 0]], np.complex64)
    Q = matrix(q, properties=("isometry",))
    assert (Q.H @ Q).structural_key == spider(Axis(2)).structural_key
    assert len((Q @ Q.H).factors) == 2
    assert len((Q.H @ matrix(q.copy(), properties=("isometry",))).factors) == 2
    assert len((Q.H @ diag(np.arange(3)) @ Q).factors) == 2
    assert len(Q.hadamard(Q.H.T).factors) == 2
    u = matrix(q[:2], properties=("unitary",))
    assert (u @ u.H).structural_key == (u.H @ u).structural_key == spider(Axis(2)).structural_key
    assert (Q.T @ Q).factors


def test_regular_graphs_and_relabeling():
    # Two connected 3-regular graphs with equal local refinement colors:
    # K3,3 and the triangular prism, with consistent edge port colors.
    cube = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 7, 5), (3, 1, 8), (6, 4, 2))
    prism = ((0, 1, 2), (0, 3, 4), (5, 1, 4), (6, 7, 2), (6, 3, 8), (5, 7, 8))
    x = np.arange(8).reshape(2, 2, 2)
    wires = (Spider(Axis(2)),) * 9
    sig = Signature(cod=space(2, 2, 2))

    def graph(legs):
        return OpenHypergraph(tuple(Factor(x, sig, p) for p in legs), wires, (), ())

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
        return atom(x, Signature(cod=Space(axes)))

    u = np.arange(24).reshape(2, 4, 3) + 1j
    v = np.arange(30).reshape(2, 5, 3) - 2j
    U = state(u, (batch, i, rank)).repartition((0, 1), (2,))
    V = state(v, (batch, j, rank)).repartition((0, 1), (2,))
    outer = U.batch_diagonal() @ V.batch_diagonal().H
    product = outer.diagonal(0, 0).axis_sum(0)
    np.testing.assert_allclose(evaluate_dense(product), np.einsum("bir,bjr->ij", u, v.conj()))
    analysis = product.connected_components()
    assert len(analysis.components) == len(analysis.bonds) == 1
    bond = analysis.bonds[0]
    assert bond.space == Space((batch, rank)) and len(bond.wires) == 2
    assert set(bond.sides) == {(0,), (1,)}
    kron = U.tensor(V).connected_components()
    assert {(c.rows, c.cols) for c in kron.components} == {((0, 1), (0,)), ((2, 3), (1,))}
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
                lti_ssm(stx.diag(x[:1]), x[1:2], x[2:], length=3),
                np.array([[4.0, 0.0, 0.0], [8.0, 4.0, 0.0], [16.0, 8.0, 4.0]]),
            ),
        )
        for operator, expected in ops:
            g = atom(operator)
            assert g.factors[0].value is operator
            assert g.signature == Signature(space(expected.shape[1]), space(expected.shape[0]))
            np.testing.assert_allclose(evaluate_dense(g), expected, atol=1e-12)
            np.testing.assert_allclose(evaluate_dense(g.T), expected.T, atol=1e-12)
        Q = atom(ops[4][0])
        assert (Q.H @ Q).structural_key == spider(Axis(2)).structural_key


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
        g = matrix(asarray(np.eye(2, dtype=np.float32))) @ diag(asarray([1.0, 2.0]))
        leaves, spec = flatten(g)
        assert len(leaves) == 2
        tied = matrix(leaves[0]).tensor(matrix(leaves[0]))
        assert len(flatten(tied)[0]) == 1
        rebuilt = spec.unflatten(leaves)
        assert flatten(rebuilt)[1] == spec and rebuilt.structural_key == g.structural_key
        for placeholder in (0, None):
            axes = [placeholder] * len(leaves)
            assert spec.flatten_up_to(spec.unflatten(axes)) == axes
        if backend == "torch":
            run = torch.compile(evaluate_dense, backend="eager", fullgraph=True)
            np.testing.assert_allclose(run(rebuilt), np.diag([1.0, 2.0]))
