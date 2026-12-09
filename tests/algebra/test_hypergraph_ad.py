"""Dense AD oracles for hole-punched contractions, including tied storage."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.algebra import (
    Axis,
    OpenHypergraph,
    Signature,
    Space,
    diag,
    einsum,
    evaluate_dense,
    hvp_hypergraph,
    jvp_hypergraph,
    punch_hole,
    spider,
    vjp_hypergraph,
    wire_vjp,
)
from structax.egraph import EGraph, FactoredNode, HypergraphNode, add_hypergraph, saturate


def _data(shape, rng, complex_):
    x = rng.normal(size=shape).astype(np.float32)
    return x + 1j * rng.normal(size=shape).astype(np.float32) if complex_ else x


def _sum(terms):
    assert all(isinstance(term, OpenHypergraph) for term in terms)
    return sum(map(evaluate_dense, terms))


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


def _check(graph, fn, values, directions, seed):
    x, dx = tuple(map(jnp.asarray, values)), tuple(map(jnp.asarray, directions))
    fs, ws = vjp_hypergraph(graph, seed)
    occurrences = [(i, f.value, fs) for i, f in enumerate(graph.factors)]
    occurrences.extend((i, graph.wires[i].weight, ws) for i in ws)
    # Supply the direction at just one occurrence of each storage object.
    positions = {id(v): k for k, v in enumerate(values)}
    df, dw, seen = {}, {}, set()
    for i, value, grads in occurrences:
        if id(value) not in seen:
            (df if grads is fs else dw)[i] = directions[positions[id(value)]]
            seen.add(id(value))

    @jax.jit
    def oracle(x, dx, seed):
        primal, tangent = jax.jvp(fn, x, dx)
        # JAX encodes complex covectors with the bilinear pairing.
        _, pullback = jax.vjp(fn, *x)
        vjp = pullback(seed.conj())
        grad = jax.grad(lambda *args: jnp.vdot(seed, fn(*args)).real, argnums=tuple(range(len(x))))
        g, hv = jax.jvp(grad, x, dx)
        return primal, tangent, vjp, g, hv

    primal, tangent, vjp, g, hv = oracle(x, dx, jnp.asarray(seed))
    _close(evaluate_dense(graph), primal)
    _close(_sum(jvp_hypergraph(graph, df, dw)), tangent)
    hf, hw = hvp_hypergraph(graph, seed, df, dw)
    for i, value, grads in occurrences:
        k = positions[id(value)]
        actual = evaluate_dense(grads[i])
        _close(actual, vjp[k].conj())
        _close(actual, g[k].conj())
        _close(_sum((hf if grads is fs else hw)[i]), hv[k].conj())
        assert np.iscomplexobj(actual) == np.iscomplexobj(value)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("equation", ["ia,ab,jb->ij", "abc,ia,jb->ijc", "bir,bjr->ij"])
def test_einsum_derivatives(equation, complex_):
    rng = np.random.default_rng(17)
    dims = dict(i=3, j=2, a=2, b=2, c=2, r=3)
    lhs, out = equation.split("->")
    shapes = [tuple(dims[a] for a in term) for term in lhs.split(",")]
    values = [_data(s, rng, complex_) for s in shapes]
    directions = [_data(s, rng, complex_) for s in shapes]
    seed = _data(tuple(dims[a] for a in out), rng, complex_)
    _check(
        einsum(equation, *values),
        lambda *xs: jnp.einsum(equation, *xs),
        values,
        directions,
        seed,
    )


def test_weighted_hadamard_and_real_parameter_projection():
    rng = np.random.default_rng(42)
    w, a, b = [_data(s, rng, c) for s, c in [((2,), False), ((2, 2), True), ((2, 2), True)]]
    g = diag(w).hadamard(einsum("ij->ij", a)).hadamard(einsum("ij->ij", b).H.T)
    seed = _data((2, 2), rng, True)
    directions = [_data(x.shape, rng, np.iscomplexobj(x)) for x in (w, a, b)]
    _check(g, lambda w, a, b: jnp.diag(w) * a * b.conj(), [w, a, b], directions, seed)
    i = next(i for i, wire in enumerate(g.wires) if wire.weight is w)
    _close(evaluate_dense(wire_vjp(g, i, seed)), np.diag(seed * a.conj() * b).real)


@pytest.mark.parametrize("conjugated", [False, True])
def test_shared_storage(conjugated):
    rng = np.random.default_rng(1)
    a, da, seed = (_data((2, 2), rng, True) for _ in range(3))
    atom = OpenHypergraph.atom(a)
    g = einsum("ik,jk->ij", atom, atom.H.T if conjugated else atom)
    _check(
        g,
        lambda x: jnp.einsum("ik,jk->ij", x, x.conj() if conjugated else x),
        [a],
        [da],
        seed,
    )
    fs, ws = vjp_hypergraph(g, seed)
    assert fs[0] is fs[1] and not ws
    individual = [punch_hole(g, i, seed) for i in range(2)]
    _close(evaluate_dense(fs[1]), _sum(individual))
    only, _ = vjp_hypergraph(g, seed, factors=[1])
    assert only.keys() == {1}
    _close(evaluate_dense(only[1]), evaluate_dense(fs[1]))


def test_weight_shared_between_factor_and_wire():
    rng = np.random.default_rng(4)
    w, dw, seed = (_data((2,), rng, True) for _ in range(3))
    g = diag(w).H @ OpenHypergraph.atom(w)
    _check(g, lambda v: v.conj() * v, [w], [dw], seed)


def test_aliases_with_different_axis_names_and_cuts():
    x = np.array([2.0, 3.0])
    a, b = Space((Axis(2, "a"),)), Space((Axis(2, "b"),))
    g = OpenHypergraph.atom(x, Signature(cod=a)).tensor(OpenHypergraph.atom(x, Signature(dom=b)))
    seed = np.array([[1.0, 3.0], [4.0, 2.0]])
    dx = np.array([2.0, -1.0])
    fs, _ = vjp_hypergraph(g, seed)
    hf, _ = hvp_hypergraph(g, seed, {0: dx})
    for i, factor in enumerate(g.factors):
        assert fs[i].signature == factor.signature
        assert all(term.signature == factor.signature for term in hf[i])
        _close(evaluate_dense(fs[i]), (seed + seed.T) @ x)
        _close(_sum(hf[i]), (seed + seed.T) @ dx)


def test_repeated_ports_scalar_and_empty_directions():
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    g = replace(einsum("ii->", x), scalar=3)
    _close(evaluate_dense(punch_hole(g, 0, 2.0)), 6 * np.eye(3))
    assert jvp_hypergraph(g, {}) == ()
    assert hvp_hypergraph(g, 2.0, {0: x}) == ({0: ()}, {})
    assert vjp_hypergraph(g, 2.0, factors=[]) == ({}, {})
    with pytest.raises(ValueError, match="wire"):
        wire_vjp(g, 0, 2.0)
    with pytest.raises(ValueError, match="tangent shape"):
        jvp_hypergraph(g, {0: x[0]})


def test_structured_seed_cancellation_and_fixed_seed_hvp():
    q = np.array([[1, 0], [0, 1j], [0, 0]], np.complex64)
    x = np.array([2j, 3], np.complex64)
    sig = Signature(Space((Axis(2),)), Space((Axis(3),)))
    Q = OpenHypergraph.atom(q, sig, properties=("isometry",))
    X = OpenHypergraph.atom(x)
    g, seed = Q @ X, Q @ X
    ix = next(i for i, f in enumerate(g.factors) if f.value is x)
    iq = 1 - ix
    hole = punch_hole(g, ix, seed)
    assert len(hole.factors) == 1 and hole.factors[0].value is x
    _close(evaluate_dense(hole), x)
    dq = np.ones_like(q) * (1 + 2j)
    h, _ = hvp_hypergraph(g, seed, {iq: dq, ix: x})
    _close(_sum(h[ix]), dq.conj().T @ (q @ x))
    _close(_sum(h[iq]), np.outer(q @ x, x.conj()))


def test_seed_weight_fusion_preserves_hvp():
    x, w = np.array([1.0, 3.0]), np.array([2.0, -3.0])
    g = diag(w) @ OpenHypergraph.atom(x)
    seed = diag(w) @ OpenHypergraph.atom(x)
    i = next(i for i, wire in enumerate(g.wires) if wire.weight is w)
    hf, _ = hvp_hypergraph(g, seed, {}, {i: x})
    _close(_sum(hf[0]), x * (w * x))


def test_eclass_sharing_of_primal_subcontraction():
    # For (A B) ⊗ Kᴴ the swap cotangent sends the two legs of A B
    # straight to the hole for K. Kronecker extraction in the primal
    # must therefore find the entire pullback as one of its children.
    sig = Signature(Space((Axis(2),)), Space((Axis(2),)))
    a, b, k = [OpenHypergraph.atom(np.arange(4.0).reshape(2, 2) + i, sig) for i in range(3)]
    g = (a @ b).tensor(k.H)
    eye = spider(Axis(2))
    swap = eye.tensor(eye).repartition((0, 1), (3, 2))
    idx = next(i for i, f in enumerate(g.factors) if f.value is k.factors[0].value)
    fs, _ = vjp_hypergraph(g, swap, factors=[idx])
    _close(evaluate_dense(fs[idx]), evaluate_dense(a @ b))
    e = EGraph()
    primal, reverse = (add_hypergraph(e, h) for h in (g, fs[idx]))

    def children(i):
        return next(n.child_eclasses for n in e[i].nodes if isinstance(n, HypergraphNode))

    assert set(children(reverse)) < set(children(primal))
    saturate(e)
    assert any(
        isinstance(n, FactoredNode) and n.form == "kron_parts" and e.find(reverse) in n.parts
        for n in e[primal].nodes
    )


def test_torch_autograd():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a = torch.tensor([[1 + 2j, 3j], [2 - 1j, 1]], requires_grad=True)
        w = torch.tensor([2 - 1j, 1j], requires_grad=True)
        dw, da = w.detach().conj(), a.detach() * (2 + 1j)
        seed = torch.tensor([[1 + 1j, 2j], [-3j, 2]])
        g = einsum("ik,kl,jl->ij", a, diag(w).H, OpenHypergraph.atom(a).H.T)

        def fn(a, w):
            return (a * w.conj()) @ a.mH

        loss = (seed.conj() * fn(a, w)).sum().real
        grad = torch.autograd.grad(loss, (a, w), create_graph=True)
        hess = torch.autograd.grad(
            (grad[0].conj() * da).sum().real + (grad[1].conj() * dw).sum().real, (a, w)
        )
        _, jvp = torch.autograd.functional.jvp(fn, (a, w), (da, dw))
        i = next(i for i, s in enumerate(g.wires) if s.weight is w)
        fs, ws = vjp_hypergraph(g, seed)
        hf, hw = hvp_hypergraph(g, seed, {0: da}, {i: dw})
        torch.testing.assert_close(_sum(jvp_hypergraph(g, {0: da}, {i: dw})), jvp)
        for actual, expected in [
            (evaluate_dense(fs[0]), grad[0]),
            (evaluate_dense(ws[i]), grad[1]),
            (_sum(hf[0]), hess[0]),
            (_sum(hw[i]), hess[1]),
        ]:
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("seed", (np.ones(2), 1j * np.ones(2)))
def test_complex_coefficient_projects_the_whole_real_storage_pullback(seed):
    x = np.array([2.0, 3.0])
    direction = np.array([-2.0, 4.0])
    graph = 1j * OpenHypergraph.atom(x)
    gradient = evaluate_dense(punch_hole(graph, 0, seed))
    np.testing.assert_array_equal(gradient, (-1j * seed).real)
    assert not np.iscomplexobj(gradient)
    tangent = evaluate_dense(jvp_hypergraph(graph, {0: direction})[0])
    assert np.vdot(seed, tangent).real == np.vdot(gradient, direction).real


def test_complex_coefficient_on_tied_conjugated_wire_and_factor():
    x = np.array([2 + 1j, -1 + 3j])
    direction = np.array([1 - 2j, 3j])
    seed = np.array([1 + 4j, -3j])
    coefficient = 2 - 1j
    g = coefficient * (diag(x).H @ OpenHypergraph.atom(x))
    _check(g, lambda v: coefficient * v.conj() * v, [x], [direction], seed)


def test_primal_property_is_absent_from_factor_and_wire_tangents():
    x = np.ones(2)
    graph = stx.assume(diag(x).hadamard(einsum("ij->ij", np.eye(2))), stx.positive_definite)
    terms = jvp_hypergraph(graph, {0: -np.eye(2)}, {graph.cod_ports[0]: -x})
    assert len(terms) == 2 and all(not term.properties for term in terms)
