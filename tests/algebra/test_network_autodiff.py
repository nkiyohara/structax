"""Dense AD oracles for hole-punched contractions, including tied storage."""

from dataclasses import replace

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
    TensorSpace,
    einsum,
    evaluate_dense,
    network_hvp,
    network_jvp,
    network_vjp,
    node_cotangent,
    wire_cotangent,
)
from structax.egraph import saturate_operators
from structax.operators import Kronecker


def _data(shape, rng, complex_):
    x = rng.normal(size=shape).astype(np.float32)
    return x + 1j * rng.normal(size=shape).astype(np.float32) if complex_ else x


def _sum(terms):
    assert all(isinstance(term, TensorNetwork) for term in terms)
    return sum(map(evaluate_dense, terms))


def _check(graph, fn, values, directions, seed):
    x, dx = tuple(map(jnp.asarray, values)), tuple(map(jnp.asarray, directions))
    fs, ws = network_vjp(graph, seed)
    occurrences = [(i, f.value, fs) for i, f in enumerate(graph.nodes)]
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
    assert_close(evaluate_dense(graph), primal, rtol=2e-05, atol=2e-05)
    assert_close(_sum(network_jvp(graph, df, dw)), tangent, rtol=2e-05, atol=2e-05)
    hf, hw = network_hvp(graph, seed, df, dw)
    for i, value, grads in occurrences:
        k = positions[id(value)]
        actual = evaluate_dense(grads[i])
        assert_close(actual, vjp[k].conj(), rtol=2e-05, atol=2e-05)
        assert_close(actual, g[k].conj(), rtol=2e-05, atol=2e-05)
        assert_close(_sum((hf if grads is fs else hw)[i]), hv[k].conj(), rtol=2e-05, atol=2e-05)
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
    g = (
        TensorNetwork.from_diagonal(w)
        .multiply(einsum("ij->ij", a))
        .multiply(einsum("ij->ij", b).H.T)
    )
    seed = _data((2, 2), rng, True)
    directions = [_data(x.shape, rng, np.iscomplexobj(x)) for x in (w, a, b)]
    _check(g, lambda w, a, b: jnp.diag(w) * a * b.conj(), [w, a, b], directions, seed)
    i = next(i for i, wire in enumerate(g.wires) if wire.weight is w)
    assert_close(
        evaluate_dense(wire_cotangent(g, i, seed)),
        np.diag(seed * a.conj() * b).real,
        rtol=2e-05,
        atol=2e-05,
    )


@pytest.mark.parametrize("conjugated", [False, True])
def test_shared_storage(conjugated):
    rng = np.random.default_rng(1)
    a, da, seed = (_data((2, 2), rng, True) for _ in range(3))
    atom = TensorNetwork.from_array(a)
    g = einsum("ik,jk->ij", atom, atom.H.T if conjugated else atom)
    _check(
        g,
        lambda x: jnp.einsum("ik,jk->ij", x, x.conj() if conjugated else x),
        [a],
        [da],
        seed,
    )
    fs, ws = network_vjp(g, seed)
    assert fs[0] is fs[1] and not ws
    individual = [node_cotangent(g, i, seed) for i in range(2)]
    assert_close(evaluate_dense(fs[1]), _sum(individual), rtol=2e-05, atol=2e-05)
    only, _ = network_vjp(g, seed, nodes=[1])
    assert only.keys() == {1}
    assert_close(evaluate_dense(only[1]), evaluate_dense(fs[1]), rtol=2e-05, atol=2e-05)


def test_weight_shared_between_factor_and_wire():
    rng = np.random.default_rng(4)
    w, dw, seed = (_data((2,), rng, True) for _ in range(3))
    g = TensorNetwork.from_diagonal(w).H @ TensorNetwork.from_array(w)
    _check(g, lambda v: v.conj() * v, [w], [dw], seed)


def test_aliases_with_different_axis_names_and_cuts():
    x = np.array([2.0, 3.0])
    a, b = TensorSpace((Axis(2, "a"),)), TensorSpace((Axis(2, "b"),))
    g = TensorNetwork.from_array(x, signature=Signature(outputs=a)).tensor_product(
        TensorNetwork.from_array(x, signature=Signature(inputs=b))
    )
    seed = np.array([[1.0, 3.0], [4.0, 2.0]])
    dx = np.array([2.0, -1.0])
    fs, _ = network_vjp(g, seed)
    hf, _ = network_hvp(g, seed, {0: dx})
    for i, factor in enumerate(g.nodes):
        assert fs[i].signature == factor.signature
        assert all(term.signature == factor.signature for term in hf[i])
        assert_close(evaluate_dense(fs[i]), (seed + seed.T) @ x, rtol=2e-05, atol=2e-05)
        assert_close(_sum(hf[i]), (seed + seed.T) @ dx, rtol=2e-05, atol=2e-05)


def test_repeated_ports_scalar_and_empty_directions():
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    g = replace(einsum("ii->", x), coefficient=3)
    assert_close(evaluate_dense(node_cotangent(g, 0, 2.0)), 6 * np.eye(3), rtol=2e-05, atol=2e-05)
    assert network_jvp(g, {}) == ()
    assert network_hvp(g, 2.0, {0: x}) == ({0: ()}, {})
    assert network_vjp(g, 2.0, nodes=[]) == ({}, {})
    with pytest.raises(ValueError, match="wire"):
        wire_cotangent(g, 0, 2.0)
    with pytest.raises(ValueError, match="tangent shape"):
        network_jvp(g, {0: x[0]})


def test_structured_seed_cancellation_and_fixed_seed_hvp():
    q = np.array([[1, 0], [0, 1j], [0, 0]], np.complex64)
    x = np.array([2j, 3], np.complex64)
    sig = Signature(inputs=TensorSpace((Axis(2),)), outputs=TensorSpace((Axis(3),)))
    Q = TensorNetwork.from_array(
        q,
        *(stx.properties.isometric,),
        signature=sig,
    )
    X = TensorNetwork.from_array(x)
    g, seed = Q @ X, Q @ X
    ix = next(i for i, f in enumerate(g.nodes) if f.value is x)
    iq = 1 - ix
    hole = node_cotangent(g, ix, seed)
    assert len(hole.nodes) == 1 and hole.nodes[0].value is x
    assert_close(evaluate_dense(hole), x, rtol=2e-05, atol=2e-05)
    dq = np.ones_like(q) * (1 + 2j)
    h, _ = network_hvp(g, seed, {iq: dq, ix: x})
    assert_close(_sum(h[ix]), dq.conj().T @ (q @ x), rtol=2e-05, atol=2e-05)
    assert_close(_sum(h[iq]), np.outer(q @ x, x.conj()), rtol=2e-05, atol=2e-05)


def test_seed_weight_fusion_preserves_hvp():
    x, w = np.array([1.0, 3.0]), np.array([2.0, -3.0])
    g = TensorNetwork.from_diagonal(w) @ TensorNetwork.from_array(x)
    seed = TensorNetwork.from_diagonal(w) @ TensorNetwork.from_array(x)
    i = next(i for i, wire in enumerate(g.wires) if wire.weight is w)
    hf, _ = network_hvp(g, seed, {}, {i: x})
    assert_close(_sum(hf[0]), x * (w * x), rtol=2e-05, atol=2e-05)


def test_eclass_sharing_of_primal_subcontraction():
    # For (A B) ⊗ Kᴴ the swap cotangent sends the two legs of A B
    # straight to the hole for K. Kronecker extraction in the primal
    # must therefore find the entire pullback as one of its children.
    sig = Signature(inputs=TensorSpace((Axis(2),)), outputs=TensorSpace((Axis(2),)))
    a, b, k = [
        TensorNetwork.from_array(np.arange(4.0).reshape(2, 2) + i, signature=sig) for i in range(3)
    ]
    g = (a @ b).tensor_product(k.H)
    eye = TensorNetwork.from_wire(Axis(2))
    swap = eye.tensor_product(eye)._recut((0, 1), (3, 2))
    idx = next(i for i, f in enumerate(g.nodes) if f.value is k.nodes[0].value)
    fs, _ = network_vjp(g, swap, nodes=[idx])
    assert_close(evaluate_dense(fs[idx]), evaluate_dense(a @ b), rtol=2e-05, atol=2e-05)
    with stx.use_backend("numpy"):
        graph = saturate_operators(
            (g, fs[idx]), stx.api.default_rules, stx.Limits(), backend="numpy"
        )
        reverse = graph.add(fs[idx])
        assert any(
            graph.add(factor) == reverse
            for equivalent, _ in graph.equivalents(g)
            if isinstance(equivalent, Kronecker)
            for factor in equivalent.factors
        )
        plan = stx.plan((g, fs[idx]))
        contractions = [ins for ins in plan._program.body if ins.op == "einsum"]
        assert len(contractions) == 2
        (shared,) = contractions[0].outputs
        assert shared in contractions[1].inputs


@pytest.mark.torch
def test_torch_autograd():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a = torch.tensor([[1 + 2j, 3j], [2 - 1j, 1]], requires_grad=True)
        w = torch.tensor([2 - 1j, 1j], requires_grad=True)
        dw, da = w.detach().conj(), a.detach() * (2 + 1j)
        seed = torch.tensor([[1 + 1j, 2j], [-3j, 2]])
        g = einsum(
            "ik,kl,jl->ij", a, TensorNetwork.from_diagonal(w).H, TensorNetwork.from_array(a).H.T
        )

        def fn(a, w):
            return (a * w.conj()) @ a.mH

        loss = (seed.conj() * fn(a, w)).sum().real
        grad = torch.autograd.grad(loss, (a, w), create_graph=True)
        hess = torch.autograd.grad(
            (grad[0].conj() * da).sum().real + (grad[1].conj() * dw).sum().real, (a, w)
        )
        _, jvp = torch.autograd.functional.jvp(fn, (a, w), (da, dw))
        i = next(i for i, s in enumerate(g.wires) if s.weight is w)
        fs, ws = network_vjp(g, seed)
        hf, hw = network_hvp(g, seed, {0: da}, {i: dw})
        torch.testing.assert_close(_sum(network_jvp(g, {0: da}, {i: dw})), jvp)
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
    graph = 1j * TensorNetwork.from_array(x)
    gradient = evaluate_dense(node_cotangent(graph, 0, seed))
    np.testing.assert_array_equal(gradient, (-1j * seed).real)
    assert not np.iscomplexobj(gradient)
    tangent = evaluate_dense(network_jvp(graph, {0: direction})[0])
    assert np.vdot(seed, tangent).real == np.vdot(gradient, direction).real


def test_complex_coefficient_on_tied_conjugated_wire_and_factor():
    x = np.array([2 + 1j, -1 + 3j])
    direction = np.array([1 - 2j, 3j])
    seed = np.array([1 + 4j, -3j])
    coefficient = 2 - 1j
    g = coefficient * (TensorNetwork.from_diagonal(x).H @ TensorNetwork.from_array(x))
    _check(g, lambda v: coefficient * v.conj() * v, [x], [direction], seed)


def test_primal_property_is_absent_from_factor_and_wire_tangents():
    x = np.ones(2)
    graph = stx.assume(
        TensorNetwork.from_diagonal(x).multiply(einsum("ij->ij", np.eye(2))), stx.positive_definite
    )
    terms = network_jvp(graph, {0: -np.eye(2)}, {graph.output_ports[0]: -x})
    assert len(terms) == 2 and all(not term.properties for term in terms)
