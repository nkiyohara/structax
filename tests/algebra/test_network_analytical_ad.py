"""Dense and finite-difference oracles for analytical tensor-network plans."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close

import structax as stx
from structax.algebra import TensorNetwork
from structax.api.plans import _compile_rule_plan
from structax.backends import by_name
from structax.egraph import EGraph, extract, saturate
from structax.egraph.execution import _emit_network
from structax.egraph.lower import lower_query
from structax.ir.trace import current
from structax.planner.structure import separate_inputs
from structax.queries import (
    Apply,
    Contract,
    DenseEntries,
    DiagonalEntries,
    Norm,
    QuadraticForm,
    Query,
    Trace,
)
from structax.rules import reduction, tensor_network_ad

_READS = (Contract, Apply, DenseEntries, DiagonalEntries, Norm, QuadraticForm, Trace)


@reduction(_READS, where=lambda q: isinstance(q.operator, TensorNetwork))
def _network_primal(query: Query):
    # U1 exposes the tensor emitter independently of the ordinary primal rule library.
    graph = EGraph()
    root = lower_query(graph, query.operator if isinstance(query, Contract) else query)
    saturate(graph, stx.default_rules.network_rewrites)
    extracted = extract(graph, (root,), stx.Limits(max_dense_entries=64), verify_residuals=False)
    (answer,) = _emit_network(extracted, graph.storage, current().default_dtype, None, False)
    shape, _ = query.output_spec(frozenset())
    return answer.value.reshape(shape)


@pytest.fixture(scope="module")
def analytical_plan():
    rules = stx.default_rules
    if not any(Contract in r.query_types for r in rules.of_kind("reduction")):
        rules = rules.extend(_network_primal)
    rules = rules.extend(*(r for r in tensor_network_ad.rules if r not in rules))
    limits = stx.Limits(max_dense_entries=64)

    def plan(queries, *, force=False):
        if not force:
            return stx.plan(queries, rules=rules, limits=limits)
        # Exercise the rule planner directly for reads still served by the network plan.
        structure, _ = separate_inputs(queries)
        dtype = by_name(structure.backend).default_dtype
        return _compile_rule_plan(structure, rules, limits, True, dtype)

    return plan


def _contract(equation, *operands):
    return Contract(stx.einsum(equation, *operands))


def _reference_einsum(equation, xp, *operands):
    return xp.einsum(equation, *operands)


def _weighted(a, w):
    return _contract("iji,jk->k", a, TensorNetwork.from_diagonal(w).H)


def _shared(u):
    return _contract("ir,jr->ij", u, stx.einsum("jr->jr", u).conj())


def _structured(d, u, v, x):
    diagonal = TensorNetwork.from_array(stx.diag(d))
    return _contract("ij,jk,k->i", diagonal, stx.low_rank(u, v), x)


def _wire_basis(u, v, w):
    return stx.einsum("ir,jr,rs->ij|s", u, v, TensorNetwork.from_diagonal(w))


def _dense_basis(xp, u, v, w):
    return xp.einsum("ir,jr,r->ijr", u, v, w).reshape((-1, w.shape[0]))


def _wire_query(name, u, v, w):
    a = _wire_basis(u, v, w)
    return getattr(stx, name)(a if name == "norm" else a.H @ a)


def _wire_reference(query, xp, u, v, w):
    a = _dense_basis(xp, u, v, w)
    if query == "norm":
        return xp.linalg.norm(a)
    return getattr(xp, query)(a.conj().T @ a).real


def _einsum_case(equation, shapes, name):
    return pytest.param(
        partial(_contract, equation), partial(_reference_einsum, equation), shapes, (), id=name
    )


_WIRE_SHAPES = ((3, 2), (4, 2), (2,))
_CASES = (
    _einsum_case("ii->", ((3, 3),), "scalar-trace"),
    _einsum_case("ij,j->i", ((2, 3), (3,)), "matvec"),
    _einsum_case("ij,jk->ik", ((2, 3), (3, 4)), "matmul"),
    _einsum_case("ij,jk,kl->ijl", ((2, 3), (3, 4), (4, 5)), "three-tensor"),
    _einsum_case("ij,jk->ik", ((2, 0), (0, 4)), "empty-contracted-axis"),
    _einsum_case("ij,jk->ik", ((0, 3), (3, 4)), "empty-output-axis"),
    pytest.param(
        _weighted,
        lambda xp, a, w: xp.einsum("iji,j->j", a, w.conj()),
        ((3, 4, 3), (4,)),
        (1,),
        id="weighted-wire",
    ),
    pytest.param(
        lambda w: _contract("ij,j->i", TensorNetwork.from_diagonal(w).H, w),
        lambda xp, w: w.conj() * w,
        ((4,),),
        (0,),
        id="shared-factor-and-wire",
    ),
    pytest.param(
        _shared,
        lambda xp, u: u @ u.conj().T,
        ((3, 2),),
        (0,),
        id="shared-complex-U",
    ),
    pytest.param(
        lambda u: _contract("ir,jr->ij", u, u),
        lambda xp, u: u @ u.T,
        ((3, 2),),
        (),
        id="repeated-real-U",
    ),
    pytest.param(
        _structured,
        lambda xp, d, u, v, x: d * (u @ (v.conj().T @ x)),
        ((3,), (3, 2), (4, 2), (4,)),
        (),
        id="structured-diagonal-low-rank",
    ),
    pytest.param(
        lambda a, x: _contract("ij,j->i", stx.inv(stx.dense(a)), x),
        lambda xp, a, x: xp.linalg.solve(a, x),
        ((2, 2), (2,)),
        (),
        id="inverse-generator-action",
    ),
    pytest.param(
        lambda u, v, w, x: stx.apply(_wire_basis(u, v, w), x),
        lambda xp, u, v, w, x: _dense_basis(xp, u, v, w) @ x,
        (*_WIRE_SHAPES, (2, 3)),
        (),
        id="wire-apply-with-columns",
    ),
    pytest.param(
        lambda u, v, w: stx.dense_entries(_wire_basis(u, v, w)),
        _dense_basis,
        _WIRE_SHAPES,
        (),
        id="wire-dense-entries",
    ),
    pytest.param(
        lambda a, x: stx.quadratic_form(stx.einsum("ij->i|j", a), x),
        lambda xp, a, x: xp.einsum("i,ij,j->", x.conj(), a, x),
        ((3, 3), (3,)),
        (0, 1),
        id="complex-quadratic-form",
    ),
    *(
        pytest.param(
            partial(_wire_query, name),
            partial(_wire_reference, name),
            _WIRE_SHAPES,
            (),
            id=f"wire-{name}",
        )
        for name in ("norm", "trace", "diagonal")
    ),
)


def _sample(rng, shape, *, complex_):
    value = rng.normal(size=shape)
    return value + 1j * rng.normal(size=shape) if complex_ else value


def _data(shapes, complex_slots, array):
    rng = np.random.default_rng(613)

    def sample():
        return tuple(
            array(_sample(rng, shape, complex_=i in complex_slots))
            for i, shape in enumerate(shapes)
        )

    return sample(), sample(), rng


def _assert_close(actual, expected):
    assert_close(actual, expected, rtol=2e-11, atol=2e-11)


def _check_centered_difference(evaluate, point, direction, tangent, seed, directional_gradient):
    step = 1e-5
    plus = evaluate(*(x + step * dx for x, dx in zip(point, direction, strict=True)))
    minus = evaluate(*(x - step * dx for x, dx in zip(point, direction, strict=True)))
    difference = (plus - minus) / (2 * step)
    assert_close(tangent, difference, rtol=1e-7, atol=1e-8)
    assert_close(directional_gradient, (seed.conj() * difference).sum().real, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("query,reference,shapes,complex_slots", _CASES)
def test_analytical_network_jax(analytical_plan, query, reference, shapes, complex_slots):
    with jax.default_device(jax.devices("cpu")[0]), stx.use_backend("jax"):
        point, direction, rng = _data(shapes, complex_slots, jnp.asarray)
        initial = query(*point)
        plan = analytical_plan(initial, force=not isinstance(initial, Contract))
        dense = partial(reference, jnp)

        def evaluate(*args):
            return plan(query(*args))

        primal, tangent = jax.jvp(evaluate, point, direction)
        expected, expected_tangent = jax.jvp(dense, point, direction)
        _assert_close(primal, expected)
        _assert_close(tangent, expected_tangent)

        seed = jnp.asarray(_sample(rng, expected.shape, complex_=jnp.iscomplexobj(expected)))
        _, pullback = jax.vjp(evaluate, *point)
        _, dense_pullback = jax.vjp(dense, *point)
        # JAX uses bilinear covectors. Conjugate the Hilbert seed before the VJP.
        bars = pullback(seed.conj())
        _assert_close(bars, dense_pullback(seed.conj()))
        gradient = jax.grad(
            lambda *args: jnp.vdot(seed, evaluate(*args)).real, argnums=tuple(range(len(point)))
        )(*point)
        _assert_close(gradient, bars)
        assert tuple(g.dtype for g in gradient) == tuple(x.dtype for x in point)
        directional = sum((g * dx).sum().real for g, dx in zip(gradient, direction, strict=True))
        _check_centered_difference(evaluate, point, direction, tangent, seed, directional)


@pytest.mark.parametrize("query,reference,shapes,complex_slots", _CASES)
def test_analytical_network_torch(analytical_plan, query, reference, shapes, complex_slots):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        point, direction, rng = _data(shapes, complex_slots, partial(torch.as_tensor, device="cpu"))
        point = tuple(x.requires_grad_() for x in point)
        initial = query(*point)
        plan = analytical_plan(initial, force=not isinstance(initial, Contract))
        dense = partial(reference, torch)

        def evaluate(*args):
            return plan(query(*args))

        ad = torch.autograd.forward_ad
        with ad.dual_level():
            dual = tuple(ad.make_dual(x, dx) for x, dx in zip(point, direction, strict=True))
            primal, tangent = ad.unpack_dual(evaluate(*dual))
            expected, expected_tangent = ad.unpack_dual(dense(*dual))
        _assert_close(primal, expected)
        _assert_close(tangent, expected_tangent)

        seed = torch.as_tensor(
            _sample(rng, expected.shape, complex_=expected.is_complex()), device="cpu"
        )
        bars = torch.autograd.grad(evaluate(*point), point, seed)
        _assert_close(bars, torch.autograd.grad(dense(*point), point, seed))
        gradient = torch.autograd.grad((seed.conj() * evaluate(*point)).sum().real, point)
        _assert_close(gradient, bars)
        assert tuple(g.dtype for g in gradient) == tuple(x.dtype for x in point)
        directional = sum(
            (g.conj() * dx).sum().real for g, dx in zip(gradient, direction, strict=True)
        )
        with torch.no_grad():
            _check_centered_difference(evaluate, point, direction, tangent, seed, directional)


@pytest.mark.parametrize("shared", [False, True], ids=["separate-storage", "shared-storage"])
def test_degenerate_eigenpairs_preserve_independent_trace_derivatives(analytical_plan, shared):
    with jax.default_device(jax.devices("cpu")[0]), stx.use_backend("jax"):
        a = jnp.diag(jnp.array([2.0, 2.0, 5.0]))
        b = 2 * a
        da = jnp.arange(9.0).reshape(a.shape)
        db = da + 1
        point, direction = ((a,), (da,)) if shared else ((a, b), (da, db))

        def queries(*x):
            return (
                stx.eigenpairs(stx.dense(x[0], stx.hermitian)),
                _contract("ii->", x[-1]),
            )

        initial = queries(*point)
        plan = analytical_plan(initial)
        pairs, trace = plan.results(initial)
        assert bool(pairs.ok) and bool(trace.ok)
        assert all(np.isfinite(value).all() for value in pairs.value)

        def evaluate(*x):
            return plan(queries(*x))

        jvp = jax.jit(lambda x, dx: jax.jvp(evaluate, x, dx))
        _, (pair_tangent, trace_tangent) = jvp(point, direction)
        assert all(np.isnan(value).all() for value in pair_tangent)
        _assert_close(trace_tangent, jnp.trace(direction[-1]))

        _, pullback = jax.vjp(evaluate, *point)
        pair_seed = tuple(jnp.ones_like(value) for value in pairs.value)
        trace_bar = pullback((jax.tree.map(jnp.zeros_like, pair_seed), jnp.ones_like(trace.value)))
        _assert_close(trace_bar[-1], jnp.eye(a.shape[0]))
        if not shared:
            _assert_close(trace_bar[0], jnp.zeros_like(a))

        joint_bar = pullback((pair_seed, jnp.ones_like(trace.value)))
        assert np.isnan(joint_bar[0]).all()
        if not shared:
            _assert_close(joint_bar[-1], jnp.eye(a.shape[0]))

        for mode in ("forward", "reverse"):
            _analytical_report(plan, mode)


def _analytical_report(plan, mode):
    explanation = plan.explain(derivative=mode)
    assert f"Derivative ({mode})" in explanation
    cost = plan.cost(derivative=mode)
    derivative = "reverse derivative (estimate)" if mode == "reverse" else "forward derivative"
    assert cost.queries[derivative].flops > 0
    assert "backend-dependent" not in str(cost)
    diagram = plan.diagram(format="dot", derivative=mode).source
    op = "jvp" if mode == "forward" else "vjp"
    assert f"analytical_{op}" in diagram
    assert f"backend_{op}" not in diagram
    return explanation, diagram


def test_torch_degenerate_eigenpairs_with_contraction(analytical_plan):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a = torch.eye(2, dtype=torch.float64, requires_grad=True)
        b = torch.ones_like(a, requires_grad=True)

        def queries(a, b):
            return stx.eigenpairs(stx.dense(a, stx.hermitian)), _contract("ii->", b)

        plan = analytical_plan(queries(a, b))
        ad = torch.autograd.forward_ad
        with ad.dual_level():
            pairs, trace = plan(queries(ad.make_dual(a, b), ad.make_dual(b, a)))
            assert all(torch.isnan(ad.unpack_dual(y).tangent).all() for y in pairs)
            torch.testing.assert_close(ad.unpack_dual(trace).tangent, a.trace())

        pairs, trace = plan(queries(a, b))
        only_trace = torch.autograd.grad(trace, (a, b), retain_graph=True)
        torch.testing.assert_close(only_trace[0], torch.zeros_like(a))
        torch.testing.assert_close(only_trace[1], a)
        da, db = torch.autograd.grad(trace + sum(y.sum() for y in pairs), (a, b))
        assert torch.isnan(da).all()
        torch.testing.assert_close(db, a)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_analytical_network_reports_derivative_ssa(analytical_plan, mode):
    a = np.arange(6.0).reshape(2, 3)
    b = np.arange(12.0).reshape(3, 4)
    c = np.arange(20.0).reshape(4, 5)
    with stx.use_backend("numpy"):
        plan = analytical_plan(_contract("ij,jk,kl->ijl", a, b, c))
        explanation, diagram = _analytical_report(plan, mode)
    assert "einsum" in explanation
    assert "einsum" in diagram
    if mode == "forward":
        assert "directional" not in explanation


def test_low_rank_generator_derivatives_keep_the_thin_bond(analytical_plan):
    rng = np.random.default_rng(18)
    u, v, x = (rng.normal(size=s) for s in ((17, 2), (23, 2), (23,)))
    with stx.use_backend("numpy"):
        query = _contract("ij,j->i", stx.low_rank(u, v), x)
        plan = analytical_plan(query)
        _assert_close(plan(query), u @ (v.T @ x))
        for program in (plan.reverse.scalar_program, plan.forward.program):
            sizes = [np.prod(slot.shape) for ins in program.body for slot in ins.outputs]
            assert max(map(int, sizes)) <= 64


def test_exact_slots_in_mixed_network_plan(analytical_plan, autodiff_backend):
    from structax.operators import guard_operator

    array = autodiff_backend.array
    x = array(np.array([2.0, 4.0]))
    dx = array(np.array([3.0, 5.0]))
    indices = array(np.array([1, 0], dtype=np.int32))
    code = array(np.int32(stx.Status.OK))
    queries = (
        _contract("ij,j->i", indices.reshape((1, 2)), x),
        guard_operator(stx.permutation(indices), code) @ x,
        stx.sample(stx.diag(x, stx.positive_definite), autodiff_backend.key(9)),
    )
    plan = analytical_plan(queries)
    _, arrays = separate_inputs(queries)
    records, held = plan._primal(*arrays)
    moving = plan.forward.floating
    assert len(moving) == 1
    (slot,) = moving
    directions = tuple(dx if i == slot else None for i in range(len(arrays)))
    tangents, _ = plan.forward.tangent(arrays, directions, (records, held))
    draw = records[2][0]
    _assert_close(tuple(v for v, _, _ in tangents), (dx[:1], dx[indices], dx * draw / (2 * x)))
    assert all(status is None for _, status, _ in tangents)

    weights = tuple((v * 0 + 1, None, (None,) * len(info)) for v, _, info in records)
    bars = plan.reverse.backward(arrays, (records, held), (weights, (None,) * len(held)))
    _assert_close(bars[slot], 1 + indices + draw / (2 * x))
    assert all(bar is None for i, bar in enumerate(bars) if i != slot)
