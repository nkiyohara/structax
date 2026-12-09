"""Exponential identities and non-Hermitian function actions against dense oracles."""

from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as la
from support.arrays import to_host_array

import structax as stx
from structax import default_rules
from structax.rules import infer

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


@contextmanager
def _backend(name):
    if name == "torch":
        torch = pytest.importorskip("torch")
        convert = torch.as_tensor
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with stx.use_backend(name):
        yield convert


def _compute(query):
    return stx.results(query, limits=LIMITS)


def _low_rank_data():
    # VᴴU is a nonzero nilpotent Jordan block and (UVᴴ)³ = 0.
    u = np.eye(7, 2, dtype=complex)
    v = np.zeros_like(u)
    v[1, 0], v[2, 1] = 1j, 0.5
    b = np.arange(14).reshape(7, 2) / 17 + 0.1j
    return u, v, b


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_nilpotent_low_rank(backend):
    u, v, b = _low_rank_data()
    a = u @ v.conj().T
    expected = b + a @ b + a @ (a @ b) / 2
    with _backend(backend) as array:
        q = stx.apply(stx.expm(stx.low_rank(array(u), array(v))), array(b))
        plan = stx.plan(q, limits=LIMITS)
        assert "exponential_low_rank" in {r.name for r in plan.rules_used}
        result = plan.results(q)
        assert np.all(to_host_array(result.status) == stx.Status.OK)
        np.testing.assert_allclose(to_host_array(result.value), expected, atol=9e-16, rtol=0)
        assert all(out.shape != (7, 7) for ins in plan._program.body for out in ins.outputs)


_CASES = ("apply", "entries", "diagonal", "trace", "quad")


def _query(kind, a, b):
    if kind == "apply":
        return stx.apply(a, b)
    if kind == "entries":
        return stx.entries(a, (0, 1, 1), (1, 0, 0))
    if kind == "diagonal":
        return stx.diagonal(a, 1)
    if kind == "trace":
        return stx.trace(a)
    return stx.quadratic_form(a, b)


def _contract(kind, a, b):
    if kind == "apply":
        return a @ b
    if kind == "entries":
        return a[[0, 1, 1], [1, 0, 0]]
    if kind == "diagonal":
        return np.diag(a, 1)
    if kind == "trace":
        return np.trace(a)
    return np.sum(b.conj() * (a @ b), axis=0)


def _check_jax(fn, ref, inputs, directions):
    eps = 2e-5
    plus, minus = (
        tuple(x + t * d for x, d in zip(inputs, directions, strict=True)) for t in (eps, -eps)
    )
    diff = (ref(*plus) - ref(*minus)) / (2 * eps)
    inputs, directions = tuple(map(jnp.asarray, inputs)), tuple(map(jnp.asarray, directions))
    primal, tangent = jax.jvp(fn, inputs, directions)
    np.testing.assert_allclose(primal, ref(*map(np.asarray, inputs)), atol=4e-12)
    np.testing.assert_allclose(tangent, diff, atol=3e-9, rtol=1e-8)
    bar = jnp.ones_like(primal) * (0.4 + 0.2j if jnp.iscomplexobj(primal) else 0.4)
    grads = jax.grad(lambda *xs: jnp.real(jnp.vdot(bar, fn(*xs))), tuple(range(len(inputs))))(
        *inputs
    )
    paired = sum(jnp.real(jnp.sum(g * d)) for g, d in zip(grads, directions, strict=True))
    np.testing.assert_allclose(paired, jnp.real(jnp.vdot(bar, tangent)), atol=2e-10)


@pytest.mark.parametrize("kind", _CASES)
@pytest.mark.parametrize("inverse", [False, True], ids=["block", "inverse"])
def test_closure_differentials(kind, inverse):
    a = np.array([[0.25j, 0.5], [-0.1j, 0.2]])
    e = np.array([[0.11, -0.03j], [0.2, 0.12j]])
    b = np.arange(4 if inverse else 6).reshape(-1, 2) / 5 + 0.12j

    def fn(x, b):
        op = (
            stx.inv(stx.expm(stx.dense(x)))
            if inverse
            else stx.expm(stx.block_diag(stx.dense(x), stx.diag(x[:1, 0])))
        )
        return _compute(_query(kind, op, b)).value

    def ref(x, b):
        f = la.expm(-x) if inverse else la.block_diag(la.expm(x), np.exp(x[:1, 0]))
        return _contract(kind, f, b)

    _check_jax(fn, ref, (a, b), (e, b / 7))


def test_trace_identity_complex_derivatives_and_status():
    a = np.array([[0.1 + 1j, 3], [0, 0.2 - 0.3j]])
    e = np.array([[1j, 2], [-1j, 0.4 + 0.1j]])
    _check_jax(
        lambda x: _compute(stx.logabsdet(stx.expm(stx.dense(x)))).value,
        lambda x: np.trace(x).real,
        (a,),
        (e,),
    )
    op = stx.expm(stx.dense(a))
    properties = infer(op, default_rules)
    assert stx.invertible in properties and stx.positive_definite not in properties
    with _backend("numpy") as array:
        q = stx.solve(stx.expm(stx.dense(array(a))), array(np.ones(2)))
        result = _compute(q)
        assert result.status == stx.Status.OK
        assert result.diagnostics.backward_error < 1e-12
        bad = np.array([[complex(0.1, np.nan)]])
        assert _compute(stx.logabsdet(stx.expm(stx.dense(bad)))).status != stx.Status.OK


def test_low_rank_differentials():
    args = _low_rank_data()
    rng = np.random.default_rng(71)
    directions = tuple((rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) / 7 for x in args)
    _check_jax(
        lambda u, v, b: _compute(stx.apply(stx.expm(stx.low_rank(u, v)), b)).value,
        lambda u, v, b: la.expm(u @ v.conj().T) @ b,
        args,
        directions,
    )


_FUNCTIONS = (
    (stx.expm, la.expm),
    (stx.logm, la.logm),
    (stx.sqrtm, la.sqrtm),
    (lambda a: stx.fractional_matrix_power(a, 0.3), lambda a: la.fractional_matrix_power(a, 0.3)),
    (stx.sinm, la.sinm),
    (stx.cosm, la.cosm),
    (stx.sinhm, la.sinhm),
    (stx.coshm, la.coshm),
    (stx.tanhm, la.tanhm),
    (
        stx.matrix_function("cubic", lambda x: x * x * x, derivative=lambda x: 3 * x * x),
        lambda a: np.linalg.matrix_power(a, 3),
    ),
)


@pytest.mark.parametrize(
    "function,reference",
    _FUNCTIONS,
    ids=["exp", "log", "sqrt", "power", "sin", "cos", "sinh", "cosh", "tanh", "cubic"],
)
def test_arnoldi_analytic_functions(function, reference):
    a = np.array([[1.1, 1.3j], [0.0, 1.6]], dtype=complex)
    b = np.array([[1.0, 0.0], [0.3j, 1.0]])
    with _backend("numpy") as array:
        q = stx.apply(function(stx.dense(array(a))), array(b), method=stx.ArnoldiFunction(2))
        result = _compute(q)
    assert np.all(result.status == stx.Status.OK)
    np.testing.assert_allclose(result.value, reference(a) @ b, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_arnoldi_jordan_and_breakdown(backend):
    a = np.diag(np.ones(2), 1)
    b = np.eye(3)[:, (2, 0, 0)].copy()
    b[:, 2] = 0
    with _backend(backend) as array:

        def action(m):
            return _compute(
                stx.apply(
                    stx.expm(stx.dense(array(a))),
                    array(b),
                    method=stx.ArnoldiFunction(m, rtol=1e-12),
                )
            )

        result = action(3)
        np.testing.assert_allclose(to_host_array(result.value), la.expm(a) @ b, atol=2e-13)
        assert np.all(to_host_array(result.status) == stx.Status.OK)
        stopped = action(1)
        assert np.any(to_host_array(stopped.status) == stx.Status.NOT_CONVERGED)


def test_arnoldi_full_derivatives():
    a = np.array([[1.1, 0.4j], [0.2, 0.9]])
    b = np.array([[1.0, 0.3j], [0.5, 0.7]])
    _check_jax(
        lambda x, b: (
            _compute(stx.apply(stx.sinm(stx.dense(x)), b, method=stx.ArnoldiFunction(2))).value
        ),
        lambda x, b: la.sinm(x) @ b,
        (a, b),
        (a.T / 5, b / 7),
    )


def test_arnoldi_held_invariant_subspace():
    a = np.array([[0.2, 0.1, 0.4], [1.0, -0.2, 0.3], [0.0, 0.0, 0.5]])
    e = np.array([[0.1, -0.2, 0.3], [0.05, 0.2, 0.0], [0.7, -0.3, 0.2]])
    b = np.array([1.0, 0.0, 0.0])
    db = np.array([0.2, -0.1, 0.7])

    def action(x, rhs):
        return _compute(stx.apply(stx.expm(stx.dense(x)), rhs, method=stx.ArnoldiFunction(2))).value

    def held(x, rhs):
        return np.r_[la.expm(x[:2, :2]) @ rhs[:2], 0.0]

    _check_jax(action, held, (a, b), (e, db))


@pytest.mark.parametrize("method", ["arnoldi", "thin"])
def test_torch_frechet(method):
    torch = pytest.importorskip("torch")
    u, v, b = _low_rank_data()
    if method == "arnoldi":
        u = np.array([[0.3j, 0.4], [-0.2j, 0.1]])
        v, b = np.eye(2, dtype=complex), b[:2]
    rng = np.random.default_rng(39)
    directions = [rng.normal(size=x.shape) / 3 + 0.13j for x in (u, v, b)]
    eps = 1e-5

    def reference(t):
        x, y, z = (base + t * diff for base, diff in zip((u, v, b), directions, strict=True))
        return la.expm(x @ y.conj().T) @ z

    expected = (reference(eps) - reference(-eps)) / (2 * eps)
    with stx.use_backend("torch"):
        inputs = tuple(torch.tensor(x, requires_grad=True) for x in (u, v, b))
        tangents = tuple(torch.tensor(d) for d in directions)

        def run(x, y, z):
            opt = stx.ArnoldiFunction(2) if method == "arnoldi" else None
            return _compute(stx.apply(stx.expm(stx.low_rank(x, y)), z, method=opt)).value

        with torch.autograd.forward_ad.dual_level():
            duals = tuple(
                torch.autograd.forward_ad.make_dual(x, d)
                for x, d in zip(inputs, tangents, strict=True)
            )
            dy = torch.autograd.forward_ad.unpack_dual(run(*duals)).tangent
            np.testing.assert_allclose(to_host_array(dy), expected, atol=8e-10)
        bar = torch.tensor(np.full(b.shape, 0.1 + 0.7j))
        loss = (bar.conj() * run(*inputs)).real.sum()
        grads = torch.autograd.grad(loss, inputs)
        pair = sum((g.conj() * d).real.sum() for g, d in zip(grads, tangents, strict=True))
        np.testing.assert_allclose(
            to_host_array(pair), np.vdot(to_host_array(bar), expected).real, atol=8e-10
        )


def test_arnoldi_padding_respects_scalar_domain():
    function = stx.matrix_function(
        "resolvent",
        lambda z: 1 / (2 - z),
        derivative=lambda z: 1 / ((2 - z) * (2 - z)),
        domain="unit_disk",
    )
    with _backend("numpy"):
        a = stx.diag(np.array([0.25, 0.5, 0.75]))
        b = np.column_stack([np.eye(3)[:, 0], np.zeros(3)])
        result = _compute(stx.apply(function(a), b, method=stx.ArnoldiFunction(3)))
        assert result.ok
        np.testing.assert_allclose(result.value, b / 1.75)


def test_dense_off_block_frechet_and_rectangular_summands():
    a = np.diag([0.2, 0.8])
    e = np.array([[0.0, 1.0], [-0.5, 0.0]])
    b = jnp.array([0.4, 0.6])

    def fn(x):
        return _compute(stx.solve(stx.expm(stx.dense(x)), b)).value

    _, change = jax.jvp(fn, (jnp.array(a),), (jnp.array(e),))
    np.testing.assert_allclose(change, la.expm_frechet(-a, -e, compute_expm=False) @ b)
    with _backend("numpy"):
        left, right = np.array([[0.2, 0.1]]), np.array([[0.3], [0.4]])
        op = stx.block_diag(stx.dense(left), stx.dense(right))
        q = stx.apply(stx.expm(op), np.ones(3))
        p = stx.plan(q, limits=stx.Limits(max_dense_entries=9))
        assert "exponential_blocks" not in {r.name for r in p.rules_used}
        np.testing.assert_allclose(p(q), la.expm(la.block_diag(left, right)) @ np.ones(3))


def test_matrix_free_projection_and_core_memory():
    n = 16
    with _backend("numpy"):
        a = stx.banded((np.ones(n - 1),), (1,))
        b = np.eye(n)[:, 3]
        q = stx.apply(stx.expm(a), b, method=stx.ArnoldiFunction(4))
        result = _compute(q)
        assert result.ok
        np.testing.assert_allclose(result.value, la.expm(np.diag(np.ones(n - 1), 1)) @ b)
        u, v, b = _low_rank_data()
        q = stx.apply(stx.expm(stx.low_rank(u, v)), b)
        with pytest.raises(stx.PlanningError):
            stx.plan(q, limits=stx.Limits(max_dense_entries=0, max_memory_entries=2))


def test_original_solve_promise_and_incoming_status():
    with _backend("numpy"):
        a = stx.dense(np.array([[1.0, 3.0], [0.0, 2.0]]), stx.hermitian)
        assert _compute(stx.solve(stx.expm(a), np.ones(2))).status == stx.Status.VIOLATED
        from structax.operators import Factored

        original = stx.dense(np.eye(2))
        stale = Factored(original, original, np.array(int(stx.Status.VIOLATED), dtype=np.int32))
        assert _compute(stx.logabsdet(stx.expm(stale))).status == stx.Status.VIOLATED


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("shift", [6.0, 10.0])
def test_shifted_hermitian_exponential_backward_error(backend, shift):
    with _backend(backend) as array:
        a = stx.dense(array(np.array([[shift, 0.2], [0.2, shift]])), stx.positive_definite)
        traced = stx.partial_trace(
            stx.kron(a, stx.diag(array(np.array([0.4, 0.6])))), shape=(2, 2), axes=1
        )
        b = array(np.array([1.0, 2.0]))
        result = stx.results(
            stx.solve(stx.expm(traced), b), limits=stx.Limits(max_dense_entries=16)
        )
        x = np.asarray(result.unwrap())
        small = np.array([[np.cosh(0.2), np.sinh(0.2)], [np.sinh(0.2), np.cosh(0.2)]])
        np.testing.assert_allclose(np.exp(shift) * small @ x, b, rtol=1e-14)
        assert result.diagnostics.backward_error < 1e-14
