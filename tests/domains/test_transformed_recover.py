"""Recovery across native Torch transforms and projected Gramian solves."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.implicit import find_root, fixed_point, minimize
from structax.riccati import solve_lyapunov_factor


def _recover(result, fallback):
    return stx.recover(result, replace(result, status=result.status * 0, value=fallback)).value


@pytest.mark.torch
@pytest.mark.parametrize("mode", ["eager", "vmap", "compile"])
@pytest.mark.parametrize(
    "solver,callback",
    [
        (find_root, lambda x, p, unused: x - 2 * p),
        (fixed_point, lambda x, p, unused: x / 2 + p),
        (minimize, lambda x, p, unused: ((x - 2 * p) ** 2).sum()),
    ],
)
def test_torch_mixed_implicit_recovery(mode, solver, callback):
    torch = pytest.importorskip("torch")

    def run(initial, p, unused):
        return solver.results(callback, initial, p, unused, ndims=1, in_axes=0, max_iterations=0)

    if mode == "compile":
        run = torch.compile(run, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
    elif mode == "vmap":
        run = torch.func.vmap(
            lambda x, p, unused: solver.results(callback, x, p, unused, max_iterations=0)
        )

    with stx.use_backend("torch"):
        initial = torch.tensor([[2.0, 2.0], [0.0, 0.0]], dtype=torch.float64)
        p, unused, q = (torch.ones_like(initial, requires_grad=True) for _ in range(3))
        result = run(initial, p, unused)
        assert result.status[0] == 0 and result.status[1] != 0
        active = torch.autograd.grad(result.value[:, 1].sum(), (p, unused), retain_graph=True)
        assert all(g[1].isnan().all() for g in active)
        assert torch.equal(active[0][0], initial.new_tensor([0.0, 2.0]))
        value = _recover(result, 3 * q)
        dp, du, dq = torch.autograd.grad(value.sum(), (p, unused, q), retain_graph=True)
        assert torch.equal(dp, initial)
        assert torch.equal(du, torch.zeros_like(du))
        assert torch.equal(dq, 3 * (initial == 0))
        (shared,) = torch.autograd.grad(_recover(result, 3 * p).sum(), p)
        assert torch.equal(shared, dp + dq)


CASES = [
    ("diag", "short"),
    ("tridiagonal", "short"),
    ("adi", "short"),
    ("diag", "nonfinite"),
    ("diag", "unstable"),
    ("discrete", "unstable"),
    ("adi", "unstable"),
    ("diag", "singular"),
    ("adi", "singular"),
]


def _problem(array, kind, failure):
    if failure == "short":
        d = -np.logspace(-3, 3, 20)
    elif kind == "discrete":
        d = np.array([2.0, 0.5])
    else:
        first = {"singular": 1.0, "unstable": 0.5, "nonfinite": -0.5}[failure]
        d = np.array([first]) if kind == "adi" else np.array([first, -1.0])
    b = np.ones((len(d), 1))
    if failure == "nonfinite":
        b[0, 0] = np.nan
    return array(d), array(b)


def _solve(xp, kind, d, b):
    method = None
    if kind == "adi":
        operator = stx.dense(xp.diag(d))
        method = stx.methods.ADI()
    elif kind == "tridiagonal":
        edge = xp.zeros_like(d[1:])
        operator = stx.banded((edge, d, edge), (-1, 0, 1))
    else:
        operator = stx.diag(d)
    return solve_lyapunov_factor.results(
        operator, b, continuous=kind != "discrete", method=method, max_iterations=2
    )


@pytest.mark.parametrize("kind,failure", CASES)
def test_jax_iterative_failure(kind, failure):
    d, b = _problem(jnp.asarray, kind, failure)

    def loss(d, b):
        result = _solve(jnp, kind, d, b)
        fallback = 3 * d[:, None] * jnp.ones_like(result.value)
        return result.value.sum(), _recover(result, fallback).sum()

    result = _solve(jnp, kind, d, b)
    assert not result.ok and jnp.isnan(result.value).all()
    (active, recovered), pull = jax.vjp(loss, d, b)
    assert jnp.isnan(active) and jnp.isfinite(recovered)
    zero, one = jnp.zeros_like(active), jnp.ones_like(active)
    bars = pull((one, zero))
    shared, forcing = pull((zero, one))
    _, tangent = jax.jvp(loss, (d, b), (jnp.ones_like(d), jnp.ones_like(b)))
    np.testing.assert_array_equal(shared, 3 * result.value.shape[1])
    np.testing.assert_array_equal(forcing, 0)
    assert all(jnp.isnan(g).all() for g in bars)
    assert jnp.isnan(tangent[0])


@pytest.mark.torch
@pytest.mark.parametrize("kind,failure", CASES)
def test_torch_iterative_failure(kind, failure):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        d, b = _problem(torch.tensor, kind, failure)
        d.requires_grad_()
        b.requires_grad_()
        result = _solve(torch, kind, d, b)
        assert not result.ok and torch.isnan(result.value).all()
        bars = torch.autograd.grad(result.value.sum(), (d, b), retain_graph=True)
        fallback = 3 * d[:, None] * torch.ones_like(result.value)
        value = _recover(result, fallback)
        shared, forcing = torch.autograd.grad(value.sum(), (d, b))
        assert torch.equal(shared, torch.full_like(d, 3 * value.shape[1]))
        assert torch.equal(forcing, torch.zeros_like(b))
        assert all(torch.isnan(g).all() for g in bars)
        _, tangent = torch.func.jvp(
            lambda d, b: _solve(torch, kind, d, b).value,
            (d, b),
            (torch.ones_like(d), torch.ones_like(b)),
        )
        assert torch.isnan(tangent).all()


@pytest.mark.parametrize("kind", ["diag", "tridiagonal", "adi", "discrete"])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_healthy_projected_gramian_trace(backend, kind):
    # For diagonal dynamics, trace(P) is the sum of the scalar Gramians.
    d = np.array([-0.25, -0.5])
    b = np.array([[1.0], [0.5]])
    discrete = kind == "discrete"
    denom = 1 - d**2 if discrete else -2 * d
    expected = np.sum(b[:, 0] ** 2 / denom)
    dd = 2 * (d if discrete else 1) * b[:, 0] ** 2 / denom**2
    db = 2 * b / denom[:, None]
    with stx.use_backend(backend):
        xp = jnp if backend == "jax" else pytest.importorskip("torch")

        def loss(d, b):
            z = _solve(xp, kind, d, b).value
            return (z * z).sum()

        if backend == "jax":
            args = jnp.asarray(d), jnp.asarray(b)
            value, bars = jax.jit(jax.value_and_grad(loss, (0, 1)))(*args)
            _, tangent = jax.jvp(loss, args, tuple(map(jnp.ones_like, args)))
        else:
            args = xp.tensor(d), xp.tensor(b)
            value, pull = xp.func.vjp(loss, *args)
            bars = pull(xp.ones_like(value))
            _, tangent = xp.func.jvp(loss, args, tuple(map(xp.ones_like, args)))
        np.testing.assert_allclose(value, expected, rtol=1e-12)
        np.testing.assert_allclose(bars[0], dd, rtol=1e-10)
        np.testing.assert_allclose(bars[1], db, rtol=1e-10)
        np.testing.assert_allclose(tangent, dd.sum() + db.sum(), rtol=1e-10)


@pytest.mark.parametrize("kind", ["diag", "adi"])
def test_jit_mapped_singular_shift(kind):
    def loss(p):
        result = _solve(jnp, kind, p.reshape(1), jnp.ones((1, 1)))
        value = _recover(result, (3 * p).reshape(1, 1))
        return (value**2).sum()

    # The stable lane has Gramian -1/(2p). The singular lane uses (3p)^2.
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(loss)))(jnp.array([-0.5, 1.0]))
    np.testing.assert_allclose(values, [1, 9], rtol=1e-12)
    np.testing.assert_allclose(gradients, [2, 18], rtol=1e-12)
    assert gradients[1] == 18


@pytest.mark.torch
@pytest.mark.parametrize("mode", ["vmap", "compile"])
@pytest.mark.parametrize("shared", [False, True])
def test_nonfinite_log_residual(mode, shared):
    torch = pytest.importorskip("torch")
    axis = None if shared else 0

    def equation(x, p):
        return p[0] * x.log() - 1

    def solve(x, p):
        return find_root.results(equation, x, p, ndims=1, in_axes=axis)

    with stx.use_backend("torch"):
        if mode == "compile":
            run = torch.compile(solve, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
        else:
            run = torch.func.vmap(lambda x, p: find_root.results(equation, x, p), in_dims=(0, axis))

        x = torch.tensor([[2.0], [0.0]], dtype=torch.float64)
        p = torch.ones((1, 1) if shared else (2, 1, 1), dtype=x.dtype, requires_grad=True)
        result = run(x, p)
        assert result.status[0] == 0 and result.status[1] == stx.Status.UNRESOLVED
        active = torch.autograd.grad(result.value[1].sum(), p, retain_graph=True)[0]
        assert active[-1].isnan().all()
        recovered = _recover(result, torch.zeros_like(x))
        grad = torch.autograd.grad(recovered.sum(), p)[0]
        torch.testing.assert_close(recovered, x.new_tensor([[np.e], [0.0]]), rtol=1e-10, atol=0)
        if not shared:
            assert grad[1].item() == 0
        torch.testing.assert_close(grad[0], torch.full_like(grad[0], -np.e), rtol=1e-10, atol=0)


@pytest.mark.torch
@pytest.mark.parametrize("compiled", [False, True])
def test_nonfinite_log_parameter(compiled):
    torch = pytest.importorskip("torch")

    def solve(x, p):
        return find_root.results(
            lambda x, data: x - data["target"].log(),
            x,
            {"target": p},
            ndims=int(compiled),
            in_axes=0 if compiled else None,
            max_iterations=0,
        )

    with stx.use_backend("torch"):
        run = (
            torch.compile(solve, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
            if compiled
            else torch.func.vmap(solve)
        )
        p = torch.tensor([1.0, 0.0], requires_grad=True)
        result = run(torch.zeros_like(p), p)
        assert result.status[0] == 0 and result.status[1] == stx.Status.UNRESOLVED
        active = torch.autograd.grad(result.value.sum(), p, retain_graph=True)[0]
        assert active[0] == 1 and active[1].isnan()
        recovered = _recover(result, 3 * p)
        (grad,) = torch.autograd.grad(recovered.sum(), p)
        assert torch.equal(grad, p.new_tensor([1.0, 3.0]))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("bad,banded", [(np.nan, False), (np.inf, False), (np.nan, True)])
def test_nonfinite_discrete_projection(backend, bad, banded):
    with stx.use_backend(backend):
        if backend == "jax":
            xp, vjp = jnp, jax.vjp
        else:
            torch = pytest.importorskip("torch")
            xp, vjp = torch, torch.func.vjp
        edge = xp.asarray([0.1], dtype=xp.float64)

        def solve(first, b):
            d = xp.asarray([first, 0.5], dtype=xp.float64)
            a = stx.banded((edge, d, edge), (-1, 0, 1)) if banded else stx.diag(d)
            return solve_lyapunov_factor.results(a, b, continuous=False, max_iterations=2)

        def loss(b, q):
            result = solve(bad, b)
            fallback = 3 * q * xp.ones_like(result.value)
            return result.value.sum(), _recover(result, fallback).sum()

        b = xp.ones((2, 1), dtype=xp.float64)
        q = xp.asarray(1.0, dtype=b.dtype)
        assert not solve(bad, b).ok
        (active, value), pull = vjp(loss, b, q)
        one, zero = xp.ones_like(value), xp.zeros_like(value)
        assert xp.isnan(active) and xp.isfinite(value)
        assert xp.isnan(pull((one, zero))[0]).all()
        db, dq = pull((zero, one))
        assert (db == 0).all()
        assert dq == value

        def trace(scale):
            z = solve(0.25, b * scale).value
            return (z * z).sum()

        # The Gramian is quadratic in the forcing amplitude.
        gramian, healthy = vjp(trace, q)
        assert xp.isfinite(gramian) and gramian > 0
        np.testing.assert_allclose(healthy(one)[0], 2 * gramian, rtol=1e-10)
