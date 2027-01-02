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
