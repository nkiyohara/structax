"""Jacobi contractions for positive diagonal plus Gram updates above rank two."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

PD = stx.positive_definite
LIMITS = stx.Limits(max_dense_entries=400)


def test_gp_reverse_reuses_the_capacitance_cholesky():
    # The dimensions of benchmarks.gpu_strong_baselines.gp_grad. Price the
    # complete reverse plan, including the conditional bordered solve.
    n, rank = 100_000, 20
    with stx.use_backend("numpy"):
        matrix = stx.diag(np.ones(n), PD) + stx.low_rank(np.zeros((n, rank)))
        plan = stx.plan((stx.solve(matrix, np.ones(n)), stx.logdet(matrix)), limits=LIMITS)
        assert plan.cost(derivative="reverse").total.flops.value < 260_000_000
        primal = [i for i in plan._program.body if i.op == "cholesky"]
        assert len(primal) == 1
        assert tuple(map(int, primal[0].inputs[0].shape)) == (rank, rank)
        reverse = plan._reverse.scalar_program.body
        assert not any(i.op in ("cholesky", "lu") for i in reverse)
        # Both substitutions for C⁻¹ use the same factor as the solve's adjoint.
        solves = [i for i in reverse if i.op == "solve_triangular"]
        assert len({i.inputs[0] for i in solves}) == 1
        assert sum(tuple(map(int, i.inputs[1].shape)) == (rank, rank) for i in solves) == 2


def _inputs(dtype, high):
    rng = np.random.default_rng(319)
    u = rng.normal(size=(9, 3)) * 0.08
    if np.issubdtype(dtype, np.complexfloating):
        u = u + 0.08j * rng.normal(size=u.shape)
    u = u.astype(dtype)
    d = np.linspace(1, 2, len(u), dtype=u.real.dtype)
    if high:
        # The first two leverages round to one. Subtraction from one would
        # lose the entire derivative, while the full matrix is well conditioned.
        d[:2] = np.finfo(d.dtype).eps / 8
        u[:2] = np.eye(2, 3)
    return d, u


def _dense(d, u):
    return jnp.linalg.slogdet(jnp.diag(d) + u @ u.conj().T)[1]


def _logdet(d, u):
    return stx.compute(stx.logdet(stx.diag(d, PD) + stx.low_rank(u)), limits=LIMITS)


@pytest.mark.parametrize("optimize", ["forward", "joint"])
def test_gp_loss_and_mixed_hvp(optimize):
    d, u = map(jnp.asarray, _inputs(np.float64, False))
    rhs = jnp.sin(d)

    def loss(x, y):
        matrix = stx.diag(x, PD) + stx.low_rank(y)
        solve, logdet = stx.compute((stx.solve(matrix, rhs), stx.logdet(matrix)), optimize=optimize)
        return (rhs @ solve + logdet) / 2

    def reference(x, y):
        matrix = jnp.diag(x) + y @ y.T
        return (rhs @ jnp.linalg.solve(matrix, rhs) + _dense(x, y)) / 2

    def evaluate(f):
        return jax.jvp(jax.value_and_grad(f, (0, 1)), (d, u), (jnp.cos(d), jnp.cos(u)))

    with stx.use_backend("jax"):
        actual, expected = evaluate(loss), evaluate(reference)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("high", [False, True])
def test_gram_derivatives(dtype, high):
    d, u = map(jnp.asarray, _inputs(dtype, high))
    tol = 3e-5 if d.dtype == np.float32 else 2e-12
    with stx.use_backend("jax"):
        actual = jax.jit(jax.grad(_logdet, (0, 1)))(d, u)
        expected = jax.grad(_dense, (0, 1))(d, u)
        for got, want in zip(actual, expected, strict=True):
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
        args = (d, u), (jnp.cos(d), jnp.sin(u))
        np.testing.assert_allclose(
            jax.jvp(_logdet, *args)[1], jax.jvp(_dense, *args)[1], rtol=tol, atol=tol
        )


@pytest.mark.parametrize("high", [False, True])
def test_gram_curvature(high):
    d, u = map(jnp.asarray, _inputs(np.float64, high))

    def loss(x):
        return _logdet(x, u) ** 2

    def reference(x):
        return _dense(x, u) ** 2

    with stx.use_backend("jax"):
        expected = jax.hessian(reference)(d)
        actual = jax.jit(jax.jacfwd(jax.grad(loss)))(d)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
        step = jnp.cos(d)
        hvp = jax.jvp(jax.grad(loss), (d,), (step,))[1]
        np.testing.assert_allclose(hvp, expected @ step, rtol=1e-11, atol=1e-11)


def test_parallel_rows_do_not_displace_a_high_leverage_pivot():
    # Three larger rows share a single direction. Only the independent
    # first row has unit leverage to working precision. Cross a tile boundary.
    d = jnp.ones(1025).at[0].set(2.0**-55)
    u = jnp.zeros((1025, 3)).at[0, 0].set(1.0).at[1:4, 1].set(1e10)
    with stx.use_backend("jax"):
        diagonal, basis = jax.jit(jax.grad(_logdet, (0, 1)))(d, u)
    expected = jnp.ones_like(d).at[1:4].set(2 / 3)
    np.testing.assert_allclose(diagonal, expected, rtol=1e-12)
    np.testing.assert_allclose(basis[0], [2, 0, 0], rtol=1e-12)
    np.testing.assert_allclose(basis[1:4, 1], 2e-10 / 3, rtol=1e-12)


@pytest.mark.parametrize("bad", [-1.0, 0.0, np.inf, np.nan])
def test_failed_gram_and_recovery(bad):
    def result(d, u):
        return stx.results(stx.logdet(stx.diag(d, PD) + stx.low_rank(u)))

    def recovered(d, other, u):
        return stx.recover(result(d, u), result(other, u)).value

    good, u = map(jnp.asarray, _inputs(np.float64, False))
    d = good.at[0].set(bad)
    with stx.use_backend("jax"):
        assert int(result(d, u).status) == stx.Status.VIOLATED
        active = jax.grad(lambda x: result(x, u).value)(d)
        assert jnp.isnan(active).all()
        failed, fallback, shared = jax.jit(jax.grad(recovered, (0, 1, 2)))(d, good, u)
        expected = jax.jit(jax.grad(lambda x, y: result(x, y).value, (0, 1)))(good, u)
        np.testing.assert_array_equal(failed, jnp.zeros_like(d))
        np.testing.assert_array_equal(fallback, expected[0])
        np.testing.assert_array_equal(shared, expected[1])


def test_singular_update_without_a_diagonal_promise():
    with stx.use_backend("jax"):
        u = jnp.eye(8, 3)
        d = jnp.ones(8).at[-1].set(0.0)
        value = stx.results(stx.logabsdet(stx.diag(d) + stx.low_rank(u)))
        assert int(value.status) == stx.Status.UNRESOLVED
        assert jnp.isnan(value.value)


@pytest.mark.torch
@pytest.mark.parametrize("high", [False, True])
def test_torch_gram_derivatives(high):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        d, u = (torch.tensor(x, requires_grad=True) for x in _inputs(np.complex128, high))
        actual = torch.autograd.grad(_logdet(d, u), (d, u))
        dense = torch.linalg.slogdet(torch.diag(d) + u @ u.mH).logabsdet
        expected = torch.autograd.grad(dense, (d, u))
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=2e-12, atol=2e-12)


@pytest.fixture
def bordered_pivots(monkeypatch):
    from structax.calculus import second

    # JAX traces both branches. Record only the LU solves that actually run.
    pivots = []
    solve = second._bordered_gram_inverse

    def record(z, d, size, indices):
        jax.debug.callback(pivots.append, indices)
        return solve(z, d, size, indices)

    monkeypatch.setattr(second, "_bordered_gram_inverse", record)
    return pivots


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gp_reuse_across_signal_levels(dtype, bordered_pivots):
    rank, repeats = 20, 2048
    basis = np.tile(np.eye(rank, dtype=dtype), (repeats, 1))
    d = jnp.ones(len(basis), dtype=dtype)
    tol = 2e-5 if dtype == np.float32 else 2e-12
    with stx.use_backend("jax"):
        grad = jax.jit(jax.grad(_logdet, (0, 1)))
        for signal in (0.01, 0.1, 1.0, 10.0):
            u = basis * dtype(np.sqrt(signal))
            diagonal, action = grad(d, jnp.asarray(u))
            # UᴴU = repeats * signal * I. Each row has leverage < 1/repeats.
            scale = 1 / (1 + repeats * signal)
            np.testing.assert_allclose(diagonal, 1 - signal * scale, rtol=tol)
            np.testing.assert_allclose(action, 2 * scale * u, rtol=tol)
            jax.effects_barrier()
            assert not bordered_pivots

        # Even with small leverages, a badly conditioned capacitance must
        # take the bordered branch. Keep the same shape and compiled gradient.
        u = basis.copy()
        u[:, 0] *= 1e5
        jax.block_until_ready(grad(d, jnp.asarray(u)))
        jax.effects_barrier()
        assert len(bordered_pivots) == 1


def test_high_leverage_pivots_follow_diagonal_order(bordered_pivots):
    d = jnp.ones(9).at[:3].set(jnp.array([1.0, 4.0, 2.0]) * 2**-56)
    u = jnp.eye(9, 3)
    with stx.use_backend("jax"):
        actual = jax.jit(jax.grad(_logdet, (0, 1)))(d, u)
        expected = jax.grad(_dense, (0, 1))(d, u)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=2e-12, atol=2e-12)
        jax.effects_barrier()
        np.testing.assert_array_equal(bordered_pivots, [[0, 2, 1]])


def test_border_with_a_large_unselected_gram():
    # Four tiny pivots but only three border slots. The repeated direction
    # leaves a term of order 1/t in the unscaled LU, hiding a unit pivot.
    t = 2.0**-64
    d = jnp.ones(9).at[:4].set(t)
    u = jnp.eye(9, 3).at[3, 2].set(1.0)
    with stx.use_backend("jax"):
        diagonal, action = jax.jit(jax.grad(_logdet, (0, 1)))(d, u)
    expected = jnp.ones_like(d).at[2:4].set((1 + t) / (t * (2 + t)))
    np.testing.assert_allclose(diagonal, expected, rtol=2e-12)
    np.testing.assert_allclose(action, 2 * u / jnp.array([1 + t, 1 + t, 2 + t]), rtol=2e-12)


def test_nearly_equal_columns_keep_the_difference_in_the_basis_gradient():
    # In sum/difference coordinates the first two eigenvalues are known
    # exactly. Subtracting the columns after the solve loses the small mode.
    t, delta = 2.0**-38, 2.0**-35
    d = jnp.ones(9).at[:2].set(t)
    block = jnp.array([[1 + delta, 1 - delta], [1 - delta, 1 + delta]])
    u = jnp.eye(9, 3).at[:2, :2].set(block)
    with stx.use_backend("jax"):
        diagonal, action = jax.jit(jax.grad(_logdet, (0, 1)))(d, u)
    common, difference = 1 / (4 + t), 1 / (t + 4 * delta**2)
    np.testing.assert_allclose(diagonal[:2], (common + difference) / 2, rtol=2e-12)
    expected = 2 * (common + delta * difference * np.array([[1, -1], [-1, 1]]))
    np.testing.assert_allclose(action[:2, :2], expected, rtol=2e-12)


def _batch(mixed):
    d, u = _inputs(np.float64, False)
    other_d, other_u = _inputs(np.float64, mixed)
    return jnp.stack((d, other_d)), jnp.stack((u, other_u))


def test_gp_vmap_skips_bordered_qr_for_an_entirely_safe_batch(monkeypatch):
    from structax.calculus import second

    calls = []
    border = second._border_rows

    def observe(d, u, unit):
        # A Python side effect would only record tracing of the QR branch.
        jax.debug.callback(calls.append, d)
        return border(d, u, unit)

    monkeypatch.setattr(second, "_border_rows", observe)
    with stx.use_backend("jax"):
        evaluate = jax.jit(jax.vmap(jax.value_and_grad(_logdet, (0, 1))))
        reference = jax.vmap(jax.value_and_grad(_dense, (0, 1)))
        for mixed in (False, True):
            args = _batch(mixed)
            actual, expected = evaluate(*args), reference(*args)
            for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                np.testing.assert_allclose(got, want, rtol=2e-12, atol=2e-12)
            jax.effects_barrier()
            assert bool(calls) == mixed


def test_gp_eager_grad_does_not_trace_an_inactive_border(monkeypatch):
    from structax.calculus import second

    traces = []
    border = second._border_rows

    def observe(d, u, unit):
        traces.append(True)
        return border(d, u, unit)

    monkeypatch.setattr(second, "_border_rows", observe)
    with stx.use_backend("jax"):
        grad = jax.grad(_logdet, (0, 1))
        for high in (False, False, True):
            args = tuple(map(jnp.asarray, _inputs(np.float64, high)))
            expected = jax.grad(_dense, (0, 1))(*args)
            for got, want in zip(grad(*args), expected, strict=True):
                np.testing.assert_allclose(got, want, rtol=2e-12, atol=2e-12)
            assert bool(traces) == high


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_gp_batched_curvature(jacobian):
    with stx.use_backend("jax"):
        hessian = jax.jit(jax.vmap(jacobian(jax.grad(_logdet))))
        for mixed in (False, True):
            args = _batch(mixed)
            expected = jax.vmap(jax.hessian(_dense))(*args)
            np.testing.assert_allclose(hessian(*args), expected, rtol=2e-11, atol=2e-11)


def test_gp_batched_failure_and_shared_recovery():
    def result(d, u):
        return stx.results(stx.logdet(stx.diag(d, PD) + stx.low_rank(u)), limits=LIMITS)

    def loss(d, u):
        return result(d, u).value

    def recovered(d, fallback, u):
        return stx.recover(result(d, u), result(fallback, u)).value

    good, u = _batch(True)
    good, u = jnp.tile(good, (2, 1)), jnp.tile(u, (2, 1, 1))
    d = good.at[2:, 0].set(-1.0)
    with stx.use_backend("jax"):
        active = jax.jit(jax.vmap(jax.grad(loss, (0, 1))))
        for bar in active(d, u):
            assert jnp.isfinite(bar[:2]).all()
            assert jnp.isnan(bar[2:]).all()
        primary, backup, shared = jax.jit(jax.vmap(jax.grad(recovered, (0, 1, 2))))(d, good, u)
        diagonal, basis = active(good, u)
        np.testing.assert_array_equal(primary, diagonal.at[2:].set(0))
        np.testing.assert_array_equal(backup, diagonal.at[:2].set(0))
        np.testing.assert_array_equal(shared, basis)


def test_gp_vmap_keeps_qr_out_of_the_entry_computation():
    # XLA can hoist both QRs while leaving a debug callback in the loop.
    # Inspect the optimized executable without instrumentation as well.
    with stx.use_backend("jax"):
        evaluate = jax.jit(jax.vmap(jax.value_and_grad(_logdet, (0, 1))))
        hlo = evaluate.lower(*_batch(False)).compile().as_text()
    entry = next(block for block in hlo.split("\n\n") if block.startswith("ENTRY"))
    assert "geqrf" in hlo
    assert "geqrf" not in entry
