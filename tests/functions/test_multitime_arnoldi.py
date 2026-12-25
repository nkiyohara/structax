"""Shared, matrix-free Arnoldi actions against independent dense series."""

from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as la
from support.arrays import to_host_array

import structax as stx
from structax.functions.matrix_functions import exp_action
from structax.planner.share import uses

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


def _reference(a, b, k, t):
    if not k:
        return la.expm(t * a) @ b
    term = b / factorial(k)
    value = term.copy()
    for j in range(1, 48):
        term = (t / (k + j)) * (a @ term)
        value += term
    return value


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("verify", [False, True])
def test_time_order(dtype, verify):
    a = np.array([[0.1, 0.7, 0.3], [-0.1, 0.2, 0.4], [0, 0.2, -0.3]])
    b = np.array([0.3, -0.5, 1.0])
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 0.4j * a.T
        b = b + 0.2j * b[::-1]
    times = (0.7, -0.3, 0.0, 0.7)
    with stx.use_backend("numpy"):
        op, rhs = stx.dense(a.astype(dtype)), b.astype(dtype)
        queries = exp_action(op, rhs, times=times, steps=3)
        queries += stx.linalg.phi_actions(
            op, rhs, order=3, times=times, method=stx.methods.ArnoldiFunction(num_steps=3)
        )
        results = stx.results(queries, limits=LIMITS, verify_residuals=verify)
    tol = 2e-6 if np.finfo(dtype).eps > 1e-10 else 2e-13
    for i, result in enumerate(results):
        assert result.status == stx.Status.OK
        assert result.value.dtype == dtype
        expected = _reference(a, b, 0 if i < len(times) else 3, times[i % len(times)])
        for part in (np.real, np.imag):
            np.testing.assert_allclose(part(result.value), part(expected), atol=tol, rtol=tol)


def test_independent_columns(backend):
    a = stx.dense(backend.array(np.array([[0.0, 1.0], [0.0, 0.0]])))
    b = backend.array(np.eye(2))
    queries = exp_action(a, b, times=(1.0,), steps=1)
    queries += stx.linalg.phi_actions(
        a, b, order=2, times=(0.0, 1.0), method=stx.methods.ArnoldiFunction(num_steps=1)
    )
    exponential, zero, phi = stx.results(queries, limits=LIMITS)
    np.testing.assert_array_equal(to_host_array(zero.unwrap()), np.eye(2) / 2)
    for result, factor in ((exponential, 1.0), (phi, 0.5)):
        np.testing.assert_array_equal(
            to_host_array(result.status), [stx.Status.OK, stx.Status.NOT_CONVERGED]
        )
        values = to_host_array(result.value)
        np.testing.assert_array_equal(values[:, 0], [factor, 0.0])
        assert np.isnan(values[:, 1]).all()


def test_priced_sharing():
    with stx.use_backend("numpy"):
        n = 32
        data = np.ones(n - 1, np.float32)
        a = stx.banded((data,), (1,))
        b = np.eye(n, dtype=np.float32)[:, 2]
        times = (0.25, -0.5, 1.0)
        queries = exp_action(a, b, times=times, steps=3)
        queries += stx.linalg.phi_actions(
            a, b, order=2, times=times, method=stx.methods.ArnoldiFunction(num_steps=3)
        )
        shared = stx.plan(queries, limits=LIMITS)
        assert str(shared.program()).count("arnoldi_projection") == 1
        assert sum(u.operation == "arnoldi_projection" for u in uses(shared._assembled)) == 1
        assert all(out.shape != (n, n) for ins in shared._program.body for out in ins.outputs)
        assert all(r.ok for r in shared.results(queries))
        distinct = tuple(
            stx.linalg.phi_actions(
                a, b.copy(), order=k, times=(t,), method=stx.methods.ArnoldiFunction(num_steps=3)
            )[0]
            for k in (0, 2)
            for t in times
        )
        separate = stx.plan(distinct, limits=LIMITS)
        assert str(separate.program()).count("arnoldi_projection") == 6
        work = shared.cost().total
        assert int(work.flops) < int(separate.cost().total.flops)
        assert int(work.stored_entries) < int(separate.cost().total.stored_entries)
        with pytest.raises(stx.PlanningError):
            stx.plan(queries, limits=stx.Limits(max_stored_entries=int(work.stored_entries) - 1))
        other = stx.banded((data.copy(),), (1,))
        mixed = queries + exp_action(other, b, times=times, steps=3)
        mixed += exp_action(a, b, times=times, steps=2)
        mixed += exp_action(a, b.astype(np.float64), times=times, steps=3)
        assert str(stx.plan(mixed, limits=LIMITS).program()).count("arnoldi_projection") == 4


def test_breakdown_and_local_failures():
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        a = stx.dense(np.array([[2.0, 1.0], [0.0, 3.0]]))
        b = np.eye(2)[:, 0]
        times = (0.25, 1000.0, 0.0, np.nan, -0.125, np.inf)
        results = stx.results(exp_action(a, b, times=times, steps=1), limits=LIMITS)
        for t, r in zip(times, results, strict=True):
            if np.isfinite(t) and t < 1:
                assert r.ok
                np.testing.assert_allclose(r.value, np.exp(2 * t) * b)
            else:
                assert not r.ok
                assert np.isnan(r.value).all()
        for op, rhs in ((a, np.zeros(2)), (stx.dense(np.zeros((2, 2))), np.ones(2))):
            q = stx.linalg.phi_actions(
                op, rhs, order=2, times=(0.25,), method=stx.methods.ArnoldiFunction(num_steps=1)
            )
            (result,) = stx.results(q, limits=LIMITS)
            assert result.ok
            np.testing.assert_allclose(result.value, rhs / 2)
        q = stx.linalg.phi_actions(
            a, np.ones(2), order=2, times=(0, 1), method=stx.methods.ArnoldiFunction(num_steps=1)
        )
        zero, missed = stx.results(q, limits=LIMITS)
        np.testing.assert_array_equal(zero.unwrap(), np.full(2, 0.5))
        assert missed.status == stx.Status.NOT_CONVERGED
        assert np.isnan(missed.value).all()


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_scaled_nilpotent(scale):
    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[0.0, scale], [0.0, 0.0]]))
        b = np.array([0.0, 1.0])
        q = exp_action(a, b, steps=2, times=(1 / scale,))
        (r,) = stx.results(q, limits=LIMITS)
        np.testing.assert_allclose(r.unwrap(), [1.0, 1.0])


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", ["generic", "phi", "bad_time"])
def test_failed_ad_lanes(compiled, kind):
    def evaluate(x, b):
        a = stx.dense(x)
        if kind == "generic":
            q = stx.apply(stx.expm(a), b, method=stx.methods.ArnoldiFunction(num_steps=1))
        else:
            t = np.inf if kind == "bad_time" else 0.5
            q = stx.linalg.phi_actions(
                a, b, order=1, times=(t,), method=stx.methods.ArnoldiFunction(num_steps=1)
            )[0]
        return stx.compute(q, limits=LIMITS)

    def derivatives(x, b):
        primal, tangent = jax.jvp(evaluate, (x, b), (jnp.zeros_like(x), jnp.zeros_like(b)))
        _, back = jax.vjp(evaluate, x, b)
        return primal, tangent, *back(jnp.ones_like(b))

    run = jax.vmap(derivatives)
    if compiled:
        run = jax.jit(run)
    a = jnp.array([[0.2, 1.0], [0.0, -0.1]])
    matrices = jnp.stack([a, a, a.at[0, 0].set(jnp.inf), a])
    rhs = jnp.array([[1.0, 0], [0, 1.0], [1.0, 0], [jnp.nan, 1.0]])
    for result in run(matrices, rhs):
        if kind == "bad_time":
            assert np.isnan(result).all()
        else:
            assert np.isfinite(result[0]).all()
            assert np.isnan(result[1:]).all()


def test_complex_projected_derivative():
    a = jnp.array([[0.1j, 0.5], [0.2, -0.3j]])
    b = jnp.array([0.3j, 1.0])
    e, db = a.T / 3, b[::-1] / 4

    def action(x, y):
        queries = stx.linalg.phi_actions(
            stx.dense(x),
            y,
            order=2,
            times=(0.7, np.inf),
            method=stx.methods.ArnoldiFunction(num_steps=2),
        )
        return stx.compute(queries, limits=LIMITS)[0]

    _, tangent = jax.jit(lambda x, y: jax.jvp(action, (x, y), (e, db)))(a, b)
    h = 1e-5
    plus, minus = (
        _reference(np.asarray(a + s * e), np.asarray(b + s * db), 2, 0.7) for s in (h, -h)
    )
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * h), atol=1e-10)
    ga, gb = jax.jit(jax.grad(lambda x, y: jnp.real(action(x, y).sum()), (0, 1)))(a, b)
    pairing = jnp.real((ga * e).sum() + (gb * db).sum())
    np.testing.assert_allclose(pairing, jnp.real(tangent.sum()), atol=1e-12)


@pytest.mark.parametrize("case", ["eigenvector", "two_modes", "invariant_block", "singular"])
def test_numerical_breakdown(backend, case):
    rng = np.random.default_rng(42)
    n = 6
    matrix = rng.normal(size=(n, n)) / n
    if case == "eigenvector":
        matrix += matrix.T
        b = np.linalg.eigh(matrix)[1][:, -1]
    elif case == "two_modes":
        matrix = np.diag(np.linspace(0.1, 0.9, n))
        b = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    elif case == "invariant_block":
        u = la.qr(matrix)[0]
        block = np.array([[0.1, 0.0, 0.3], [1.0, -0.2, 0.0], [0.0, 0.8, 0.5]])
        matrix = u @ la.block_diag(block, np.eye(n - 3)) @ u.T
        b = u[:, 0]
    else:
        matrix[:, :3] = 0
        b = rng.normal(size=n)

    a, rhs = stx.dense(backend.array(matrix)), backend.array(b)
    steps = n if case == "singular" else 4
    queries = (stx.apply(stx.expm(a), rhs, method=stx.methods.ArnoldiFunction(num_steps=steps)),)
    queries += exp_action(a, rhs, times=(0.75,), steps=steps)
    queries += stx.linalg.phi_actions(
        a, rhs, order=2, times=(-0.5,), method=stx.methods.ArnoldiFunction(num_steps=steps)
    )
    results = stx.results(queries, limits=LIMITS)
    assert all(r.ok for r in results), results
    for r, (k, t) in zip(results, [(0, 1.0), (0, 0.75), (2, -0.5)], strict=True):
        np.testing.assert_allclose(
            to_host_array(r.value), _reference(matrix, b, k, t), rtol=2e-12, atol=2e-13
        )


@pytest.mark.parametrize("n", [3, 6])
@pytest.mark.parametrize("full", [False, True])
def test_delayed_amplification(backend, n, full):
    # A tiny first link hides a large return to e1 beyond the second step.
    # Evaluate the reference in coordinates where every link is O(1).
    balanced = np.diag(np.ones(n - 1), -1)
    balanced[0, 0], balanced[0, -1] = 1, 10
    scale = np.full(n, 1e-18)
    scale[0] = 1
    matrix = scale[:, None] * balanced / scale[None, :]
    b = np.eye(n)[:, 0]
    a, rhs = stx.dense(backend.array(matrix)), backend.array(b)
    steps = n if full else 2
    times = (1.0, 0.5)
    queries = exp_action(a, rhs, times=times, steps=steps)
    queries += stx.linalg.phi_actions(
        a, rhs, order=2, times=times, method=stx.methods.ArnoldiFunction(num_steps=steps)
    )
    results = stx.results(queries, limits=LIMITS)
    for result, (k, time) in zip(results, [(0, 1.0), (0, 0.5), (2, 1.0), (2, 0.5)], strict=True):
        if full:
            assert result.ok
            expected = scale * _reference(balanced, b, k, time)
            np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-12)
        else:
            assert result.status == stx.Status.NOT_CONVERGED
            assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.parametrize(
    "function",
    [
        stx.linalg.cosm,
        stx.linalg.sinm,
        stx.linalg.coshm,
        stx.linalg.sinhm,
        stx.linalg.sqrtm,
        stx.linalg.logm,
    ],
)
def test_generic_delayed_amplification(function):
    with stx.use_backend("numpy"):
        matrix = np.array([[1.0, 0, 1e19], [1e-18, 0, 0], [0, 1.0, 0]])
        if function not in (stx.linalg.cosm, stx.linalg.sinm):
            matrix += 20 * np.eye(3)
        query = stx.apply(
            function(stx.dense(matrix)),
            np.eye(3)[:, 0],
            method=stx.methods.ArnoldiFunction(num_steps=2),
        )
        result = stx.results(query, limits=LIMITS)
        assert result.status == stx.Status.NOT_CONVERGED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize(
    "function", [stx.linalg.cosm, stx.linalg.sinm, stx.linalg.coshm, stx.linalg.sinhm]
)
def test_bounded_small_link(function):
    # With no large return entry the exponential bound permits this projection.
    with stx.use_backend("numpy"):
        matrix = np.array([[2.0, 0, 0], [1e-18, 1, 0], [0, 1, 3]])
        b = np.eye(3)[:, 0]
        query = stx.apply(
            function(stx.dense(matrix)), b, method=stx.methods.ArnoldiFunction(num_steps=2)
        )
        result = stx.results(query, limits=LIMITS)
        expected = getattr(la, function.name)(matrix) @ b
        np.testing.assert_allclose(result.unwrap(), expected, atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize(
    "case,scale", [("diagonal", 100), ("skew", 10), ("skew", 12), ("skew", 100), ("laplacian", 1e6)]
)
def test_normal_projection(backend, case, scale):
    rng = np.random.default_rng(0)
    n = 40 if case == "laplacian" else 20
    dtype = np.float64 if case == "laplacian" else np.float32
    if case == "laplacian":
        difference = np.diff(np.eye(n), axis=0)
        matrix = -difference.T @ difference
    elif case == "diagonal":
        matrix = -np.diag(np.linspace(0, 1, n))
    else:
        matrix = rng.normal(size=(n, n))
        matrix -= matrix.T
    matrix = (matrix * (scale / la.norm(matrix, 2))).astype(dtype)
    b = rng.normal(size=n).astype(dtype)
    a, rhs = stx.dense(backend.array(matrix)), backend.array(b)
    queries = exp_action(a, rhs, times=(1.0,), steps=n)
    queries += stx.linalg.phi_actions(
        a, rhs, order=1, times=(1.0,), method=stx.methods.ArnoldiFunction(num_steps=n)
    )
    results = stx.results(queries, limits=LIMITS)
    assert all(result.ok for result in results), results
    # The extra column gives φ₁(A)b without inverting the singular Laplacian.
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n], augmented[:n, n] = matrix, b
    reference = la.expm(augmented)
    targets = (reference[:n, :n] @ b.astype(np.float64), reference[:n, n])
    for result, expected in zip(results, targets, strict=True):
        tol = 2e-9 if dtype == np.float64 else 1e-4
        assert la.norm(to_host_array(result.value) - expected) <= tol * la.norm(expected)


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("dtype,scale", [(np.float32, 1e4), (np.float32, 2e5), (np.float64, 4e13)])
def test_large_skew_phase_error(backend, dtype, scale):
    # A full normal projection still has to resolve the phase of the rotation.
    a = backend.array(np.array([[0, scale], [-scale, 0]], dtype=dtype))
    b = backend.array(np.array([1, 0], dtype=dtype))

    def query(x, y):
        return exp_action(stx.dense(x), y, times=(1.0,), steps=2)[0]

    result = stx.results(query(a, b), limits=LIMITS)
    assert result.status == stx.Status.NOT_CONVERGED
    assert result.diagnostics.error_indicator > 0
    assert np.isnan(to_host_array(result.value)).all()
    if backend.name == "jax":

        def loss(x, y):
            return stx.compute(query(x, y), limits=LIMITS).sum()

        for gradient in jax.jit(jax.grad(loss, argnums=(0, 1)))(a, b):
            assert np.isnan(gradient).all()


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("dtype,scale", [(np.float32, 100), (np.float64, 1e3), (np.float64, 1e6)])
def test_stiff_breakdown(backend, dtype, scale):
    diagonal = np.repeat([-scale, -1.0, 0.0], 10).astype(dtype)
    b = np.random.default_rng(42).normal(size=30).astype(dtype)
    a, rhs = stx.dense(backend.array(np.diag(diagonal))), backend.array(b)
    queries = (stx.apply(stx.expm(a), rhs, method=stx.methods.ArnoldiFunction(num_steps=10)),)
    queries += exp_action(a, rhs, times=(1.0,), steps=10)
    queries += stx.linalg.phi_actions(
        a, rhs, order=1, times=(1.0,), method=stx.methods.ArnoldiFunction(num_steps=10)
    )
    results = stx.results(queries, limits=LIMITS)
    assert all(result.ok for result in results), results
    x = diagonal.astype(np.float64)
    phi = np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0)
    for result, weights in zip(results, (np.exp(x), np.exp(x), phi), strict=True):
        tol = 2e-9 if dtype == np.float64 else 3e-5
        assert la.norm(to_host_array(result.value) - weights * b) <= tol * la.norm(weights * b)


def _ill_conditioned(r):
    return np.array([[0, r, 0], [1 / r, 0, 0], [0, 0, -0.5]]), np.array([1.0, 0.3, 1.0])


def _timed_query(a, b, order, times):
    if order:
        return stx.linalg.phi_actions(
            stx.dense(a),
            b,
            order=order,
            times=times,
            method=stx.methods.ArnoldiFunction(num_steps=3),
        )
    return exp_action(stx.dense(a), b, times=times, steps=3)


@pytest.mark.parametrize("r", [1e8, 1e9])
@pytest.mark.parametrize("order", [0, 1, 2])
def test_projected_growth(backend, r, order):
    matrix, b = _ill_conditioned(r)
    a, rhs = backend.array(matrix), backend.array(b)
    long, short = stx.results(_timed_query(a, rhs, order, (1.0, 1 / r)), limits=LIMITS)
    assert long.status == stx.Status.NOT_CONVERGED
    assert np.isnan(to_host_array(long.value)).all()
    expected = _reference(matrix, b, order, 1 / r)
    np.testing.assert_allclose(to_host_array(short.unwrap()), expected, rtol=1e-12)


def test_projected_growth_norm_overflow():
    # Each output entry fits in float64, but the Euclidean norm does not.
    with stx.use_backend("numpy"), np.errstate(over="ignore"):
        a = stx.dense(np.eye(2) / 2)
        query = exp_action(a, np.full(2, 8e307), times=(1.0,), steps=2)
        (result,) = stx.results(query, limits=LIMITS)
        assert result.status == stx.Status.NOT_CONVERGED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("order", [0, 1, 2])
def test_projected_growth_jax_gradients(order):
    def loss(x, y):
        return stx.compute(_timed_query(x, y, order, (1.0,))[0], limits=LIMITS).sum()

    matrices, vectors = zip(*(_ill_conditioned(r) for r in (1e8, 1e9)), strict=True)
    run = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1))))
    for gradient in run(jnp.asarray(matrices), jnp.asarray(vectors)):
        assert np.isnan(gradient).all()


@pytest.mark.torch
@pytest.mark.parametrize("order", [0, 1, 2])
def test_projected_growth_torch_gradients(order):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        for r in (1e8, 1e9):
            a, b = (torch.tensor(x, requires_grad=True) for x in _ill_conditioned(r))
            value = stx.compute(_timed_query(a, b, order, (1.0,))[0], limits=LIMITS)
            for gradient in torch.autograd.grad(value.sum(), (a, b)):
                assert torch.isnan(gradient).all()


@pytest.mark.parametrize("n", [6, 20])
def test_eigenvector_full_gradients(n):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(n, n)) / n
    a += a.T
    b = np.linalg.eigh(a)[1][:, -1]

    def loss(x, y):
        query = exp_action(stx.dense(x), y, times=(1.0,), steps=len(b))[0]
        return stx.compute(query, limits=LIMITS).sum()

    ga, gb = jax.grad(loss, argnums=(0, 1))(jnp.asarray(a), jnp.asarray(b))
    expected = la.expm_frechet(a.T, np.outer(np.ones_like(b), b), compute_expm=False)
    np.testing.assert_allclose(ga, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(gb, la.expm(a.T) @ np.ones_like(b), rtol=1e-12, atol=1e-13)


def test_spectral_cutoff_remains_padded():
    with stx.use_backend("numpy"):
        matrix = np.array([[1.0, 0, 1e19], [1e-18, 0, 0], [0, 1.0, 0]])
        b = np.eye(3)[:, 0]
        query = stx.linalg.krylov_projection(
            stx.dense(matrix), b, method=stx.methods.Arnoldi(num_steps=3)
        )
        q, h, residual, active = stx.compute(query, limits=LIMITS, errors="raise")
        np.testing.assert_array_equal(active, [True, False, False])
        np.testing.assert_array_equal(q, np.diag(b))
        np.testing.assert_array_equal(h, np.diag(b))
        np.testing.assert_array_equal(residual, [0, 1e-18, 0])


def test_early_relative_cutoff_is_not_happy_breakdown():
    with stx.use_backend("numpy"):
        a = stx.dense(np.array([[1.0, 1e18, 0.0], [1e-18, 1.0, 0.0], [0, 0, 0]]))
        q = exp_action(a, np.eye(3)[:, 0], times=(1.0,), steps=2)
        (r,) = stx.results(q, limits=LIMITS)
        assert r.status == stx.Status.NOT_CONVERGED
        assert np.isnan(r.value).all()


@pytest.mark.parametrize("scale", [1e-170, 1e170])
def test_scaled_cutoff_amplification(scale):
    # The same tA must give the same decision even when A @ tail would
    # underflow or overflow. The much shorter time is safe on this basis.
    with stx.use_backend("numpy"):
        a = stx.dense(scale * np.array([[1.0, 1e18, 0.0], [1e-18, 1.0, 0.0], [0, 0, 0]]))
        b = np.eye(3)[:, 0]
        times = (1 / scale, 1e-6 / scale)
        queries = exp_action(a, b, times=times, steps=2)
        queries += stx.linalg.phi_actions(
            a, b, order=2, times=times, method=stx.methods.ArnoldiFunction(num_steps=2)
        )
        long_exp, short_exp, long_phi, short_phi = stx.results(queries, limits=LIMITS)
        for r in (long_exp, long_phi):
            assert r.status == stx.Status.NOT_CONVERGED
            assert np.isnan(r.value).all()
        assert short_exp.ok and short_phi.ok


def test_restart_boundary():
    with pytest.raises(TypeError):
        stx.methods.ArnoldiFunction(num_steps=2, num_cycles=2)


def test_successive_projection_is_time_local():
    # After two steps the successive projections agree within tolerance only
    # for the short time. The missing third coordinate matters at t=1.
    a = jnp.diag(jnp.ones(2), -1)
    b = jnp.array([1.0, 0, 0])

    def run(x):
        queries = exp_action(
            stx.dense(x),
            b,
            times=(1e-6, 1.0),
            method=stx.methods.ArnoldiFunction(num_steps=2, rtol=1e-5),
        )
        short, long = stx.results(queries, limits=LIMITS)
        return short.value, short.status, long.value, long.status

    values, statuses, missed, failures = jax.jit(jax.vmap(run))(jnp.stack((a, a * 0)))
    np.testing.assert_allclose(values[0], np.array([1.0, 1e-6, 0.0]), atol=1e-15)
    np.testing.assert_array_equal(statuses, [stx.Status.OK] * 2)
    np.testing.assert_array_equal(failures, [stx.Status.NOT_CONVERGED, stx.Status.OK])
    assert np.isnan(missed[0]).all()
    np.testing.assert_array_equal(missed[1], b)


def test_zero_time_derivative_off_subspace():
    def run(a, b):
        return stx.compute(
            stx.linalg.phi_actions(
                stx.dense(a),
                b,
                order=2,
                times=(0,),
                method=stx.methods.ArnoldiFunction(num_steps=1),
            )[0]
        )

    a = jnp.eye(2)
    b = jnp.zeros(2)
    db = jnp.array([1.0, 2.0])
    _, change = jax.jvp(run, (a, b), (a, db))
    np.testing.assert_array_equal(change, db / 2)
    ga, gb = jax.vjp(run, a, b)[1](db)
    np.testing.assert_array_equal(ga, jnp.zeros_like(a))
    np.testing.assert_array_equal(gb, db / 2)
