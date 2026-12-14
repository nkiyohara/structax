"""Block elimination, boundary scans, and mathematical solve derivatives."""

import importlib
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, use_backend
from structax.ir import Region

ss = importlib.import_module("structax.structures._semiseparable")

scans_backend = importlib.import_module("structax.backends.scans")

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)


def entries(n=7, rank=2, dtype=np.float64, transition="diagonal"):
    rng = np.random.default_rng(421)

    def array(shape):
        x = rng.normal(size=shape)
        if np.dtype(dtype).kind == "c":
            x = x + 0.3j * rng.normal(size=shape)
        return x.astype(dtype)

    d = (2 + array((n,)) / 10).astype(dtype)
    u, v = (array((n, rank)) / 8 for _ in range(2))
    shape = (max(0, n - 1), rank)
    if transition == "matrix":
        shape += (rank,)
    a = None if transition == "identity" else array(shape) / 4
    return d, u, v, a, array((n, 2))


def dense(d, u, v, a, xp=np, lower=True):
    n = len(d)
    columns = []
    for j in range(n):
        column = [d[i] * 0 for i in range(n)]
        column[j] = d[j]
        state = v[j]
        for i in range(j + 1, n) if lower else range(j - 1, -1, -1):
            if a is not None:
                step = a[i - 1 if lower else i]
                state = step @ state if a.ndim == 3 else step * state
            column[i] = u[i] @ state
        columns.append(xp.stack(column))
    return xp.stack(columns, axis=1) if n else xp.zeros((0, 0), dtype=d.dtype)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transition", ["identity", "diagonal", "matrix"])
@pytest.mark.parametrize("lower", [True, False])
def test_numpy_all_orientations_and_tail(dtype, transition, lower):
    tolerance = 64 * np.finfo(dtype).eps
    with use_backend("numpy"):
        for n in (6, 7):
            d, u, v, a, rhs = entries(n=n, dtype=dtype, transition=transition)
            op = stx.state_space.semiseparable_triangular(d, u, v, a, lower=lower, chunk_size=3)
            matrix = dense(d, u, v, a, lower=lower)
            for leaf, reference in zip(
                (op, op.T, op.H, op.conj()),
                (matrix, matrix.T, matrix.conj().T, matrix.conj()),
                strict=True,
            ):
                for b in (rhs[:, 0], rhs):
                    result = stx.results(stx.solve(leaf, b), limits=stx.Limits(max_dense_entries=0))
                    serial = stx.results(stx.solve(replace(leaf, chunk_size=None), b))
                    assert result.ok and serial.ok
                    assert isinstance(result.value, np.ndarray)
                    assert_close(
                        result.value, np.linalg.solve(reference, b), rtol=tolerance, atol=tolerance
                    )
                    assert_close(result.value, serial.value, rtol=tolerance, atol=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize("n,rank", [(0, 2), (1, 2), (2, 2), (7, 0)])
@pytest.mark.parametrize("transition", ["identity", "diagonal", "matrix"])
def test_edge_sizes_and_empty_columns(n, rank, transition):
    tolerance = 64 * np.finfo(np.float64).eps
    d, u, v, a, rhs = entries(n, rank, transition=transition)
    op = stx.state_space.semiseparable_triangular(d, u, v, a, chunk_size=2)
    matrix = dense(d, u, v, a)
    for b in (rhs[:, 0], rhs, rhs[:, :0]):
        for leaf, reference in zip(
            (op, op.T, op.H, op.conj()),
            (matrix, matrix.T, matrix.conj().T, matrix.conj()),
            strict=True,
        ):
            result = stx.results(stx.solve(leaf, jnp.asarray(b)))
            assert result.ok
            assert_close(
                result.value, np.linalg.solve(reference, b), rtol=tolerance, atol=tolerance
            )


@pytest.mark.slow
@pytest.mark.parametrize("pivot", [0.0, np.inf, np.nan])
@pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
def test_bad_pivots(pivot, backend):
    convert = jnp.asarray if backend == "jax" else np.asarray
    if backend == "torch":
        convert = pytest.importorskip("torch").from_numpy
    with use_backend(backend):
        d, u, v, a, rhs = entries()
        d[3] = pivot
        op = stx.state_space.semiseparable_triangular(*map(convert, (d, u, v, a)), chunk_size=3)
        for checked in (False, True):
            result = stx.results(stx.solve(op, convert(rhs)), verify_residuals=checked)
            assert np.all(np.asarray(result.status) == stx.Status.UNRESOLVED)
            assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transition", ["identity", "diagonal", "matrix"])
def test_jax_parallel_and_sequential(dtype, transition, monkeypatch):
    tolerance = 64 * np.finfo(dtype).eps
    d, u, v, a, rhs = entries(dtype=dtype, transition=transition)
    op = stx.state_space.semiseparable_triangular(d, u, v, a, chunk_size=3)
    query = stx.solve(op.H, jnp.asarray(rhs))
    plan = stx.plan(query)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    serial = plan.results(query)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    result = jax.jit(lambda q: plan.results(q))(query)
    assert result.ok and serial.ok
    assert_close(
        result.value,
        np.linalg.solve(dense(d, u, v, a).conj().T, rhs),
        rtol=tolerance,
        atol=tolerance,
    )
    assert_close(result.value, serial.value, rtol=tolerance, atol=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize("transition", ["identity", "diagonal", "matrix"])
def test_jax_equation_derivatives(transition, monkeypatch):
    tolerance = 64 * np.finfo(np.float64).eps
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    d, u, v, a, b = entries(n=5, dtype=np.complex128, transition=transition)
    args = tuple(jnp.asarray(x) for x in (d, u, v, b, a) if x is not None)

    def structured(d, u, v, b, *steps):
        op = stx.state_space.semiseparable_triangular(
            d, u, v, steps[0] if steps else None, chunk_size=2
        )
        return stx.compute(stx.solve(op.H, b))

    def reference(d, u, v, b, *steps):
        matrix = dense(d, u, v, steps[0] if steps else None, xp=jnp)
        return jnp.linalg.solve(matrix.conj().T, b)

    dots = tuple(jnp.full_like(x, 0.03 + 0.01j) for x in args)
    for actual, expected in zip(
        jax.jvp(structured, args, dots), jax.jvp(reference, args, dots), strict=True
    ):
        assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert_close(jax.jit(structured)(*args), reference(*args), rtol=tolerance, atol=tolerance)
    batch = tuple(jnp.stack((x, x + delta)) for x, delta in zip(args, dots, strict=True))
    assert_close(
        jax.jit(jax.vmap(structured))(*batch),
        jax.vmap(reference)(*batch),
        rtol=tolerance,
        atol=tolerance,
    )
    for function in (structured, reference):
        gradient = jax.grad(
            lambda *xs: jnp.real(jnp.sum(function(*xs))), argnums=tuple(range(len(args)))
        )(*args)
        if function is structured:
            actual_gradient = gradient
        else:
            for actual, expected in zip(actual_gradient, gradient, strict=True):
                assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("transition", ["identity", "diagonal", "matrix"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_torch_equation_derivatives(transition, dtype):
    tolerance = 64 * np.finfo(dtype).eps
    torch = pytest.importorskip("torch")
    d, u, v, a, b = entries(n=5, transition=transition, dtype=dtype)
    args = tuple(torch.from_numpy(x).requires_grad_() for x in (d, u, v, b, a) if x is not None)

    def structured(d, u, v, b, *steps):
        op = stx.state_space.semiseparable_triangular(
            d, u, v, steps[0] if steps else None, chunk_size=2
        )
        return stx.compute(stx.solve(op.H, b))

    def reference(d, u, v, b, *steps):
        matrix = dense(d, u, v, steps[0] if steps else None, xp=torch)
        return torch.linalg.solve(matrix.conj().T, b)

    with use_backend("torch"):
        result, expected = structured(*args), reference(*args)
        assert_close(result.detach(), expected.detach(), rtol=tolerance, atol=tolerance)
        for actual, expected in zip(
            torch.autograd.grad(result.real.sum(), args),
            torch.autograd.grad(expected.real.sum(), args),
            strict=True,
        ):
            assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        direction = tuple(torch.full_like(x, 0.03) for x in args)
        for actual, expected in zip(
            torch.func.jvp(structured, args, direction),
            torch.func.jvp(reference, args, direction),
            strict=True,
        ):
            assert_close(actual.detach(), expected.detach(), rtol=tolerance, atol=tolerance)


def instructions(body):
    for ins in body:
        yield ins
        for arg in ins.inputs:
            if isinstance(arg, Region):
                yield from instructions(arg.body)


def test_block_cost_and_memory_limit():
    d, u, v, a, b = entries(n=17)
    op = stx.state_space.semiseparable_triangular(d, u, v, a, chunk_size=4)
    query = stx.solve(op, b)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0), verify_residuals=False)
    body = tuple(instructions(plan._program.body))
    (solve,) = (ins for ins in body if ins.op == "_semiseparable_block_solve")
    assert solve.inputs[0].shape == (5, 4, 4)
    assert int(solve.work.flops) == 5 * 4**2 * (2 + 2)
    assert all(tuple(value.shape) != (17, 17) for ins in body for value in ins.outputs)
    cost = stx.cost(query, limits=stx.Limits(max_dense_entries=0), verify_residuals=False)
    assert str(cost) == str(plan.cost())
    with pytest.raises(stx.PlanningError, match="stored_entries"):
        stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_stored_entries=1))


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_affine_range_failure_uses_sequential(scale, monkeypatch):
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    sequential = by_name("jax").kernels["_semiseparable_scan"]
    calls = []

    def fallback(*args):
        jax.debug.callback(lambda: calls.append(True))
        return sequential(*args)

    def step(state, source, transfer):
        return (transfer @ state + source, state), jnp.int32(0)

    state = jnp.zeros((1, 1))
    transfers = jnp.array([1, scale, scale, 0, 1], dtype=jnp.float64)[:, None, None]
    source = jnp.zeros((5, 1, 1))
    result = scans_backend.jax_affine_scan(
        fallback, step, state, source, transfers, block_sources=True, dense_transfers=True
    )
    jax.block_until_ready(result)
    expected = sequential(step, state, source, transfers)
    assert calls == [True]
    for actual, expected in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_boundary_scan_accepts_safe_noncommuting_transfers(dtype, monkeypatch):
    tolerance = 64 * np.finfo(dtype).eps
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    sequential = by_name("jax").kernels["_semiseparable_scan"]
    calls = []

    def fallback(*args):
        jax.debug.callback(lambda: calls.append(True))
        return sequential(*args)

    def step(state, source, transfer):
        return (transfer @ state + source, state), jnp.int32(0)

    transfers = jnp.array([[[0.5, 0.1], [0.2, 0.4]], [[0.2, -0.3], [0.1, 0.6]]] * 4, dtype=dtype)
    source = jnp.arange(32, dtype=jnp.float64).reshape(8, 2, 2).astype(dtype) / 10
    state = jnp.zeros((2, 2), dtype=dtype)
    result = scans_backend.jax_affine_scan(
        fallback, step, state, source, transfers, block_sources=True, dense_transfers=True
    )
    jax.block_until_ready(result)
    assert not calls
    expected = sequential(step, state, source, transfers)
    for actual, expected in zip(result[:2], expected[:2], strict=True):
        assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_local_overflow_falls_back_to_row_substitution(monkeypatch):
    tolerance = 64 * np.finfo(np.float64).eps
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    n = 7
    d = jnp.full(n, 1e-200)
    u = jnp.full((n, 1), 1e200)
    v = jnp.zeros((n, 1))
    op = stx.state_space.semiseparable_triangular(d, u, v, chunk_size=3)
    from structax.families.semiseparable.algorithms import _chunked

    _, valid = _chunked((u, v, None), d[:, None], 3, d)
    assert not valid
    result = jax.jit(lambda b: stx.results(stx.solve(op, b)))(d)
    assert result.ok
    assert_close(result.value, np.ones(n), rtol=tolerance, atol=tolerance)


def test_chunk_product_underflow_preserves_the_original_equation(monkeypatch):
    tolerance = 64 * np.finfo(np.float64).eps
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    n = 7
    d = jnp.ones(n)
    u = jnp.zeros((n, 1)).at[4, 0].set(1e200)
    v = jnp.zeros((n, 1)).at[2, 0].set(1e200)
    a = jnp.ones((n - 1, 1)).at[2:4, 0].set(1e-200)
    op = stx.state_space.semiseparable_triangular(d, u, v, a, chunk_size=3)
    expected = np.ones(n)
    expected[4] = 0
    for checked in (True, False):
        result = jax.jit(lambda b: stx.results(stx.solve(op, b), verify_residuals=checked))(
            jnp.ones(n)
        )
        assert result.ok
        assert_close(result.value, expected, rtol=tolerance, atol=tolerance)
    # The independent backward-error action must also use the original recurrence.
    assert_close(op.matvec(jnp.asarray(expected)), np.ones(n), rtol=tolerance, atol=tolerance)


def test_cancellation_in_boundary_states(monkeypatch):
    tolerance = 64 * np.finfo(np.float64).eps
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    n = 19
    # A rank-one representation of the lower triangular matrix of ones.
    op = stx.state_space.semiseparable_triangular(
        jnp.ones(n), jnp.ones((n, 1)), jnp.ones((n, 1)), chunk_size=3
    )
    rhs = jnp.full(n, 1e12).at[::2].add(0.125)
    result = jax.jit(lambda b: stx.results(stx.solve(op, b)))(rhs)
    sequential = stx.results(stx.solve(replace(op, chunk_size=None), rhs))
    expected = np.concatenate((np.asarray(rhs[:1]), np.diff(np.asarray(rhs))))
    assert result.ok and sequential.ok
    assert_close(result.value, expected, rtol=tolerance, atol=tolerance)
    assert_close(result.value, sequential.value, rtol=tolerance, atol=tolerance)


def test_rejected_nonfinite_trial_does_not_corrupt_equation_derivatives():
    d = jnp.ones(7)
    u = v = jnp.zeros((7, 1))
    a = jnp.full((6, 1), 1e200)

    def value(u, v):
        op = stx.state_space.semiseparable_triangular(d, u, v, a, chunk_size=3)
        return stx.compute(stx.solve(op, d))

    gradients = jax.jit(jax.grad(lambda u, v: value(u, v).sum(), argnums=(0, 1)))(u, v)
    for gradient in gradients:
        np.testing.assert_array_equal(gradient, np.zeros((7, 1)))
    primal, tangent = jax.jit(
        lambda u, v: jax.jvp(value, (u, v), (jnp.ones_like(u), jnp.zeros_like(v)))
    )(u, v)
    np.testing.assert_array_equal(primal, np.ones(7))
    np.testing.assert_array_equal(tangent, np.zeros(7))


@pytest.mark.parametrize(
    *representative_cases(
        ("lower", [True, False]),
        ("transition", ["identity", "diagonal", "matrix"]),
        ("dtype", DTYPES),
    )
)
def test_numpy_all_orientations_and_tail_smoke(dtype, transition, lower):
    test_numpy_all_orientations_and_tail(dtype, transition, lower)


@pytest.mark.parametrize(
    *representative_cases(
        ("transition", ["identity", "diagonal", "matrix"]),
        ("n,rank", [(0, 2), (1, 2), (2, 2), (7, 0)]),
    )
)
def test_edge_sizes_and_empty_columns_smoke(n, rank, transition):
    test_edge_sizes_and_empty_columns(n, rank, transition)


@pytest.mark.parametrize(
    *representative_cases(("transition", ["identity", "diagonal", "matrix"]), ("dtype", DTYPES))
)
def test_jax_parallel_and_sequential_smoke(dtype, transition, monkeypatch):
    test_jax_parallel_and_sequential(dtype, transition, monkeypatch)


@pytest.mark.parametrize(
    *representative_cases(("backend", ["jax", "numpy", "torch"]), ("pivot", [0.0, np.inf, np.nan]))
)
def test_bad_pivots_smoke(pivot, backend):
    test_bad_pivots(pivot, backend)


@pytest.mark.parametrize(*representative_cases(("transition", ["identity", "diagonal", "matrix"])))
def test_jax_equation_derivatives_smoke(transition, monkeypatch):
    test_jax_equation_derivatives(transition, monkeypatch)


@pytest.mark.parametrize(*representative_cases(("dtype", DTYPES)))
def test_dense_boundary_scan_accepts_safe_noncommuting_transfers_smoke(dtype, monkeypatch):
    test_dense_boundary_scan_accepts_safe_noncommuting_transfers(dtype, monkeypatch)
