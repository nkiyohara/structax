"""Execution and layout controls for leading query batches."""

import jax
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx


def solve(a, b):
    return stx.solve(stx.dense(a, stx.positive_definite), b)


@pytest.mark.parametrize("chunk", [None, 2])
@pytest.mark.parametrize("leading", [(), (1,), (5,)])
def test_factor_calls(monkeypatch, chunk, leading):
    from scipy import linalg

    calls = []
    cholesky = linalg.cholesky

    def count(a, **kwargs):
        calls.append(a.copy())
        return cholesky(a, **kwargs)

    monkeypatch.setattr(linalg, "cholesky", count)
    scales = np.arange(2.0, 2 + int(np.prod(leading))).reshape(leading)
    a = scales[..., None, None] * np.eye(3)
    b = np.arange(15.0).reshape(5, 3)
    with stx.use_backend("numpy"):
        options = {} if chunk is None else {"chunk_size": chunk}
        query = stx.batch(solve, a, b, ndims=(len(leading), 1), **options)
        result = stx.results(query)
    np.testing.assert_allclose(result.unwrap(), b / scales[..., None])
    assert len(calls) == scales.size
    np.testing.assert_array_equal(calls, a.reshape(-1, 3, 3))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("n", [2, 3])
def test_column_layout(autodiff_backend, n, axis):
    if autodiff_backend.name == "jax":

        def mapped(f):
            return jax.vmap(f, out_axes=axis)
    else:
        import torch

        def mapped(f):
            return torch.vmap(f, out_dims=axis)

    def answer(x, codes):
        return stx.Result(x, codes, stx.Diagnostics(iterations=codes), status_axes=("column",))

    data = autodiff_backend.array(np.arange(4.0 * n).reshape(2, n, 2))
    codes = autodiff_backend.array(np.array([[0, 1], [0, 0]]))
    result = mapped(answer)(data, codes)
    expected = mapped(lambda x, c: stx.values(answer(x, c)))(data, codes)
    np.testing.assert_equal(to_host_array(stx.values(result)), to_host_array(expected))
    masked = np.where(to_host_array(codes)[:, None, :] == 0, to_host_array(data), np.nan)
    np.testing.assert_equal(to_host_array(stx.values(result)), np.moveaxis(masked, 0, axis))
    for field in (result.status, result.diagnostics.iterations):
        np.testing.assert_equal(to_host_array(field), np.moveaxis(to_host_array(codes), 0, axis))


@pytest.mark.parametrize("size", [0, 5])
@pytest.mark.parametrize("invalid", [False, True])
def test_chunk_status(backend, size, invalid):
    a = backend.array(np.diag([2.0, -1.0 if invalid else 3.0, 4.0]))
    b = np.ones((2, size, 3, 2))
    if size:
        b[0, 1, :, 1] = np.nan
        b[1, -1, :, 0] = np.nan
    rhs = backend.array(b)
    query = stx.batch(solve, a, rhs, ndims=(0, 2), chunk_size=4)
    actual = stx.results(query)
    reference = stx.results(stx.batch(solve, a, rhs, ndims=(0, 2)))
    assert actual.status.shape == (2, size, 2)
    assert actual.status_axes == ("batch", "batch", "column")
    np.testing.assert_equal(to_host_array(actual.status), to_host_array(reference.status))
    failed = np.isnan(b).any(axis=2) | invalid
    np.testing.assert_equal(to_host_array(actual.status) != 0, failed)
    np.testing.assert_equal(
        np.isnan(to_host_array(stx.values(actual))), np.broadcast_to(failed[:, :, None, :], b.shape)
    )
    for name in ("backward_error", "residual_norm", "rhs_norm"):
        np.testing.assert_allclose(
            to_host_array(getattr(actual.diagnostics, name)),
            to_host_array(getattr(reference.diagnostics, name)),
            atol=1e-12,
        )


def test_shared_gradient(autodiff_backend):
    a = autodiff_backend.array(np.diag([2.0, 3.0, 4.0]))
    b = autodiff_backend.array(np.arange(15.0).reshape(5, 3))

    def objective(matrix, rhs, chunk):
        q = stx.batch(solve, matrix, rhs, ndims=(0, 1), chunk_size=chunk)
        return (stx.compute(q) ** 2).sum()

    if autodiff_backend.name == "jax":

        def gradients(chunk):
            return jax.jit(jax.grad(lambda x, y: objective(x, y, chunk), (0, 1)))(a, b)
    else:
        import torch

        a.requires_grad_()
        b.requires_grad_()

        def gradients(chunk):
            return torch.autograd.grad(objective(a, b, chunk), (a, b))

    actual = gradients(2)
    for result, reference in zip(actual, gradients(None), strict=True):
        np.testing.assert_allclose(to_host_array(result), to_host_array(reference), atol=1e-12)
    d = np.diag(to_host_array(a))
    np.testing.assert_allclose(
        np.diag(to_host_array(actual[0])), -2 * (to_host_array(b) ** 2).sum(axis=0) / d**3
    )


@pytest.mark.parametrize("chunk", [0, -1, True, 1.5])
def test_bad_chunk(chunk):
    with pytest.raises((ValueError, TypeError), match="positive integer"):
        stx.batch(solve, np.eye(2), np.ones((2, 2)), ndims=(0, 1), chunk_size=chunk)


def test_workspace_bound(monkeypatch):
    import re

    from structax.backends import by_name

    backend = by_name("numpy")
    original = backend.batch_kernel
    widths = []

    def observe(name, arrays, shapes, options, count):
        if name == "solve_triangular":
            widths.append(count)
        return original(name, arrays, shapes, options, count)

    monkeypatch.setattr(backend, "batch_kernel", observe)

    def measure(size, chunk):
        widths.clear()
        query = stx.batch(solve, np.eye(3), np.ones((size, 3)), ndims=(0, 1), chunk_size=chunk)
        np.testing.assert_allclose(stx.compute(query), np.ones((size, 3)))
        report = stx.explain(query)
        return (
            max(widths, default=0),
            int(re.search(r"peak workspace: (\d+)", report)[1]),
            int(re.search(r"Retained outputs: (\d+)", report)[1]),
        )

    with stx.use_backend("numpy"):
        assert measure(0, 2) == (0, 0, 0)
        width, peak, outputs = measure(5, 2)
        assert width == 2 and widths[-1] == 1
        assert measure(15, 2) == (2, peak, outputs * 3)
        assert measure(15, None)[1] > peak > 0


def test_partial_broadcast(backend):
    a = np.arange(2.0, 5.0).reshape(3, 1, 1, 1) * np.eye(2)
    b = np.arange(8.0).reshape(1, 4, 2)
    query = stx.batch(solve, backend.array(a), backend.array(b), ndims=2, chunk_size=5)
    result = stx.compute(query)
    np.testing.assert_allclose(to_host_array(result), b / np.diagonal(a, axis1=-2, axis2=-1))


def test_nested_column_layout(autodiff_backend):
    if autodiff_backend.name == "jax":
        vmap = jax.vmap
    else:
        from torch import vmap

    def answer(x, c):
        return stx.Result(x, c, stx.Diagnostics(), status_axes=("column",))

    data = autodiff_backend.array(np.arange(24.0).reshape(2, 2, 3, 2))
    codes = autodiff_backend.array(np.array([[[0, 1], [0, 0]], [[2, 0], [0, 3]]]))
    result = vmap(vmap(answer))(data, codes)
    assert result.status_axes == ("batch", "batch", "column")
    expected = vmap(vmap(lambda x, c: stx.values(answer(x, c))))(data, codes)
    np.testing.assert_equal(to_host_array(stx.values(result)), to_host_array(expected))


@pytest.mark.parametrize("compiled", [False, True])
def test_reuse_chunked_plan(monkeypatch, compiled):
    from scipy import linalg

    calls = []
    cholesky = linalg.cholesky

    def count(a, **kwargs):
        calls.append(a.copy())
        return cholesky(a, **kwargs)

    monkeypatch.setattr(linalg, "cholesky", count)
    with stx.use_backend("numpy"):

        def bind(n, scale):
            return stx.batch(solve, np.eye(3) * scale, np.ones((n, 3)), ndims=(0, 1), chunk_size=2)

        plan = stx.plan(bind(4, 1))
        if compiled:
            plan = plan.compile()
        for size, scale in ((0, 1), (5, 2), (7, 3)):
            np.testing.assert_allclose(plan(bind(size, scale)), np.ones((size, 3)) / scale)
    np.testing.assert_equal(calls, [np.eye(3) * 2, np.eye(3) * 3])


def test_compiled_chunks():
    import jax.numpy as jnp

    query = stx.batch(solve, jnp.eye(3), jnp.ones((5, 3)), ndims=(0, 1), chunk_size=2)
    np.testing.assert_allclose(stx.plan(query).compile()(query), np.ones((5, 3)))


@pytest.mark.parametrize("chunk", [None, 2])
@pytest.mark.parametrize("transform", ["grad_jit", "jit_jvp", "jacfwd", "grad_vmap"])
def test_jax_transforms(chunk, transform):
    import jax.numpy as jnp

    a = 2 * jnp.eye(3)
    b = jnp.arange(15.0).reshape(5, 3)

    def actual(matrix):
        q = stx.batch(solve, matrix, b, ndims=(0, 1), chunk_size=chunk)
        return stx.compute(q).sum()

    def reference(matrix):
        return jnp.linalg.solve(matrix, b.T).sum()

    def apply(f):
        if transform == "grad_jit":
            return jax.grad(jax.jit(f))(a)
        if transform == "jit_jvp":
            return jax.jit(lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),)))(a)
        if transform == "jacfwd":
            return jax.jacfwd(f)(a)
        return jax.grad(lambda x: jax.vmap(f)(x).sum())(jnp.stack((a, a * 2)))

    np.testing.assert_allclose(apply(actual), apply(reference), atol=1e-12)


@pytest.mark.parametrize("chunk", [None, 2])
def test_jax_maps_an_output_independent_of_the_mapped_input(chunk):
    """Its value and its tangent need the same axis inside the scan over chunks."""
    import jax.numpy as jnp

    a = 2 * jnp.eye(3)
    b = jnp.arange(15.0).reshape(5, 3)
    scale = jnp.diag(jnp.arange(1.0, 4.0))

    def pair(matrix, rhs):
        return solve(matrix, rhs), stx.apply(stx.dense(scale), rhs)

    def total(matrix):
        q = stx.batch(pair, matrix, b, ndims=(0, 1), chunk_size=chunk)
        x, y = stx.compute(q)
        assert y.shape == b.shape
        return x.sum() + (y * matrix[0, 0]).sum()

    def reference(matrix):
        return jnp.linalg.solve(matrix, b.T).sum() + (b @ scale * matrix[0, 0]).sum()

    def mapped(f):
        return jax.grad(lambda x: jax.vmap(f)(x).sum())(jnp.stack((a, a * 2)))

    np.testing.assert_allclose(mapped(total), mapped(reference), atol=1e-12)


@pytest.mark.parametrize("chunk", [None, 2])
@pytest.mark.parametrize("transform", ["value", "jvp", "vjp"])
def test_jax_leaves_an_output_independent_of_the_mapped_input_unmapped(chunk, transform):
    """`out_axes=None` asks for one copy, whose derivative counts each lane once."""
    import jax.numpy as jnp

    matrices = jnp.stack((2 * jnp.eye(3), jnp.diag(jnp.arange(3.0, 6.0))))
    b = jnp.arange(15.0).reshape(5, 3)
    scale = jnp.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [1.0, 0.0, 1.0]])

    def pair(matrix, rhs):
        return solve(matrix, rhs), stx.apply(stx.dense(scale), rhs)

    def actual(matrix, rhs):
        return stx.compute(stx.batch(pair, matrix, rhs, ndims=(0, 1), chunk_size=chunk))

    def reference(matrix, rhs):
        return jnp.linalg.solve(matrix, rhs.T).T, rhs @ scale.T

    def result(f):
        def mapped(matrices, rhs):
            return jax.vmap(f, in_axes=(0, None), out_axes=(0, None))(matrices, rhs)

        directions = matrices / 3, b + 1
        if transform == "value":
            return mapped(matrices, b)
        if transform == "jvp":
            return jax.jvp(mapped, (matrices, b), directions)
        value, pullback = jax.vjp(mapped, matrices, b)
        return value, pullback(jax.tree.map(jnp.cos, value))

    found, expected = result(actual), result(reference)
    assert jax.tree.map(jnp.shape, found) == jax.tree.map(jnp.shape, expected)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-11), found, expected)


@pytest.mark.parametrize("size", [0, 2])
@pytest.mark.parametrize("out_axes", [0, (0, None)])
@pytest.mark.parametrize("transform", ["value", "jvp", "grad", "hessian"])
def test_jax_maps_an_empty_batch(size, out_axes, transform):
    """An empty batch has no lane to take the output from that all lanes share."""
    import jax.numpy as jnp

    matrices = jnp.broadcast_to(2 * jnp.eye(3), (size, 3, 3))
    v = jnp.arange(3.0)
    d = jnp.array([1.0, 2.0, 3.0])

    def actual(m, y):
        return stx.compute(
            (stx.solve(stx.dense(m, stx.positive_definite), y), stx.apply(stx.diag(d), y))
        )

    def reference(m, y):
        return jnp.linalg.solve(m, y), d * y

    def result(f):
        def mapped(y):
            return jax.vmap(f, in_axes=(0, None), out_axes=out_axes)(matrices, y)

        def total(y):
            return sum((x**2 / 2 + x).sum() for x in mapped(y))

        if transform == "value":
            return mapped(v)
        if transform == "jvp":
            return jax.jvp(mapped, (v,), (v + 1,))
        return (jax.grad if transform == "grad" else jax.hessian)(total)(v)

    found, expected = result(actual), result(reference)
    assert jax.tree.map(jnp.shape, found) == jax.tree.map(jnp.shape, expected)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-11), found, expected)


@pytest.mark.torch
@pytest.mark.parametrize("chunk", [None, 2])
@pytest.mark.parametrize("transform", ["grad", "jvp"])
def test_torch_transforms(chunk, transform):
    torch = pytest.importorskip("torch")
    a = 2 * torch.eye(3, dtype=torch.float64)
    b = torch.arange(15, dtype=torch.float64).reshape(5, 3)

    def actual(matrix):
        q = stx.batch(solve, matrix, b, ndims=(0, 1), chunk_size=chunk)
        return stx.compute(q).sum()

    def reference(matrix):
        return torch.linalg.solve(matrix, b.T).sum()

    def apply(f):
        if transform == "grad":
            return torch.func.grad(f)(a)
        return torch.func.jvp(f, (a,), (torch.ones_like(a),))

    with stx.use_backend("torch"):
        torch.testing.assert_close(apply(actual), apply(reference))


@pytest.mark.parametrize("operation", [lambda x: x.max(), lambda x: x[..., 0]])
def test_column_tree_leaves(operation):
    import jax.numpy as jnp

    result = stx.results(solve(2 * jnp.eye(3), jnp.ones((3, 2))))
    mapped = jax.tree.map(operation, result)
    expected = jax.tree.leaves((result.value, result.status, result.diagnostics))
    assert len(jax.tree.leaves(result)) == len(expected) == 5
    for x, y in zip(jax.tree.leaves(mapped), expected, strict=True):
        np.testing.assert_equal(np.asarray(x), np.asarray(operation(y)))


@pytest.mark.parametrize("control", ["scan", "cond"])
def test_column_result_control_flow(control):
    import jax.numpy as jnp

    def answer(x, codes):
        return stx.Result(x, codes, stx.Diagnostics(), status_axes=("column",))

    initial = answer(jnp.ones((3, 2)), jnp.array([0, 0]))

    def increment(r):
        return answer(r.value + 1, r.status)

    if control == "scan":
        result, _ = jax.lax.scan(lambda r, _: (increment(r), None), initial, None, length=2)
        expected = 3
    else:
        result = jax.lax.cond(True, increment, lambda r: r, initial)
        expected = 2
    assert jax.tree.structure(result) == jax.tree.structure(initial)
    np.testing.assert_array_equal(stx.values(result), np.full((3, 2), expected))
    np.testing.assert_array_equal(result.status, initial.status)


@pytest.mark.parametrize(
    "autodiff_backend", ["jax", pytest.param("torch", marks=pytest.mark.torch)], indirect=True
)
@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 4, 0)])
def test_prebuilt_column_result(autodiff_backend, shape):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    codes = np.zeros((shape[0], shape[2]), dtype=np.int32)
    if shape[2]:
        codes[0, 1] = 1
    result = stx.Result(
        autodiff_backend.array(data),
        autodiff_backend.array(codes),
        stx.Diagnostics(),
        status_axes=("batch", "column"),
    )
    if autodiff_backend.name == "jax":
        mapped = jax.vmap(lambda r: r, out_axes=1)(result)
    else:
        import torch

        mapped = torch.vmap(lambda r: r, out_dims=1)(result)
    expected = np.where(codes[:, None, :] == 0, data, np.nan)
    np.testing.assert_equal(to_host_array(mapped.status), codes.T)
    np.testing.assert_equal(to_host_array(stx.values(mapped)), np.moveaxis(expected, 0, 1))


def test_zero_column_layout(autodiff_backend):
    def answer(x, codes):
        return stx.Result(x, codes, stx.Diagnostics(), status_axes=("column",))

    data = autodiff_backend.array(np.empty((3, 4, 0)))
    codes = autodiff_backend.array(np.empty((3, 0), dtype=np.int32))
    if autodiff_backend.name == "jax":
        mapped = jax.vmap(answer, out_axes=1)
    else:
        import torch

        mapped = torch.vmap(answer, out_dims=1)
    result = mapped(data, codes)
    assert result.status.shape == (0, 3)
    assert stx.values(result).shape == (4, 3, 0)


@pytest.mark.parametrize("chunk", [None, 2])
def test_execution_policy(monkeypatch, tmp_path, chunk):
    from scipy import linalg

    from structax.backends import by_name

    backend = by_name("numpy")
    kernel = backend.batch_kernel
    cholesky = linalg.cholesky
    widths = []
    calls = []

    def record(name, arrays, shapes, options, count):
        widths.append(count)
        return kernel(name, arrays, shapes, options, count)

    def factor(a, **kwargs):
        calls.append(a.shape)
        return cholesky(a, **kwargs)

    monkeypatch.setattr(backend, "batch_kernel", record)
    monkeypatch.setattr(linalg, "cholesky", factor)
    with stx.use_backend("numpy"):
        a = 2 * np.eye(3)
        b = np.arange(15.0).reshape(5, 3)
        q = stx.batch(solve, a, b, ndims=(0, 1), chunk_size=chunk)
        plan = stx.plan(q)
        path = tmp_path / "plan.json"
        stx.serialization.save_plan(plan, path)
        loaded = stx.serialization.load_plan(path)
        for run in (
            stx.compute,
            stx.results,
            plan,
            plan.results,
            plan.compile(),
            loaded,
            loaded.results,
            loaded.compile(),
        ):
            calls.clear()
            widths.clear()
            np.testing.assert_allclose(stx.values(run(q)), b / 2, atol=1e-12)
            assert calls == [(3, 3)]
            assert max(widths) == (chunk or 5)
