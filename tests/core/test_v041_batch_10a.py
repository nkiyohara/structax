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
