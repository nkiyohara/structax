"""Independent leading axes preserve scalar planning, checks and column semantics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.batches import FAMILIES, close, problem, to_numpy

import structax as sx
from structax.api import _compile


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        torch.set_num_threads(1)

        def convert(a):
            return torch.as_tensor(np.asarray(a).copy())
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with jax.enable_x64(), sx.use_backend(name):
        yield name, convert


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("columns", (None, 2))
def test_joint_queries(backend, family, columns):
    name, convert = backend
    inputs, operator, queries, matrix = problem(family, columns=columns)
    arrays = tuple(map(convert, inputs))
    batch = sx.batch(queries, *arrays, ndims=2)
    plan = sx.plan(batch)
    result = plan(batch)
    rhs = inputs[-1]
    solution = np.linalg.solve(matrix, rhs[..., None] if columns is None else rhs)
    close(result[0].value, solution[..., 0] if columns is None else solution)
    close(result[1].value, np.linalg.slogdet(matrix)[1])
    close(result[2].value, np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1))
    assert all(answer.ok for answer in result)
    assert result[0].status.shape == (2, 3, *((columns,) if columns is not None else ()))
    assert result[0].diagnostics.backward_error.shape == result[0].status.shape
    assert result[1].status.shape == (2, 3)
    for index in np.ndindex(2, 3):
        scalar = queries(*(a[index] for a in arrays))
        assert sx.plan(scalar) is plan
        for actual, expected in zip(result, plan(scalar), strict=True):
            close(actual.value[index], expected.value)
            close(actual.status[index], expected.status)
        close(
            result[0].diagnostics.backward_error[index],
            plan(scalar)[0].diagnostics.backward_error,
        )
    if name == "jax":
        mapped = jax.jit(jax.vmap(jax.vmap(lambda *a: plan(queries(*a)))))(*arrays)
        for actual, expected in zip(result, mapped, strict=True):
            close(actual.value, expected.value)
            close(actual.status, expected.status)
        compiled = jax.jit(plan)(batch)
        close(compiled[0].value, result[0].value)
    flat = tuple(a.reshape((6, *a.shape[2:])) for a in arrays)
    direct_sum = sx.direct_sum(operator, *flat[:-1])
    stacked_rhs = flat[-1].reshape((-1, columns) if columns is not None else (-1,))
    stacked = sx.compute((sx.solve(direct_sum, stacked_rhs), sx.logdet(direct_sum)))
    close(stacked[0].value, to_numpy(result[0].value).reshape(stacked_rhs.shape))
    close(stacked[1].value, to_numpy(result[1].value).sum())
    names = {rule.name for rule in plan.rules_used}
    if family == "woodbury":
        assert any("woodbury" in name for name in names), names
    if family == "banded":
        assert "banded_cholesky" in names, names


def test_broadcasting_cache(backend):
    _, convert = backend

    def query(d, b):
        return sx.solve(sx.diag(d), b)

    d = convert(np.arange(1.0, 5).reshape(1, 1, 4))
    b = convert(np.ones((2, 3, 4)))
    batch = sx.batch(query, d, b, ndims=2)
    plan = sx.plan(batch)
    cache = _compile.cache_info()
    other = sx.batch(query, d.reshape(4), convert(np.ones((7, 4))), ndims=(0, 1))
    assert sx.plan(other) is plan
    assert _compile.cache_info().misses == cache.misses
    close(plan(batch).value, np.ones((2, 3, 4)) / np.arange(1.0, 5))
    close(plan(other).value, np.ones((7, 4)) / np.arange(1.0, 5))
    assert not isinstance(batch, sx.Operator)
    assert sx.direct_sum(sx.dense, convert(np.ones((2, 4, 4)))).shape == (8, 8)


def test_failure_locality(backend):
    _, convert = backend
    arrays, _, queries, matrix = problem("dense", columns=2)
    a, b = arrays
    a[0, 1] = np.diag([2.0, -1, 2, 2])
    b[1, 2, :, 1] = np.nan
    result = sx.compute(sx.batch(queries, convert(a), convert(b), ndims=2))
    for answer in result:
        assert np.all(to_numpy(answer.status[0, 1]) == sx.Status.VIOLATED)
        assert np.isnan(to_numpy(answer.value[0, 1])).all()
    status = to_numpy(result[0].status)
    assert status[1, 2, 0] == sx.Status.OK
    assert status[1, 2, 1] != sx.Status.OK
    assert result[1].status[1, 2] == sx.Status.OK
    assert result[2].status[1, 2] == sx.Status.OK
    close(result[0].value[0, 0], np.linalg.solve(matrix[0, 0], b[0, 0]))
    assert np.isfinite(to_numpy(result[0].diagnostics.backward_error[0, 0])).all()
    direct_sum = sx.direct_sum(
        lambda matrix: sx.dense(matrix, sx.positive_definite), convert(a.reshape(6, 4, 4))
    )
    total = sx.compute(sx.logdet(direct_sum))
    assert total.status == sx.Status.VIOLATED
    assert np.isnan(to_numpy(total.value))


def test_empty_batch(backend):
    _, convert = backend
    inputs, _, queries, _ = problem("dense", shape=(2, 0))
    result = sx.compute(sx.batch(queries, *map(convert, inputs), ndims=2))
    assert result[0].value.shape == (2, 0, 4)
    assert result[0].status.shape == (2, 0)
    assert all(answer.ok for answer in result)


def test_validation():
    def query(d, b):
        return sx.solve(sx.diag(d), b)

    a, b = np.ones((2, 4)), np.ones((3, 4))
    with pytest.raises(ValueError, match="broadcast"):
        sx.batch(query, a, b)
    with pytest.raises(ValueError, match="ndims"):
        sx.batch(query, a, a, ndims=3)
    with pytest.raises(TypeError, match="integers"):
        sx.batch(query, a, a, ndims=True)
    with pytest.raises(TypeError, match="query"):
        sx.batch(lambda d: sx.diag(d), a)
    with pytest.raises(TypeError):
        sx.batch(lambda d: sx.logdet(sx.diag(d + 1)), a)
    batch = sx.batch(query, a, a)
    with pytest.raises(ValueError, match="Tune a scalar"):
        sx.plan(batch, tune=True)


def test_numpy_native_dispatch(monkeypatch):
    from structax.backends import by_name

    backend = by_name("numpy")
    names = []
    original = backend.batch_kernel

    def record(name, *args):
        result = original(name, *args)
        if result is not NotImplemented:
            names.append(name)
        return result

    monkeypatch.setattr(backend, "batch_kernel", record)
    with sx.use_backend("numpy"):
        for family in ("dense", "banded"):
            inputs, _, query, _ = problem(family)
            sx.compute(sx.batch(query, *inputs, ndims=2))
    assert {"cholesky", "solve_triangular", "banded_cholesky", "banded_substitution"} <= set(names)


def test_query_tree(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    b = convert(np.ones((1, 2, 3, 4, 0)))

    def queries(b):
        k = sx.diag(d)
        return {"answer": sx.solve(k, b), "diagonal": [sx.diagonal(k)]}

    result = sx.compute(sx.batch(queries, b, ndims=3))
    assert result["answer"].value.shape == (1, 2, 3, 4, 0)
    assert result["answer"].status.shape == (1, 2, 3, 0)
    assert result["answer"].ok
    close(result["diagonal"][0].value, np.broadcast_to(np.arange(2.0, 6), (1, 2, 3, 4)))


def test_structural_planning():
    class Unreadable:
        shape = (5, 4)
        dtype = np.dtype("float64")

        def __array__(self, *args, **kwargs):
            raise AssertionError("planning read an input value")

        def __getitem__(self, index):
            raise AssertionError("planning indexed an input")

    with sx.use_backend("numpy"):
        queries = sx.batch(lambda d: sx.logdet(sx.diag(d)), Unreadable())
        assert sx.plan(queries).program.inputs[0].shape == (4,)


def test_batch_resource_limits(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    scalar = sx.logdet(sx.diag(d))
    plan = sx.plan(scalar)
    flops = int(plan.program.work.flops)
    queries = sx.batch(lambda d: sx.logdet(sx.diag(d)), convert(np.ones((20, 4))))
    with pytest.raises(sx.PlanningError):
        sx.plan(queries, limits=sx.Limits(flops=flops))
    limited = sx.plan(scalar, limits=sx.Limits(flops=flops))
    with pytest.raises(sx.PlanningError):
        limited(queries)
    assert int(sx.cost(queries).queries["logdet(K)"].flops) == 20 * int(
        sx.cost(scalar).queries["logdet(K)"].flops
    )
    assert "Leading batch shape (20,)" in sx.explain(queries)
    with sx.inspect() as inspection:
        sx.compute(queries)
    assert inspection.calls[0].batch_shape == (20,)
    assert inspection.calls[0].cost == sx.cost(queries)


@pytest.mark.parametrize("width", (1, 2))
def test_numpy_complex_bands(width):
    rng = np.random.default_rng(29)
    n = 5
    bands = [np.full((3, n), 4.0 + 0j)]
    offsets = [0]
    matrix = np.broadcast_to(4 * np.eye(n, dtype=complex), (3, n, n)).copy()
    for offset in range(1, width + 1):
        below = (rng.normal(size=(3, n - offset)) + 1j * rng.normal(size=(3, n - offset))) / 20
        bands.extend((below, below.conj()))
        offsets.extend((-offset, offset))
        i = np.arange(n - offset)
        matrix[:, i + offset, i] = below
        matrix[:, i, i + offset] = below.conj()
    rhs = rng.normal(size=(3, n, 2)) + 1j * rng.normal(size=(3, n, 2))

    def queries(*arrays):
        a = sx.banded(arrays[:-1], offsets, sx.positive_definite)
        return sx.solve(a, arrays[-1]), sx.diagonal(sx.inv(a)), sx.logdet(a)

    with sx.use_backend("numpy"):
        x, diagonal, ld = sx.compute(sx.batch(queries, *bands, rhs))
    close(x.value, np.linalg.solve(matrix, rhs))
    close(diagonal.value, np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1))
    close(ld.value, np.linalg.slogdet(matrix)[1])


def test_general_dense_fallback(backend):
    _, convert = backend
    matrices = np.array([[[0.0, 2], [1, -1]], [[2.0, -1], [3, 0]]])
    rhs = np.arange(4.0).reshape(2, 2)

    def queries(a, b):
        return sx.solve(sx.dense(a), b), sx.slogdet(sx.dense(a))

    solve, slogdet = sx.compute(sx.batch(queries, convert(matrices), convert(rhs)))
    close(solve.value, np.linalg.solve(matrices, rhs[..., None])[..., 0])
    for actual, expected in zip(slogdet.value, np.linalg.slogdet(matrices), strict=True):
        close(actual, expected)
    assert solve.ok and slogdet.ok


def test_scalar_cache_ignores_leading_shape_and_factory_identity(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    b = convert(np.ones(4))
    plan = sx.plan(sx.solve(sx.diag(d), b))
    misses = _compile.cache_info().misses
    for shape in ((7,), (2, 3), (1, 2, 3), (0,)):
        query = sx.batch(
            lambda d, b: sx.solve(sx.diag(d), b),
            d,
            convert(np.ones((*shape, 4))),
            ndims=(0, len(shape)),
        )
        assert sx.plan(query) is plan
        assert _compile.cache_info().misses == misses
        close(plan(query).value, np.ones((*shape, 4)) / np.arange(2.0, 6))


def test_banded_failure_locality(backend):
    _, convert = backend
    inputs, _, queries, _ = problem("banded", shape=(3,), columns=2)
    diagonal, off, rhs = inputs
    diagonal[1, 0] = -1
    rhs[2, :, 1] = np.nan
    arrays = tuple(map(convert, (diagonal, off, rhs)))
    binding = sx.batch(queries, *arrays)
    plan = sx.plan(binding)
    actual = plan(binding)
    for i in range(3):
        expected = plan(queries(*(array[i] for array in arrays)))
        for batched, scalar in zip(actual, expected, strict=True):
            close(batched.value[i], scalar.value)
            close(batched.status[i], scalar.status)
        close(actual[0].diagnostics.backward_error[i], expected[0].diagnostics.backward_error)
    assert all(np.all(to_numpy(answer.status[1]) == sx.Status.VIOLATED) for answer in actual)
    assert actual[0].status[2, 0] == sx.Status.OK
    assert actual[0].status[2, 1] != sx.Status.OK
    assert actual[1].status[2] == actual[2].status[2] == sx.Status.OK


@pytest.mark.parametrize("family", FAMILIES)
def test_empty_rhs(backend, family):
    _, convert = backend
    inputs, _, queries, matrix = problem(family, shape=(2,), columns=0)
    solve, logdet, diagonal = sx.compute(sx.batch(queries, *map(convert, inputs)))
    assert solve.value.shape == inputs[-1].shape
    assert solve.status.shape == (2, 0)
    assert solve.diagnostics.backward_error.shape == (2, 0)
    assert solve.ok and logdet.ok and diagonal.ok
    close(logdet.value, np.linalg.slogdet(matrix)[1])
    close(diagonal.value, np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1))
