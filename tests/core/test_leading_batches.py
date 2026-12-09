"""Independent leading axes preserve scalar planning, checks and column semantics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.batches import FAMILIES, close, problem, to_numpy

import structax as stx
from structax.api.plans import _compile_rule_plan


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
    with jax.enable_x64(), stx.use_backend(name):
        yield name, convert


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("columns", (None, 2))
def test_joint_queries(backend, family, columns):
    name, convert = backend
    inputs, operator, queries, matrix = problem(family, columns=columns)
    arrays = tuple(map(convert, inputs))
    batch = stx.batch(queries, *arrays, ndims=2)
    plan = stx.plan(batch)
    result = plan(batch, return_result=True)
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
        assert stx.plan(scalar) is plan
        for actual, expected in zip(result, plan(scalar, return_result=True), strict=True):
            close(actual.value[index], expected.value)
            close(actual.status[index], expected.status)
        close(
            result[0].diagnostics.backward_error[index],
            plan(scalar, return_result=True)[0].diagnostics.backward_error,
        )
    if name == "jax":
        mapped = jax.jit(jax.vmap(jax.vmap(lambda *a: plan(queries(*a), return_result=True))))(
            *arrays
        )
        for actual, expected in zip(result, mapped, strict=True):
            close(actual.value, expected.value)
            close(actual.status, expected.status)
        compiled = jax.jit(plan)(batch)
        close(compiled[0], result[0].value)
    flat = tuple(a.reshape((6, *a.shape[2:])) for a in arrays)
    direct_sum = stx.direct_sum(operator, *flat[:-1])
    stacked_rhs = flat[-1].reshape((-1, columns) if columns is not None else (-1,))
    stacked = stx.compute(
        (stx.solve(direct_sum, stacked_rhs), stx.logdet(direct_sum)), return_result=True
    )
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
        return stx.solve(stx.diag(d), b)

    d = convert(np.arange(1.0, 5).reshape(1, 1, 4))
    b = convert(np.ones((2, 3, 4)))
    batch = stx.batch(query, d, b, ndims=2)
    plan = stx.plan(batch)
    cache = _compile_rule_plan.cache_info()
    other = stx.batch(query, d.reshape(4), convert(np.ones((7, 4))), ndims=(0, 1))
    assert stx.plan(other) is plan
    assert _compile_rule_plan.cache_info().misses == cache.misses
    close(plan(batch), np.ones((2, 3, 4)) / np.arange(1.0, 5))
    close(plan(other), np.ones((7, 4)) / np.arange(1.0, 5))
    assert not isinstance(batch, stx.Operator)
    assert stx.direct_sum(stx.dense, convert(np.ones((2, 4, 4)))).shape == (8, 8)


def test_failure_locality(backend):
    _, convert = backend
    arrays, _, queries, matrix = problem("dense", columns=2)
    a, b = arrays
    a[0, 1] = np.diag([2.0, -1, 2, 2])
    b[1, 2, :, 1] = np.nan
    result = stx.compute(stx.batch(queries, convert(a), convert(b), ndims=2), return_result=True)
    for answer in result:
        assert np.all(to_numpy(answer.status[0, 1]) == stx.Status.VIOLATED)
        assert np.isnan(to_numpy(answer.value[0, 1])).all()
    status = to_numpy(result[0].status)
    assert status[1, 2, 0] == stx.Status.OK
    assert status[1, 2, 1] != stx.Status.OK
    assert result[1].status[1, 2] == stx.Status.OK
    assert result[2].status[1, 2] == stx.Status.OK
    close(result[0].value[0, 0], np.linalg.solve(matrix[0, 0], b[0, 0]))
    assert np.isfinite(to_numpy(result[0].diagnostics.backward_error[0, 0])).all()
    direct_sum = stx.direct_sum(
        lambda matrix: stx.dense(matrix, stx.positive_definite), convert(a.reshape(6, 4, 4))
    )
    total = stx.compute(stx.logdet(direct_sum), return_result=True)
    assert total.status == stx.Status.VIOLATED
    assert np.isnan(to_numpy(total.value))


def test_empty_batch(backend):
    _, convert = backend
    inputs, _, queries, _ = problem("dense", shape=(2, 0))
    result = stx.compute(stx.batch(queries, *map(convert, inputs), ndims=2), return_result=True)
    assert result[0].value.shape == (2, 0, 4)
    assert result[0].status.shape == (2, 0)
    assert all(answer.ok for answer in result)


def test_validation():
    def query(d, b):
        return stx.solve(stx.diag(d), b)

    a, b = np.ones((2, 4)), np.ones((3, 4))
    with pytest.raises(ValueError, match="broadcast"):
        stx.batch(query, a, b)
    with pytest.raises(ValueError, match="ndims"):
        stx.batch(query, a, a, ndims=3)
    with pytest.raises(TypeError, match="integers"):
        stx.batch(query, a, a, ndims=True)
    with pytest.raises(TypeError, match="query"):
        stx.batch(lambda d: stx.diag(d), a)
    with pytest.raises(TypeError):
        stx.batch(lambda d: stx.logdet(stx.diag(d + 1)), a)
    batch = stx.batch(query, a, a)
    with pytest.raises(ValueError, match="Tune a scalar"):
        stx.plan(batch, tune=True)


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
    with stx.use_backend("numpy"):
        for family in ("dense", "banded"):
            inputs, _, query, _ = problem(family)
            stx.compute(stx.batch(query, *inputs, ndims=2))
    assert {"cholesky", "solve_triangular", "banded_cholesky", "banded_substitution"} <= set(names)


def test_query_tree(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    b = convert(np.ones((1, 2, 3, 4, 0)))

    def queries(b):
        k = stx.diag(d)
        return {"answer": stx.solve(k, b), "diagonal": [stx.diagonal(k)]}

    result = stx.compute(stx.batch(queries, b, ndims=3), return_result=True)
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

    with stx.use_backend("numpy"):
        queries = stx.batch(lambda d: stx.logdet(stx.diag(d)), Unreadable())
        assert stx.plan(queries)._program.inputs[0].shape == (4,)


def test_batch_resource_limits(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    scalar = stx.logdet(stx.diag(d))
    plan = stx.plan(scalar)
    flops = int(plan._program.work.flops)
    queries = stx.batch(lambda d: stx.logdet(stx.diag(d)), convert(np.ones((20, 4))))
    with pytest.raises(stx.PlanningError):
        stx.plan(queries, limits=stx.Limits(flops=flops))
    limited = stx.plan(scalar, limits=stx.Limits(flops=flops))
    with pytest.raises(stx.PlanningError):
        limited(queries)
    assert int(stx.cost(queries).queries["logdet(K)"].flops) == 20 * int(
        stx.cost(scalar).queries["logdet(K)"].flops
    )
    assert "Leading batch shape (20,)" in stx.explain(queries)
    with stx.inspect() as inspection:
        stx.compute(queries)
    assert inspection.calls[0].batch_shape == (20,)
    assert inspection.calls[0].cost == stx.cost(queries)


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
        a = stx.banded(arrays[:-1], offsets, stx.positive_definite)
        return stx.solve(a, arrays[-1]), stx.diagonal(stx.inv(a)), stx.logdet(a)

    with stx.use_backend("numpy"):
        x, diagonal, ld = stx.compute(stx.batch(queries, *bands, rhs))
    close(x, np.linalg.solve(matrix, rhs))
    close(diagonal, np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1))
    close(ld, np.linalg.slogdet(matrix)[1])


def test_general_dense_fallback(backend):
    _, convert = backend
    matrices = np.array([[[0.0, 2], [1, -1]], [[2.0, -1], [3, 0]]])
    rhs = np.arange(4.0).reshape(2, 2)

    def queries(a, b):
        return stx.solve(stx.dense(a), b), stx.slogdet(stx.dense(a))

    solve, slogdet = stx.compute(
        stx.batch(queries, convert(matrices), convert(rhs)), return_result=True
    )
    close(solve.value, np.linalg.solve(matrices, rhs[..., None])[..., 0])
    for actual, expected in zip(slogdet.value, np.linalg.slogdet(matrices), strict=True):
        close(actual, expected)
    assert solve.ok and slogdet.ok


def test_scalar_cache_ignores_leading_shape_and_factory_identity(backend):
    _, convert = backend
    d = convert(np.arange(2.0, 6))
    b = convert(np.ones(4))
    plan = stx.plan(stx.solve(stx.diag(d), b))
    misses = _compile_rule_plan.cache_info().misses
    for shape in ((7,), (2, 3), (1, 2, 3), (0,)):
        query = stx.batch(
            lambda d, b: stx.solve(stx.diag(d), b),
            d,
            convert(np.ones((*shape, 4))),
            ndims=(0, len(shape)),
        )
        assert stx.plan(query) is plan
        assert _compile_rule_plan.cache_info().misses == misses
        close(plan(query), np.ones((*shape, 4)) / np.arange(2.0, 6))


def test_banded_failure_locality(backend):
    _, convert = backend
    inputs, _, queries, _ = problem("banded", shape=(3,), columns=2)
    diagonal, off, rhs = inputs
    diagonal[1, 0] = -1
    rhs[2, :, 1] = np.nan
    arrays = tuple(map(convert, (diagonal, off, rhs)))
    binding = stx.batch(queries, *arrays)
    plan = stx.plan(binding)
    actual = plan(binding, return_result=True)
    for i in range(3):
        expected = plan(queries(*(array[i] for array in arrays)), return_result=True)
        for batched, scalar in zip(actual, expected, strict=True):
            close(batched.value[i], scalar.value)
            close(batched.status[i], scalar.status)
        close(actual[0].diagnostics.backward_error[i], expected[0].diagnostics.backward_error)
    assert all(np.all(to_numpy(answer.status[1]) == stx.Status.VIOLATED) for answer in actual)
    assert actual[0].status[2, 0] == stx.Status.OK
    assert actual[0].status[2, 1] != stx.Status.OK
    assert actual[1].status[2] == actual[2].status[2] == stx.Status.OK


@pytest.mark.parametrize("family", FAMILIES)
def test_empty_rhs(backend, family):
    _, convert = backend
    inputs, _, queries, matrix = problem(family, shape=(2,), columns=0)
    solve, logdet, diagonal = stx.compute(
        stx.batch(queries, *map(convert, inputs)), return_result=True
    )
    assert solve.value.shape == inputs[-1].shape
    assert solve.status.shape == (2, 0)
    assert solve.diagnostics.backward_error.shape == (2, 0)
    assert solve.ok and logdet.ok and diagonal.ok
    close(logdet.value, np.linalg.slogdet(matrix)[1])
    close(diagonal.value, np.linalg.inv(matrix).diagonal(axis1=-2, axis2=-1))
