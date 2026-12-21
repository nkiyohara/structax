"""Level-batched PyTorch sparse kernels against the scalar recurrences of NumPy."""

import json
import os
import shutil
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name, sparse_schedule
from structax.backends.sparse_schedule import (
    EliminationLevels,
    SubstitutionLevels,
    elimination_levels,
    substitution_levels,
)
from structax.families.sparse.direct import (
    SparseTriangular,
    analyze_sparse,
    selected_inverse_entries,
    static_sparse,
)
from structax.families.sparse.direct.kernels import (
    _sparse_eliminate,
    _sparse_selected,
    _sparse_substitute,
)

LIMITS = stx.Limits(max_dense_entries=0)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def _random(rng, shape, dtype):
    value = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        value = value + 1j * rng.normal(size=shape)
    return value.astype(dtype)


def _graph(kind, n, rng):
    """Undirected edges of one test graph."""
    if kind == "path":
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "star":
        return [(0, i) for i in range(1, n)]
    if kind == "forest":
        return [(i, (i - 1) // 2) for i in range(1, n) if i % 5]
    if kind == "empty":
        return []
    return [(i, j) for i in range(n) for j in range(i) if rng.random() < 0.2]


def _pattern(kind, n, rng):
    edges = _graph(kind, n, rng)
    rows = [*range(n), *(i for i, _ in edges), *(j for _, j in edges)]
    cols = [*range(n), *(j for _, j in edges), *(i for i, _ in edges)]
    return rows, cols


def _values(kind, rows, cols, n, dtype, rng):
    """Entries of a diagonally dominant Hermitian or general matrix."""
    count = (len(rows) - n) // 2
    half = _random(rng, count, dtype)
    other = _random(rng, count, dtype) if kind == "lu" else half.conj()
    signs = np.where(np.arange(n) % 2, -1.0, 1.0) if kind != "cholesky" else np.ones(n)
    return np.concatenate([signs * (4.0 * n + rng.random(n)), half, other]).astype(dtype)


PROPERTIES = {"cholesky": (stx.positive_definite,), "ldlt": (stx.hermitian,), "lu": ()}


def _operator(kind, values, rows, cols, n, **options):
    return static_sparse(values, rows, cols, (n, n), *PROPERTIES[kind], **options)


def _dense(torch, values, rows, cols, n):
    index = torch.tensor(rows), torch.tensor(cols)
    return torch.zeros((n, n), dtype=values.dtype).index_put(index, values, accumulate=True)


def _plan(query, limits=LIMITS, backend="torch"):
    with stx.use_backend(backend):
        return stx.plan(query, limits=limits)


def _steps(plan, name):
    return [ins for ins in plan._program.body if ins.op == name]


def _grid(width, dimensions):
    points = list(product(range(width), repeat=dimensions))
    position = {p: i for i, p in enumerate(points)}
    edges = [
        (i, position[q])
        for i, p in enumerate(points)
        for axis in range(dimensions)
        if (q := (*p[:axis], p[axis] + 1, *p[axis + 1 :])) in position
    ]
    n = len(points)
    rows = [*range(n), *(i for i, _ in edges), *(j for _, j in edges)]
    cols = [*range(n), *(j for _, j in edges), *(i for i, _ in edges)]
    return n, rows, cols


# Schedules.


@pytest.mark.parametrize("kind", ["path", "star", "forest", "random", "empty"])
def test_elimination_schedule_locates_every_update(kind):
    """Compare the packed positions with the explicit cliques of every column."""
    rng = np.random.default_rng(3)
    rows, cols = _pattern(kind, 23, rng)
    analysis = analyze_sparse(static_sparse(np.ones(len(rows)), rows, cols, (23, 23)))
    ptr, later = analysis.column_ptr, analysis.rows
    schedule = EliminationLevels(later, ptr)
    order, parent, steps, workspace = schedule.layout
    tables = schedule.tables
    assert sorted(order) == list(range(23))
    assert tuple(parent) == analysis.parent
    np.testing.assert_array_equal(tables.slots[tables.unpack], np.arange(len(later)))

    level = {}
    opened = {}
    for index, step in enumerate(steps):
        size = (step.neighbors + 1) ** 2
        for slot in range(step.start, step.stop):
            j = int(order[slot])
            entries = later[ptr[j] : ptr[j + 1]]
            assert len(entries) == step.neighbors + 1
            packed = step.entries + (slot - step.start) * (step.neighbors + 1)
            assert tables.widths[slot] == len(entries)
            assert tuple(tables.slots[packed : packed + len(entries)]) == tuple(
                range(ptr[j], ptr[j + 1])
            )
            children = [level[c] for c in range(23) if parent[c] == j]
            level[j] = 1 + max(children, default=-1)
            assert (step.front is None) == (not children)
            if children:
                # A front keeps its block from the first update to its own elimination.
                block = slice(step.front + (slot - step.start) * size, None)
                opened[j] = block.start, size, min(children), level[j]
            if parent[j] >= 0:
                first = packed - slot
                relative = tables.relative[first : first + step.neighbors]
                target = later[ptr[parent[j]] : ptr[parent[j] + 1]]
                assert tuple(target[r] for r in relative) == entries[1:]
                assert tables.parent_width[slot] == len(target)
        assert index == 0 or level[int(order[step.start])] >= level[int(order[step.start - 1])]
    for slot in range(23):
        j = int(order[slot])
        if parent[j] >= 0:
            assert tables.parent_front[slot] == opened[int(parent[j])][0]
            assert tables.siblings[slot] == list(parent).count(parent[j])
    live = list(opened.values())
    for time in range(max(level.values()) + 1):
        owner = np.full(workspace, -1)
        for start, size, first, last in live:
            if first <= time <= last:
                assert (owner[start : start + size] == -1).all()
                owner[start : start + size] = start
    assert schedule.index_entries == sum(map(len, tables))


@pytest.mark.parametrize("lower", [True, False])
def test_substitution_schedule_orders_dependencies(lower):
    rng = np.random.default_rng(5)
    n = 17
    support = np.tril(rng.random((n, n)) < 0.2, -1)
    support = support if lower else support.T
    rows, cols = np.nonzero(support)
    ptr = np.concatenate(([0], np.cumsum(support.sum(axis=1))))
    schedule = SubstitutionLevels(tuple(cols.tolist()), tuple(ptr.tolist()), lower)
    tables, (_, steps) = schedule.tables, schedule.layout
    np.testing.assert_array_equal(tables.order[tables.restore], np.arange(n))
    np.testing.assert_array_equal(tables.order[tables.targets], rows[tables.slots])
    np.testing.assert_array_equal(tables.order[tables.sources], cols[tables.slots])
    assert steps[-1].stop == n and steps[-1].last == len(cols)
    for step in steps:
        assert (tables.sources[step.first : step.last] < step.start).all()
        targets = tables.targets[step.first : step.last]
        assert ((targets >= step.start) & (targets < step.stop)).all()
    assert schedule.index_entries == sum(map(len, tables))


def test_schedule_refuses_a_pattern_without_fill():
    # Column 0 couples rows 1 and 2, and column 1 does not store the fill entry.
    with pytest.raises(ValueError, match="filled pattern"):
        EliminationLevels((0, 1, 2, 1, 2), (0, 3, 4, 5)).tables


def test_schedule_storage_is_packed_and_linear_in_the_factor():
    """The tables of a 3D grid hold a few int32 per factor entry, not one per update."""
    n, rows, cols = _grid(12, 3)
    analysis = analyze_sparse(static_sparse(np.ones(len(rows)), rows, cols, (n, n)))
    schedule = EliminationLevels(analysis.rows, analysis.column_ptr)
    later = np.diff(analysis.column_ptr) - 1
    updates = int(np.sum(later * (later + 1) // 2))
    tables = schedule.tables
    assert all(table.dtype == np.int32 for table in tables)
    assert sum(map(len, tables)) == schedule.index_entries == 4 * analysis.nnz + 4 * n
    assert schedule.index_entries < updates / 10
    # The reused workspace stays well below the sum of all fronts.
    assert schedule.layout.workspace < schedule.front_entries / 10


# Lazy allocation.


@pytest.fixture
def schedule_builds(monkeypatch):
    """Record every schedule, layout and table built while a test runs."""
    elimination_levels.cache_clear()
    substitution_levels.cache_clear()
    built = []
    for kind in (EliminationLevels, SubstitutionLevels):
        for name in ("layout", "tables"):
            prop = vars(kind)[name]

            def record(self, compute=prop.func, label=f"{kind.__name__}.{name}"):
                built.append(label)
                return compute(self)

            replacement = sparse_schedule.cached_property(record)
            replacement.__set_name__(kind, name)
            monkeypatch.setattr(kind, name, replacement)
    yield built
    elimination_levels.cache_clear()
    substitution_levels.cache_clear()


def _direct_queries(array):
    """Every kernel with a level schedule, on a small grid."""
    n, rows, cols = _grid(3, 2)
    rng = np.random.default_rng(8)
    b = array(rng.normal(size=n))
    for kind in PROPERTIES:
        a = _operator(kind, array(_values(kind, rows, cols, n, "float64", rng)), rows, cols, n)
        yield stx.solve(a, b)
        yield stx.diagonal(stx.inv(a))


@pytest.mark.parametrize("name", ["numpy", "jax"])
def test_backends_without_level_batching_never_build_a_schedule(name, schedule_builds):
    assert not by_name(name).batches_elimination_levels
    with jax.enable_x64():
        for query in _direct_queries(np.asarray if name == "numpy" else jnp.asarray):
            plan = _plan(query, backend=name)
            with stx.use_backend(name):
                assert plan.results(query).ok
            assert not any("schedule" in dict(ins.static) for ins in plan._program.body)
    assert schedule_builds == []
    assert elimination_levels.cache_info().currsize == 0
    assert substitution_levels.cache_info().currsize == 0


@pytest.mark.torch
def test_sparse_qr_factorization_never_builds_an_elimination_schedule(torch, schedule_builds):
    from structax.families.sparse.direct import analyze_sparse_qr, kernels

    a = static_sparse(torch.ones(5), (0, 1, 2, 3, 3), (0, 1, 2, 0, 2), (4, 3))
    analysis = analyze_sparse_qr(a)
    table = by_name("torch").kernels
    upper, cosine, sine, good = table["_sparse_qr_factor"](a.values, analysis=analysis)
    table["_sparse_qr_apply"](cosine, sine, torch.ones(4), analysis=analysis, adjoint=True)
    assert good and kernels._schedule_entries(None) == 0
    assert schedule_builds == []


@pytest.mark.torch
def test_torch_packs_indices_at_the_first_execution_and_shares_them(torch, schedule_builds):
    n, rows, cols = _grid(4, 2)
    values = torch.full((len(rows),), -1.0, dtype=torch.float64)
    values[:n] = 5.0
    a = _operator("cholesky", values, rows, cols, n)
    query = stx.solve(a, torch.ones(n, dtype=torch.float64)), stx.diagonal(stx.inv(a))
    plan = _plan(query)
    (factor,), (inverse,) = _steps(plan, "_sparse_eliminate"), _steps(plan, "_sparse_selected")
    schedule = dict(factor.static)["schedule"]
    assert dict(inverse.static)["schedule"] is schedule
    # The detector fires: planning reads the layout to price the plan, but no table.
    assert "EliminationLevels.layout" in schedule_builds
    assert not any(name.endswith("tables") for name in schedule_builds)
    assert not schedule.materialized

    for _ in range(2):
        assert all(result.ok for result in plan.results(query))
    assert schedule.materialized
    assert schedule_builds.count("EliminationLevels.tables") == 1
    assert schedule_builds.count("SubstitutionLevels.tables") == 2


# Values against the scalar recurrences.


def _factor_case(kind, graph, n, dtype, rng):
    rows, cols = _pattern(graph, n, rng)
    analysis = analyze_sparse(static_sparse(np.ones(len(rows)), rows, cols, (n, n)))
    ptr = np.asarray(analysis.column_ptr, dtype=np.int32)
    lower = _random(rng, analysis.nnz, dtype)
    upper = _random(rng, analysis.nnz if kind == "lu" else 0, dtype)
    diagonal = 3.0 * n * (np.where(np.arange(n) % 3, 1, -1) if kind != "cholesky" else 1)
    lower[ptr[:-1]] = diagonal
    if kind == "lu":
        upper[ptr[:-1]] = diagonal
    counts = np.diff(ptr)
    options = {
        "kind": kind,
        "work": int(np.sum((counts - 1) * counts // 2)),
        "depth": int(counts.max()).bit_length(),
    }
    indices = np.asarray(analysis.rows, dtype=np.int32), ptr
    return lower, upper, indices, options, elimination_levels(analysis.rows, analysis.column_ptr)


def _compare(actual, expected, dtype):
    for value, reference in zip(actual, expected, strict=True):
        value = value.numpy()
        assert value.shape == reference.shape and value.dtype == reference.dtype
        scale = np.abs(reference).max(initial=0)
        tolerance = 200 * np.finfo(dtype).eps * scale
        np.testing.assert_allclose(value, reference, rtol=0, atol=tolerance)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
@pytest.mark.parametrize("graph", ["path", "star", "forest", "random", "empty"])
def test_kernels_match_the_scalar_recurrences(torch, graph, kind, dtype):
    rng = np.random.default_rng(17)
    scalar, batched = by_name("numpy").kernels, by_name("torch").kernels
    tensor = torch.from_numpy
    for n in (1, 2, 19):
        lower, upper, indices, options, schedule = _factor_case(kind, graph, n, dtype, rng)
        *expected, good = scalar["_sparse_eliminate"](lower, *indices, upper, **options)
        *actual, valid = batched["_sparse_eliminate"](
            tensor(lower), None, None, tensor(upper), schedule=schedule, **options
        )
        assert good and valid
        _compare(actual, expected, dtype)

        lower, upper = expected
        unit = kind != "cholesky"
        if kind == "ldlt":
            upper = lower[indices[1][:-1]]
        options["unit"] = unit
        expected = scalar["_sparse_selected"](lower, upper, *indices, **options)
        factors = tensor(lower), tensor(upper)
        _compare(
            batched["_sparse_selected"](*factors, None, None, schedule=schedule, **options),
            expected,
            dtype,
        )
        if kind == "lu":
            continue
        inverse = expected[0]
        directions = _random(rng, lower.shape, dtype), _random(rng, lower.shape, dtype)
        for name in ("_sparse_selected_tangent", "_sparse_selected_adjoint"):
            _compare(
                batched[name](
                    *factors,
                    tensor(inverse),
                    *map(tensor, directions),
                    None,
                    None,
                    schedule=schedule,
                    **options,
                ),
                scalar[name](lower, upper, inverse, *directions, *indices, **options),
                dtype,
            )


@pytest.mark.torch
def test_kernels_read_concrete_indices_without_a_schedule(torch):
    rng = np.random.default_rng(2)
    lower, upper, indices, options, schedule = _factor_case("lu", "random", 9, "float64", rng)
    arrays = torch.from_numpy(lower), *map(torch.from_numpy, indices), torch.from_numpy(upper)
    direct = _sparse_eliminate(*arrays, **options)
    scheduled = _sparse_eliminate(*arrays, schedule=schedule, **options)
    assert all(map(torch.equal, direct, scheduled))


@pytest.mark.torch
def test_split_batches_give_the_same_factor(torch, monkeypatch):
    """A level larger than one batch uses several, with the same entries."""
    rng = np.random.default_rng(4)
    lower, upper, indices, options, schedule = _factor_case("lu", "forest", 40, "float64", rng)
    assert schedule.layout.steps
    monkeypatch.setattr(sparse_schedule, "_BATCH_ENTRIES", 8)
    split = EliminationLevels(schedule.rows, schedule.ptr)
    assert len(split.layout.steps) > len(schedule.layout.steps)
    assert split.batch_entries < schedule.batch_entries
    arrays = torch.from_numpy(lower), None, None, torch.from_numpy(upper)
    kernel = by_name("torch").kernels["_sparse_eliminate"]
    for a, b in zip(
        kernel(*arrays, schedule=split, **options),
        kernel(*arrays, schedule=schedule, **options),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-14, atol=1e-14)


# Failures.


@pytest.mark.torch
@pytest.mark.parametrize(
    ("kind", "entries"),
    [
        ("cholesky", [1.0, 2.0, 2.0, 1.0]),
        ("cholesky", [-1.0, 0.0, 0.0, 1.0]),
        ("cholesky", [np.nan, 0.0, 0.0, 1.0]),
        ("ldlt", [1.0, 1.0, 1.0, 1.0]),
        ("ldlt", [0.0, 1.0, 1.0, 0.0]),
        ("ldlt", [1.0, np.inf, np.inf, 1.0]),
        ("ldlt", [1.0, 2.0, 3.0, 1.0]),
        ("lu", [1.0, 2.0, 1.0, 2.0]),
        ("lu", [0.0, 1.0, 0.0, 1.0]),
        ("lu", [1.0, np.nan, 1.0, 5.0]),
    ],
)
def test_failed_factorizations_report_the_status_of_numpy(torch, kind, entries):
    """A failed block in a direct sum masks every answer, on both backends alike."""
    n = 5
    rows = [0, 0, 1, 1, 2, 3, 4]
    cols = [0, 1, 0, 1, 2, 3, 4]
    values = np.array([*entries, 3.0, 4.0, 5.0])
    answers = {}
    for name, array in (("numpy", np.asarray), ("torch", torch.as_tensor)):
        with stx.use_backend(name):
            a = _operator(kind, array(values), rows, cols, n, ordering="natural")
            queries = stx.solve(a, array(np.ones(n))), stx.diagonal(stx.inv(a))
            answers[name] = stx.results(queries, limits=LIMITS)
    for reference, result in zip(answers["numpy"], answers["torch"], strict=True):
        assert int(reference.status) == int(result.status) != 0
        assert np.isnan(np.asarray(result.value)).all()
        assert np.isnan(np.asarray(reference.value)).all()


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("orientation", ["plain", "adjoint"])
@pytest.mark.parametrize(("unit", "pivot"), [(False, 2.0), (False, 0.0), (False, 1e-18), (True, 0)])
def test_triangular_solve_of_any_pattern_checks_its_pivots(torch, dtype, orientation, unit, pivot):
    rng = np.random.default_rng(6)
    n = 11
    support = np.tril(rng.random((n, n)) < 0.3, -1) | np.eye(n, dtype=bool)
    support[4, 2] = True
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(support))
    matrix = np.where(support, 0.2 * _random(rng, (n, n), dtype) + 2 * np.eye(n), 0)
    matrix[2 if orientation == "adjoint" else 4, 2 if orientation == "adjoint" else 4] = pivot
    rhs = _random(rng, (n, 3), dtype)
    answers = []
    for name, array in (("numpy", np.asarray), ("torch", torch.as_tensor)):
        with stx.use_backend(name):
            a = SparseTriangular(array(matrix[rows, cols]), rows, cols, (n, n), unit=unit)
            a = a.H if orientation == "adjoint" else a
            answers.append(stx.results(stx.solve(a, array(rhs)), limits=LIMITS))
    reference, result = answers
    np.testing.assert_array_equal(np.asarray(result.status), reference.status)
    succeeds = unit or pivot == 2.0
    assert bool((np.asarray(result.status) == 0).all()) == succeeds
    np.testing.assert_allclose(np.asarray(result.value), reference.value, rtol=1e-12)
    if succeeds:
        dense = matrix - np.diag(np.diag(matrix)) + np.eye(n) if unit else matrix
        dense = dense.conj().T if orientation == "adjoint" else dense
        np.testing.assert_allclose(dense @ np.asarray(result.value), rhs, atol=1e-12)


# Cancellation among the updates of one level.


def _star(kind, dtype, hub):
    """Leaves coupled only to a last hub, with an exact Schur complement of `hub`.

    The summed updates of the leaves absorb the diagonal entry of the hub. At `hub` = 0
    the matrix is exactly singular, and all its entries are exact in `dtype`.
    """
    single = np.dtype(dtype) == np.float32
    big = 2.0**13 if single else 2.0**27
    if kind in ("cholesky", "many"):
        # 1 + m t² with t² a quarter of the machine epsilon or less, which 1 + t² rounds
        # away. With many leaves the loss exceeds any fixed multiple of the epsilon.
        count = 1024 if kind == "many" else 8 if single else 4
        small = 2.0 ** (-13 if single else -27)
        kind, leaves = "cholesky", np.ones(count + 1)
        left = right = np.array([1.0] + [small] * count)
        corner = 1.0 + count * small**2
    elif kind == "ldlt":
        leaves, corner = np.array([1.0, 1.0, -1.0]), 1.0
        left = right = np.array([big, 1.0, big])
    else:
        leaves, left = np.ones(3), np.array([big, 1.0, big])
        right, corner = np.array([big, 1.0, -big]), 1.0
    m = len(leaves)
    rows = [*range(m + 1), *[m] * m, *range(m)]
    cols = [*range(m + 1), *range(m), *[m] * m]
    values = np.concatenate([leaves, [corner + hub], left, right])
    assert (values.astype(dtype) == values).all()
    return kind, values.astype(dtype), rows, cols, m + 1


STARS = ["cholesky", "many", "ldlt", "lu"]


def _star_queries(kind, values, rows, cols, n, b):
    a = _operator(kind, values, rows, cols, n, ordering="natural")
    return stx.solve(a, b), stx.diagonal(stx.inv(a)), stx.logabsdet(a)


@pytest.mark.torch
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("star", STARS)
def test_an_exactly_singular_star_fails_on_every_backend(torch, star, dtype, verify):
    kind, values, rows, cols, n = _star(star, dtype, 0.0)
    arrays = {"numpy": np.asarray, "jax": jnp.asarray, "torch": torch.as_tensor}
    with jax.enable_x64():
        for name, array in arrays.items():
            with stx.use_backend(name):
                # A zero right-hand side has a zero residual for any factor.
                b = array(np.zeros(n, dtype=dtype))
                queries = _star_queries(kind, array(values), rows, cols, n, b)
                plan = stx.plan(queries, limits=LIMITS, verify_residuals=verify)
                for result in plan.results(queries):
                    assert int(result.status) != 0, name
                    assert np.isnan(np.asarray(result.value)).all(), name


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("star", STARS)
def test_derivatives_at_an_exactly_singular_star_are_nan(torch, star, dtype):
    kind, values, rows, cols, n = _star(star, dtype, 0.0)

    def answer(v):
        return stx.compute(
            stx.logabsdet(_operator(kind, v, rows, cols, n, ordering="natural")), limits=LIMITS
        )

    with jax.enable_x64():
        point = jnp.asarray(values)
        assert jnp.isnan(jax.grad(answer)(point)).any()
        assert jnp.isnan(jax.jvp(answer, (point,), (jnp.ones_like(point),))[1])
    point = torch.from_numpy(values)
    leaf = point.clone().requires_grad_()
    answer(leaf).backward()
    assert leaf.grad.isnan().any()
    assert torch.func.jvp(answer, (point,), (torch.ones_like(point),))[1].isnan()


@pytest.mark.torch
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("star", STARS)
def test_a_resolved_pivot_next_to_a_singular_star_succeeds(torch, star, dtype, verify):
    """The scale of the updates must not refuse a pivot that they leave well resolved."""
    single = dtype == "float32"
    # In units of the largest update: far above the machine epsilon, and far below one.
    size = 1.0 if star in ("cholesky", "many") else 2.0 ** (26 if single else 54)
    hub = size * 2.0 ** (-9 if single else -30)
    kind, values, rows, cols, n = _star(star, dtype, hub)
    b = torch.zeros(n, dtype=torch.as_tensor(values).dtype)
    b[-1] = hub
    queries = _star_queries(kind, torch.from_numpy(values), rows, cols, n, b)
    plan = stx.plan(queries, limits=LIMITS, verify_residuals=verify)
    solution, diagonal, logabsdet = plan.results(queries)
    assert solution.ok and diagonal.ok and logabsdet.ok
    # The last unknown is the right-hand side over the exact Schur complement `hub`.
    assert abs(float(solution.value[-1]) - 1) < 0.1
    assert abs(float(diagonal.value[-1]) * hub - 1) < 0.1
    assert abs(float(logabsdet.value) - np.log(hub)) < 0.1


# Errors that a pivot inherits from earlier levels.


def _inherited(kind, dtype, n, hub=0.0):
    """A coupled pair whose second pivot t loses accuracy, above t times a path Laplacian.

    The Laplacian is singular, and so is the matrix at `hub` = 0. Its last pivot is then the
    roundoff of the second one, which its own updates of size t do not show.
    """
    real = np.zeros(0, dtype).real.dtype
    k, t = (41.0, 2.0**-9) if real == np.float32 else (49.0, 2.0**-30)
    x, y, z = {"cholesky": (2.0, 2.0, 2.0), "ldlt": (k * k, k, k), "lu": (k, 1.0, k)}[kind]
    m = n - 1
    laplacian = np.diag(np.full(m, 2.0)) + np.eye(m, k=1) + np.eye(m, k=-1)
    laplacian[0, 0] = laplacian[-1, -1] = 1.0
    matrix = np.zeros((n, n))
    matrix[0, 0], matrix[0, 1], matrix[1, 0] = x, z, y
    matrix[1:, 1:] = t * laplacian
    matrix[1, 1] += y * z / x
    matrix[-1, -1] += hub * t
    if np.dtype(dtype).kind == "c":
        # A diagonal unitary congruence with exact entries.
        phase = 1j ** (np.arange(n) % 4)
        matrix = phase[:, None] * matrix * phase.conj()
    assert (matrix.astype(dtype) == matrix).all()
    return matrix.astype(dtype), hub * t


def _of_matrix(kind, matrix, array, ordering="natural"):
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(matrix))
    return _operator(kind, array(matrix[rows, cols]), rows, cols, len(matrix), ordering=ordering)


INHERITED = [
    *product(PROPERTIES, ("float32", "float64"), (3, 16)),
    *product(PROPERTIES, ("complex64", "complex128"), (16,)),
]


@pytest.mark.parametrize("mode", ["numpy", "jax", "jit"])
@pytest.mark.parametrize(("kind", "dtype", "n"), INHERITED)
def test_scalar_elimination_inherited_pivot_error(kind, dtype, n, mode):
    singular, _ = _inherited(kind, dtype, n)
    healthy, shift = _inherited(kind, dtype, n, hub=0.5)
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(singular))

    def answer(values):
        a = _operator(kind, values, rows, cols, n, ordering="natural")
        result = stx.results(stx.logabsdet(a), limits=LIMITS)
        return result.status, result.value

    array = np.asarray if mode == "numpy" else jnp.asarray
    evaluate = jax.jit(answer) if mode == "jit" else answer
    with stx.use_backend("numpy" if mode == "numpy" else "jax"):
        status, value = evaluate(array(healthy[rows, cols]))
        assert int(status) == stx.Status.OK
        expected = np.log(healthy[0, 0].real) + (n - 2) * np.log(2 * shift) + np.log(shift)
        np.testing.assert_allclose(value, expected, atol=2e-3)
        status, value = evaluate(array(singular[rows, cols]))
        assert int(status) != stx.Status.OK
        assert np.isnan(value)


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_scalar_inherited_failure_under_jax_transforms(kind, dtype):
    singular, _ = _inherited(kind, dtype, 3)
    healthy, _ = _inherited(kind, dtype, 3, hub=0.5)
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(singular))

    def answer(values):
        a = _operator(kind, values, rows, cols, 3, ordering="natural")
        return stx.compute(stx.logabsdet(a), limits=LIMITS)

    def derivatives(values):
        value, tangent = jax.jvp(answer, (values,), (jnp.ones_like(values),))
        return value, tangent, jax.grad(answer)(values)

    batch = jnp.asarray(np.stack([a[rows, cols] for a in (singular, healthy)]))
    with stx.use_backend("jax"):
        for output in derivatives(batch[0]):
            assert np.isnan(output).all()
        for output in jax.jit(jax.vmap(derivatives))(batch):
            assert np.isnan(output[0]).all()
            assert np.isfinite(output[1]).all()


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_scalar_pivot_error_preserves_mixed_scales(kind, dtype):
    # A single absolute error scale or squaring unscaled bounds loses one block.
    exponent = 100 if np.finfo(dtype).bits == 32 else 900
    block = np.array([[4, 1, -1], [1, 4, 1], [-1, 1, 4]], dtype=dtype)
    if np.iscomplexobj(block):
        block[1, 0], block[0, 1] = 1 + 1j, 1 - 1j
    if kind == "ldlt":
        block[1, 1] *= -1
    if kind == "lu":
        block[0, 2] = 2
    matrix = np.kron(np.diag([2.0**exponent, 2.0**-exponent]), block).astype(dtype)
    expected = 2 * np.linalg.slogdet(block.astype(np.complex128)).logabsdet
    for backend, array in (("numpy", np.asarray), ("jax", jnp.asarray)):
        with stx.use_backend(backend):
            a = _of_matrix(kind, matrix, array)
            result = stx.results(stx.logabsdet(a), limits=LIMITS)
            assert result.ok
            np.testing.assert_allclose(result.value, expected, rtol=5e-6)


def _check_scalar_logabsdet(kind, matrix, expected):
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(matrix))

    def answer(values):
        a = _operator(kind, values, rows, cols, len(matrix), ordering="natural")
        result = stx.results(stx.logabsdet(a), limits=LIMITS)
        return result.status, result.value

    for backend, array, evaluate in (
        ("numpy", np.asarray, answer),
        ("jax", jnp.asarray, answer),
        ("jax", jnp.asarray, jax.jit(answer)),
    ):
        with stx.use_backend(backend):
            status, value = evaluate(array(matrix[rows, cols]))
        if expected is None:
            assert int(status) == stx.Status.UNRESOLVED
            assert np.isnan(value)
        else:
            assert int(status) == stx.Status.OK
            np.testing.assert_allclose(value, expected, rtol=3e-6, atol=1e-7)


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_scalar_negligible_subnormal_input(kind, dtype):
    t = np.finfo(dtype).tiny / 4
    _check_scalar_logabsdet(kind, np.array([[1, t], [t, 1]], dtype), 0)
    if np.dtype(dtype).kind == "c":
        _check_scalar_logabsdet(kind, np.array([[1, -1j * t], [1j * t, 1]], dtype), 0)


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_negligible_multiplier(kind, dtype):
    # Normal entries can give a subnormal multiplier without affecting the determinant.
    x, y = (1e4, 1e-37) if dtype == "float32" else (1e20, 1e-300)
    matrix = np.array([[x, 1 if kind == "lu" else y], [y, -1 if kind == "ldlt" else 1]], dtype)
    _check_scalar_logabsdet(kind, matrix, np.log(x))


def test_scalar_negligible_multipliers_across_columns():
    matrix = np.full((20, 20), 1e-37, dtype=np.float32)
    np.fill_diagonal(matrix, [1e4, 1] * 10)
    _check_scalar_logabsdet("ldlt", matrix, 10 * np.log(1e4))


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_scaled_pivots(kind, dtype):
    # A diagonal congruence of [[4, 1], [1, 4]] needs repeated equilibration.
    s = 1e16 if dtype == "float32" else 1e34
    _check_scalar_logabsdet(kind, np.array([[4 * s, 1], [1, 4 / s]], dtype), np.log(15))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_lu_subnormal_schur_update(dtype):
    if dtype == "float32":
        b, d, e = 2.0**-65, 2.0**-125, 2.0**-120
    else:
        b, d, e = 2.0**-515, 2.0**-1020, 2.0**-1015
    # Choose the last pivot to vanish, dividing before multiplying to avoid
    # underflow in the reference. Flushing b² leaves a spurious finite pivot.
    f = b * b + (e - b * b) * ((e - b * b) / (d - b * b))
    _check_scalar_logabsdet("lu", np.array([[1, b, b], [b, d, e], [b, e, f]], dtype), None)


@pytest.mark.parametrize("phase", [1.0, 1j])
def test_scalar_lu_subnormal_upper_update(phase):
    # The update to the initially zero (1, 2) entry cancels the final pivot.
    b, d, e = 2.0**-65, 2.0**-125, 2.0**-120
    dtype = np.complex64 if phase == 1j else np.float32
    matrix = np.array([[1, 0, b * phase], [b, d, 0], [0, e, -d * phase]], dtype)
    _check_scalar_logabsdet("lu", matrix, None)


@pytest.mark.parametrize("phase", [1.0, 1 + 0j, 1j])
def test_scalar_lu_subnormal_lower_difference(phase):
    # A difference of 2**-130 in the last row cancels the last pivot.
    # Rotating the row puts that difference in the imaginary component.
    b, d = 2.0**-63, 2.0**-125
    dtype = np.complex64 if isinstance(phase, complex) else np.float32
    matrix = np.array([[1, b, 0], [0, b, 1], [2 * b, (1 + 2.0**-5) * d, 2.0**-67]], dtype)
    matrix[2] *= phase
    _check_scalar_logabsdet("lu", matrix, None)

    # Equal operands cancel exactly, leaving the product of the diagonal entries.
    matrix[2, 1] = phase * d
    _check_scalar_logabsdet("lu", matrix, -130 * np.log(2))


def test_scalar_lu_subnormal_upper_difference():
    # The first upper update leaves half the smallest normal number.
    b, t = 2.0**-63, 2.0**-126
    matrix = np.array([[1, 0, b], [b, 2 * t, 1.5 * t], [0, 2.0**-120, 2.0**-122]], np.float32)
    _check_scalar_logabsdet("lu", matrix, None)
    matrix[1, 2] = t
    _check_scalar_logabsdet("lu", matrix, -247 * np.log(2))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_lu_cannot_drop_a_subnormal_multiplier(dtype):
    # The second row is the first times 1/big. That multiplier can be
    # flushed either on reading the input or on dividing by the pivot.
    big = 2.0 ** (np.finfo(dtype).maxexp - 1)
    for x, y in ((1, 1 / big), (big, 1)):
        matrix = np.array([[x, big], [y, 1]], dtype=dtype)
        for backend, array in (("numpy", np.asarray), ("jax", jnp.asarray)):
            with stx.use_backend(backend):
                a = _of_matrix("lu", matrix, array)
                result = stx.results(stx.logabsdet(a), limits=LIMITS)
                assert int(result.status) == stx.Status.UNRESOLVED
                assert np.isnan(result.value)


@pytest.mark.torch
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(("kind", "dtype", "n"), INHERITED)
def test_a_pivot_below_the_error_of_an_earlier_pivot_fails(torch, kind, dtype, n, verify):
    matrix, _ = _inherited(kind, dtype, n)
    a = _of_matrix(kind, matrix, torch.as_tensor)
    b = torch.zeros(n, dtype=torch.as_tensor(matrix).dtype)
    queries = stx.solve(a, b), stx.diagonal(stx.inv(a)), stx.logabsdet(a)
    for result in stx.plan(queries, limits=LIMITS, verify_residuals=verify).results(queries):
        assert int(result.status) != 0
        assert result.value.isnan().all()


@pytest.mark.torch
@pytest.mark.parametrize(("kind", "dtype", "n"), INHERITED)
def test_derivatives_below_the_error_of_an_earlier_pivot_are_nan(torch, kind, dtype, n):
    matrix, _ = _inherited(kind, dtype, n)
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(matrix))

    def answer(v):
        return stx.compute(
            stx.logabsdet(_operator(kind, v, rows, cols, n, ordering="natural")), limits=LIMITS
        )

    point = torch.from_numpy(matrix[rows, cols])
    leaf = point.clone().requires_grad_()
    answer(leaf).backward()
    assert leaf.grad.isnan().any()
    assert torch.func.jvp(answer, (point,), (torch.ones_like(point),))[1].isnan()


@pytest.mark.torch
@pytest.mark.parametrize(("kind", "dtype", "n"), INHERITED)
def test_a_pivot_above_the_error_of_an_earlier_pivot_succeeds(torch, kind, dtype, n):
    # The last pivot of the Laplacian part is `hub`, up to the error of the second pivot.
    matrix, hub = _inherited(kind, dtype, n, hub=0.5)
    result = stx.results(stx.logabsdet(_of_matrix(kind, matrix, torch.as_tensor)), limits=LIMITS)
    exact = np.log({"cholesky": 2.0, "ldlt": 41.0**2, "lu": 41.0}[kind])
    if np.zeros(0, dtype).real.dtype == np.float64 and kind != "cholesky":
        exact = np.log({"ldlt": 49.0**2, "lu": 49.0}[kind])
    assert result.ok
    assert abs(float(result.value) - (exact + (n - 2) * np.log(2 * hub) + np.log(hub))) < 0.1


def _two_branches(kind, dtype, signs):
    """Two copies of the singular pair meet at a last hub, with couplings of these signs.

    The errors of both branches then reach the last pivot with these signs. The positions
    once had equal codes in a fixed table of random signs, so opposite errors cancelled.
    """
    n, hub = 479, 478
    pair, _ = _inherited(kind, dtype, 3)
    matrix = np.eye(n, dtype=dtype)
    for (i, j), sign in zip(((193, 325), (214, 477)), signs, strict=True):
        matrix[np.ix_([i, j], [i, j])] = pair[:2, :2]
        matrix[j, hub], matrix[hub, j] = sign * pair[1, 2], sign * pair[2, 1]
    matrix[hub, hub] = 2 * pair[2, 2]
    return matrix


SCALARS = ("float32", "float64", "complex64", "complex128")


@pytest.mark.torch
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("signs", [(1, 1), (1, -1)])
@pytest.mark.parametrize("dtype", SCALARS)
@pytest.mark.parametrize("kind", PROPERTIES)
def test_errors_of_separate_branches_cannot_cancel(torch, kind, dtype, signs, verify):
    matrix = _two_branches(kind, dtype, signs)
    a = _of_matrix(kind, matrix, torch.as_tensor)
    b = torch.zeros(len(matrix), dtype=torch.as_tensor(matrix).dtype)
    queries = stx.solve(a, b), stx.diagonal(stx.inv(a)), stx.logabsdet(a)
    for result in stx.plan(queries, limits=LIMITS, verify_residuals=verify).results(queries):
        assert int(result.status) != 0
        assert result.value.isnan().all()


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("kind", PROPERTIES)
def test_derivatives_below_the_errors_of_two_branches_are_nan(torch, kind, dtype):
    matrix = _two_branches(kind, dtype, (1, -1))
    rows, cols = (tuple(v.tolist()) for v in np.nonzero(matrix))

    def answer(v):
        a = _operator(kind, v, rows, cols, len(matrix), ordering="natural")
        return stx.compute(stx.logabsdet(a), limits=LIMITS)

    point = torch.from_numpy(matrix[rows, cols])
    leaf = point.clone().requires_grad_()
    answer(leaf).backward()
    assert leaf.grad.isnan().any()
    assert torch.func.jvp(answer, (point,), (torch.ones_like(point),))[1].isnan()


@pytest.mark.torch
@pytest.mark.parametrize("dtype", SCALARS)
@pytest.mark.parametrize("kind", PROPERTIES)
def test_the_pivot_error_bounds_the_error_of_every_pivot(torch, monkeypatch, kind, dtype):
    """Compare the bound with the exact error from a factorization in rational arithmetic."""
    from structax.backends import torch_sparse

    squares, pivot_error = [], torch_sparse._inherited

    def record(sweep, factor, local):
        squares.append(pivot_error(sweep, factor, local))
        return squares[-1]

    monkeypatch.setattr(torch_sparse, "_inherited", record)
    monkeypatch.setattr(torch_sparse, "_balance", lambda rows, cols, a, b, n: [a.new_ones(n)] * 2)
    rng = np.random.default_rng(47)
    eliminate = by_name("torch").kernels["_sparse_eliminate"]
    for graph in ("path", "star", "forest", "random"):
        lower, upper, _, options, schedule = _factor_case(kind, graph, 14, dtype, rng)
        # Pivots of the size of the updates lose more accuracy than dominant ones.
        lower[list(schedule.ptr[:-1])] /= 6
        if kind == "lu":
            upper[list(schedule.ptr[:-1])] /= 6
        arrays = torch.from_numpy(lower), None, None, torch.from_numpy(upper)
        first, second, _ = eliminate(*arrays, schedule=schedule, **options)
        bound = torch.empty_like(squares[0])
        bound[schedule.tables.columns] = (squares[0] * squares[-1]).sqrt()
        squares.clear()
        pivots = (second if kind == "lu" else first)[list(schedule.ptr[:-1])].tolist()
        exact = _exact_pivots(kind, lower, upper, schedule)
        for value, reference, limit in zip(pivots, exact, bound.tolist(), strict=True):
            real, imaginary = Fraction(complex(value).real), Fraction(complex(value).imag)
            if kind == "cholesky":
                real = real**2
            error = abs(complex(float(real - reference[0]), float(imaginary - reference[1])))
            assert error <= limit


def _exact_pivots(kind, lower, upper, schedule):
    """Pivots of unpivoted elimination as pairs of rational real and imaginary parts."""

    def exact(z):
        z = complex(z)
        return Fraction(z.real), Fraction(z.imag)

    def times(x, y):
        return x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]

    n, zero = schedule.n, (Fraction(0), Fraction(0))
    matrix = [[zero] * n for _ in range(n)]
    for j in range(n):
        for p in range(schedule.ptr[j], schedule.ptr[j + 1]):
            i = schedule.rows[p]
            matrix[i][j] = exact(lower[p])
            matrix[j][i] = exact(upper[p] if kind == "lu" else np.conj(lower[p]))
    for j in range(n):
        re, im = matrix[j][j]
        size = re**2 + im**2
        inverse = re / size, -im / size
        for i in range(j + 1, n):
            factor = times(matrix[i][j], inverse)
            for k in range(j + 1, n):
                change = times(factor, matrix[j][k])
                matrix[i][k] = tuple(x - y for x, y in zip(matrix[i][k], change, strict=True))
    return [matrix[j][j] for j in range(n)]


@pytest.mark.torch
@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_inherited_errors_do_not_grow_on_well_conditioned_matrices(torch, kind, dtype):
    """Dense fronts and long chains, where a recursion on magnitudes grows exponentially.

    For the correlation matrix it exceeds the pivots by 1e10 at n = 120 in float64, and
    the condition number is below 400.
    """
    distance = np.abs(np.subtract.outer(np.arange(300), np.arange(300)))
    correlation = 0.9**distance
    path = 2.0 * (distance == 0) - (distance == 1)
    for matrix in (correlation[:120, :120], correlation[:200, :200], path):
        matrix = matrix.astype(dtype)
        result = stx.results(
            stx.logabsdet(_of_matrix(kind, matrix, torch.as_tensor)), limits=LIMITS
        )
        assert result.ok
        expected = np.linalg.slogdet(matrix.astype(np.float64)).logabsdet
        np.testing.assert_allclose(float(result.value), expected, rtol=1e-3)


@pytest.mark.torch
def test_the_pivot_test_accepts_badly_scaled_general_matrices(torch):
    rng = np.random.default_rng(43)
    n = 40
    band = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < 3
    matrix = np.where(band, rng.normal(size=(n, n)), 0) + 6 * np.eye(n)
    matrix = 10.0 ** rng.uniform(-5, 5, (n, 1)) * matrix * 10.0 ** rng.uniform(-5, 5, n)
    result = stx.results(stx.logabsdet(_of_matrix("lu", matrix, torch.as_tensor)), limits=LIMITS)
    assert result.ok
    np.testing.assert_allclose(float(result.value), np.linalg.slogdet(matrix).logabsdet, rtol=1e-12)


# Saved plans.


@pytest.mark.torch
@pytest.mark.parametrize(
    ("kind", "ordering"), [*product(PROPERTIES, ("natural", "amd")), ("triangular", None)]
)
def test_a_loaded_plan_rebuilds_its_schedule_at_the_first_execution(
    torch, schedule_builds, tmp_path, kind, ordering
):
    rng = np.random.default_rng(41)
    n, rows, cols = _grid(4, 2)
    b = torch.from_numpy(rng.normal(size=n))
    if kind == "triangular":
        pairs = sorted((i, j) for i, j in zip(rows, cols, strict=True) if i >= j)
        lower_rows, lower_cols = map(tuple, zip(*pairs, strict=True))
        values = torch.tensor([4.0 if i == j else -1.0 for i, j in pairs], dtype=torch.float64)
        query = (stx.solve(SparseTriangular(values, lower_rows, lower_cols, (n, n)), b),)
    else:
        values = torch.from_numpy(_values(kind, rows, cols, n, "float64", rng))
        a = _operator(kind, values, rows, cols, n, ordering=ordering)
        query = stx.solve(a, b), stx.diagonal(stx.inv(a)), stx.logabsdet(a)

    def schedules(plan):
        static = [dict(ins.static) for ins in plan._program.body]
        return [options["schedule"] for options in static if "schedule" in options]

    plan = _plan(query)
    # Run first, so that the saved schedules hold tables that must not be written.
    expected = plan.results(query)
    assert schedules(plan) and all(s.materialized for s in schedules(plan))
    path = tmp_path / "plan.json"
    stx.serialization.save_plan(plan, path)
    schedule_builds.clear()
    loaded = stx.serialization.load_plan(path)
    assert schedules(loaded) == schedules(plan)
    assert not any(s.materialized for s in schedules(loaded))
    # Validation assembles the selected rules again. Pricing reads their layouts, which
    # the loaded program shares, but no table.
    distinct = {id(s) for s in schedules(loaded)}
    assert not any(name.endswith("tables") for name in schedule_builds)
    assert len(schedule_builds) == len(distinct)

    for result, reference in zip(loaded.results(query), expected, strict=True):
        assert result.ok and torch.equal(result.value, reference.value)
    assert all(s.materialized for s in schedules(loaded))
    assert sum(name.endswith("tables") for name in schedule_builds) == len(distinct)
    assert len(schedule_builds) == 2 * len(distinct)


def _tridiagonal(torch, n=5):
    rows = [*range(n), *range(1, n), *range(n - 1)]
    cols = [*range(n), *range(n - 1), *range(1, n)]
    values = torch.tensor([4.0] * n + [1.0] * (2 * n - 2), dtype=torch.float64)
    return _operator("cholesky", values, rows, cols, n, ordering="natural")


def _save(query, path):
    stx.serialization.save_plan(stx.plan(query, limits=LIMITS, verify_residuals=False), path)
    return json.loads(path.read_text())


def _rewrite(document, path):
    """Refresh the transport checksum, so that only the meaning of the record is wrong."""
    data = json.dumps(document["payload"], sort_keys=True, separators=(",", ":"))
    document["checksum"] = sha256(data.encode("ascii")).hexdigest()
    path.write_text(json.dumps(document))


def _records(document, name):
    found = document["payload"]["objects"]
    return [r for r in found if r.get("record", "").rsplit(".", 1)[-1] == name]


def _append(document, container):
    """Store a container of its own, which no other record shares."""
    document["payload"]["objects"].append(container)
    return {"ref": len(document["payload"]["objects"]) - 1}


@pytest.mark.torch
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(
    ("record", "field", "change"),
    [
        ("SubstitutionLevels", "lower", None),
        ("SubstitutionLevels", "cols", (0, 2)),
        ("SubstitutionLevels", "ptr", (2, 2)),
        ("EliminationLevels", "rows", (1, 2)),
        ("EliminationLevels", "ptr", (1, 1)),
        ("_SparsePermutation", "order", (0, 1)),
        ("_SelectedSparseTriangular", "rows", (1, 2)),
    ],
)
def test_a_changed_symbolic_record_is_refused_on_load(
    torch, tmp_path, record, field, change, shared
):
    a = _tridiagonal(torch)
    query = stx.solve(a, torch.ones(5, dtype=torch.float64)), stx.diagonal(stx.inv(a))
    path = tmp_path / "plan.json"
    document = _save(query, path)
    _rewrite(document, path)
    # The unchanged document loads, so the rewrite itself is not what fails below.
    assert stx.serialization.load_plan(path).results(query)[0].ok

    parts = _records(document, record)[0]["fields"]
    if change is None:
        parts[field] = not parts[field]
    else:
        position, value = change
        container = document["payload"]["objects"][parts[field]["ref"]]
        if not shared:
            container = json.loads(json.dumps(container))
            parts[field] = _append(document, container)
        assert container["items"][position] != value
        container["items"][position] = value
    _rewrite(document, path)
    with pytest.raises(ValueError, match="does not match|Invalid plan checkpoint"):
        stx.serialization.load_plan(path)


@pytest.mark.torch
def test_a_schedule_of_another_matrix_is_refused_on_load(torch, tmp_path):
    """Both patterns are valid in the plan and have equal sizes."""
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    cases = [_compile_case(torch, _PATTERNS[name]) for name in ("path", "star")]
    query = tuple(
        stx.solve(_operator("cholesky", *case, 5, ordering="natural"), b) for case in cases
    )
    path = tmp_path / "plan.json"
    document = _save(query, path)
    assert all(result.ok for result in stx.serialization.load_plan(path).results(query))
    first, second = (r["fields"] for r in _records(document, "EliminationLevels"))
    assert first != second
    first["rows"], second["rows"] = second["rows"], first["rows"]
    first["ptr"], second["ptr"] = second["ptr"], first["ptr"]
    _rewrite(document, path)
    with pytest.raises(ValueError, match="belongs to another matrix"):
        stx.serialization.load_plan(path)


def _shared_values(torch, kind, coupled="star"):
    """Two patterns that read one tensor of values, and so one input of the program."""
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    values, rows, cols = _compile_case(torch, _PATTERNS["path"])
    other = {"star": [(0, 4), (1, 4), (2, 4), (3, 4)], "moved": [(0, 1), (1, 2), (2, 4), (3, 4)]}
    _, *star = _compile_case(torch, other[coupled])
    pairs = (rows, cols), star
    if kind == "triangular":
        values = values[:9]
        pairs = tuple((r[:5] + c[5:9], c[:5] + r[5:9]) for r, c in ((p[0], p[1]) for p in pairs))
        pairs = tuple((tuple(map(max, r, c)), tuple(map(min, r, c))) for r, c in pairs)
        return [stx.solve(SparseTriangular(values, *p, (5, 5)), b) for p in pairs]
    return [stx.solve(_operator(kind, values, *p, 5, ordering="natural"), b) for p in pairs]


_SCHEDULES = {
    "eliminations": ("EliminationLevels", None, ("rows", "ptr")),
    "lower solves": ("SubstitutionLevels", True, ("cols", "ptr")),
    "upper solves": ("SubstitutionLevels", False, ("cols", "ptr")),
}


@pytest.mark.torch
@pytest.mark.parametrize("swapped", _SCHEDULES)
@pytest.mark.parametrize("kind", [*PROPERTIES, "triangular"])
def test_swapped_schedules_of_patterns_with_shared_values_are_refused(
    torch, tmp_path, kind, swapped
):
    if kind == "triangular" and swapped != "lower solves":
        pytest.skip("a supplied lower triangle has one schedule")
    query = tuple(_shared_values(torch, kind))
    path = tmp_path / "plan.json"
    document = _save(query, path)
    record, lower, names = _SCHEDULES[swapped]
    expected = stx.plan(query, limits=LIMITS, verify_residuals=False)(query)
    for value, reference in zip(stx.serialization.load_plan(path)(query), expected, strict=True):
        assert torch.equal(value, reference)
    first, second = (
        r["fields"] for r in _records(document, record) if r["fields"].get("lower") == lower
    )
    assert first != second
    for name in names:
        first[name], second[name] = second[name], first[name]
    _rewrite(document, path)
    with pytest.raises(ValueError, match="belongs to another matrix"):
        stx.serialization.load_plan(path)


@pytest.mark.torch
@pytest.mark.parametrize("op", ["_sparse_eliminate", "_sparse_substitute"])
def test_a_program_with_exchanged_schedules_is_refused(torch, tmp_path, op):
    """The selected rules keep their schedules. Only the instructions of the program swap."""
    query = tuple(_shared_values(torch, "cholesky", "moved"))
    path = tmp_path / "plan.json"
    document = _save(query, path)
    objects = document["payload"]["objects"]
    (assembled,) = _records(document, "Assembled")
    program = objects[assembled["fields"]["program"]["ref"]]["fields"]
    body = [objects[r["ref"]]["fields"] for r in objects[program["body"]["ref"]]["items"]]
    uses = [fields for fields in body if op in json.dumps(fields["op"])]
    # A solve with a Cholesky factor substitutes forward and then backward.
    first, second = uses if op == "_sparse_eliminate" else uses[::2]
    assert first["static"] != second["static"]
    first["static"], second["static"] = second["static"], first["static"]
    _rewrite(document, path)
    with pytest.raises(ValueError, match="does not match its rules"):
        stx.serialization.load_plan(path)


def _shared_logdets(torch, kind, second):
    """Determinants of two patterns that read one tensor of values."""
    values, rows, cols = _compile_case(torch, _PATTERNS["path"])
    _, *other = _compile_case(torch, second)
    pairs = (rows, cols), other
    operators = [_operator(kind, values, *p, 5, ordering="natural") for p in pairs]
    return tuple(map(stx.logabsdet, operators)), [_dense(torch, values, *p, 5) for p in pairs]


def _program_uses(document, op):
    """The instructions of one kernel in the saved program, in order."""
    objects = document["payload"]["objects"]
    (assembled,) = _records(document, "Assembled")
    program = objects[assembled["fields"]["program"]["ref"]]["fields"]
    body = [objects[r["ref"]]["fields"] for r in objects[program["body"]["ref"]]["items"]]
    return [fields for fields in body if op in json.dumps(fields["op"])]


def _refuse_exchange(document, path, first, second):
    """The selected rules keep their schedules. Only two instructions of the program swap."""
    assert first["static"] != second["static"]
    first["static"], second["static"] = second["static"], first["static"]
    _rewrite(document, path)
    with pytest.raises(ValueError, match="does not match its rules"):
        stx.serialization.load_plan(path)


# The elimination work of the path is 4. The second pattern does the same work or more.
_SECOND = {
    "same work": ((0, 1), (1, 2), (2, 4), (3, 4)),
    "more work": ((0, 1), (0, 2), (1, 2), (3, 4)),
}


@pytest.mark.torch
@pytest.mark.parametrize("second", _SECOND)
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_program_with_exchanged_eliminations_is_refused(torch, tmp_path, kind, second):
    query, matrices = _shared_logdets(torch, kind, _SECOND[second])
    path = tmp_path / "plan.json"
    document = _save(query, path)
    uses = _program_uses(document, "_sparse_eliminate")
    work = [dict(ins.static)["work"] for ins in _steps(_plan(query), "_sparse_eliminate")]
    assert (work[0] == work[1]) == (second == "same work")
    # The unchanged plan of both patterns loads and gives the right answers.
    for value, matrix in zip(stx.serialization.load_plan(path)(query), matrices, strict=True):
        torch.testing.assert_close(value, torch.linalg.slogdet(matrix).logabsdet)
    _refuse_exchange(document, path, *uses)


@pytest.mark.torch
@pytest.mark.parametrize("exchanged", ["forward", "backward", "directions of one solve"])
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_program_with_exchanged_substitutions_is_refused(torch, tmp_path, kind, exchanged):
    """Two solves differ in their schedules, and the directions of one also in an option."""
    first, second = _shared_values(torch, kind)
    single = exchanged == "directions of one solve"
    path = tmp_path / "plan.json"
    document = _save((first,) if single else (first, second), path)
    uses = _program_uses(document, "_sparse_substitute")
    # Each solve substitutes forward and then backward.
    assert len(uses) == (2 if single else 4)
    pair = uses if single else uses[exchanged == "backward" :: 2]
    _refuse_exchange(document, path, *pair)


def _content(document, value):
    """A saved value with its references resolved, to compare records by meaning."""
    if isinstance(value, dict):
        if set(value) == {"ref"}:
            return _content(document, document["payload"]["objects"][value["ref"]])
        return {k: _content(document, v) for k, v in value.items()}
    return [_content(document, v) for v in value] if isinstance(value, list) else value


def _instructions(document, op):
    """Every record of a kernel: the bodies of the candidates and the program."""
    found = [r["fields"] for r in _records(document, "Instruction")]
    return [fields for fields in found if fields["op"] in (op, {"kernel": op})]


def _change_statics(document, op, change):
    """Give each static record of a kernel its replacement, wherever it is used."""
    count = 0
    for fields in _instructions(document, op):
        static = change(fields["static"])
        count += static != fields["static"]
        fields["static"] = static
    # A change of only the candidate or only the program is another control.
    assert count >= 2


def _refuse_consistent_change(document, path):
    _rewrite(document, path)
    with pytest.raises(ValueError, match="do not follow from its operator|does not match|belongs"):
        stx.serialization.load_plan(path)


def _plain_load(query, path):
    """Save and load without a change, so that only a later change can be refused."""
    document = _save(query, path)
    expected = stx.plan(query, limits=LIMITS, verify_residuals=False)(query)
    for value, reference in zip(stx.serialization.load_plan(path)(query), expected, strict=True):
        assert (value == reference).all()
    return document


@pytest.mark.torch
@pytest.mark.parametrize("change", ["two backward", "two forward", "both exchanged"])
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_direction_changed_in_the_rules_and_the_program_is_refused(torch, tmp_path, kind, change):
    """The candidates and the program agree on the wrong direction of a substitution."""
    query = tuple(_shared_values(torch, kind)[:1])
    path = tmp_path / "plan.json"
    document = _plain_load(query, path)
    forward, backward = (
        fields["static"] for fields in _program_uses(document, "_sparse_substitute")
    )
    names = [_content(document, static) for static in (forward, backward)]
    assert names[0] != names[1]
    swaps = {
        "two backward": (backward, backward),
        "two forward": (forward, forward),
        "both exchanged": (backward, forward),
    }[change]
    _change_statics(
        document,
        "_sparse_substitute",
        lambda static: swaps[names.index(_content(document, static))],
    )
    _refuse_consistent_change(document, path)


def _set_option(document, name, change):
    """Replace one static option of a kernel, and keep the others."""
    objects = document["payload"]["objects"]

    def changed(static):
        items = []
        for ref in objects[static["ref"]]["items"]:
            key, value = objects[ref["ref"]]["items"]
            if key == name:
                ref = _append(document, {"container": "tuple", "items": [key, change(value)]})
            items.append(ref)
        return _append(document, {"container": "tuple", "items": items})

    return changed


@pytest.mark.torch
@pytest.mark.parametrize(
    ("op", "option", "change"),
    [
        ("_sparse_substitute", "unit", lambda v: not v),
        ("_sparse_eliminate", "kind", lambda v: "ldlt" if v == "cholesky" else "cholesky"),
        ("_sparse_eliminate", "work", lambda v: v + 1),
        ("_sparse_eliminate", "depth", lambda v: v + 1),
        ("_sparse_selected", "unit", lambda v: not v),
        ("_sparse_selected", "work", lambda v: v + 1),
        ("_sparse_selected", "depth", lambda v: v + 1),
    ],
)
@pytest.mark.parametrize("kind", PROPERTIES)
def test_an_option_changed_in_the_rules_and_the_program_is_refused(
    torch, tmp_path, kind, op, option, change
):
    a = _operator(kind, *_compile_case(torch, _PATTERNS["path"]), 5)
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    query = stx.solve(a, b), stx.diagonal(stx.inv(a))
    path = tmp_path / "plan.json"
    document = _plain_load(query, path)
    _change_statics(document, op, _set_option(document, option, change))
    _refuse_consistent_change(document, path)


@pytest.mark.torch
@pytest.mark.parametrize("kind", PROPERTIES)
def test_indices_changed_in_the_rules_and_the_program_are_refused(torch, tmp_path, kind):
    """The vectors that place the entries and the permutations are not free either."""
    a = _operator(kind, *_compile_case(torch, _PATTERNS["star"]), 5)
    query = (stx.solve(a, torch.arange(1.0, 6.0, dtype=torch.float64)),)
    path = tmp_path / "plan.json"
    reference = _plain_load(query, path)
    vectors = {
        json.dumps(_content(reference, fields["static"]))
        for fields in _instructions(reference, "_sparse_indices")
    }
    assert vectors
    for vector in vectors:
        document = json.loads(json.dumps(reference))

        def rotated(value, document=document):
            items = document["payload"]["objects"][value["ref"]]["items"]
            return _append(document, {"container": "tuple", "items": [*items[1:], items[0]]})

        change = _set_option(document, "positions", rotated)
        uses = [
            fields
            for fields in _instructions(document, "_sparse_indices")
            if json.dumps(_content(document, fields["static"])) == vector
        ]
        assert len(uses) >= 2
        for fields in uses:
            fields["static"] = change(fields["static"])
        _refuse_consistent_change(document, path)


def _complex_solve(torch, kind):
    values, rows, cols = _compile_case(torch, _PATTERNS["star"])
    # Opposite imaginary parts keep the matrix Hermitian.
    sign = torch.tensor([0.0] * 5 + [1.0] * 4 + [-1.0] * 4, dtype=torch.float64)
    a = _operator(kind, torch.complex(values, 0.5 * sign), rows, cols, 5)
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    operator = stx.inv(a).H if kind == "lu" else stx.inv(a)
    return (stx.apply(operator, b + 1j * b.flip(0)),)


@pytest.mark.torch
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_conjugation_changed_in_the_rules_and_the_program_is_refused(torch, tmp_path, kind):
    """The backward solve reads the conjugated factor. Negation has the same signature."""
    path = tmp_path / "plan.json"
    document = _plain_load(_complex_solve(torch, kind), path)
    uses = _instructions(document, "conj")
    assert len(uses) >= 2
    for fields in uses:
        fields["op"] = {"kernel": "neg"} if isinstance(fields["op"], dict) else "neg"
    _refuse_consistent_change(document, path)


@pytest.mark.torch
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_permutation_reversed_in_the_rules_and_the_program_is_refused(torch, tmp_path, kind):
    """Reading the operand of an inverse order applies the permutation the other way."""
    op = "inverse_permutation"
    path = tmp_path / "plan.json"
    document = _plain_load(_complex_solve(torch, kind), path)
    objects = document["payload"]["objects"]
    skipped, dropped = {}, []
    for fields in _instructions(document, op):
        (source,) = objects[fields["inputs"]["ref"]]["items"]
        (output,) = objects[fields["outputs"]["ref"]]["items"]
        skipped[output["ref"]] = source
        dropped.append(next(i for i, r in enumerate(objects) if r.get("fields") is fields))
    count = 0
    for fields in [r["fields"] for r in _records(document, "Instruction")]:
        items = objects[fields["inputs"]["ref"]]["items"]
        changed = [skipped.get(v.get("ref"), v) if isinstance(v, dict) else v for v in items]
        if changed != items:
            count += 1
            fields["inputs"] = _append(document, {"container": "tuple", "items": changed})
    assert count >= 2
    # An instruction that nothing reads would be the only trace of the change.
    for record in objects:
        if record.get("container") == "tuple":
            record["items"] = [
                v for v in record["items"] if not (isinstance(v, dict) and v.get("ref") in dropped)
            ]
    _refuse_consistent_change(document, path)


@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_direction_changed_in_a_plan_without_schedules_is_refused(tmp_path, kind):
    """NumPy reads its indices from vectors, and the same option gives the direction."""
    rows, cols = [0, 1, 2, 1, 2, 0, 1], [0, 1, 2, 0, 1, 1, 2]
    values = np.array([4.0, 5.0, 6.0, -1.0, -1.5, -1.0, -1.5])
    a = _operator(kind, values, rows, cols, 3)
    query = (stx.solve(a, np.arange(1.0, 4.0)),)
    path = tmp_path / "plan.json"
    document = _plain_load(query, path)
    _change_statics(document, "_sparse_substitute", _set_option(document, "lower", lambda v: not v))
    _refuse_consistent_change(document, path)


@pytest.mark.torch
def test_plans_with_assembled_and_supplied_patterns_survive_validation(torch, tmp_path):
    """Patterns that no input holds: sums, products, QR factors and supplied triangles."""
    n = 5
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    a = _tridiagonal(torch)
    star = _operator("cholesky", *_compile_case(torch, _PATTERNS["star"]), n)
    lower = SparseTriangular(
        torch.tensor([2.0, 1.0, 3.0, 1.0, 4.0, 5.0, 6.0], dtype=torch.float64),
        (0, 1, 1, 2, 2, 3, 4),
        (0, 0, 1, 1, 2, 3, 4),
        (n, n),
    )
    tall = static_sparse(b, (0, 1, 2, 3, 3), (0, 1, 2, 0, 2), (4, 3))
    shift = stx.diag(b, stx.positive_definite)
    queries = {
        "sum": stx.solve(a + shift, b),
        "two sparse terms": stx.diagonal(stx.inv(a + star)),
        "product": stx.solve(lower @ lower.H, b),
        "triangle": (stx.solve(lower, b), stx.solve(lower.H, b)),
        "selected": stx.diagonal(stx.inv(lower @ lower.H)),
        "least squares": stx.lstsq(tall, b[:4]),
        "factored": stx.solve(stx.factor(a), b),
        "batch": stx.solve(a, torch.stack((b, b), dim=1)),
    }
    for name, query in queries.items():
        path = tmp_path / "plan.json"
        plan = _plan(query)
        stx.serialization.save_plan(plan, path)
        loaded = stx.serialization.load_plan(path)
        expected, actual = plan(query), loaded(query)
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert torch.equal(x, y), name


@pytest.mark.torch
@pytest.mark.parametrize("kind", PROPERTIES)
def test_a_plan_with_a_wider_working_precision_survives_validation(torch, tmp_path, kind):
    """The rules see float64 operators, while the saved query keeps its float32 arrays."""
    values, rows, cols = _compile_case(torch, _PATTERNS["path"])
    a = _operator(kind, values.float(), rows, cols, 5)
    query = stx.solve(a, torch.arange(1.0, 6.0, dtype=torch.float32)), stx.logabsdet(a)
    limits = stx.Limits(max_dense_entries=0, working_dtype="float64")
    plan = stx.plan(query, limits=limits)
    path = tmp_path / "plan.json"
    stx.serialization.save_plan(plan, path)
    for value, reference in zip(stx.serialization.load_plan(path)(query), plan(query), strict=True):
        assert value.dtype == torch.float32 and torch.equal(value, reference)


# Derivatives and transforms.


def _scalar_answer(torch, query_name, values, b, rows, cols, n, kind):
    a = _operator(kind, values, rows, cols, n)
    picks = (0, 1, 2), (0, 1, 2)
    query = {
        "solve": lambda: stx.solve(a, b),
        "logabsdet": lambda: stx.logabsdet(a),
        "selected": lambda: selected_inverse_entries(a, *picks),
    }[query_name]()
    return _plan(query)(query)


def _scalar_reference(torch, query_name, values, b, rows, cols, n):
    matrix = _dense(torch, values, rows, cols, n)
    if query_name == "solve":
        return torch.linalg.solve(matrix, b)
    if query_name == "logabsdet":
        return torch.linalg.slogdet(matrix).logabsdet
    return torch.linalg.inv(matrix).diagonal()[:3]


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
@pytest.mark.parametrize("query", ["solve", "logabsdet", "selected"])
def test_derivatives_match_dense_linear_algebra(torch, query, kind, dtype):
    rng = np.random.default_rng(29)
    n = 8
    rows, cols = _pattern("random", n, rng)
    values = torch.from_numpy(_values(kind, rows, cols, n, dtype, rng))
    direction = torch.from_numpy(_values(kind, rows, cols, n, dtype, rng))
    b = torch.from_numpy(_random(rng, n, dtype))

    def answer(v, rhs):
        return _scalar_answer(torch, query, v, rhs, rows, cols, n, kind)

    def reference(v, rhs):
        return _scalar_reference(torch, query, v, rhs, rows, cols, n)

    torch.testing.assert_close(answer(values, b), reference(values, b))
    moved = torch.func.jvp(answer, (values, b), (direction, b))
    torch.testing.assert_close(moved, torch.func.jvp(reference, (values, b), (direction, b)))

    gradients = []
    seed = None
    for function in (answer, reference):
        leaf = values.clone().requires_grad_()
        value = function(leaf, b)
        if seed is None:
            seed = torch.from_numpy(_random(rng, tuple(value.shape), value.detach().numpy().dtype))
        (value * seed.conj()).sum().real.backward()
        gradients.append(leaf.grad)
    if kind != "lu":
        # Both triangles are free inputs of the dense solve. Compare the
        # derivatives along Hermitian directions, where the promise holds.
        pairings = [(g.conj() * direction).sum().real for g in gradients]
        torch.testing.assert_close(*pairings)
    else:
        torch.testing.assert_close(*gradients)


@pytest.mark.torch
@pytest.mark.parametrize("batched", ["values", "vector", "both"])
@pytest.mark.parametrize("unit", [False, True])
def test_substitution_supports_functional_transforms(torch, batched, unit):
    """`vmap`, `jvp` and `vjp` reach this kernel when a derivative program maps columns."""
    rng = np.random.default_rng(31)
    cols, ptr = (0, 0, 1, 2), (0, 0, 1, 3, 4)
    matrix_rows = torch.tensor([1, 2, 2, 3])
    values = torch.from_numpy(rng.normal(size=(3, 4)))
    vector = torch.from_numpy(rng.normal(size=(3, 4)))
    pivots = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    schedule = substitution_levels(cols, ptr, True)

    def solve(v, x):
        empty = v.new_zeros(0)
        return _sparse_substitute(
            v, x, *(empty,) * 3, pivots, empty, empty, lower=True, unit=unit, schedule=schedule
        )[0]

    def reference(v, x):
        diagonal = torch.ones_like(pivots) if unit else pivots
        lower = torch.diag(diagonal).index_put((matrix_rows, torch.tensor(cols)), v)
        return torch.linalg.solve(lower, x)

    axes = None if batched == "vector" else 0, None if batched == "values" else 0
    arguments = values if axes[0] == 0 else values[0], vector if axes[1] == 0 else vector[0]
    mapped = torch.func.vmap(solve, in_dims=axes)(*arguments)
    torch.testing.assert_close(mapped, torch.func.vmap(reference, in_dims=axes)(*arguments))
    point, tangent = (values[0], vector[0]), (values[1], vector[1])
    torch.testing.assert_close(
        torch.func.jvp(solve, point, tangent), torch.func.jvp(reference, point, tangent)
    )
    pulled = torch.func.vjp(solve, *point)[1](vector[2])
    torch.testing.assert_close(pulled, torch.func.vjp(reference, *point)[1](vector[2]))
    leaves = [x.clone().requires_grad_() for x in point]
    torch.testing.assert_close(torch.autograd.grad(solve(*leaves) @ vector[2], leaves), pulled)


@pytest.mark.torch
def test_elimination_under_vmap_matches_separate_calls(torch):
    rng = np.random.default_rng(37)
    lower, upper, _, options, schedule = _factor_case("lu", "random", 9, "float64", rng)
    scale = torch.linspace(1, 2, 3, dtype=torch.float64)[:, None]
    lowers, uppers = torch.from_numpy(lower) * scale, torch.from_numpy(upper) * scale

    def factor(a, b):
        empty = a.new_zeros(0)
        first, second, good = _sparse_eliminate(a, empty, empty, b, schedule=schedule, **options)
        inverse = _sparse_selected(
            first, second, empty, empty, unit=True, schedule=schedule, **options
        )
        return first, second, good, *inverse

    mapped = torch.func.vmap(factor)(lowers, uppers)
    for i in range(3):
        for value, reference in zip(mapped, factor(lowers[i], uppers[i]), strict=True):
            torch.testing.assert_close(value[i], reference)


# Compilation.


def _compile_case(torch, edges):
    """Five unknowns and four edges, so that every pattern has one tensor signature."""
    rows = [*range(5), *(i for i, _ in edges), *(j for _, j in edges)]
    cols = [*range(5), *(j for _, j in edges), *(i for i, _ in edges)]
    values = [4.0, 5.0, 6.0, 7.0, 8.0, *[-1.0, -1.1, -1.2, -1.3] * 2]
    return torch.tensor(values, dtype=torch.float64), rows, cols


_PATTERNS = {
    "path": ((0, 1), (1, 2), (2, 3), (3, 4)),
    "star": ((0, 4), (0, 3), (0, 2), (0, 1)),
    "cycle": ((0, 1), (0, 2), (1, 2), (3, 4)),
}


def _compiled_solves(torch, compiler, kind="cholesky"):
    """Compile one plan per pattern, then run each again. Return the graph counts."""
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    graphs = []

    def count(graph, examples):
        graphs.append(graph)
        return compiler(graph, examples)

    runs = {}
    for repeat in range(2):
        for name, edges in _PATTERNS.items():
            values, rows, cols = _compile_case(torch, edges)
            values = (values * (1 + repeat)).requires_grad_()
            a = _operator(kind, values, rows, cols, 5)
            query = stx.solve(a, b), stx.logabsdet(a)
            if name not in runs:
                runs[name] = _plan(query).compile(backend=count, fullgraph=True)
            solution, logdet = runs[name](query)
            matrix = _dense(torch, values, rows, cols, 5)
            torch.testing.assert_close(solution, torch.linalg.solve(matrix, b))
            torch.testing.assert_close(logdet, torch.linalg.slogdet(matrix).logabsdet)
            (actual,) = torch.autograd.grad(solution.sum() + logdet, values)
            expected = torch.linalg.solve(matrix, b).sum() + torch.linalg.slogdet(matrix).logabsdet
            torch.testing.assert_close(actual, torch.autograd.grad(expected, values)[0])
        if not repeat:
            first = len(graphs)
    return first, len(graphs)


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
def test_distinct_patterns_compile_in_one_process_and_reuse_their_graphs(torch, kind):
    from torch._dynamo.backends.debugging import aot_eager

    first, total = _compiled_solves(torch, aot_eager, kind)
    assert first == len(_PATTERNS)
    assert total == first


@pytest.mark.torch
def test_tables_saved_from_one_recording_break_the_next(torch, monkeypatch):
    """The control: a cache of index tensors hands fake tensors to a later recording."""
    from torch._dynamo.backends.debugging import aot_eager

    from structax.backends import torch_sparse

    build, saved = torch_sparse._tables, {}

    def shared(schedule, like):
        if schedule not in saved:
            saved[schedule] = build(schedule, like)
        return saved[schedule]

    monkeypatch.setattr(torch_sparse, "_tables", shared)
    with pytest.raises(Exception, match="Mixing fake modes|FakeTensor"):
        _compiled_solves(torch, aot_eager)


@pytest.mark.torch
@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")),
    reason="Inductor needs a C++ compiler",
)
def test_inductor_compiles_distinct_patterns(torch):
    from torch._inductor import compile as inductor

    first, total = _compiled_solves(torch, inductor)
    assert total == first == len(_PATTERNS)


@pytest.mark.torch
def test_one_compiled_function_keeps_patterns_apart(torch):
    """Patterns are guarded structure. A second one cannot run the code of the first."""
    b = torch.arange(1.0, 6.0, dtype=torch.float64)
    graphs = []

    def count(graph, examples):
        graphs.append(graph)
        return graph

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend=count)
    @stx.compute(limits=LIMITS)
    def solve(a, rhs):
        return stx.solve(a, rhs), stx.diagonal(stx.inv(a))

    for expected_graphs in (len(_PATTERNS), len(_PATTERNS)):
        for edges in _PATTERNS.values():
            values, rows, cols = _compile_case(torch, edges)
            solution, diagonal = solve(_operator("cholesky", values, rows, cols, 5), b)
            matrix = _dense(torch, values, rows, cols, 5)
            torch.testing.assert_close(solution, torch.linalg.solve(matrix, b))
            torch.testing.assert_close(diagonal, torch.linalg.inv(matrix).diagonal())
        assert len(graphs) == expected_graphs


@pytest.mark.torch
def test_compiled_failure_returns_the_eager_status(torch):
    values, rows, cols = _compile_case(torch, _PATTERNS["cycle"])
    b = torch.ones(5, dtype=torch.float64)
    query = stx.solve(_operator("cholesky", values, rows, cols, 5), b)
    compiled = _plan(query).compile(backend="aot_eager", fullgraph=True)
    assert compiled.results(query).ok
    values = values.clone()
    values[2] = -6.0
    query = stx.solve(_operator("cholesky", values, rows, cols, 5), b)
    result = compiled.results(query)
    assert int(result.status) == int(_plan(query).results(query).status) == stx.Status.VIOLATED
    assert result.value.isnan().all()


# Limits and costs.


@lru_cache(maxsize=1)
def _grid_query():
    import torch

    n, rows, cols = _grid(6, 2)
    values = torch.full((len(rows),), -1.0, dtype=torch.float64)
    values[:n] = 5.0
    a = _operator("cholesky", values, rows, cols, n)
    return stx.solve(a, torch.ones(n, dtype=torch.float64))


@pytest.mark.torch
def test_schedule_workspace_counts_toward_the_storage_limit(torch, schedule_builds):
    query = _grid_query()
    plan = _plan(query)
    required = int(plan._program.work.stored_entries)
    (factor,) = _steps(plan, "_sparse_eliminate")
    schedule = dict(factor.static)["schedule"]
    nnz = len(schedule.rows)
    checked = schedule.workspace() + schedule.pivot_entries
    assert int(factor.work.stored_entries) == 2 * nnz + 1 + checked
    assert schedule.pivot_entries > nnz
    assert schedule.workspace() > schedule.index_entries > 2 * nnz
    for solve in _steps(plan, "_sparse_substitute"):
        levels = dict(solve.static)["schedule"]
        assert int(solve.work.stored_entries) >= 2 * schedule.n + levels.index_entries

    exact = stx.Limits(max_dense_entries=0, max_stored_entries=required)
    assert _plan(query, exact).results(query).ok
    schedule_builds.clear()
    elimination_levels.cache_clear()
    with pytest.raises(stx.PlanningError, match="stored_entries") as refusal:
        _plan(query, stx.Limits(max_dense_entries=0, max_stored_entries=required - 1))
    assert str(required) in str(refusal.value)
    # A refused plan never allocates the tables it was refused for.
    assert not any(name.endswith("tables") for name in schedule_builds)


@pytest.mark.torch
def test_selected_inverse_variations_charge_both_front_stacks(torch):
    n, rows, cols = _grid(4, 2)
    values = torch.full((len(rows),), -1.0, dtype=torch.float64)
    values[:n] = 5.0
    query = selected_inverse_entries(_operator("cholesky", values, rows, cols, n), [0], [0])
    plan = _plan(query)
    (step,) = [
        ins
        for ins in plan._derivative_program("reverse").body
        if ins.op == "_sparse_selected_adjoint"
    ]
    schedule = dict(step.static)["schedule"]
    nnz = len(schedule.rows)
    assert int(step.work.stored_entries) == 4 * nnz + schedule.workspace(fronts=2)
    assert schedule.workspace(fronts=2) - schedule.workspace() == schedule.layout.workspace


@pytest.mark.torch
def test_cost_estimates_follow_fronts_and_levels(torch):
    """Work follows the visited fronts, and sequential depth follows the batches."""

    def work(kind, n):
        rows, cols = _pattern(kind, n, np.random.default_rng(0))
        values = torch.full((len(rows),), -0.5, dtype=torch.float64)
        values[:n] = float(n)
        a = _operator("cholesky", values, rows, cols, n, ordering="natural")
        (factor,) = _steps(_plan(stx.logdet(a)), "_sparse_eliminate")
        return factor.work, dict(factor.static)["schedule"]

    n = 512
    forest, levels = work("empty", n)
    chain, chained = work("path", n)
    assert len(levels.layout.steps) == 1 and len(chained.layout.steps) == n
    assert int(chain.depth) == n * int(forest.depth)
    # A dense update needs no binary search, unlike the scalar recurrence.
    assert int(chain.flops) < n * n
    profile = stx.api.HardwareProfile(
        "dispatch bound", flops_per_second=1e12, bytes_per_second=1e12, depth_seconds=1e-6
    )
    from structax.limits import ExecutionCost

    prices = [
        profile.price(ExecutionCost(float(w.flops), 0, 0, float(w.depth))) for w in (forest, chain)
    ]
    assert prices[1] > 0.9 * n * prices[0]
