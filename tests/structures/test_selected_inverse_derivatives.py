"""Selected-inverse derivatives follow the factor recurrence instead of solving columns.

The block tridiagonal covariance and the sparse filled-graph selected inverse both
compute their values in linear time. Their tangents and pullbacks must also be
linear in the chain length or graph size, and must agree with dense
differentiation in arbitrary, including non-Hermitian, directions.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.families.block_banded import block_tridiagonal, inverse_blocks
from structax.families.sparse.direct import SparseTriangular
from structax.ir import Region
from structax.sparsity import selected_inverse_entries, static_sparse

LIMITS = stx.Limits(max_dense_entries=0)

TOLERANCE = {"float32": 2e-4, "float64": 1e-10, "complex128": 1e-10}


def _random(rng, shape, dtype):
    values = rng.normal(size=shape)
    if dtype == "complex128":
        values = values + 1j * rng.normal(size=shape)
    return values.astype(dtype)


def _executed(body):
    """IR instructions run, counting a region once per map element or scan step."""
    total, ops = 0, {}
    for instruction in body:
        total += 1
        ops[instruction.op] = ops.get(instruction.op, 0) + 1
        static = dict(instruction.static)
        if instruction.op == "map":
            times = int(static.get("count", 1))
        elif "scan" in instruction.op and len(instruction.outputs) > 1:
            times = int(instruction.outputs[1].shape[0])
        else:
            times = 1
        for region in (v for v in instruction.inputs if isinstance(v, Region)):
            inner, inner_ops = _executed(region.body)
            total += times * inner
            for op, count in inner_ops.items():
                ops[op] = ops.get(op, 0) + times * count
    return total, ops


def _derivative_programs(planned):
    return planned._reverse.scalar_program, planned._forward.program


def _check_derivatives(function, reference, arguments, dtype, rng):
    tolerance = TOLERANCE[dtype]
    np.testing.assert_allclose(function(*arguments), reference(*arguments), atol=tolerance)
    directions = tuple(jnp.asarray(_random(rng, x.shape, dtype)) for x in arguments)
    _, tangent = jax.jit(lambda *a: jax.jvp(function, a, directions))(*arguments)
    _, expected = jax.jvp(reference, arguments, directions)
    np.testing.assert_allclose(tangent, expected, atol=tolerance, rtol=tolerance)
    seed = jnp.asarray(_random(rng, expected.shape, dtype))

    def loss(f):
        return lambda *a: jnp.real(jnp.sum(jnp.conj(seed) * f(*a)))

    argnums = tuple(range(len(arguments)))
    actual = jax.jit(jax.grad(loss(function), argnums=argnums))(*arguments)
    wanted = jax.grad(loss(reference), argnums=argnums)(*arguments)
    for a, w in zip(actual, wanted, strict=True):
        np.testing.assert_allclose(a, w, atol=tolerance, rtol=tolerance)


# Block tridiagonal covariance (Kalman smoother marginals and lag-one cross covariances).


def _block_dense(lower, diagonal, upper):
    count, width = diagonal.shape[:2]
    matrix = jnp.zeros((count * width,) * 2, dtype=diagonal.dtype)
    for i in range(count):
        matrix = matrix.at[i * width : (i + 1) * width, i * width : (i + 1) * width].set(
            diagonal[i]
        )
    for i in range(count - 1):
        rows, cols = slice((i + 1) * width, (i + 2) * width), slice(i * width, (i + 1) * width)
        matrix = matrix.at[rows, cols].set(lower[i]).at[cols, rows].set(upper[i])
    return matrix


def _dense_blocks(matrix, count, width, offset):
    def block(i, j):
        return matrix[i * width : (i + 1) * width, j * width : (j + 1) * width]

    if offset == 0:
        return jnp.stack([block(i, i) for i in range(count)])
    pairs = [(i, i + 1) if offset == 1 else (i + 1, i) for i in range(count - 1)]
    return jnp.stack([block(i, j) for i, j in pairs])


def _precision_bands(rng, count, width, dtype):
    lower = 0.3 * _random(rng, (count - 1, width, width), dtype)
    diagonal = _random(rng, (count, width, width), dtype)
    diagonal = 6 * np.eye(width) + 0.5 * (diagonal + np.conj(diagonal.swapaxes(1, 2)))
    upper = np.conj(lower.swapaxes(1, 2))
    return tuple(jnp.asarray(x.astype(dtype)) for x in (lower, diagonal, upper))


def _covariance_plan(bands, offset, *properties):
    def query(lower, diagonal, upper):
        return inverse_blocks(block_tridiagonal(diagonal, lower, *properties, upper=upper), offset)

    planned = stx.plan(query(*bands), limits=LIMITS)
    return planned, (lambda *a: planned(query(*a)))


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128"])
@pytest.mark.parametrize(("count", "offset"), [(1, 0), (4, 0), (4, 1), (4, -1)])
def test_block_covariance_derivatives_match_dense_in_every_direction(dtype, count, offset):
    rng = np.random.default_rng(17 + count + offset)
    width = 3
    bands = _precision_bands(rng, count, width, dtype)
    planned, function = _covariance_plan(bands, offset, stx.positive_definite)
    assert "inverse_blocks_from_sqrt_factor" in {rule.name for rule in planned.rules_used}

    def reference(lower, diagonal, upper):
        inverse = jnp.linalg.inv(_block_dense(lower, diagonal, upper))
        return _dense_blocks(inverse, count, width, offset)

    # The separate upper band lets the directions leave the Hermitian matrices.
    _check_derivatives(function, reference, bands, dtype, rng)


def test_block_covariance_shares_one_root_across_offsets_under_vmap():
    rng = np.random.default_rng(5)
    count, width = 5, 2
    lower, diagonal, _ = _precision_bands(rng, count, width, "float64")

    def queries(d):
        a = block_tridiagonal(d, lower, stx.positive_definite, upper=None)
        return inverse_blocks(a, 0), inverse_blocks(a, 1)

    planned = stx.plan(queries(diagonal), limits=LIMITS)

    def loss(d):
        marginal, cross = planned(queries(d))
        return jnp.sum(marginal**2) + jnp.sum(jnp.sin(cross))

    def reference(d):
        inverse = jnp.linalg.inv(_block_dense(lower, d, jnp.swapaxes(lower, 1, 2)))
        marginal = _dense_blocks(inverse, count, width, 0)
        return jnp.sum(marginal**2) + jnp.sum(jnp.sin(_dense_blocks(inverse, count, width, 1)))

    shifts = jnp.linspace(0.0, 1.0, 3)[:, None, None, None] * jnp.eye(width)
    actual = jax.vmap(jax.grad(loss))(diagonal + shifts)
    expected = jax.vmap(jax.grad(reference))(diagonal + shifts)
    np.testing.assert_allclose(actual, expected, atol=1e-11)
    pullback, _ = _derivative_programs(planned)
    _, ops = _executed(pullback.body)
    assert ops.get("_semiseparable_scan", 0) <= 6


def _covariance_cost(count, *properties):
    rng = np.random.default_rng(count)
    bands = _precision_bands(rng, count, 2, "float64")
    planned, _ = _covariance_plan(bands, 0, *properties)
    return [_executed(program.body) for program in _derivative_programs(planned)]


def test_block_covariance_derivative_work_is_linear_in_the_chain_length():
    costs = {count: _covariance_cost(count, stx.positive_definite) for count in (8, 16, 32)}
    for program in range(2):
        executed = [costs[count][program][0] for count in (8, 16, 32)]
        solves = [costs[count][program][1].get("solve_triangular", 0) for count in (8, 16, 32)]
        # Each step of the two linear sweeps solves once with its pivot.
        assert solves == [2 * count for count in (8, 16, 32)]
        assert executed[2] / executed[1] < 2.1 and executed[1] / executed[0] < 2.1


def test_column_route_control_has_quadratic_derivative_work():
    # Without a Cholesky root the general LU route keeps the column rule: one solve
    # with a unit block column per time step. The linear-scaling check must fail here.
    costs = {count: _covariance_cost(count) for count in (8, 16)}
    solves = [costs[count][0][1].get("solve_triangular", 0) for count in (8, 16)]
    assert solves[1] / solves[0] > 3.5


def test_block_covariance_column_route_still_matches_dense():
    rng = np.random.default_rng(23)
    count, width = 3, 2
    bands = _precision_bands(rng, count, width, "float64")
    planned, function = _covariance_plan(bands, 1)
    assert "selected_inverse_blocks" in {rule.name for rule in planned.rules_used}

    def reference(lower, diagonal, upper):
        inverse = jnp.linalg.inv(_block_dense(lower, diagonal, upper))
        return _dense_blocks(inverse, count, width, 1)

    _check_derivatives(function, reference, bands, "float64", rng)


def test_block_covariance_failure_reaches_the_derivatives():
    rng = np.random.default_rng(29)
    lower, diagonal, _ = _precision_bands(rng, 4, 2, "float64")
    query = inverse_blocks(block_tridiagonal(diagonal, lower, stx.positive_definite, upper=None), 0)
    planned = stx.plan(query, limits=LIMITS)
    indefinite = diagonal.at[2].set(-jnp.eye(2))

    def loss(d):
        a = block_tridiagonal(d, lower, stx.positive_definite, upper=None)
        return jnp.sum(planned(inverse_blocks(a, 0)))

    answer = planned.results(
        inverse_blocks(block_tridiagonal(indefinite, lower, stx.positive_definite, upper=None), 0)
    )
    assert not np.all(np.asarray(answer.ok))
    assert np.isnan(jax.grad(loss)(indefinite)).any()
    assert np.isfinite(jax.grad(loss)(diagonal)).all()


# Sparse selected inverse on the filled graph.


def _graph(kind, n, rng):
    if kind == "path":
        return n, [(i + 1, i) for i in range(n - 1)]
    if kind == "tree":
        return n, [(i, int(rng.integers(0, i))) for i in range(1, n)]
    if kind == "band":
        return n, [(i, j) for i in range(n) for j in range(max(0, i - 2), i)]
    width = int(np.sqrt(n))
    edges = [(i, i - 1) for i in range(width**2) if i % width]
    return width**2, edges + [(i, i - width) for i in range(width, width**2)]


def _sparse_problem(kind, n, dtype, definite, rng, *, ordering="amd"):
    n, edges = _graph(kind, n, rng)
    rows = [*range(n), *(i for i, _ in edges), *(j for _, j in edges)]
    cols = [*range(n), *(j for _, j in edges), *(i for i, _ in edges)]
    off = 0.5 * _random(rng, (len(edges),), dtype)
    if definite:
        diagonal = 6.0 * np.ones(n)
    else:
        diagonal = np.where(np.arange(n) % 2, -6.0, 6.0) + 1.0
    values = np.concatenate([diagonal.astype(dtype), off, np.conj(off)])
    properties = (stx.hermitian, stx.positive_definite) if definite else (stx.hermitian,)
    head = edges[:4]
    # Diagonal entries, both orientations of some edges, and a repeated entry.
    picks_r = (*range(n), *(i for i, _ in head), *(j for _, j in head), 0)
    picks_c = (*range(n), *(j for _, j in head), *(i for i, _ in head), 0)

    def query(v):
        a = static_sparse(v, rows, cols, (n, n), *properties, ordering=ordering)
        return selected_inverse_entries(a, picks_r, picks_c)

    def reference(v):
        matrix = jnp.zeros((n, n), dtype=v.dtype).at[jnp.array(rows), jnp.array(cols)].add(v)
        return jnp.linalg.inv(matrix)[jnp.array(picks_r), jnp.array(picks_c)]

    return query, reference, jnp.asarray(values)


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128"])
@pytest.mark.parametrize("definite", [True, False], ids=["cholesky", "ldlt"])
@pytest.mark.parametrize("kind", ["path", "tree", "band", "grid"])
def test_sparse_selected_inverse_derivatives_match_dense(dtype, definite, kind):
    rng = np.random.default_rng(len(kind) + definite)
    query, reference, values = _sparse_problem(kind, 9, dtype, definite, rng)
    planned = stx.plan(query(values), limits=LIMITS)
    pullback, tangent = _derivative_programs(planned)
    for program, kernel in (
        (pullback, "_sparse_selected_adjoint"),
        (tangent, "_sparse_selected_tangent"),
    ):
        _, ops = _executed(program.body)
        assert ops.get(kernel) == 1 and "_sparse_substitute" not in ops
    # Every stored value varies independently, so directions need not be Hermitian.
    _check_derivatives(lambda v: planned(query(v)), reference, (values,), dtype, rng)


def _sparse_cost(n, *properties):
    rows = [*range(n), *range(1, n), *range(n - 1)]
    cols = [*range(n), *range(n - 1), *range(1, n)]
    values = jnp.concatenate([4.0 * jnp.ones(n), -jnp.ones(2 * (n - 1))])
    picks = (tuple(range(n)) + tuple(range(1, n)), tuple(range(n)) + tuple(range(n - 1)))
    a = static_sparse(values, rows, cols, (n, n), *properties, ordering="natural")
    planned = stx.plan(selected_inverse_entries(a, *picks), limits=LIMITS)
    return [program.work.flops for program in _derivative_programs(planned)]


def test_sparse_selected_inverse_derivative_work_is_linear_on_a_path():
    costs = {n: _sparse_cost(n, stx.hermitian, stx.positive_definite) for n in (16, 32, 64)}
    for program in range(2):
        work = [costs[n][program] for n in (16, 32, 64)]
        assert work[2] / work[1] < 2.2 and work[1] / work[0] < 2.2


def test_sparse_lu_control_keeps_the_quadratic_column_route():
    # A general LU factor has no Hermitian recurrence. Its two solves per pair must
    # fail the linear-scaling check, which shows that the check detects them.
    costs = {n: _sparse_cost(n) for n in (16, 32)}
    assert costs[32][0] / costs[16][0] > 3.5


def test_sparse_lu_selected_inverse_derivatives_match_dense():
    rng = np.random.default_rng(31)
    n = 6
    rows = [*range(n), *range(1, n), *range(n - 1)]
    cols = [*range(n), *range(n - 1), *range(1, n)]
    values = jnp.asarray(np.concatenate([5 + rng.random(n), rng.normal(size=2 * (n - 1))]))
    picks = ((0, 1, 3, 2), (0, 0, 3, 3))

    def query(v):
        return selected_inverse_entries(static_sparse(v, rows, cols, (n, n)), *picks)

    def reference(v):
        matrix = jnp.zeros((n, n), dtype=v.dtype).at[jnp.array(rows), jnp.array(cols)].add(v)
        return jnp.linalg.inv(matrix)[jnp.array(picks[0]), jnp.array(picks[1])]

    planned = stx.plan(query(values), limits=LIMITS)
    _check_derivatives(lambda v: planned(query(v)), reference, (values,), "float64", rng)


def test_sparse_selected_inverse_failure_reaches_the_derivatives():
    rng = np.random.default_rng(37)
    query, _, values = _sparse_problem("path", 8, "float64", True, rng, ordering="natural")
    planned = stx.plan(query(values), limits=LIMITS)
    indefinite = values.at[3].set(-6.0)
    assert not np.all(np.asarray(planned.results(query(indefinite)).ok))

    def loss(v):
        return jnp.sum(planned(query(v)))

    assert np.isnan(jax.grad(loss)(indefinite)).any()
    assert np.isfinite(jax.grad(loss)(values)).all()


@pytest.mark.parametrize("definite", [True, False], ids=["cholesky", "ldlt"])
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float64", 1e200), ("float64", 1e-200), ("float32", 1e22), ("float32", 1e-22)],
)
def test_sparse_selected_inverse_derivatives_keep_extreme_pivots(dtype, scale, definite):
    # d(1/v) = -dv / v² is representable although v² is not, so the pivot square
    # must never be formed.
    values = jnp.asarray(np.array([scale, scale if definite else -scale], dtype=dtype))
    properties = (stx.hermitian, stx.positive_definite) if definite else (stx.hermitian,)

    def query(v):
        a = static_sparse(v, (0, 1), (0, 1), (2, 2), *properties)
        return selected_inverse_entries(a, (0, 1), (0, 1))

    planned = stx.plan(query(values), limits=LIMITS)
    pullback, tangent = _derivative_programs(planned)
    assert _executed(pullback.body)[1].get("_sparse_selected_adjoint") == 1
    assert _executed(tangent.body)[1].get("_sparse_selected_tangent") == 1
    function = jax.jit(lambda v: planned(query(v)))
    expected = -1 / np.asarray(values)
    _, change = jax.jvp(function, (values,), (values,))
    _, pull = jax.vjp(function, values)
    for result in (change, pull(values)[0]):
        np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


@pytest.mark.parametrize("unit", [False, True])
def test_supplied_sparse_factor_derivatives_keep_the_column_route(unit):
    # L Lᴴ from a supplied triangle has no stored entries to vary along, so its
    # derivatives keep two solves per pair.
    picks = ((0, 1, 1, 0), (1, 0, 1, 1))
    values = jnp.array([2.0, 0.4, 3.0])

    def query(v):
        factor = SparseTriangular(v, (0, 1, 1), (0, 0, 1), (2, 2), unit=unit)
        return selected_inverse_entries(factor @ factor.H, *picks)

    def reference(v):
        factor = jnp.zeros((2, 2)).at[jnp.array([0, 1, 1]), jnp.array([0, 0, 1])].set(v)
        if unit:
            factor = factor.at[jnp.diag_indices(2)].set(1.0)
        return jnp.linalg.inv(factor @ factor.T)[jnp.array(picks[0]), jnp.array(picks[1])]

    planned = stx.plan(query(values), limits=LIMITS)
    rng = np.random.default_rng(43)
    _check_derivatives(lambda v: planned(query(v)), reference, (values,), "float64", rng)


def _loop_copies(function, *arguments):
    """Full copies of the first argument's buffer inside compiled loop bodies.

    One such copy per iteration makes a linear sweep quadratic.
    """
    hlo = jax.jit(function).lower(*arguments).compile().as_text()
    size = arguments[0].shape[0]
    copies = 0
    for computation in hlo.split("\n\n"):
        if not computation.startswith("ENTRY"):
            copies += len(re.findall(rf"f64\[{size}\]\{{0\}} copy\(", computation))
    return copies


def _path_pattern(n):
    rows = np.asarray([i for j in range(n) for i in ((j, j + 1) if j < n - 1 else (j,))])
    ptr = np.r_[0, np.cumsum([2] * (n - 1) + [1])]
    return jnp.asarray(rows, dtype=jnp.int32), jnp.asarray(ptr, dtype=jnp.int32)


@pytest.mark.parametrize("kernel", ["_sparse_selected_tangent", "_sparse_selected_adjoint"])
def test_sparse_selected_variation_updates_its_buffers_in_place_under_xla(kernel):
    n = 256
    rows, ptr = _path_pattern(n)
    zeros = jnp.zeros(2 * n - 1)
    run = by_name("jax").kernels[kernel]

    def function(below, values, upper, inverse, above):
        return run(
            values,
            upper,
            inverse,
            below,
            above,
            rows,
            ptr,
            kind="cholesky",
            unit=False,
            work=n,
            depth=2,
        )

    assert _loop_copies(function, zeros, zeros + 1, jnp.zeros(0), zeros, zeros) == 0


def test_buffer_copy_detector_flags_a_read_from_before_an_update():
    # The adjoint once read slot p of both buffers, updated one and then reused the
    # value it had read: XLA kept the old buffer alive with a full copy per step.
    n = 256
    zeros = jnp.zeros(n)

    def stale(first, second):
        def outer(j, state):
            def inner(p, state):
                first, second = state
                a, c = first[p], second[p]
                first = first.at[(p + 1) % n].add(a * c)
                second = second.at[(p + 1) % n].add(a + c)
                return first, second

            return jax.lax.fori_loop(j, n - 1, inner, state)

        return jax.lax.fori_loop(0, n, outer, (first, second))

    assert _loop_copies(stale, zeros, zeros) > 0


@pytest.mark.torch
def test_torch_selected_inverse_gradients_match_dense():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(41)
    count, width = 4, 2
    lower, diagonal, _ = (np.asarray(x) for x in _precision_bands(rng, count, width, "float64"))
    d = torch.tensor(diagonal, requires_grad=True)
    lower_t = torch.tensor(lower)
    a = block_tridiagonal(d, lower_t, stx.positive_definite, upper=None)
    query = inverse_blocks(a, 1)
    value = stx.plan(query, limits=LIMITS)(query)
    seed = torch.tensor(rng.normal(size=tuple(value.shape)))
    (actual,) = torch.autograd.grad((value * seed).sum(), d)
    d_ref = torch.tensor(diagonal, requires_grad=True)
    matrix = torch.zeros((count * width,) * 2, dtype=torch.float64)
    for i in range(count):
        matrix = matrix.index_put(
            (
                torch.arange(i * width, (i + 1) * width)[:, None],
                torch.arange(i * width, (i + 1) * width),
            ),
            d_ref[i],
        )
    for i in range(count - 1):
        r, c = (
            torch.arange((i + 1) * width, (i + 2) * width),
            torch.arange(i * width, (i + 1) * width),
        )
        matrix = matrix.index_put((r[:, None], c), lower_t[i]).index_put(
            (c[:, None], r), lower_t[i].T
        )
    inverse = torch.linalg.inv(matrix)
    blocks = torch.stack(
        [
            inverse[i * width : (i + 1) * width, (i + 1) * width : (i + 2) * width]
            for i in range(count - 1)
        ]
    )
    (expected,) = torch.autograd.grad((blocks * seed).sum(), d_ref)
    torch.testing.assert_close(actual, expected)

    n = 7
    rows = [*range(n), *range(1, n), *range(n - 1)]
    cols = [*range(n), *range(n - 1), *range(1, n)]
    raw = np.concatenate([5 + rng.random(n), -0.5 * np.ones(2 * (n - 1))])
    v = torch.tensor(raw, requires_grad=True)
    picks = ((0, 3, 4, 6), (0, 3, 3, 5))
    sparse = static_sparse(v, rows, cols, (n, n), stx.hermitian, stx.positive_definite)
    query = selected_inverse_entries(sparse, *picks)
    value = stx.plan(query, limits=LIMITS)(query)
    seed = torch.tensor(rng.normal(size=len(picks[0])))
    (actual,) = torch.autograd.grad((value * seed).sum(), v)
    v_ref = torch.tensor(raw, requires_grad=True)
    matrix = torch.zeros((n, n), dtype=torch.float64).index_put(
        (torch.tensor(rows), torch.tensor(cols)), v_ref, accumulate=True
    )
    entries = torch.linalg.inv(matrix)[torch.tensor(picks[0]), torch.tensor(picks[1])]
    (expected,) = torch.autograd.grad((entries * seed).sum(), v_ref)
    torch.testing.assert_close(actual, expected)
