"""Saddle-point systems whose square constraint blocks carry the whole factorization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.operators import Zero

# Nothing larger than one constraint block may be formed, and no column maps run.
LIMITS = stx.Limits(max_dense_entries=16, max_column_loops=0)
RULES = {
    "solve_square_constraints",
    "slogdet_square_constraints",
    "diagonal_inverse_square_constraints",
}


def entries(rng, shape, complex_values):
    x = rng.normal(size=shape)
    return x + 1j * rng.normal(size=shape) if complex_values else x


def blocks(m=4, n=4, *, leading=True, complex_values=False, seed=3):
    """C of order m, B of order n and a remaining block of rank one."""
    rng = np.random.default_rng(seed)
    c = entries(rng, (m, m), complex_values) + 3 * np.eye(m)
    b = entries(rng, (n, n), complex_values) + 3 * np.eye(n)
    shape = (m, n) if leading else (n, m)
    a = np.outer(entries(rng, shape[0], complex_values), entries(rng, shape[1], complex_values))
    return a, c, b


def system(a, c, b, *, leading=True, convert=np.asarray):
    a = None if a is None else stx.dense(convert(a))
    c, b = stx.dense(convert(c)), stx.dense(convert(b))
    return stx.block([[a, c], [b, None]] if leading else [[None, c], [b, a]])


def assemble(a, c, b, *, leading=True):
    m, n = len(c), len(b)
    if a is None:
        a = np.zeros((m, n) if leading else (n, m))
    if leading:
        return np.block([[a, c], [b, np.zeros((n, m))]])
    return np.block([[np.zeros((m, n)), c], [b, a]])


def answer(query, limits=LIMITS):
    plan = stx.plan(query, limits=limits)
    result = plan.results(query)
    assert np.all(to_host_array(result.ok)), (result.status, plan.explain())
    return result.value, plan


def names(plan):
    return {rule.name for rule in plan.rules_used}


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("sizes", [(4, 4), (3, 4), (4, 3)])
def test_singular_remaining_block(backend, leading, complex_values, sizes):
    a, c, b = blocks(*sizes, leading=leading, complex_values=complex_values)
    assert np.linalg.matrix_rank(a) == 1
    full = assemble(a, c, b, leading=leading)
    rhs = np.random.default_rng(5).normal(size=(len(full), 2)).astype(full.dtype)
    op = system(a, c, b, leading=leading, convert=backend.array)
    for oriented, dense in ((op, full), (op.H, full.conj().T), (op.T, full.T)):
        x, plan = answer(stx.solve(oriented, backend.array(rhs)))
        assert RULES & names(plan) and plan.relied_on == ()
        np.testing.assert_allclose(to_host_array(x), np.linalg.solve(dense, rhs), atol=1e-12)
    (sign, magnitude), plan = answer(stx.slogdet(op))
    assert RULES & names(plan) and plan.relied_on == ()
    expected = np.linalg.slogdet(full)
    np.testing.assert_allclose(to_host_array(sign), expected[0], atol=1e-13)
    np.testing.assert_allclose(to_host_array(magnitude), expected[1], atol=1e-12)
    value, plan = answer(stx.logabsdet(op))
    assert RULES & names(plan)
    np.testing.assert_allclose(to_host_array(value), expected[1], atol=1e-12)
    np.testing.assert_allclose(
        to_host_array(answer(stx.apply(op, backend.array(rhs)))[0]), full @ rhs, atol=1e-12
    )


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("sizes", [(4, 4), (3, 4), (4, 2)])
@pytest.mark.parametrize("zero", [False, True])
def test_inverse_diagonals(leading, sizes, zero):
    a, c, b = blocks(*sizes, leading=leading)
    a = None if zero else a
    inverse = np.linalg.inv(assemble(a, c, b, leading=leading))
    limits = stx.Limits(max_dense_entries=16)
    with stx.use_backend("numpy"):
        op = stx.inv(system(a, c, b, leading=leading))
        for offset in (0, 1, -2, 5):
            value, plan = answer(stx.diagonal(op, offset), limits)
            np.testing.assert_allclose(value, np.diagonal(inverse, offset), atol=1e-12)
            # A short diagonal can be cheaper to read from selected columns.
            assert names(plan) & RULES
        np.testing.assert_allclose(answer(stx.trace(op), limits)[0], np.trace(inverse), atol=1e-12)
        identity = np.eye(len(inverse))
        np.testing.assert_allclose(answer(stx.apply(op, identity))[0], inverse, atol=1e-12)


def test_zero_remaining_block_keeps_the_dtype_of_the_whole():
    _, c, b = blocks()
    wide = Zero((4, 4), np.dtype(complex))
    with stx.use_backend("numpy"):
        op = stx.block([[wide, stx.dense(c)], [stx.dense(b), None]])
        rhs = np.arange(8.0)
        x, plan = answer(stx.solve(op, rhs))
        assert x.dtype == complex and RULES & names(plan)
        np.testing.assert_allclose(x, np.linalg.solve(assemble(None, c, b), rhs), atol=1e-12)
        (sign, magnitude), _ = answer(stx.slogdet(op))
        np.testing.assert_allclose((sign, magnitude), np.linalg.slogdet(assemble(None, c, b)))


def test_false_promise_on_the_remaining_block_is_reported():
    # A promised block keeps its Schur complement route, which checks the promise.
    _, c, b = blocks()
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        a = stx.dense(np.zeros((4, 4)), stx.positive_definite)
        op = stx.block([[a, stx.dense(c)], [stx.dense(b), None]])
        result = stx.results(stx.slogdet(op), limits=LIMITS)
    assert result.status == stx.Status.VIOLATED
    assert np.all(np.isnan(result.value))


@pytest.mark.parametrize("kind", ["zero", "near"])
def test_promised_remaining_block_keeps_its_route_with_singular_constraints(kind):
    b = singular(kind, False)
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        lower = stx.dense(b)
        first = stx.dense(np.diag([2.0, 3.0, 4.0, 5.0]), stx.positive_definite)
        query = stx.solve(stx.block([[first, lower.T], [lower, None]]), np.ones(8))
        plan = stx.plan(query, limits=LIMITS)
        result = plan.results(query)
    assert "eliminate_block" in names(plan) and not RULES & names(plan)
    assert not result.ok and np.all(np.isnan(result.value))


def test_promised_constraints_are_the_only_promises_relied_on():
    a, _, _ = blocks()
    c, b = np.diag([2.0, 3.0, 4.0, 5.0]) + 0.1, np.diag([5.0, 4.0, 3.0, 2.0]) - 0.1
    with stx.use_backend("numpy"):
        op = stx.block(
            [
                [stx.dense(a), stx.dense(c, stx.positive_definite)],
                [stx.dense(b, stx.positive_definite), None],
            ]
        )
        query = stx.slogdet(op)
        value, plan = answer(query)
        assert RULES & names(plan) and "cholesky" in names(plan)
        assert {prop for _, prop in plan.relied_on} <= {stx.positive_definite, stx.hermitian}
        assert all("K.rows[0][0]" not in path for path, _ in plan.relied_on)
        np.testing.assert_allclose(value, np.linalg.slogdet(assemble(a, c, b)))


def singular(kind, complex_values):
    """An exactly rank-deficient matrix, or one whose last pivot is lost to rounding."""
    rng = np.random.default_rng(17)
    q = np.linalg.qr(entries(rng, (4, 4), complex_values))[0]
    p = np.linalg.qr(entries(rng, (4, 4), complex_values))[0]
    if kind == "exact":
        x = np.round(8 * entries(rng, (4, 4), complex_values))
        x[:, 3] = x[:, 0]
        return x
    if kind == "zero":
        return np.zeros((4, 4), q.dtype)
    return q @ np.diag([1.0, 0.5, 0.2, 1e-17]) @ p


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("which", ["c", "b"])
@pytest.mark.parametrize("kind", ["exact", "zero", "near"])
@pytest.mark.parametrize("zero", [False, True])
def test_singular_constraints_never_report_success(leading, complex_values, which, kind, zero):
    a, c, b = blocks(leading=leading, complex_values=complex_values)
    a = None if zero else a
    if which == "c":
        c = singular(kind, complex_values)
    else:
        b = singular(kind, complex_values)
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        op = system(a, c, b, leading=leading)
        # The second right-hand side would vanish in the failing block.
        rhs = np.stack((np.ones(8), np.zeros(8)), axis=1)
        queries = (
            stx.solve(op, rhs),
            stx.solve(op.H, rhs),
            stx.slogdet(op),
            stx.logabsdet(op),
            stx.diagonal(stx.inv(op)),
            stx.trace(stx.inv(op)),
        )
        for query in queries:
            result = stx.results(query, limits=stx.Limits(max_dense_entries=16))
            assert not np.any(result.ok), (query, result)
            assert np.all(np.isin(result.status, (stx.Status.UNRESOLVED, stx.Status.VIOLATED)))
            value = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.all(np.isnan(v)) for v in value), query


@pytest.mark.parametrize("bad", [0, 5])
def test_failed_columns_stay_isolated(bad):
    a, c, b = blocks()
    rhs = np.random.default_rng(8).normal(size=(8, 3))
    rhs[bad, 1] = np.nan
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        query = stx.solve(system(a, c, b), rhs)
        result = stx.results(query, limits=LIMITS)
    np.testing.assert_array_equal(result.status == stx.Status.OK, [True, False, True])
    assert np.all(np.isnan(result.value[:, 1]))
    np.testing.assert_allclose(
        result.value[:, ::2], np.linalg.solve(assemble(a, c, b), rhs[:, ::2]), atol=1e-12
    )


def test_one_factorization_per_constraint_is_shared():
    a, c, b = blocks()
    with stx.use_backend("numpy"):
        op = system(a, c, b)
        query = (stx.solve(op, np.ones(8)), stx.slogdet(op))
        plan = stx.plan(query, limits=LIMITS)
        ops = [ins.op for ins in plan._program.body]
        assert ops.count("lu") == 2
        assert all(result.ok for result in plan.results(query))


def constraint_queries(op, rhs):
    inverse = stx.inv(op)
    return (
        stx.solve(op, rhs),
        stx.solve(op.H, rhs),
        stx.slogdet(op),
        stx.logabsdet(op),
        stx.diagonal(inverse),
        stx.trace(inverse),
        stx.apply(inverse, np.eye(len(rhs))),
    )


def hidden_null_vector(shift=0.0):
    """A matrix with an exact null vector that has zero inner product with the starting
    vectors of a 1-norm condition estimate, while elimination leaves nonzero pivots."""
    v = np.array([0.0, 1.0, 1.0, -1.0, -1.0])
    b = 11 * (np.eye(5) - np.outer(v, v) / 4)
    b[0, 0] = 1 / 8
    assert not np.any(b @ v)
    return b + shift * np.eye(5), v


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("which", ["b", "c"])
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("phase", [1.0, 1j])
def test_hidden_null_vector_is_refused(verify, leading, which, zero, phase):
    b, v = hidden_null_vector()
    c = np.eye(5)
    if which == "c":
        b, c = c, b
    a = None if zero else np.diag([1.0, 0, 0, 0, 0])
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        op = system(a, c * phase, b * phase, leading=leading)
        for query in constraint_queries(op, np.concatenate((v, v))):
            result = stx.results(
                query, limits=stx.Limits(max_dense_entries=25), verify_residuals=verify
            )
            assert np.all(result.status == stx.Status.UNRESOLVED), (query, result)
            value = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.all(np.isnan(x)) for x in value), query


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("swapped", [False, True])
def test_shifted_null_vector_is_solved(leading, swapped):
    b, v = hidden_null_vector(1.0)
    c = np.eye(5)
    if swapped:
        b, c = c, b
    a = np.diag([1.0, 0, 0, 0, 0])
    full, rhs = assemble(a, c, b, leading=leading), np.concatenate((v, v))
    inverse = np.linalg.inv(full)
    expected = (
        inverse @ rhs,
        inverse.T @ rhs,
        np.linalg.slogdet(full),
        np.linalg.slogdet(full)[1],
        np.diagonal(inverse),
        np.trace(inverse),
        inverse,
    )
    with stx.use_backend("numpy"):
        op = system(a, c, b, leading=leading)
        for query, reference in zip(constraint_queries(op, rhs), expected, strict=True):
            value, plan = answer(query, stx.Limits(max_dense_entries=25))
            assert plan.relied_on == ()
            np.testing.assert_allclose(value, reference, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_exactly_singular_integer_constraints_are_never_accepted(dtype):
    # Small integers make the dependence exact, while elimination rounds its pivots.
    rng = np.random.default_rng(29)
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for trial in range(25):
            b = rng.integers(-9, 10, size=(5, 5)).astype(dtype)
            if np.dtype(dtype).kind == "c":
                b += 1j * rng.integers(-9, 10, size=(5, 5))
            b[:, 4] = b[:, :4] @ rng.integers(-3, 4, size=4)
            b[:, 1] *= 2.0 ** rng.integers(-20, 21)
            b[2] *= 2.0 ** rng.integers(-20, 21)
            op = system(None, np.eye(5, dtype=dtype), b, leading=bool(trial % 2))
            for query in (stx.solve(op, np.ones(10, dtype)), stx.slogdet(op)):
                result = stx.results(
                    query, limits=stx.Limits(max_dense_entries=25), verify_residuals=False
                )
                assert result.status == stx.Status.UNRESOLVED, (trial, b)


def test_structured_constraints_are_certified_from_their_factors():
    # No constraint of order 16 is formed. Its inverse would hold 256 entries.
    small = np.array([[2.0, 1.0], [0.0, 3.0]])
    regular = stx.kron(stx.dense(np.eye(4) + 0.1), stx.diag(np.arange(1.0, 5.0)))
    limits = stx.Limits(max_dense_entries=64, max_column_loops=0)
    rhs = np.ones(32)
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        for last, ok in ((small, True), (np.ones((2, 2)), False)):
            blocks_ = stx.block_diag(*(stx.dense(small) for _ in range(7)), stx.dense(last))
            op = stx.block([[None, regular], [blocks_, None]])
            for query in (stx.solve(op, rhs), stx.slogdet(op)):
                result = stx.results(query, limits=limits)
                assert bool(result.ok) is ok, result


def test_a_constraint_too_large_to_certify_is_not_planned():
    with stx.use_backend("numpy"):
        lower = stx.diag(np.arange(1.0, 17.0)) + stx.low_rank(np.ones((16, 1)))
        op = stx.block([[None, stx.identity(16)], [lower, None]])
        query = stx.solve(op, np.ones(32))
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(max_dense_entries=64, max_column_loops=0))
        value, plan = answer(query, stx.Limits(max_dense_entries=256, max_column_loops=0))
        assert RULES & names(plan)
        full = np.diag(np.arange(1.0, 17.0)) + 1
        np.testing.assert_allclose(value[:16], np.linalg.solve(full, np.ones(16)), atol=1e-12)


def test_the_route_wins_over_a_whole_factorization():
    # A limit that admits the whole matrix also admits dense LU, which is cheaper only
    # for very small blocks.
    rng = np.random.default_rng(4)
    a, c, b = (rng.normal(size=(32, 32)) + shift * np.eye(32) for shift in (0, 9, 9))
    with stx.use_backend("numpy"):
        op = system(a, c, b)
        for query in (stx.solve(op, np.ones(64)), stx.slogdet(op)):
            _, plan = answer(query, stx.Limits(max_dense_entries=64 * 64))
            assert RULES & names(plan)


def test_dense_and_rectangular_grids_keep_their_routes():
    a, c, b = blocks()
    with stx.use_backend("numpy"):
        grids = (
            stx.block([[stx.dense(a + 4 * np.eye(4)), stx.dense(c)], [stx.dense(b), stx.dense(c)]]),
            stx.block(
                [
                    [stx.dense(a @ a.T + np.eye(4), stx.positive_definite), stx.dense(b[:2].T)],
                    [stx.dense(b[:2]), None],
                ]
            ),
        )
        for op in grids:
            plan = stx.plan(
                stx.solve(op, np.ones(op.shape[0])), limits=stx.Limits(max_dense_entries=64)
            )
            assert not RULES & names(plan)


@pytest.mark.parametrize("promised", [False, True])
def test_search_completes_on_a_small_budget(promised):
    # The alternative is one directed factorization, so the search does not multiply.
    a, c, b = blocks()
    h = a @ a.T + np.eye(4)
    with stx.use_backend("numpy"):
        lower = stx.dense(b)
        first = stx.dense(h, stx.positive_definite) if promised else stx.dense(h)
        op = stx.block([[first, lower.T], [lower, None]])
        query = (stx.solve(op, np.ones(8)), stx.slogdet(op))
        limits = stx.Limits(max_dense_entries=16, max_column_loops=0, search_budget=400)
        plan = stx.plan(query, limits=limits)
        x, (sign, magnitude) = (result.value for result in plan.results(query))
    full = np.block([[h, b.T], [b, np.zeros((4, 4))]])
    np.testing.assert_allclose(x, np.linalg.solve(full, np.ones(8)), atol=1e-11)
    np.testing.assert_allclose((sign, magnitude), np.linalg.slogdet(full), atol=1e-11)


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("complex_values", [False, True])
def test_solve_and_determinant_derivatives(leading, complex_values):
    a, c, b = map(jnp.asarray, blocks(leading=leading, complex_values=complex_values))
    rhs = jnp.linspace(-1.0, 1.0, 8)

    def full(a, c, b):
        zero = jnp.zeros((4, 4))
        return jnp.block([[a, c], [b, zero]] if leading else [[zero, c], [b, a]])

    def structured(a, c, b, rhs):
        op = system(a, c, b, leading=leading, convert=jnp.asarray)
        x = stx.compute(stx.solve(op, rhs), limits=LIMITS)
        _, magnitude = stx.compute(stx.slogdet(op), limits=stx.Limits(max_dense_entries=16))
        return jnp.sum(jnp.abs(x) ** 2) + magnitude

    def reference(a, c, b, rhs):
        dense = full(a, c, b)
        x = jnp.linalg.solve(dense, rhs)
        return jnp.sum(jnp.abs(x) ** 2) + jnp.linalg.slogdet(dense)[1]

    args = (a, c, b, rhs)
    np.testing.assert_allclose(jax.jit(structured)(*args), reference(*args), rtol=1e-12)
    actual = jax.jit(jax.grad(structured, argnums=(0, 1, 2, 3)))(*args)
    expected = jax.grad(reference, argnums=(0, 1, 2, 3))(*args)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-11)
    directions = tuple(jnp.ones_like(x) * (0.3 + i) for i, x in enumerate(args))
    np.testing.assert_allclose(
        jax.jvp(structured, args, directions)[1], jax.jvp(reference, args, directions)[1]
    )


def test_gradient_through_a_singular_hessian_is_finite():
    _, c, b = map(jnp.asarray, blocks())

    def objective(t):
        op = system(t * jnp.zeros((4, 4)), c, b, convert=jnp.asarray)
        return jnp.sum(stx.compute(stx.solve(op, jnp.ones(8)), limits=LIMITS))

    assert np.isfinite(jax.grad(objective)(1.0))
