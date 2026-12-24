import importlib
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close
from support.cases import representative_cases

import structax as stx
from structax.families.semiseparable import (
    Semiseparable,
    SemiseparableTriangular,
    causal_state_space,
    semiseparable,
    semiseparable_triangular,
)
from structax.families.semiseparable.rules import rules
from structax.kernels.scans import semiseparable_associative_scan, semiseparable_scan

LIMITS = stx.Limits(max_dense_entries=0)

RULES = stx.api.default_rules.extend(
    *(rule for rule in rules if rule.name not in {r.name for r in stx.api.default_rules})
)

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)

ORIENTATIONS = (
    (lambda a: a, lambda x: x),
    (lambda a: a.T, lambda x: x.T),
    (lambda a: a.H, lambda x: x.conj().T),
    (lambda a: a.conj(), lambda x: x.conj()),
)


@pytest.fixture
def root_shapes(monkeypatch):
    # Exercise the same whitelist entry that joins this lane at the Wave Gate.
    forms = stx.rules.forms
    original = forms.solvable.parts
    triangle = semiseparable_triangular(np.ones(2), np.ones((2, 1)), np.ones((2, 1)))
    if original(triangle) is None:

        def solvable(a):
            return (a,) if isinstance(a, SemiseparableTriangular) else original(a)

        monkeypatch.setattr(forms, "_solvable", solvable)
        monkeypatch.setattr(forms, "solvable", replace(forms.solvable, parts=solvable))


def array(rng, shape, dtype):
    value = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        value = value + 1j * rng.normal(size=shape)
    return value.astype(dtype)


def entries(dtype=np.float64, n=7, rank=2, transition="diagonal"):
    rng = np.random.default_rng(12)
    u = array(rng, (n, rank), dtype) / 5
    v = array(rng, (n, rank), dtype) / 5
    steps = max(0, n - 1)
    shape = (steps, rank, rank) if transition == "full" else (steps, rank)
    a = None if transition == "identity" else array(rng, shape, dtype) / 3
    d = np.linspace(2, 3, n, dtype=dtype)
    return d, u, v, a


def strict_triangle(u, v, a, *, lower):
    n, rank = u.shape
    result = np.zeros((n, n), dtype=u.dtype)
    for j in range(n):
        state = v[j]
        rows = range(j + 1, n) if lower else range(j - 1, -1, -1)
        for i in rows:
            if a is not None:
                t = a[i - 1 if lower else i]
                state = t @ state if t.ndim == 2 else t * state
            result[i, j] = u[i] @ state
    return result


def dense(d, u, v, a):
    lower = strict_triangle(u, v, a, lower=True)
    return np.diag(d) + lower + lower.conj().T


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transition", ["identity", "diagonal", "full"])
def test_actions_and_bounds(dtype, transition):
    tolerance = 2e-6 if np.finfo(dtype).bits == 32 else 3e-13
    d, u, v, a = entries(dtype, transition=transition)
    rng = np.random.default_rng(15)
    rhs = array(rng, (len(d), 3), dtype)
    upper_u = array(rng, (len(d), 3), dtype) / 5
    upper_v = array(rng, (len(d), 3), dtype) / 5
    upper_a = array(rng, (len(d) - 1, 3, 3), dtype) / 5
    above = strict_triangle(upper_u, upper_v, upper_a, lower=False)
    below = strict_triangle(u, v, a, lower=True)
    cases = (
        (lambda chunk: semiseparable(d, u, v, transitions=a, chunk_size=chunk), dense(d, u, v, a)),
        (
            lambda chunk: semiseparable(
                d,
                u,
                v,
                transitions=a,
                upper_u=upper_u,
                upper_v=upper_v,
                upper_transitions=upper_a,
                chunk_size=chunk,
            ),
            np.diag(d) + below + above,
        ),
        (
            lambda chunk: semiseparable_triangular(d, u, v, a, chunk_size=chunk),
            np.diag(d) + below,
        ),
        (
            lambda chunk: semiseparable_triangular(
                d, upper_u, upper_v, upper_a, lower=False, chunk_size=chunk
            ),
            np.diag(d) + above,
        ),
    )
    for build, matrix in cases:
        sequential, chunked = build(None), build(3)
        assert_close(
            sequential.matvec(rhs[:, 0]), matrix @ rhs[:, 0], rtol=tolerance, atol=tolerance
        )
        assert np.linalg.norm(matrix, 2) <= sequential.norm_bound() * (1 + 1e-6)
        orientations = ORIENTATIONS if dtype == np.complex128 else ORIENTATIONS[:1]
        for orient, orient_dense in orientations:
            op = orient(sequential)
            expected = orient_dense(matrix)
            actual = op.matvec(rhs)
            assert op.shape == (len(d),) * 2 and op.dtype == np.dtype(dtype)
            assert_close(actual, expected @ rhs, rtol=tolerance, atol=tolerance)
            rounding = 8 * np.finfo(np.asarray(actual).real.dtype).eps
            np.testing.assert_allclose(
                orient(chunked).matvec(rhs),
                actual,
                rtol=rounding,
                atol=rounding * np.max(np.abs(actual)),
            )


def test_causal_ssm_with_full_transitions_and_direct_term():
    d, c, b, a = entries(np.complex128, transition="full")
    direct = d + 0.5j
    # A[0] is unused when the state starts at zero.
    op = causal_state_space(np.concatenate((np.zeros_like(a[:1]), a)), b, c, direct, chunk_size=3)
    ref = np.diag(direct + np.sum(c * b, axis=1)) + strict_triangle(c, b, a, lower=True)
    rhs = np.arange(len(d), dtype=d.dtype)
    for orient, orient_dense in ORIENTATIONS:
        matrix = orient_dense(ref)
        answer = stx.results(stx.apply(orient(op), rhs), limits=LIMITS, rules=RULES)
        assert answer.ok
        assert_close(answer.value, matrix @ rhs, rtol=3e-13, atol=3e-13)
        assert np.linalg.norm(matrix, 2) <= orient(op).norm_bound()


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_triangular_solve_and_determinants(dtype):
    tolerance = 2e-6 if np.finfo(dtype).bits == 32 else 3e-13
    d, u, v, a = entries(dtype, transition="full")
    if np.dtype(dtype).kind == "c":
        d = d + 0.5j
    rhs = np.arange(len(d) * 2, dtype=dtype).reshape(len(d), 2)
    for lower in (True, False):
        t = semiseparable_triangular(d, u, v, a, lower=lower, chunk_size=3)
        reference = np.diag(d) + strict_triangle(u, v, a, lower=lower)
        for orient, orient_dense in ORIENTATIONS:
            op, matrix = orient(t), orient_dense(reference)
            queries = stx.solve(op, rhs), stx.slogdet(op), stx.logabsdet(op)
            plan = stx.plan(queries, rules=RULES, limits=LIMITS)
            solve, signed, magnitude = plan.results(queries)
            assert "solve_semiseparable_triangular" in plan.explain()
            assert solve.ok and signed.ok and magnitude.ok
            assert_close(solve.value, np.linalg.solve(matrix, rhs), rtol=tolerance, atol=tolerance)
            phase, log_abs = np.linalg.slogdet(matrix)
            assert_close(signed.value[0], phase, rtol=tolerance, atol=tolerance)
            assert_close(signed.value[1], log_abs, rtol=tolerance, atol=tolerance)
            assert_close(magnitude.value, log_abs, rtol=tolerance, atol=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["plain", "diagonal", "tridiagonal", "full_banded", "conjugate"])
def test_cholesky_queries_compose_at_zero_form_limit(case, root_shapes):
    d, u, v, a = entries(np.complex128, transition="full" if case == "full_banded" else "diagonal")
    op = semiseparable(d, u, v, transitions=a, chunk_size=3)
    reference = dense(d, u, v, a)
    shift = np.linspace(0.3, 0.5, len(d))
    if case == "diagonal":
        op = op + stx.diag(shift)
        reference += np.diag(shift)
    if case in ("tridiagonal", "full_banded"):
        below = np.linspace(0.02, 0.04, len(d) - 1) + 0.02j
        lag = 2 if case == "full_banded" else 1
        below = below[: len(d) - lag]
        op = op + stx.banded([below.conj(), shift, below], (lag, 0, -lag))
        reference += np.diag(shift) + np.diag(below, -lag) + np.diag(below.conj(), lag)
    if case == "conjugate":
        op = op.T
        reference = reference.T

    op = stx.assume(op, stx.positive_definite)
    rhs = jnp.linspace(0.2, 0.6, len(d))
    key = jax.random.key(42)
    inverse = stx.inv(op)
    queries = (
        stx.solve(op, rhs),
        stx.logdet(op),
        stx.diagonal(inverse),
        stx.sample(op, key, num_samples=4),
        stx.sample(inverse, key, num_samples=4),
        stx.trace(op),
        stx.diagonal(op),
    )
    plan = stx.plan(queries, rules=RULES, limits=LIMITS)
    assert "cholesky_semiseparable" in plan.explain()
    assert "diagonal_inv_semiseparable" in plan.explain()
    assert sum(i.op == "_semiseparable_factor_scan" for i in plan._program.body) == 1
    if case in ("diagonal", "tridiagonal", "full_banded"):
        assert "fuse_semiseparable_bands" in plan.explain()
    solve, determinant, selected, sample, inverse_sample, trace, diagonal = plan.results(queries)
    assert all(answer.ok for answer in (solve, determinant, selected, sample, inverse_sample))
    lower = np.linalg.cholesky(reference)
    draws = jax.random.normal(key, (len(d), 4), dtype=op.dtype)
    assert_close(solve.value, np.linalg.solve(reference, rhs), rtol=3e-13, atol=3e-13)
    assert_close(determinant.value, np.linalg.slogdet(reference)[1], rtol=3e-13, atol=3e-13)
    assert_close(selected.value, np.diag(np.linalg.inv(reference)), rtol=3e-13, atol=3e-13)
    # Transposing an already chosen root preserves the covariance with a conjugated lower factor.
    assert_close(sample.value, lower @ draws, rtol=3e-13, atol=3e-13)
    assert_close(
        inverse_sample.value, np.linalg.solve(lower.conj().T, draws), rtol=3e-13, atol=3e-13
    )
    assert_close(trace.value, np.trace(reference), rtol=3e-13, atol=3e-13)
    assert_close(diagonal.value, np.diag(reference), rtol=3e-13, atol=3e-13)


@pytest.mark.parametrize("pivot", [0.0, np.inf, np.nan])
def test_invalid_pivots_are_unresolved(pivot):
    d, u, v, a = entries()
    d[2] = pivot
    triangle = semiseparable_triangular(d, u, v, a)
    for op in (triangle, triangle.H):
        result = stx.results(stx.solve(op, np.ones(len(d))), limits=LIMITS, rules=RULES)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


def test_indefinite_promise_is_violated(root_shapes):
    d, u, v, a = entries()
    d[2] = -1
    op = semiseparable(d, u, v, stx.positive_definite, transitions=a)
    for q in (stx.solve(op, np.ones(len(d))), stx.logdet(op), stx.diagonal(stx.inv(op))):
        answer = stx.results(q, limits=LIMITS, rules=RULES)
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


@pytest.mark.parametrize(("n", "rank"), [(0, 2), (1, 2), (4, 0)])
def test_empty_singleton_and_rank_zero(n, rank, root_shapes):
    d, u, v, _ = entries(n=n, rank=rank, transition="identity")
    op = semiseparable(d, u, v, stx.positive_definite, transitions=np.ones((max(0, n - 1), rank)))
    rhs = np.ones(n)
    action, solve, determinant, selected = stx.results(
        (stx.apply(op, rhs), stx.solve(op, rhs), stx.logdet(op), stx.diagonal(stx.inv(op))),
        limits=LIMITS,
        rules=RULES,
    )
    assert all(answer.ok for answer in (action, solve, determinant, selected))
    assert_close(action.value, d, rtol=3e-13, atol=3e-13)
    assert_close(solve.value, 1 / d, rtol=3e-13, atol=3e-13)
    assert_close(determinant.value, np.log(d).sum(), rtol=3e-13, atol=3e-13)
    assert_close(selected.value, 1 / d, rtol=3e-13, atol=3e-13)


def test_logdet_of_hermitian_triangle():
    d = np.array([2.0, 3.0, 4.0])
    generators = np.zeros((3, 0))
    triangle = semiseparable_triangular(d, generators, generators)
    answer = stx.results(
        stx.logdet(stx.assume(triangle, stx.hermitian)), limits=LIMITS, rules=RULES
    )
    assert answer.ok
    assert_close(answer.value, np.log(d).sum(), rtol=3e-13, atol=3e-13)


@pytest.mark.slow
def test_jax_equation_derivatives(root_shapes):
    _check_equation_derivatives(4, 2)


def test_jax_equation_derivatives_smoke(root_shapes):
    _check_equation_derivatives(3, 1, compiled=True)


def _check_equation_derivatives(n, rank, *, compiled=False):
    d, u, v, a = map(jnp.asarray, entries(n=n, rank=rank))
    rhs = jnp.linspace(0.2, 0.6, len(d))
    direction = jnp.cos(jnp.arange(u.size)).reshape(u.shape)
    columns = jnp.arange(len(d))

    def operations(matrix):
        return (
            matrix @ rhs,
            jnp.linalg.solve(matrix, rhs),
            jnp.linalg.slogdet(matrix)[1],
            jnp.vdot(rhs, jnp.linalg.solve(matrix, rhs)),
            jnp.diag(jnp.linalg.inv(matrix)),
        )

    def reference(u):
        lag = columns[:, None] - columns[None, :]
        transitions = jnp.prod(
            jnp.where(
                (
                    (columns[:-1] >= columns[None, :, None])
                    & (columns[:-1] < columns[:, None, None])
                )[..., None],
                a[None, None, :, :],
                1,
            ),
            axis=2,
        )
        lower = jnp.where(lag > 0, jnp.sum(u[:, None, :] * transitions * v[None, :, :], 2), 0)
        return operations(jnp.diag(d) + lower + lower.T)

    def structured(u):
        op = semiseparable(d, u, v, stx.positive_definite, transitions=a, chunk_size=2)
        inverse = stx.inv(op)
        return tuple(
            answer.value
            for answer in stx.results(
                (
                    stx.apply(op, rhs),
                    stx.solve(op, rhs),
                    stx.logdet(op),
                    stx.quadratic_form(inverse, rhs),
                    stx.diagonal(inverse),
                ),
                limits=LIMITS,
                rules=RULES,
            )
        )

    def scalar(function, value):
        return sum(jnp.real(jnp.sum(x)) for x in function(value))

    def evaluate(function, *values):
        return (jax.jit(function) if compiled else function)(*values)

    actual = jax.jit(structured)(u)
    primal, tangent = evaluate(lambda u, du: jax.jvp(structured, (u,), (du,)), u, direction)
    expected, expected_tangent = evaluate(
        lambda u, du: jax.jvp(reference, (u,), (du,)), u, direction
    )
    for x, y, z in zip(actual, primal, expected, strict=True):
        assert_close(x, z, rtol=3e-13, atol=3e-13)
        assert_close(y, z, rtol=3e-13, atol=3e-13)
    for x, y in zip(tangent, expected_tangent, strict=True):
        assert_close(x, y, rtol=3e-13, atol=3e-13)
    assert_close(
        evaluate(jax.grad(lambda w: scalar(structured, w)), u),
        evaluate(jax.grad(lambda w: scalar(reference, w)), u),
        rtol=3e-13,
        atol=3e-13,
    )


@pytest.mark.torch
def test_torch_cpu(root_shapes):
    torch = pytest.importorskip("torch")
    d, u, v, a = entries(np.complex128)
    reference = dense(d, u, v, a)
    d, u, v, a = tuple(torch.from_numpy(x) for x in (d, u, v, a))
    op = semiseparable(d, u, v, stx.positive_definite, transitions=a, chunk_size=3)
    rhs = torch.linspace(0.2, 0.6, len(d), dtype=torch.float64)
    queries = (
        stx.apply(op, rhs),
        stx.solve(op, rhs),
        stx.logdet(op),
        stx.diagonal(stx.inv(op)),
        stx.sample(op, torch.tensor(9), num_samples=3),
        stx.sample(stx.inv(op), torch.tensor(9), num_samples=3),
    )
    action, solve, determinant, selected, sample, inverse_sample = stx.results(
        queries, limits=LIMITS, rules=RULES
    )
    assert all(
        answer.ok for answer in (action, solve, determinant, selected, sample, inverse_sample)
    )
    assert_close(action.value.numpy(), reference @ rhs.numpy(), rtol=3e-13, atol=3e-13)
    assert_close(
        solve.value.numpy(), np.linalg.solve(reference, rhs.numpy()), rtol=3e-13, atol=3e-13
    )
    assert_close(determinant.value.numpy(), np.linalg.slogdet(reference)[1], rtol=3e-13, atol=3e-13)
    assert_close(selected.value.numpy(), np.diag(np.linalg.inv(reference)), rtol=3e-13, atol=3e-13)
    assert_close(
        reference @ inverse_sample.value.numpy(), sample.value.numpy(), rtol=3e-13, atol=3e-13
    )


PACKAGE = "structax.families.semiseparable"


def test_public_exports_and_scan_ownership():
    package = importlib.import_module(PACKAGE)
    assert package.RULES is rules
    assert Semiseparable.__module__ == "structax.families.semiseparable.operators"
    assert SemiseparableTriangular.__module__ == "structax.families.semiseparable.operators"
    assert package.Semiseparable is Semiseparable
    assert package.SemiseparableTriangular is SemiseparableTriangular
    assert stx.state_space.semiseparable is semiseparable
    assert stx.state_space.semiseparable_triangular is semiseparable_triangular
    assert stx.state_space.causal_state_space is causal_state_space
    assert package.algorithms.semiseparable_scan is semiseparable_scan
    assert package.algorithms.semiseparable_associative_scan is semiseparable_associative_scan
    assert len(rules) == 46
    assert len({rule.name for rule in rules}) == 46
    assert all(rule in stx.api.default_rules for rule in rules)


@pytest.mark.slow
@pytest.mark.parametrize("chunk_size", [None, 3])
@pytest.mark.parametrize("shift", [0.0, 0.25])
def test_solve_logdet_and_diagonal_without_dense_formation(chunk_size, shift):
    n = 7
    diagonal = np.linspace(2.0, 3.0, n)
    u = np.linspace(0.1, 0.2, n)[:, None]
    v = np.linspace(0.2, 0.3, n)[:, None]
    transitions = np.full((n - 1, 1), 0.5)
    lower = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            lower[i, j] = u[i, 0] * 0.5 ** (i - j) * v[j, 0]
    matrix = np.diag(diagonal + shift) + lower + lower.T
    operator = semiseparable(
        diagonal, u, v, stx.positive_definite, transitions=transitions, chunk_size=chunk_size
    )
    if shift:
        operator = stx.assume(operator + stx.diag(np.full(n, shift)), stx.positive_definite)
    rhs = np.arange(2 * n, dtype=float).reshape(n, 2) / n
    inverse = stx.inv(operator)
    cases = (
        (stx.apply(operator, rhs), matrix @ rhs),
        (stx.solve(operator, rhs), np.linalg.solve(matrix, rhs)),
        (stx.logdet(operator), np.linalg.slogdet(matrix)[1]),
        (stx.diagonal(operator), np.diag(matrix)),
        (stx.diagonal(inverse), np.diag(np.linalg.inv(matrix))),
    )
    for query, expected in cases:
        result = stx.results(query, limits=stx.Limits(max_dense_entries=0))
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    *representative_cases(("transition", ["identity", "diagonal", "full"]), ("dtype", DTYPES))
)
def test_actions_and_bounds_smoke(dtype, transition):
    test_actions_and_bounds(dtype, transition)


@pytest.mark.parametrize(*representative_cases(("shift", [0.0, 0.25]), ("chunk_size", [None, 3])))
def test_solve_logdet_and_diagonal_without_dense_formation_smoke(chunk_size, shift):
    test_solve_logdet_and_diagonal_without_dense_formation(chunk_size, shift)


@pytest.mark.parametrize(*representative_cases(("dtype", DTYPES)))
def test_triangular_solve_and_determinants_smoke(dtype):
    test_triangular_solve_and_determinants(dtype)


@pytest.mark.parametrize(
    *representative_cases(
        ("case", ["plain", "diagonal", "tridiagonal", "full_banded", "conjugate"])
    )
)
def test_cholesky_queries_compose_at_zero_form_limit_smoke(case, root_shapes):
    test_cholesky_queries_compose_at_zero_form_limit(case, root_shapes)
