"""Structured actions, factorizations, and equation-based differentials."""

from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.api import default_rules
from structax.backends import use_backend
from structax.families.displacement import (
    CauchyLike,
    GKOFactor,
    cauchy_like,
    loewner,
    toeplitz_to_cauchy_like,
)
from structax.families.displacement.rules import rules as displacement_rules
from structax.families.lti_state_space import LTIStateSpace, lti_state_space
from structax.operators import ToeplitzLevinson

LIMITS = stx.Limits(max_dense_entries=0)

RULES = default_rules.extend(
    *(rule for rule in displacement_rules if rule not in default_rules.rules)
)

SCHUR_RULES = RULES.without("levinson", "diagonalize_tridiagonal_toeplitz")


def _toeplitz_matrix(column, row=None, *, n=None, xp=np):
    n = n or len(column)
    if row is None:
        row = xp.conj(column)
    column = xp.pad(column, (0, n - len(column)))
    row = xp.pad(row, (0, n - len(row)))
    indices = xp.arange(n)
    offset = indices[:, None] - indices
    return xp.where(offset >= 0, column[offset], row[-offset])


def _assert_solve(answer, matrix, rhs):
    assert np.all(answer.ok)
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs), rtol=2e-12, atol=2e-12)
    residual = np.asarray(matrix @ answer.value - rhs)
    error = np.linalg.norm(residual) / (
        np.linalg.norm(matrix, 2) * np.linalg.norm(answer.value) + np.linalg.norm(rhs)
    )
    rounding = 8 * len(matrix) * np.finfo(matrix.dtype).eps
    assert error <= rounding
    assert np.all(np.asarray(answer.diagnostics.backward_error) <= rounding)


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 6, 17, 42])
@pytest.mark.parametrize("complex_entries", [False, True])
def test_generalized_schur_solve_and_logdet(n, complex_entries):
    rng = np.random.default_rng(847)
    size = (n + 1) // 2
    column = rng.uniform(-0.2, 0.2, size)
    if complex_entries:
        column = column + 1j * rng.uniform(-0.2, 0.2, size)
    column[0] = 2 + 2 * np.sum(np.abs(column[1:]))
    a = stx.toeplitz(column, stx.positive_definite, n=n)
    rhs = rng.normal(size=(n, 2))
    queries = stx.solve(a, rhs), stx.logdet(a)
    plan = stx.plan(queries, limits=LIMITS, rules=SCHUR_RULES)
    assert [r.name for r in plan.rules_used].count("superfast_toeplitz") == 1
    assert sum(i.op == "_generalized_schur" for i in plan._program.body) == 1
    assert {p.name for _, p in plan.verified} >= {"positive_definite", "hermitian"}
    solved, determinant = plan.results(queries)
    matrix = _toeplitz_matrix(column, n=n)
    _assert_solve(solved, matrix, rhs)
    assert determinant.ok
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix)[1], rtol=2e-13)


@pytest.mark.parametrize("column", [[1.0, 2, 0, 0], [1.0, 0, 0, 2], [1.0, 1], [-1.0]])
def test_generalized_schur_refutes_positive_definiteness(column):
    a = stx.toeplitz(np.array(column), stx.positive_definite)
    results = stx.results(
        (stx.solve(a, np.ones(len(column))), stx.logdet(a)), rules=SCHUR_RULES, limits=LIMITS
    )
    for result in results:
        assert result.status == stx.Status.VIOLATED
        assert np.all(np.isnan(result.value))


def test_generalized_schur_checks_an_explicit_row_without_reading_its_first_entry():
    column = np.array([3, 0.5 + 0.2j, 0.1])
    row = np.array([0, 0.5 - 0.2j, 0.1])
    a = stx.toeplitz(column, stx.positive_definite, row=row)
    answer = stx.results(stx.logdet(a), rules=SCHUR_RULES, limits=LIMITS)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(_toeplitz_matrix(column))[1])
    bad = stx.toeplitz(column, stx.positive_definite, row=row.conj())
    answer = stx.results(stx.logdet(bad), rules=SCHUR_RULES, limits=LIMITS)
    assert answer.status == stx.Status.VIOLATED and np.isnan(answer.value)


def test_generalized_schur_reports_nonfinite_arithmetic_as_unresolved():
    a = stx.toeplitz(np.array([3, np.inf, 0.0]), stx.positive_definite)
    answer = stx.results(stx.logdet(a), rules=SCHUR_RULES, limits=LIMITS)
    assert answer.status == stx.Status.UNRESOLVED and np.isnan(answer.value)


@pytest.mark.parametrize(("n", "chosen"), [(17, "levinson"), (513, "superfast_toeplitz")])
def test_costed_schur_rule_crosses_over_from_levinson(n, chosen):
    column = np.zeros(n)
    column[0] = 3
    query = stx.logdet(stx.toeplitz(column, stx.positive_definite))
    plan = stx.plan(query, limits=LIMITS, rules=RULES)
    assert chosen in {rule.name for rule in plan.rules_used}
    schur = stx.plan(query, limits=LIMITS, rules=SCHUR_RULES)
    levinson = stx.plan(query, limits=LIMITS, rules=RULES.without("superfast_toeplitz"))
    (schur_kernel,) = (i for i in schur._program.body if i.op == "_generalized_schur")
    (levinson_kernel,) = (i for i in levinson._program.body if i.op == "levinson")
    levels = (n - 1).bit_length() - 1
    assert schur_kernel.work.flops == (n - 1) * (6 * levels**2 + 23 * levels + 2) + 20 * n
    assert schur_kernel.work.stored_entries == 112 * n
    assert levinson_kernel.work.flops == 2 * n**2
    assert (schur_kernel.work.flops < levinson_kernel.work.flops) == (chosen != "levinson")


def test_cauchy_like_actions_and_bounds():
    rng = np.random.default_rng(20)
    omega = rng.normal(size=73) + 1j * rng.normal(size=73)
    lam = 8 + rng.normal(size=96)
    u = rng.normal(size=(73, 3)) + 1j * rng.normal(size=(73, 3))
    v = rng.normal(size=(96, 3)) + 1j * rng.normal(size=(96, 3))
    a = cauchy_like(omega, lam, u, v)
    distance = omega[:, None] - lam
    matrix = (u @ v.conj().T) / distance
    expected_bound = np.linalg.norm(u) * np.linalg.norm(v) / np.min(np.abs(distance))
    assert a.shape == matrix.shape and a.dtype == matrix.dtype
    assert isinstance(a, CauchyLike)
    for op, target in (
        (a, matrix),
        (a.T, matrix.T),
        (a.H, matrix.conj().T),
        (a.conj(), matrix.conj()),
    ):
        rhs = rng.normal(size=(target.shape[1], 2))
        answer = stx.results(stx.apply(op, rhs), limits=LIMITS, rules=RULES)
        assert np.all(answer.ok)
        np.testing.assert_allclose(answer.value, target @ rhs, rtol=2e-13, atol=2e-13)
        queries = (stx.diagonal(op, offset=-3), stx.diagonal(op, offset=5))
        for result, wanted in zip(
            stx.results(queries, limits=LIMITS, rules=RULES),
            (np.diagonal(target, offset=-3), np.diagonal(target, offset=5)),
            strict=True,
        ):
            assert result.ok
            np.testing.assert_allclose(result.value, wanted, rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(op.norm_bound(), expected_bound, rtol=1e-14)
    square = cauchy_like(omega, lam[:73], u, v[:73])
    result = stx.results(stx.trace(square.H), limits=LIMITS, rules=RULES)
    assert result.ok
    np.testing.assert_allclose(result.value, np.trace(matrix[:, :73]).conj(), atol=2e-13)


def test_cauchy_empty_rank_and_coincident_nodes():
    a = cauchy_like(np.array([2.0, 3]), np.array([0.0]), np.empty((2, 0)), np.empty((1, 0)))
    assert a.norm_bound() == 0
    np.testing.assert_array_equal(
        stx.compute(stx.apply(a, np.ones(1)), limits=LIMITS, rules=RULES), np.zeros(2)
    )
    empty = cauchy_like(np.empty(0), np.ones(1), np.empty((0, 2)), np.ones((1, 2)))
    assert empty.norm_bound() == 0
    assert stx.compute(stx.diagonal(empty), limits=LIMITS, rules=RULES).shape == (0,)
    overlap = cauchy_like([0.0], [0.0], [[1.0]], [[1.0]])
    assert np.isinf(overlap.norm_bound())
    result = stx.results(stx.solve(overlap, np.ones(1)), limits=LIMITS, rules=RULES)
    assert result.status == stx.Status.UNRESOLVED and np.all(np.isnan(result.value))


def test_cauchy_queries_guard_coincident_nodes_on_the_same_plan():
    u = np.ones((2, 1))
    omega = np.array([0.0, 1.0])
    rhs = np.ones(2)

    def queries(lam):
        a = stx.structures.cauchy_like(omega, lam, u, u)
        return a @ rhs, stx.diagonal(a), stx.trace(a)

    with use_backend("numpy"), np.errstate(divide="raise", invalid="raise"):
        coincident = queries(np.array([0.0, 2.0]))
        disjoint = queries(np.array([3.0, 2.0]))
        plan = stx.plan(coincident, limits=LIMITS)
        assert stx.plan(disjoint, limits=LIMITS) is plan
        for result in plan.results(coincident):
            assert result.status == stx.Status.UNRESOLVED
            assert np.isnan(result.value).all()
        for result, expected in zip(
            plan.results(disjoint),
            ([-5 / 6, -3 / 2], [-1 / 3, -1], -4 / 3),
            strict=True,
        ):
            assert result.ok
            np.testing.assert_allclose(result.value, expected)


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 7])
@pytest.mark.parametrize("complex_entries", [False, True])
def test_heinig_transform_is_exact(n, complex_entries):
    column = np.array([1.0, 1.5, -0.1, 0.2, -0.4][:n])
    row = np.array([87.0, -0.5, 0.3, 0.1, 0.7, -0.2][:n])
    if complex_entries:
        column = column + 1j * column[::-1]
        row = row - 0.5j * row[::-1]
    t = stx.toeplitz(column, row=row, n=n)
    matrix = _toeplitz_matrix(column, row, n=n)
    indices = np.arange(n)
    phase = np.exp(-1j * np.pi * indices / n)
    fourier = stx.structures.dft(n)
    for operator, target in ((t, matrix), (t.T, matrix.T), (t.H, matrix.conj().T)):
        c = toeplitz_to_cauchy_like(operator)
        assert c.u.shape == c.v.shape == (n, 2)
        np.testing.assert_allclose(c.omega, np.exp(2j * np.pi * indices / n), atol=4e-15)
        np.testing.assert_allclose(c.lam, np.exp(1j * np.pi * (2 * indices + 1) / n), atol=4e-15)
        separation = np.min(np.abs(np.asarray(c.omega)[:, None] - np.asarray(c.lam)))
        np.testing.assert_allclose(separation, 2 * np.sin(np.pi / (2 * n)), atol=2e-15)
        a = fourier.H @ c @ fourier @ stx.diag(phase)
        result = stx.results(stx.apply(a, np.eye(n)), limits=LIMITS, rules=RULES)
        assert np.all(result.ok)
        np.testing.assert_allclose(result.value, target, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_fourier_determinant_phase(n):
    transform = stx.structures.dft(n)
    index = np.arange(n)
    matrix = np.exp((-2j * np.pi / n) * index[:, None] * index[None, :]) / np.sqrt(n)
    determinant = stx.results(stx.slogdet(transform.H), limits=LIMITS, rules=RULES)
    assert determinant.ok
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix.conj().T), atol=2e-14)


def _matrix_generators(matrix, omega=None, lam=None):
    n = len(matrix)
    if omega is None:
        omega = np.arange(n, dtype=float) + n + 1
    if lam is None:
        lam = np.arange(n, dtype=float)
    return omega, lam, (omega[:, None] - lam) * matrix, np.eye(n, dtype=matrix.dtype)


def _pivot_example():
    return np.array([[0.0, 0.5, 2.0], [3.0, 2.0, -0.2], [0.8, 0.4, 3.0]])


def test_gko_bound_respects_generator_scaling():
    # Each rank-one numerator is unchanged by opposite scalings of its columns.
    matrix = _pivot_example()
    omega, lam, u, v = _matrix_generators(matrix)
    bounds = []
    for scales in (np.ones(3), np.array([1e-18, 1.0, 1e18])):
        a = cauchy_like(omega, lam, u * scales, v / scales)
        factor = stx.factor(a, for_queries=(stx.solve,), rules=RULES, limits=LIMITS)
        assert isinstance(factor.factorization, GKOFactor)
        bounds.append(factor.factorization.norm_bound())
    assert bounds[0] >= np.linalg.norm(matrix)
    np.testing.assert_allclose(bounds[1], bounds[0], rtol=1e-14)


def test_gko_partial_pivoting_and_saved_factor_orientations():
    matrix = _pivot_example() + 0.25j * np.diag([0.0, 1.0, 2.0])
    # Repeated nodes on either side are permitted if the two sides are disjoint.
    args = _matrix_generators(matrix, np.array([3.0, 3, 4]), np.array([0.0, 0, 1]))
    a = cauchy_like(*args)
    saved = stx.factor(a, for_queries=(stx.solve, stx.slogdet), rules=RULES, limits=LIMITS)
    factor = saved.factorization
    assert isinstance(factor, GKOFactor)
    assert factor.permutation[0] == 1
    rhs = np.arange(1.0, 7).reshape(3, 2) + 0.1j
    for operator, target in ((saved, matrix), (saved.T, matrix.T), (saved.H, matrix.conj().T)):
        queries = stx.solve(operator, rhs), stx.slogdet(operator), stx.logabsdet(operator)
        plan = stx.plan(queries, limits=LIMITS, rules=RULES)
        assert "gko_lu" not in {r.name for r in plan.rules_used}
        solved, determinant, magnitude = plan.results(queries)
        _assert_solve(solved, target, rhs)
        assert determinant.ok and magnitude.ok
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(target), atol=2e-13)
        np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(target)[1], atol=2e-13)


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_nonsymmetric_toeplitz_solve_and_slogdet_use_gko(complex_entries):
    column = np.array([0.0, 2, 1, -0.1, 0.4])
    row = np.array([97.0, 0.5, 1, 0, 0.1])
    if complex_entries:
        column = column + 0.2j * column
        row = row - 0.1j * row
    a = stx.toeplitz(column, row=row)
    matrix = _toeplitz_matrix(column, row)
    rhs = np.arange(1.0, 6)
    queries = stx.solve(a, rhs), stx.slogdet(a), stx.logabsdet(a)
    plan = stx.plan(queries, limits=LIMITS, rules=RULES)
    assert "gko_lu" in {r.name for r in plan.rules_used}
    solved, determinant, magnitude = plan.results(queries)
    _assert_solve(solved, matrix, rhs)
    assert determinant.ok and magnitude.ok
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-13)
    np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(matrix)[1], atol=2e-13)


@pytest.mark.parametrize("matrix", [np.ones((3, 3)), np.diag([4.0, 3.0, 1e-20])])
def test_gko_rejects_singular_and_tiny_pivots(matrix):
    a = cauchy_like(*_matrix_generators(matrix))
    solved, determinant = stx.results(
        (stx.solve(a, np.ones(3)), stx.slogdet(a)), limits=LIMITS, rules=RULES
    )
    assert solved.status == determinant.status == stx.Status.UNRESOLVED
    assert np.all(np.isnan(solved.value)) and np.all(np.isnan(determinant.value))


def test_gko_rejects_generator_overflow_with_a_finite_first_pivot():
    omega, lam = np.array([4.0, 5.0]), np.array([0.0, 1.0])
    u, v = np.array([[1.2e308, 1e100], [-1.2e308, 1e100]]), np.array([[0, 1e-100], [1e-306, 0]])
    matrix = (u @ v.T) / (omega[:, None] - lam)
    assert np.all(np.isfinite(matrix)) and np.linalg.det(matrix) != 0
    result = stx.results(stx.slogdet(cauchy_like(omega, lam, u, v)), limits=LIMITS, rules=RULES)
    assert result.status == stx.Status.UNRESOLVED and np.all(np.isnan(result.value))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["schur", "gko"])
def test_jax_solve_and_determinant_differentials(kind):
    rhs = jnp.array([1.0, -0.5, 2.0])
    if kind == "schur":
        data = jnp.array([3.0, 0.5, -0.2])

        def coefficient(x):
            return stx.toeplitz(x, stx.positive_definite)

        def matrix(x):
            return _toeplitz_matrix(x, xp=jnp)

        determinant = stx.logdet
    else:
        omega = jnp.array([3.0, 4, 5])
        lam = jnp.array([-2.0, -1, 0])
        difference = omega[:, None] - lam
        data = difference * (jnp.array(_pivot_example()) + 0.2j * jnp.eye(3))
        v = jnp.eye(3)

        def coefficient(x):
            return cauchy_like(omega, lam, x, v)

        def matrix(x):
            return x / difference

        determinant = stx.slogdet

    def actual(x):
        a = coefficient(x)
        solution, log = stx.compute(
            (stx.solve(a, rhs), determinant(a)), rules=SCHUR_RULES, limits=LIMITS
        )
        if kind == "schur":
            return jnp.sum(solution), log
        phase, magnitude = log
        return jnp.real(jnp.sum(solution)), jnp.imag(phase) + magnitude

    def expected(x):
        a = matrix(x)
        phase, magnitude = jnp.linalg.slogdet(a)
        return jnp.real(jnp.sum(jnp.linalg.solve(a, rhs))), jnp.imag(phase) + magnitude

    tangent = jnp.arange(data.size, dtype=float).reshape(data.shape) / data.size
    if kind == "gko":
        tangent = tangent * (1.0 + 0.3j)
    np.testing.assert_allclose(jax.jit(actual)(data), expected(data), atol=2e-13)
    np.testing.assert_allclose(
        jax.jvp(actual, (data,), (tangent,)), jax.jvp(expected, (data,), (tangent,)), atol=2e-13
    )
    np.testing.assert_allclose(
        jax.grad(lambda x: sum(actual(x)))(data),
        jax.grad(lambda x: sum(expected(x)))(data),
        atol=2e-13,
    )


@pytest.mark.torch
def test_torch_cpu_schur_and_gko():
    torch = pytest.importorskip("torch")
    column = torch.tensor([3.0, 0.2, -0.3, 0.1, 0.05], dtype=torch.float64)
    a = stx.toeplitz(column, stx.positive_definite)
    rhs = torch.arange(1.0, 6, dtype=column.dtype)
    saved = stx.factor(a, for_queries=(stx.solve, stx.logdet), rules=SCHUR_RULES, limits=LIMITS)
    assert isinstance(saved.factorization, ToeplitzLevinson)
    solved, determinant = stx.results(
        (stx.solve(a, rhs), stx.logdet(a)), rules=SCHUR_RULES, limits=LIMITS
    )
    matrix = torch.from_numpy(_toeplitz_matrix(column.numpy()))
    torch.testing.assert_close(solved.value, torch.linalg.solve(matrix, rhs))
    torch.testing.assert_close(determinant.value, torch.linalg.slogdet(matrix).logabsdet)
    assert solved.ok and determinant.ok
    dense = _pivot_example()
    c = cauchy_like(*(torch.from_numpy(x) for x in _matrix_generators(dense)))
    t = stx.toeplitz(column, row=torch.flip(column, (0,)))
    for operator, matrix in [
        (c, dense),
        (t, _toeplitz_matrix(column.numpy(), column.numpy()[::-1])),
    ]:
        matrix = torch.from_numpy(matrix)
        b = rhs[: len(matrix)]
        solved, determinant = stx.results(
            (stx.solve(operator, b), stx.slogdet(operator)), limits=LIMITS, rules=RULES
        )
        phase, magnitude = torch.linalg.slogdet(matrix)
        torch.testing.assert_close(solved.value, torch.linalg.solve(matrix, b))
        torch.testing.assert_close(determinant.value, (phase, magnitude))
        assert solved.ok and determinant.ok


ROOT = Path(__file__).resolve().parents[2] / "src" / "structax" / "families"

FAMILIES = ("displacement", "lti_state_space")


@pytest.mark.parametrize("family", FAMILIES)
def test_direct_structure_imports(family):
    package = import_module(f"structax.families.{family}")
    assert Path(package.__file__).parent == ROOT / family
    assert package.RULES is package.rules.rules
    assert all(rule.body.__module__.endswith(f".{family}.rules") for rule in package.rules.rules)


def _example(kind):
    if kind in ("cauchy", "loewner"):
        omega, lam = np.array([3.0, 4.0, 6.0]), np.array([-2.0, -1.0, 0.0])
        difference = omega[:, None] - lam
        if kind == "cauchy":
            matrix = np.array([[0.0, 0.5, 2.0], [3.0, 2.0, -0.2], [0.8, 0.4, 3.0]])
            matrix = matrix + 0.25j * np.eye(3)
            operator = cauchy_like(omega, lam, difference * matrix, np.eye(3))
        else:
            left = np.array([1.0 + 0.2j, 3.0, 2.0])
            right = np.array([0.3, -0.8, 0.6 - 0.1j])
            operator = loewner(omega, lam, left, right)
            matrix = (left[:, None] - right) / difference
        assert isinstance(operator, CauchyLike)
        return operator, matrix
    lam = np.array([0.2 + 0.1j, -0.3, 0.4])
    b, c, d, size = np.array([0.5, 0.2, -0.1]), np.array([0.3, -0.4j, 0.6]), 1.2, 5
    output = {"c_tilde": c * (1 - lam**size)} if kind == "lti_resolvent" else {"c": c}
    operator = lti_state_space(stx.diag(lam), b, length=size, d=d, **output)
    column = np.array([np.sum(c * lam**power * b) for power in range(size)])
    column[0] += d
    row, col = np.indices((size, size))
    matrix = np.where(row >= col, column[np.maximum(row - col, 0)], 0)
    assert isinstance(operator, LTIStateSpace)
    return operator, matrix


@pytest.mark.parametrize("kind", ["cauchy", "loewner", "lti_scan", "lti_resolvent"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_direct_builders_solve_and_logdet_against_numpy(kind, orientation):
    with use_backend("numpy"):
        operator, matrix = _example(kind)
        if orientation == "transpose":
            operator, matrix = operator.T, matrix.T
        elif orientation == "adjoint":
            operator, matrix = operator.H, matrix.conj().T
        elif orientation == "conjugate":
            operator, matrix = operator.conj(), matrix.conj()
        rhs = np.arange(1.0, 2 * len(matrix) + 1).reshape(len(matrix), 2) + 0.1j
        np.testing.assert_allclose(operator.matvec(rhs), matrix @ rhs, rtol=2e-12, atol=2e-12)
        queries = stx.solve(operator, rhs), stx.slogdet(operator), stx.logabsdet(operator)
        rules = stx.api.default_rules
        if kind == "lti_scan":
            rules = rules.without("query_lti_toeplitz")
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0), rules=rules)
        names = {rule.name for rule in plan.rules_used}
        expected_rule = {
            "cauchy": "gko_lu",
            "loewner": "gko_lu",
            "lti_scan": "solve_lti_scan",
            "lti_resolvent": "lti_diagonal_to_toeplitz",
        }[kind]
        assert expected_rule in names
        solved, determinant, magnitude = plan.results(queries)
        assert np.all(solved.ok) and determinant.ok and magnitude.ok
        np.testing.assert_allclose(solved.value, np.linalg.solve(matrix, rhs), rtol=2e-12)
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-12)
        np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(matrix)[1], atol=2e-12)


@pytest.mark.parametrize(
    *representative_cases(("complex_entries", [False, True]), ("n", [1, 6, 17, 42]))
)
def test_generalized_schur_solve_and_logdet_smoke(n, complex_entries):
    test_generalized_schur_solve_and_logdet(n, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True]), ("n", [1, 7])))
def test_heinig_transform_is_exact_smoke(n, complex_entries):
    test_heinig_transform_is_exact(n, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_nonsymmetric_toeplitz_solve_and_slogdet_use_gko_smoke(complex_entries):
    test_nonsymmetric_toeplitz_solve_and_slogdet_use_gko(complex_entries)


@pytest.mark.parametrize(*representative_cases(("kind", ["schur", "gko"])))
def test_jax_solve_and_determinant_differentials_smoke(kind):
    test_jax_solve_and_determinant_differentials(kind)


@pytest.mark.parametrize("size", [24, 32, 65, 256])
@pytest.mark.parametrize("kind", ["schur", "gko"])
def test_displacement_specializes_once_per_child_size(size, kind):
    from math import ceil, log2

    import jax
    import jax.numpy as jnp

    from structax.backends import by_name
    from structax.families.displacement.algorithms import _back_substitution, _schur_pair

    backend = by_name("jax")
    x = jnp.arange(size, dtype=jnp.float32) + 1
    m = x[:, None]
    function, arrays = {
        "schur": (_schur_pair, (x, x)),
        "gko": (_back_substitution, (x, m, (x, m, m, x), m)),
    }[kind]
    # Equal children must share a call site as well as a definition. Otherwise
    # inlining can reproduce the entire recursion tree in the compiled program.
    sizes = {size}
    pending = [size]
    call_sites = 1
    while pending:
        n = pending.pop()
        if n > 1:
            children = {n // 2, n - n // 2}
            pending.extend(children - sizes)
            sizes.update(children)
            call_sites += len(children)
    assert ceil(log2(size)) <= len(sizes) <= 2 * ceil(log2(size)) + 1
    lowered = jax.jit(lambda *args: function(*args, backend=backend)).lower(*arrays)
    text = lowered.as_text()
    assert text.count(f"func.func private @{function.__name__}") == len(sizes)
    assert text.count(f"call @{function.__name__}") == call_sites
