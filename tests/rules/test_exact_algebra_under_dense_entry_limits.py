"""Exact algebraic candidates under structured formation limits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm, expm_frechet
from support.cases import representative_cases

import structax as stx
from structax.api import default_rules
from structax.families.fourier import periodic_circulant
from structax.families.low_rank import lowrank_complement
from structax.functions import kronecker_exponential
from structax.generic import least_squares, sampling, shifted_spectral, unitary_algebra
from structax.generic.catalog import core_rules

rules = stx.api.default_rules


def test_promised_unitary_cancellation():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    u = stx.dense(q, stx.properties.unitary)
    rhs = np.linspace(0, 1, len(q))
    for pair in (u @ u.H, u.H @ u):
        query = pair @ rhs
        plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
        text = plan.explain()
        assert "apply_unitary_cancellation" in text
        assert "unitary" in text
        answer = plan.results(query)
        assert answer.status == stx.Status.OK
        np.testing.assert_array_equal(answer.value, rhs)

    outer = stx.diag(np.arange(1.0, 9.0))
    query = (outer @ u @ u.H @ outer) @ rhs
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert "apply_product_with_unitary_pair" in plan.explain()
    assert "unitary" in plan.explain()
    np.testing.assert_array_equal(plan(query), outer.matvec(outer.matvec(rhs)))


def test_shift_and_product_share_a_promised_unitary_basis():
    rng = np.random.default_rng(13)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    u = stx.dense(q, stx.properties.unitary)
    left = rng.normal(size=8) + 0.3j
    right = rng.normal(size=8)
    coefficient = (0.4 + 0.2j) * (u @ stx.diag(left) @ u.H @ u @ stx.diag(right) @ u.H)
    coefficient += 1.7 * stx.identity(8)
    rhs = rng.normal(size=8)
    query = stx.solve(coefficient, rhs)
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert "factor_shared_unitary_basis" in plan.explain()
    expected = q @ ((q.conj().T @ rhs) / (1.7 + (0.4 + 0.2j) * left * right))
    answer = plan.results(query)
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(answer.value, expected, atol=3e-14)


def test_unitary_shift_of_periodic_normal_equations():
    n = 32
    h = stx.structures.convolution(np.array([[0.1, 0.5, -0.2], [0.3, 1.0, 0.4]]), (n, n))
    gram = h.H @ h
    coefficient = 1.5 * gram + 0.25 * stx.identity(n * n)
    rhs = h.H.matvec(np.cos(np.arange(n * n)))
    query = stx.solve(coefficient, rhs)
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert "factor_shared_unitary_basis" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(coefficient.matvec(answer.value), rhs, atol=2e-13)


def _kron_sum(a, b, w1=1, w2=1):
    return w1 * stx.kron(stx.dense(a), stx.identity(b.shape[0])) + w2 * stx.kron(
        stx.identity(a.shape[0]), stx.dense(b)
    )


@pytest.mark.slow
@pytest.mark.parametrize("adjoint", (False, True))
def test_kronecker_exponential_under_axis_formation_limit(adjoint):
    a = np.array([[0.1, -0.3, 0.5], [0.7, 0.2, 0.1], [0.0, 0.0, -0.2]])
    b = np.array([[0.9, -0.5], [0.0, 0.3]])
    w1, w2 = 1 + 0.2j, -0.4
    rhs = np.arange(6) - 0.2j
    op = stx.expm(_kron_sum(a, b, w1, w2))
    q = (op.H if adjoint else op) @ rhs
    plan = stx.plan(q, rules=rules, limits=stx.Limits(max_dense_entries=9))
    assert "exponential_kronecker_sum" in plan.explain()
    assert sum(i.op == "schur" for i in plan._program.body) == 2
    matrix = w1 * np.kron(a, np.eye(2)) + w2 * np.kron(np.eye(3), b)
    expected = expm(matrix.conj().T if adjoint else matrix) @ rhs
    answer = plan.results(q)
    assert answer.status == stx.Status.OK
    np.testing.assert_allclose(answer.value, expected, atol=3e-14, rtol=3e-14)
    if not adjoint:
        limits = stx.Limits(max_dense_entries=36)
        baseline = stx.cost(q, limits=limits, rules=rules.without("exponential_kronecker_sum"))
        factored = stx.cost(q, limits=limits, rules=rules)
        before = sum(baseline.queries.values(), baseline.factor + baseline.checks)
        after = sum(factored.queries.values(), factored.factor + factored.checks)
        assert after.flops.value < before.flops.value


def test_kronecker_exponential_jvp_and_pullback():
    rng = np.random.default_rng(41)
    shapes = ((3, 3), (2, 2), (), (6,))
    a, b, w, rhs = tuple(jnp.asarray(rng.normal(scale=0.3, size=s)) for s in shapes)
    da, db, dw, drhs = tuple(jnp.asarray(rng.normal(scale=0.3, size=s)) for s in shapes)

    def action(a, b, w, rhs):
        return stx.compute(
            stx.expm(_kron_sum(a, b, w, 1.0)) @ rhs,
            rules=rules,
            limits=stx.Limits(max_dense_entries=9),
        )

    primals, directions = (a, b, w, rhs), (da, db, dw, drhs)
    result, tangent = jax.jit(lambda p, d: jax.jvp(action, p, d))(primals, directions)
    matrix = np.kron(w * a, np.eye(2)) + np.kron(np.eye(3), b)
    change = np.kron(w * da + dw * a, np.eye(2)) + np.kron(np.eye(3), db)
    baseline, frechet = expm_frechet(matrix, change)
    expected = frechet @ np.asarray(rhs) + baseline @ np.asarray(drhs)
    np.testing.assert_allclose(result, baseline @ rhs, atol=4e-13)
    np.testing.assert_allclose(tangent, expected, atol=4e-13)
    cotangent = jnp.asarray(rng.normal(size=(6,)))
    _, pullback = jax.vjp(action, *primals)
    paired = sum(jnp.vdot(x, y) for x, y in zip(pullback(cotangent), directions, strict=True))
    np.testing.assert_allclose(paired, np.vdot(cotangent, expected), atol=4e-13)


@pytest.mark.slow
@pytest.mark.parametrize("axis_producer", [True, False])
def test_kronecker_exponential_matrix_uses_its_selected_action_derivative(axis_producer):
    rng = np.random.default_rng(42)
    a, b, da, db = (jnp.asarray(rng.normal(scale=0.25, size=(2, 2))) for _ in range(4))
    seed = jnp.asarray(rng.normal(size=(4, 4)))
    active = rules if axis_producer else rules.without("exponential_kronecker_sum")

    def query(a, b):
        return stx.linalg.dense_entries(stx.expm(_kron_sum(a, b)))

    plan = stx.plan(query(a, b), rules=active, limits=stx.Limits(max_dense_entries=16))
    expected_rule = "exponential_kronecker_sum" if axis_producer else "matrix_function_schur"
    assert expected_rule in plan.explain()

    def materialize(a, b):
        return plan(query(a, b))

    ident = np.eye(2)
    matrix = np.kron(a, ident) + np.kron(ident, b)
    direction = np.kron(da, ident) + np.kron(ident, db)
    expected, tangent = expm_frechet(matrix, direction)
    actual, actual_tangent = jax.jvp(materialize, (a, b), (da, db))
    np.testing.assert_allclose(actual, expected, atol=2e-13)
    np.testing.assert_allclose(actual_tangent, tangent, atol=2e-13)
    bar_a, bar_b = jax.vjp(materialize, a, b)[1](seed)
    np.testing.assert_allclose(
        np.vdot(bar_a, da) + np.vdot(bar_b, db), np.vdot(seed, tangent), atol=2e-13
    )


def test_coupled_exponential_has_no_independent_axes():
    a, b = np.arange(9.0).reshape(3, 3), np.arange(4.0).reshape(2, 2)
    coupled = _kron_sum(a, b) + stx.kron(stx.dense(a), stx.dense(b))
    with pytest.raises(stx.PlanningError, match="forming the matrix needs 36 entries"):
        stx.plan(
            stx.expm(coupled) @ np.ones(6), rules=rules, limits=stx.Limits(max_dense_entries=9)
        )


@pytest.mark.slow
@pytest.mark.parametrize("phase", (0, 2))
def test_periodic_circulant_blocks(phase):
    n, stride = 24, 3
    rng = np.random.default_rng(12)
    column = np.exp(-np.arange(n)) + 0.1j * rng.normal(size=n)
    indices = np.arange(phase, n, stride)
    c = stx.circulant(column)
    r = stx.kron(stx.identity(n // stride), stx.selection(np.array([phase]), stride))
    matrix = column[(np.arange(n)[:, None] - np.arange(n)[None, :]) % n]
    rhs = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    coefficient = 0.6 * stx.identity(n) + c.H @ r.H @ r @ c
    target = matrix[indices]
    dense = 0.6 * np.eye(n) + target.conj().T @ target

    compressed = (r @ c @ r.H) @ rhs[: len(indices)]
    compressed_plan = stx.plan(compressed, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert "subsample_circulant" in compressed_plan.explain()
    np.testing.assert_allclose(
        compressed_plan(compressed), matrix[np.ix_(indices, indices)] @ rhs[: len(indices)]
    )

    queries = (stx.solve(coefficient, rhs), stx.logdet(coefficient), stx.slogdet(coefficient))
    plan = stx.plan(queries, rules=rules, limits=stx.Limits(max_dense_entries=9))
    assert "blockwise_periodic_gram" in plan.explain()
    solve, determinant, signed = plan.results(queries)
    np.testing.assert_array_equal(solve.status, stx.Status.OK)
    assert determinant.status == stx.Status.OK
    np.testing.assert_allclose(solve.value, np.linalg.solve(dense, rhs), atol=8e-14)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(dense)[1], atol=8e-14)
    assert signed.status == stx.Status.OK
    np.testing.assert_allclose(signed.value, np.linalg.slogdet(dense), atol=8e-14)


def test_arbitrary_restriction_does_not_get_periodic_blocks():
    column = np.arange(24.0)
    indices = np.array([0, 3, 5, 9, 12, 15, 18, 21])
    c = stx.circulant(column)
    r = stx.selection(indices, 24)
    coefficient = stx.identity(24) + c.H @ r.H @ r @ c
    rhs = np.ones(24)
    query = stx.solve(coefficient, rhs)
    # An arbitrary restriction permits a rank-eight update with an 8×8 core.
    with pytest.raises(stx.PlanningError, match="forming the matrix needs 64 entries"):
        stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=9))
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=64))
    assert "blockwise_periodic_gram" not in {rule.name for rule in plan.rules_used}
    selected = column[(indices[:, None] - np.arange(24)) % 24]
    expected = np.linalg.solve(np.eye(24) + selected.T @ selected, rhs)
    np.testing.assert_allclose(plan(query, errors="raise"), expected, atol=1e-12)


def test_periodic_phase_and_weights_are_dynamic():
    n, stride = 24, 3
    column = jnp.asarray(np.exp(-np.arange(n)))
    rhs = jnp.arange(n, dtype=column.dtype)

    def query(phase, shift, weight):
        c = stx.circulant(column)
        r = stx.kron(stx.identity(n // stride), stx.selection(phase, stride))
        return stx.solve(shift * stx.identity(n) + weight * (c.H @ r.H @ r @ c), rhs)

    args = tuple(map(jnp.asarray, ([1], 0.6, 1.2)))
    plan = stx.plan(query(*args), rules=rules, limits=stx.Limits(max_dense_entries=9))
    assert "blockwise_periodic_gram" in plan.explain()
    run = jax.jit(lambda *args: plan.results(query(*args)))
    result = run(*args)
    assert result.status == stx.Status.OK
    matrix = column[(np.arange(n)[:, None] - np.arange(n)[None, :]) % n][1::stride]
    expected = np.linalg.solve(0.6 * np.eye(n) + 1.2 * matrix.T @ matrix, rhs)
    np.testing.assert_allclose(result.value, expected, atol=1e-13)
    invalid = run(jnp.array([stride]), *args[1:])
    assert invalid.status == stx.Status.VIOLATED
    assert np.isnan(invalid.value).all()


def _complement(v):
    matrix = stx.dense(v)
    return stx.identity(v.shape[0], dtype=v.dtype) - stx.inv(
        stx.identity(v.shape[0], dtype=v.dtype) + matrix @ matrix.H
    )


@pytest.mark.parametrize("scale", (0.0, 1e-9, 1.0))
def test_lowrank_inverse_complement_resolves_small_entries(scale):
    rng = np.random.default_rng(3)
    v = scale * (rng.normal(size=(8, 3)) + 1j * rng.normal(size=(8, 3)))
    b = rng.normal(size=8) + 1j * rng.normal(size=8)
    target = v @ np.linalg.solve(np.eye(3) + v.conj().T @ v, v.conj().T)
    a = _complement(v)
    queries = (a @ b, stx.diagonal(a))
    plan = stx.plan(queries, rules=rules, limits=stx.Limits(max_dense_entries=9))
    assert "lowrank_inverse_complement" in plan.explain()
    action, diagonal = plan.results(queries)
    assert action.status == diagonal.status == stx.Status.OK
    np.testing.assert_allclose(action.value, target @ b, rtol=2e-13, atol=0)
    np.testing.assert_allclose(diagonal.value, target.diagonal(), rtol=2e-13, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("diagonal", (False, True))
def test_lowrank_inverse_complement_tangent_and_pullback(diagonal):
    rng = np.random.default_rng(91)
    v = jnp.array(rng.normal(size=(8, 3)) + 1j * rng.normal(size=(8, 3))) * 1e-9
    dv = v * (0.5 + 0.4j)
    b = jnp.asarray(rng.normal(size=8) + 1j * rng.normal(size=8))

    def action(v):
        a = _complement(v)
        query = stx.diagonal(a) if diagonal else a @ b
        answer = stx.compute(query, rules=rules, limits=stx.Limits(max_dense_entries=9))
        return answer

    def reference(v):
        if diagonal:
            return jnp.diag(v @ jnp.linalg.solve(jnp.eye(3) + v.conj().T @ v, v.conj().T))
        return v @ jnp.linalg.solve(jnp.eye(3) + v.conj().T @ v, v.conj().T @ b)

    np.testing.assert_allclose(
        jax.jvp(action, (v,), (dv,))[1], jax.jvp(reference, (v,), (dv,))[1], atol=0, rtol=2e-13
    )

    def loss(f):
        return jax.grad(lambda x: jnp.real(jnp.vdot(b, f(x))))(v)

    np.testing.assert_allclose(loss(action), loss(reference), atol=0, rtol=2e-13)


def test_exact_core_registry_and_proofs_preserved():
    names = tuple(rule.name for rule in core_rules)
    assert len(names) == len(set(names))
    assert len(names) >= 348
    assert len(default_rules.rules) == len({rule.name for rule in default_rules})
    assert len(default_rules.rules) >= 504
    for module in (
        least_squares,
        sampling,
        shifted_spectral,
        unitary_algebra,
        kronecker_exponential,
        periodic_circulant,
        lowrank_complement,
    ):
        for rule in module.rules:
            assert rule.body.__module__ == module.__name__
            # Provider-specific rule bodies stay out of the universal inference view.
            owners = {
                kronecker_exponential: "structax.functions",
                periodic_circulant: "families.fourier",
                lowrank_complement: "families.low_rank",
            }
            owner = owners.get(module, "structax.generic")
            assert [p.id for p in stx.api.default_library.providers if rule in p.rules] == [owner]
            assert sum(candidate is rule for candidate in core_rules) == int(
                owner == "structax.generic"
            )
            assert sum(candidate is rule for candidate in default_rules) == 1


def test_cosine_reflective_solve_and_determinant_polynomial():
    n = 5
    modes = np.arange(n)[:, None]
    basis = np.sqrt(2 / n) * np.cos(modes * (np.arange(n) + 0.5) * np.pi / n)
    basis[0] /= np.sqrt(2)
    rhs = np.arange(1.0, n + 1)
    np.testing.assert_allclose(
        stx.compute(stx.structures.dct(n) @ rhs, errors="raise"), basis @ rhs, atol=1e-12
    )
    operator = stx.structures.reflective_tridiagonal(n, diagonal=3.0, off_diagonal=-1.0)
    matrix = np.diag([2.0, 3.0, 3.0, 3.0, 2.0]) - np.eye(n, k=1) - np.eye(n, k=-1)
    query = stx.solve(operator, rhs)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "diagonalize_reflective" in plan.explain()
    np.testing.assert_allclose(
        plan(query, errors="raise"), np.linalg.solve(matrix, rhs), atol=1e-12
    )
    coefficients = stx.compute(
        stx.linalg.det_polynomial(operator, n),
        limits=stx.Limits(max_dense_entries=0),
        errors="raise",
    )
    for shift in (0.0, 0.5, 2.0):
        np.testing.assert_allclose(
            np.polynomial.polynomial.polyval(shift, coefficients),
            np.linalg.det(np.eye(n) + shift * matrix),
            rtol=1e-12,
        )


def test_unitary_cancellation_and_lowrank_complement():
    basis, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(6, 6)))
    unitary = stx.dense(basis, stx.properties.unitary)
    rhs = np.arange(1.0, 7.0)
    query = (unitary @ unitary.H) @ rhs
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "apply_unitary_cancellation" in plan.explain()
    np.testing.assert_allclose(plan(query, errors="raise"), basis @ basis.T @ rhs, atol=1e-12)
    column = np.linspace(0.1, 0.6, 6)[:, None]
    complement = stx.identity(6) - stx.inv(stx.identity(6) + stx.low_rank(column))
    query = complement @ rhs
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
    assert "lowrank_inverse_complement" in plan.explain()
    expected = (np.eye(6) - np.linalg.inv(np.eye(6) + column @ column.T)) @ rhs
    np.testing.assert_allclose(plan(query, errors="raise"), expected, atol=1e-12)


def test_kronecker_exponential_matches_dense_eigendecomposition():
    left, right = np.array([[0.2, 0.1], [0.1, -0.3]]), np.array([[0.4, 0.2], [0.2, 0.1]])
    operator = stx.kron(stx.dense(left), stx.identity(2)) + stx.kron(
        stx.identity(2), stx.dense(right)
    )
    matrix = np.kron(left, np.eye(2)) + np.kron(np.eye(2), right)
    values, basis = np.linalg.eigh(matrix)
    rhs = np.arange(1.0, 5.0)
    query = stx.expm(operator) @ rhs
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    assert "exponential_kronecker_sum" in plan.explain()
    expected = (basis * np.exp(values)) @ basis.T @ rhs
    np.testing.assert_allclose(plan(query, errors="raise"), expected, atol=1e-12)


def test_periodic_restriction_preserves_circulant_action():
    column = np.exp(-np.arange(12.0))
    restriction = stx.kron(stx.identity(4), stx.selection(np.array([1]), 3))
    query = (restriction @ stx.circulant(column) @ restriction.H) @ np.ones(4)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "subsample_circulant" in plan.explain()
    matrix = column[(np.arange(12)[:, None] - np.arange(12)) % 12]
    indices = np.arange(1, 12, 3)
    np.testing.assert_allclose(
        plan(query, errors="raise"), matrix[np.ix_(indices, indices)] @ np.ones(4)
    )


@pytest.mark.parametrize(*representative_cases(("adjoint", (False, True))))
def test_kronecker_exponential_under_axis_formation_limit_smoke(adjoint):
    test_kronecker_exponential_under_axis_formation_limit(adjoint)


@pytest.mark.parametrize(*representative_cases(("axis_producer", [True, False])))
def test_kronecker_exponential_matrix_uses_its_selected_action_derivative_smoke(
    axis_producer,
):
    test_kronecker_exponential_matrix_uses_its_selected_action_derivative(axis_producer)


@pytest.mark.parametrize(*representative_cases(("phase", (0, 2))))
def test_periodic_circulant_blocks_smoke(phase):
    test_periodic_circulant_blocks(phase)


@pytest.mark.parametrize(*representative_cases(("diagonal", (False, True))))
def test_lowrank_inverse_complement_tangent_and_pullback_smoke(diagonal):
    test_lowrank_inverse_complement_tangent_and_pullback(diagonal)
