"""Matrix-free spectral actions, shared recurrences and pencil verification."""

from itertools import combinations
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from support.cases import representative_cases

import structax as stx
from structax import eigenpairs
from structax.linalg import (
    chebyshev_action,
    chebyshev_actions,
    det_polynomial,
    krylov_projection,
    phi_sum,
    shifted_solves,
)
from structax.methods import Arnoldi, TaylorExp
from structax.structures import dct, reflective_tridiagonal

RULES = stx.api.default_rules

NO_FORM = stx.Limits(max_dense_entries=0)


@pytest.fixture(autouse=True)
def jax_cpu_device():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def test_shifted_solves_share_actions_and_keep_independent_budgets():
    entries = jnp.arange(1.0, 9.0)
    b = jnp.ones(8)
    cg = stx.methods.CG(preconditioner=None, max_iterations=8, rtol=1e-12)
    short = stx.methods.CG(preconditioner=None, max_iterations=1, rtol=1e-12)
    early = stx.methods.CG(preconditioner=None, max_iterations=8, rtol=3e-3)

    def action(x, entries):
        return x * entries

    def questions(entries, b):
        a = stx.linear(action, (8, 8), entries.dtype, stx.hermitian, inputs=(entries,))
        return shifted_solves(a, b, (0.5, 2.0, 1_000.0), method=(cg, short, early))

    queries = questions(entries, b)
    plan = stx.plan(queries, rules=RULES, limits=NO_FORM)
    assert "shared_shifted_lanczos" in plan.explain()
    assert sum(step.op == "shifted_lanczos" for step in plan._program.body) == 1
    solved, failed, quick = jax.jit(lambda a, b: plan.results(questions(a, b)))(entries, b)
    np.testing.assert_allclose(solved.unwrap(), 1 / (entries + 0.5), rtol=1e-12)
    assert failed.status == stx.Status.NOT_CONVERGED and np.isnan(failed.value).all()
    assert quick.ok and quick.diagnostics.iterations < solved.diagnostics.iterations
    assert np.linalg.norm(b - (entries + 1_000) * quick.value) <= 3e-3 * np.linalg.norm(b)


def test_shifted_incompatible_method_uses_independent_solve():
    a = stx.dense(np.diag([1.0, 2.0, 3.0]), stx.hermitian)
    b = np.ones(3)
    cg = stx.methods.CG(preconditioner=None, rtol=1e-12)
    preconditioned = stx.methods.CG(preconditioner=stx.identity(3), rtol=1e-12)
    queries = shifted_solves(a, b, (0.5, 2.0), method=(cg, preconditioned))
    plan = stx.plan(queries, rules=RULES, limits=NO_FORM)
    assert "shared_shifted_lanczos" not in plan.explain()
    for result, shift in zip(plan.results(queries), (0.5, 2.0), strict=True):
        np.testing.assert_allclose(result.unwrap(), 1 / (np.arange(1.0, 4.0) + shift))


@pytest.mark.parametrize("hermitian", [False, True])
def test_verified_projection_relation(hermitian):
    rng = np.random.default_rng(85)
    matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    method = Arnoldi(num_steps=5)
    if hermitian:
        method = stx.methods.Lanczos(num_steps=5)
        matrix = matrix + matrix.conj().T
    a = stx.dense(matrix, *((stx.hermitian,) if hermitian else ()))
    query = krylov_projection(a, rng.normal(size=8), method=method)
    q, h, r, active = stx.compute(query, limits=NO_FORM, errors="raise")
    assert active.all()
    np.testing.assert_allclose(q.conj().T @ q, np.eye(5), atol=1e-13)
    np.testing.assert_allclose(matrix @ q, q @ h + r[:, None] * np.eye(5)[-1], atol=1e-13)
    np.testing.assert_allclose(np.tril(h, -2), 0)
    if hermitian:
        np.testing.assert_allclose(np.triu(h, 2), 0)


def test_action_errors_name_the_public_method_settings():
    a, b = stx.diag(np.ones(2)), np.ones(2)
    with pytest.raises(ValueError, match="num_steps"):
        krylov_projection(a, b, method=Arnoldi(num_steps=3))
    with pytest.raises(TypeError, match="method must be ArnoldiFunction"):
        stx.linalg.phi_actions(a, b, order=2, times=(1.0,), method=TaylorExp())


def test_projection_breakdown_has_zero_padding():
    a = stx.dense(np.diag([2.0, 3.0, 4.0]), stx.hermitian)
    q, h, r, active = stx.compute(
        krylov_projection(a, np.array([0.0, 1.0, 0.0]), method=stx.methods.Lanczos(num_steps=3)),
        limits=NO_FORM,
        errors="raise",
    )
    np.testing.assert_array_equal(active, [True, False, False])
    np.testing.assert_array_equal(q[:, 0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(q[:, 1:], 0)
    np.testing.assert_array_equal(h, np.diag([3.0, 0.0, 0.0]))
    np.testing.assert_array_equal(r, 0)


def test_dense_complex_pencil_repeated_roots_and_ill_conditioned_metric():
    rng = np.random.default_rng(581)
    z = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    u = np.linalg.qr(z)[0]
    m = np.geomspace(1e-8, 1.0, 5)
    wanted = np.array([-2.0, 1.0, 1.0, 3.0, 8.0])
    lower = np.diag(np.sqrt(m))
    matrix = lower @ (u * wanted) @ u.conj().T @ lower
    metric = stx.diag(m, stx.positive_definite)
    result = stx.results(
        eigenpairs(stx.dense(matrix, stx.hermitian), metric=metric), limits=stx.Limits()
    )
    values, vectors = result.unwrap()
    np.testing.assert_allclose(values, wanted, atol=1e-11)
    np.testing.assert_allclose(matrix @ vectors, (m[:, None] * vectors) * values, atol=1e-11)
    np.testing.assert_allclose(vectors.conj().T @ (m[:, None] * vectors), np.eye(5), atol=1e-12)


def test_dense_pencil_with_rotated_ill_conditioned_metric():
    rng = np.random.default_rng(21)

    def unitary():
        z = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        return np.linalg.qr(z)[0]

    root = unitary() * np.sqrt(np.geomspace(1e-8, 1.0, 5))
    metric = root @ root.conj().T
    u = unitary()
    expected = np.arange(1.0, 6.0)
    stiffness = root @ (u * expected) @ u.conj().T @ root.conj().T
    query = eigenpairs(
        stx.dense(stiffness, stx.hermitian), metric=stx.dense(metric, stx.positive_definite)
    )
    values, vectors = stx.compute(query, limits=stx.Limits(), errors="raise")
    np.testing.assert_allclose(values, expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(vectors.conj().T @ metric @ vectors, np.eye(5), atol=1e-8)
    np.testing.assert_allclose(stiffness @ vectors, (metric @ vectors) * values, atol=1e-11)


def test_pencil_reports_false_positive_definite_promise():
    a = stx.dense(np.eye(3), stx.hermitian)
    bad = stx.dense(np.diag([1.0, -0.1, 3.0]), stx.positive_definite)
    answer = stx.results(eigenpairs(a, metric=bad), limits=stx.Limits())
    assert answer.status == stx.Status.VIOLATED
    assert all(np.isnan(part).all() for part in answer.value)


def test_generalized_lobpcg_uses_metric_actions():
    n = 15
    m = jnp.linspace(1.0, 3.0, n)
    expected = jnp.geomspace(0.5, 8.0, n)
    a = stx.linear(lambda x, d: d * x, (n, n), m.dtype, stx.hermitian, inputs=(m * expected,))
    metric = stx.linear(lambda x, d: d * x, (n, n), m.dtype, stx.positive_definite, inputs=(m,))
    query = eigenpairs(
        a, metric=metric, k=2, method=stx.methods.LOBPCG(rtol=1e-8), key=jax.random.key(8)
    )
    values, vectors = stx.compute(query, limits=NO_FORM, errors="raise")
    np.testing.assert_allclose(values, expected[::-1][:2], atol=1e-8)
    np.testing.assert_allclose(vectors.conj().T @ (m[:, None] * vectors), np.eye(2), atol=1e-12)
    images, targets = (m * expected)[:, None] * vectors, m[:, None] * vectors * values
    residual = np.linalg.norm(images - targets, axis=0)
    assert np.all(
        residual <= 1e-8 * (np.linalg.norm(images, axis=0) + np.linalg.norm(targets, axis=0))
    )


def test_chebyshev_family_shares_degree_and_differentiates():
    matrix = jnp.array([[1.5, 0.4], [0.4, 2.5]])
    b = jnp.array([0.7, -1.3])
    coefficients = ((2.0,), (2.0, -0.5), (1.0, -2.0, 0.3, 0.0, 0.5))

    def family(a, b):
        return chebyshev_actions(stx.dense(a), b, coefficients, interval=(1, 3))

    queries = family(matrix, b)
    plan = stx.plan(queries, limits=NO_FORM)
    assert "shared_chebyshev" in plan.explain()
    (stream,) = tuple(step for step in plan._program.body if step.op == "chebyshev_stream")
    assert len(dict(stream.static)["coefficients"]) - 1 == 4
    assert sum(step.op == "matmul" for step in stream.inputs[0].body) == 1
    scaled = np.asarray(matrix) - 2 * np.eye(2)
    nodes, v = np.linalg.eigh(scaled)
    for ans, row in zip(plan.results(queries), coefficients, strict=True):
        reference = v @ (np.polynomial.chebyshev.chebval(nodes, row) * (v.T @ b))
        np.testing.assert_allclose(ans.unwrap(), reference, atol=1e-13)

    def exact(a, b):
        t = a - 2 * jnp.eye(2)
        return jnp.sum(
            b
            - 2 * t @ b
            + 0.3 * (2 * t @ t @ b - b)
            + 0.5 * (8 * t @ t @ t @ t @ b - 8 * t @ t @ b + b)
        )

    def planned(a, b):
        return jnp.sum(plan(family(a, b))[2])

    np.testing.assert_allclose(
        jax.jit(jax.grad(planned))(matrix, b), jax.grad(exact)(matrix, b), atol=2e-13
    )
    _, tangent = jax.jvp(lambda b: planned(matrix, b), (b,), (jnp.ones_like(b),))
    np.testing.assert_allclose(tangent, jax.grad(exact, 1)(matrix, b).sum(), atol=2e-13)
    np.testing.assert_allclose(
        stx.compute(
            chebyshev_action(stx.dense(matrix), b, (3.0,), interval=(1, 3)),
            limits=NO_FORM,
            errors="raise",
        ),
        3 * b,
    )


@pytest.mark.parametrize("complex_case", [False, True])
def test_nonnormal_exponential_action_multiple_rhs(complex_case):
    n = 8
    matrix = np.diag(np.arange(1.0, n) * 5, k=1)
    if complex_case:
        matrix = (1 + 0.25j) * matrix + 0.1j * np.eye(n)
    b = np.arange(n * 2, dtype=np.float64).reshape(n, 2) / n
    entries = jnp.asarray(matrix)
    a = stx.linear(lambda v, m: m @ v, matrix.shape, entries.dtype, inputs=(entries,))
    for t in (0, 0.7):
        method = TaylorExp(rtol=1e-12, num_substeps=3, max_terms=32)
        values = stx.compute(
            stx.apply(stx.expm(t * a), b, method=method), limits=NO_FORM, errors="raise"
        )
        np.testing.assert_allclose(values, scipy.linalg.expm(t * matrix) @ b, rtol=1e-11)
    answer = stx.results(
        stx.apply(stx.expm(a), b, method=TaylorExp(max_terms=1, rtol=1e-13)), limits=NO_FORM
    )
    assert np.all(answer.status == stx.Status.NOT_CONVERGED) and np.isnan(answer.value).all()


def test_phi_augmentation_handles_singular_matrix_and_vector_rhs():
    matrix = np.diag([3.0, -2.0, 4.0], k=1)
    a = stx.banded((np.diag(matrix, k=1),), (1,))
    rhs = tuple(np.arange(4.0) + 0.5 * p for p in range(4))
    expected = sum(
        np.linalg.matrix_power(matrix, k) @ b / factorial(k + p)
        for p, b in enumerate(rhs)
        for k in range(4)
    )
    query = phi_sum(a, *rhs, method=TaylorExp(rtol=1e-12))
    np.testing.assert_allclose(
        stx.compute(query, limits=NO_FORM, errors="raise"), expected, atol=2e-13
    )


def structured(query, *, limits=NO_FORM):
    return stx.results(query, limits=limits, rules=RULES)


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 4, 5])
def test_cosine_basis_normalization_and_adjoint(n):
    modes = np.arange(n)[:, None]
    c = np.sqrt(2 / n) * np.cos(modes * (np.arange(n) + 0.5) * np.pi / n)
    c[0] /= np.sqrt(2)
    x = np.arange(n * 2).reshape(n, 2) * (1 + 2j)
    basis = dct(n)
    np.testing.assert_allclose(structured(stx.apply(basis, x)).unwrap(), c @ x, atol=1e-13)
    np.testing.assert_allclose(structured(stx.apply(basis.H, x)).unwrap(), c.T @ x, atol=1e-13)


def test_reflective_null_mode_and_mixed_boundary_axis_solves():
    n = 6
    b = np.arange(float(n))
    reflective = reflective_tridiagonal(n)
    neumann = np.diag([1.0, 2, 2, 2, 2, 1]) - np.eye(n, k=1) - np.eye(n, k=-1)
    np.testing.assert_allclose(structured(stx.apply(reflective, b)).unwrap(), neumann @ b)
    np.testing.assert_array_equal(structured(stx.apply(reflective, np.ones(n))).unwrap(), 0)
    failed = structured(stx.solve(reflective, b))
    assert failed.status == stx.Status.UNRESOLVED and np.isnan(failed.value).all()
    np.testing.assert_allclose(
        structured(stx.apply(stx.pinv(reflective), b)).unwrap(),
        np.linalg.pinv(neumann) @ b,
        atol=1e-13,
    )
    dirichlet = stx.toeplitz(np.array([2.0, -1.0]), n=3)
    dirichlet_matrix = 2 * np.eye(3) - np.eye(3, k=1) - np.eye(3, k=-1)
    mixed = stx.kron(dirichlet, reflective)
    target = np.kron(dirichlet_matrix, neumann)
    rhs = np.arange(float(target.shape[0])) ** 2
    np.testing.assert_allclose(
        structured(stx.apply(stx.pinv(mixed), rhs)).unwrap(),
        np.linalg.pinv(target) @ rhs,
        atol=1e-11,
    )
    shifted = stx.kron(dirichlet, reflective_tridiagonal(n, diagonal=2.5))
    target = np.kron(dirichlet_matrix, neumann + 0.5 * np.eye(n))
    np.testing.assert_allclose(
        structured(stx.solve(shifted, rhs)).unwrap(), np.linalg.solve(target, rhs)
    )


def _minors(matrix, degree):
    return np.array(
        [
            sum(
                np.linalg.det(matrix[np.ix_(part, part)])
                for part in combinations(range(len(matrix)), k)
            )
            for k in range(degree + 1)
        ]
    )


def test_det_poly_thin_repeated_spectrum_and_structured_direct_sums():
    v = np.array([[1.0, 0], [0, 1], [0, 0], [0, 0], [0, 0]])
    basis = stx.dense(v)
    gram = basis @ basis.H
    np.testing.assert_array_equal(structured(det_polynomial(gram, 0)).unwrap(), [1.0])
    small = stx.Limits(max_dense_entries=4)
    np.testing.assert_allclose(
        structured(det_polynomial(gram, 7), limits=small).unwrap(), _minors(v @ v.T, 7)
    )
    entries = np.array([[2.0, 3.0], [5.0, 7.0]])
    stack = stx.structures.mapped_direct_sum(stx.diag, entries)
    combined = stx.block_diag(gram, stack)
    dense = scipy.linalg.block_diag(v @ v.T, np.diag(entries.ravel()))
    np.testing.assert_allclose(
        structured(det_polynomial(combined, 5), limits=small).unwrap(), _minors(dense, 5)
    )


def test_det_poly_with_a_real_schur_pair():
    matrix = np.array([[0.0, -2, 1], [1, 0, 5], [0, 0, 3]])
    a = stx.dense(matrix).T
    answer = structured(det_polynomial(a, 5), limits=stx.Limits(max_dense_entries=9))
    np.testing.assert_allclose(answer.unwrap(), _minors(matrix, 5), atol=1e-13)


@pytest.mark.parametrize(*representative_cases(("n", [1, 4, 5])))
def test_cosine_basis_normalization_and_adjoint_smoke(n):
    test_cosine_basis_normalization_and_adjoint(n)


def test_ordinary_shifted_solve_broadcast():
    with stx.use_backend("numpy"):
        a, b = stx.diag(np.array([1.0, 3.0])), np.ones(2)
        shifts = (0.0, 2.0)
        default = shifted_solves(a, b, shifts)
        explicit = shifted_solves(a, b, shifts, method=(None, None))
        assert all(q.method is None for q in (*default, *explicit))
        expected = np.array([[1.0, 1 / 3], [1 / 3, 1 / 5]])
        for queries in (default, explicit):
            np.testing.assert_allclose(stx.compute(queries), expected, rtol=1e-14)
