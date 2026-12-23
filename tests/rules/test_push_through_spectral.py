"""Stable update ranges, shifted thin spectra, and row-wise tensor contractions."""

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx


def _reference_mean(x, d, y):
    """Independent 70-digit pivoted elimination on the original reproducer's core."""
    with localcontext() as context:
        context.prec = 70
        x = [[Decimal.from_float(float(v)) for v in row] for row in x]
        d = [Decimal.from_float(float(v)) for v in d]
        b = [Decimal.from_float(float(v)) for v in y]
        n, p = len(x), len(d)
        a = [
            [sum(x[i][k] * d[k] * x[j][k] for k in range(p)) + Decimal(i == j) for j in range(n)]
            for i in range(n)
        ]
        for i in range(n):
            pivot = max(range(i, n), key=lambda j: abs(a[j][i]))
            a[i], a[pivot], b[i], b[pivot] = a[pivot], a[i], b[pivot], b[i]
            for j in range(i + 1, n):
                ratio = a[j][i] / a[i][i]
                for k in range(i + 1, n):
                    a[j][k] -= ratio * a[i][k]
                b[j] -= ratio * b[i]
        w = [Decimal(0)] * n
        for i in reversed(range(n)):
            w[i] = (b[i] - sum(a[i][j] * w[j] for j in range(i + 1, n))) / a[i][i]
        return np.array([float(d[k] * sum(x[i][k] * w[i] for i in range(n))) for k in range(p)])


def _projected_query(design, diagonal, data, rhs_design):
    basis = stx.dense(design).H
    weight = stx.diag(diagonal, stx.positive_semidefinite)
    coefficient = stx.identity(design.shape[1], dtype=design.dtype) + basis @ weight @ basis.H
    equation = "ij,j->i" if data.ndim == 1 else "ij,jk->i|k"
    rhs = stx.einsum(equation, stx.dense(rhs_design).H @ weight, data)
    return stx.solve(coefficient, rhs)


def test_projected_solve_preserves_input_identity_and_failed_columns(backend):
    rng = np.random.default_rng(1)
    h = rng.normal(size=(3, 4)).astype(np.float32)
    h[1] += 7 * h[0]
    h *= np.float32(1.01112)
    y = rng.normal(size=3).astype(np.float32)
    d = np.array([1, 0.8, 0.25], np.float32)
    gain = h.astype(float).T * d
    expected = np.linalg.solve(np.eye(4) + gain @ h, gain @ y)
    design, weight = backend.array(h), backend.array(d)
    data = backend.array(np.stack((y, np.full_like(y, np.nan)), axis=1))
    limits = stx.Limits(max_dense_entries=9)
    shared = _projected_query(design, weight, data, design)
    plan = stx.plan(shared, limits=limits)
    assert "solve_projected_update" in plan.explain()
    answer = plan.results(shared)
    np.testing.assert_array_equal(to_host_array(answer.status), [0, stx.Status.UNRESOLVED])
    assert np.isfinite(to_host_array(answer.diagnostics.backward_error)[0])
    np.testing.assert_allclose(to_host_array(answer.value)[:, 0], expected, atol=5e-6)
    assert np.isnan(to_host_array(answer.value)[:, 1]).all()
    # Distinct data may change independently after the plan is cached.
    other = _projected_query(design, weight, data, backend.array(h.copy()))
    assert "solve_projected_update" not in stx.plan(other, limits=limits).explain()


def test_projected_solve_differentiates_both_uses_of_the_design():
    def solve(x, d, y):
        return stx.compute(_projected_query(x, d, y, x), limits=stx.Limits(max_dense_entries=4))

    def reference(x, d, y):
        gain = x.T * d
        return jnp.linalg.solve(jnp.eye(x.shape[1]) + gain @ x, gain @ y)

    x = jnp.arange(10.0).reshape(2, 5) / 5
    args = x, jnp.array([0.0, 1.2]), jnp.array([-0.4, 1.0])
    for f in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(f(solve, argnums=(0, 1, 2)))(*args)
        expected = f(reference, argnums=(0, 1, 2))(*args)
        for value, target in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, target, rtol=1e-10, atol=1e-10)


def test_horseshoe_extreme_scale_push_through(backend):
    array = backend.array
    rng = np.random.default_rng(2016)
    x = rng.normal(size=(12, 96)) / np.sqrt(12)
    rng.uniform(-4, 2, 96)  # The original accuracy case consumes these before drawing y.
    y = rng.normal(size=12)
    d = np.asarray(jnp.geomspace(1e-16, 1e16, 96))
    reference = _reference_mean(x, d, y)
    stored = array(x.T)
    u = stx.dense(stored)
    q = stx.diag(array(1 / d), stx.positive_definite) + stx.low_rank(stored)
    query = stx.inv(q) @ u @ array(y)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=144))
    assert "apply_push_through" in plan.explain()
    answer = plan.results(query)
    assert_ok_value(answer, reference, rtol=1e-11, atol=1e-11)
    assert np.isfinite(to_host_array(answer.diagnostics.backward_error))
    residual = (
        np.diag(1 / d) @ to_host_array(answer.value) + x.T @ (x @ to_host_array(answer.value))
    ) - x.T @ y
    np.testing.assert_allclose(
        to_host_array(answer.diagnostics.residual_norm),
        np.linalg.norm(residual),
        atol=1e-14,
        rtol=0.01,
    )
    # Eager arrays have no provenance: this boundary is deliberately algebraic.
    eager = stx.solve(q, array(x.T @ y))
    assert "apply_push_through" not in stx.explain(eager, limits=stx.Limits(max_dense_entries=144))


@pytest.mark.parametrize("core", ["identity", "singular", "dense"])
@pytest.mark.parametrize("complex_", [False, True])
def test_push_through_with_core_and_multiple_rhs(backend, core, complex_):
    array = backend.array
    rng = np.random.default_rng(10)
    u = rng.normal(size=(9, 3))
    if complex_:
        u = u + 1j * rng.normal(size=u.shape)
    b = rng.normal(size=(3, 2))
    c = np.eye(3) if core == "identity" else np.diag([0.0, 0.4, 2.0])
    if core == "dense":
        c = np.array([[1.0, 0.2, 0], [0.2, 2, 0.1], [0, 0.1, 0.4]])
    a = np.arange(2.0, 11)
    basis = stx.dense(array(u))
    middle = (
        stx.dense(array(c), stx.positive_definite)
        if core == "dense"
        else stx.diag(array(np.diag(c).copy()))
    )
    coefficient = stx.diag(array(a), stx.positive_definite) + basis @ middle @ basis.H
    query = stx.inv(coefficient) @ basis @ array(b)
    assert_ok_value(
        stx.results(query),
        np.linalg.solve(np.diag(a) + u @ c @ u.conj().T, u @ b),
        rtol=2e-12,
        atol=2e-12,
    )
    assert "apply_push_through" in stx.explain(query)


@pytest.mark.parametrize("promised", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_shifted_thin_queries_without_matrix_formation(backend, promised, complex_):
    name, array = backend.name, backend.array
    rng = np.random.default_rng(21)
    u = rng.normal(size=(13, 3))
    if complex_:
        u = u + 1j * rng.normal(size=u.shape)
    u = np.linalg.qr(u)[0]
    basis = stx.dense(array(u), stx.properties.isometric) if promised else stx.orthonormal(array(u))
    d, sigma = np.array([-0.4, 0.0, 2.0]), 0.8
    coefficient = array(np.array(sigma)) * stx.identity(13) + basis @ stx.diag(array(d)) @ basis.H
    matrix = sigma * np.eye(13) + (u * d) @ u.conj().T
    b = rng.normal(size=(13, 2))
    limits = stx.Limits(max_dense_entries=0)
    queries = (
        stx.solve(coefficient, array(b)),
        stx.logdet(coefficient),
        stx.diagonal(stx.inv(coefficient)),
    )
    answers = stx.results(queries, limits=limits)
    for answer, reference in zip(
        answers,
        (np.linalg.solve(matrix, b), np.linalg.slogdet(matrix)[1], np.diag(np.linalg.inv(matrix))),
        strict=True,
    ):
        assert_ok_value(answer, reference, rtol=2e-12, atol=2e-12)
    assert_ok_value(
        stx.results(stx.diagonal(stx.inv(coefficient), 2), limits=limits),
        np.diag(np.linalg.inv(matrix), 2),
        rtol=2e-12,
        atol=2e-12,
    )
    key = jax.random.key(5) if name == "jax" else array(np.array(5, np.int64))
    sample = stx.results(stx.sample(coefficient, key, num_samples=4), limits=limits)
    normal = stx.compute(
        stx.sample(stx.identity(13, dtype=u.dtype), key, num_samples=4), limits=limits
    )
    root = np.sqrt(sigma) * np.eye(13) + (u * (np.sqrt(sigma + d) - np.sqrt(sigma))) @ u.conj().T
    assert_ok_value(sample, root @ to_host_array(normal), rtol=2e-12, atol=2e-12)
    assert "sample_shifted_thin" in stx.explain(stx.sample(coefficient, key), limits=limits)


@pytest.mark.parametrize("sigma,d", [(0.8, [-0.9, 1]), (-1.0, [2, 3]), (0.0, [1, 2])])
def test_shifted_thin_invalid_dynamic_values(backend, sigma, d):
    array = backend.array
    u = stx.orthonormal(array(np.eye(5)[:, :2]))
    a = (
        array(np.array(sigma)) * stx.identity(5)
        + u @ stx.diag(array(np.array(d, dtype=float))) @ u.H
    )
    answers = stx.results(
        (stx.solve(a, array(np.ones(5))), stx.logdet(a), stx.diagonal(stx.inv(a))),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert np.all(to_host_array(answers[1].status) == stx.Status.VIOLATED)
    if sigma == 0:
        assert all(
            np.all(to_host_array(answers[i].status) == stx.Status.UNRESOLVED) for i in (0, 2)
        )
    else:
        matrix = sigma * np.eye(5) + np.diag([*d, 0, 0, 0])
        assert_ok_value(answers[0], np.linalg.solve(matrix, np.ones(5)), rtol=2e-12, atol=2e-12)
        assert_ok_value(answers[2], np.diag(np.linalg.inv(matrix)), rtol=2e-12, atol=2e-12)
    promised = stx.assume(a, stx.positive_definite)
    invalid = stx.results(
        (stx.solve(promised, array(np.ones(5))), stx.diagonal(stx.inv(promised))),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert all(np.all(to_host_array(answer.status) == stx.Status.VIOLATED) for answer in invalid)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("columns", [False, True])
def test_rowwise_kron_actions_and_gram_closures(backend, complex_, columns):
    array = backend.array
    rng = np.random.default_rng(8)
    left, right = rng.normal(size=(7, 2)), rng.normal(size=(7, 3))
    if complex_:
        left = left + 1j * rng.normal(size=left.shape)
        right = right + 1j * rng.normal(size=right.shape)
    score = (left[:, :, None] * right[:, None, :]).reshape(7, 6)
    a = stx.tensor_ops.rowwise_kron(array(left), array(right))
    limits = stx.Limits(max_dense_entries=0)
    for operator, matrix in (
        (a, score),
        (a.H, score.conj().T),
        (a.T, score.T),
        (a.conj(), score.conj()),
    ):
        b = rng.normal(size=(matrix.shape[1], 2) if columns else matrix.shape[1])
        assert_ok_value(
            stx.results(operator @ array(b), limits=limits),
            matrix @ b,
            rtol=2e-12,
            atol=2e-12,
        )
    w = rng.normal(size=7)
    weight = stx.diag(array(w))
    b = rng.normal(size=6)
    for gram, matrix in (
        (a.H @ a, score.conj().T @ score),
        (a.H @ weight @ a, score.conj().T @ (w[:, None] * score)),
        (a @ a.H, score @ score.conj().T),
    ):
        assert_ok_value(
            stx.results(stx.diagonal(gram), limits=limits),
            np.diag(matrix),
            rtol=2e-12,
            atol=2e-12,
        )
        v = b if matrix.shape[0] == 6 else rng.normal(size=7)
        assert_ok_value(
            stx.results(gram @ array(v), limits=limits),
            matrix @ v,
            rtol=2e-12,
            atol=2e-12,
        )
    q1 = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
    q2 = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    q = stx.kron(stx.orthonormal(array(q1)), stx.orthonormal(array(q2)))
    transformed = score @ np.kron(q1, q2)
    assert_ok_value(
        stx.results(stx.diagonal(q.H @ a.H @ weight @ a @ q), limits=limits),
        np.sum(w[:, None] * abs(transformed) ** 2, axis=0),
        rtol=2e-12,
        atol=2e-12,
    )


@pytest.mark.parametrize(
    "feature", ["push", "solve", "logdet", "diagonal", "sample", "rowwise_kron"]
)
def test_jax_jit_grad_jvp(feature):
    rng = np.random.default_rng(5)
    u = jnp.asarray(np.linalg.qr(rng.normal(size=(7, 2)))[0])
    rhs = jnp.arange(1.0, 8)
    key = jax.random.key(9)
    noise = jax.random.normal(key, (7,), dtype=jnp.float64)

    def f(t, structured):
        d = jnp.array([-0.2, 1.3]) * t
        matrix = (1.0 + t) * jnp.eye(7) + (u * d) @ u.T
        a = (1.0 + t) * stx.identity(7) + stx.orthonormal(u) @ stx.diag(d) @ stx.orthonormal(u).H
        if feature == "push":
            diagonal = jnp.arange(1.0, 8) * t
            basis = stx.dense(u)
            a = stx.diag(diagonal, stx.positive_definite) + basis @ basis.H
            query = stx.inv(a) @ basis @ jnp.ones(2)
            ref = jnp.linalg.solve(jnp.diag(diagonal) + u @ u.T, u @ jnp.ones(2))
        elif feature == "rowwise_kron":
            left, right = u * t, jnp.reshape(jnp.arange(21.0), (7, 3)) / 10
            kr = stx.tensor_ops.rowwise_kron(left, right)
            query = stx.diagonal(kr.H @ kr)
            ref = jnp.sum(jnp.reshape(left[:, :, None] * right[:, None, :], (7, 6)) ** 2, axis=0)
        elif feature == "sample":
            query = stx.sample(a, key)
            ref = jnp.sqrt(1 + t) * noise + u @ (
                (jnp.sqrt(1 + t + d) - jnp.sqrt(1 + t)) * (u.T @ noise)
            )
        elif feature == "solve":
            query, ref = stx.solve(a, rhs), jnp.linalg.solve(matrix, rhs)
        elif feature == "logdet":
            query, ref = stx.logdet(a), jnp.linalg.slogdet(matrix)[1]
        else:
            query, ref = stx.diagonal(stx.inv(a)), jnp.diag(jnp.linalg.inv(matrix))
        value = (
            stx.compute(query, limits=stx.Limits(max_dense_entries=4 if feature == "push" else 0))
            if structured
            else ref
        )
        return jnp.sum(value)

    with stx.use_backend("jax"):

        def actual(t):
            return f(t, True)

        def expected(t):
            return f(t, False)

        np.testing.assert_allclose(jax.jit(actual)(0.7), expected(0.7), atol=2e-11)
        np.testing.assert_allclose(
            jax.jit(jax.grad(actual))(0.7), jax.grad(expected)(0.7), atol=2e-10
        )
        np.testing.assert_allclose(
            jax.jvp(actual, (0.7,), (0.4,)), jax.jvp(expected, (0.7,), (0.4,)), atol=2e-10
        )


@pytest.mark.torch
@pytest.mark.parametrize("feature", ["spectral", "push", "rowwise_kron"])
def test_torch_autograd(feature):
    torch = pytest.importorskip("torch")
    t = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    u = torch.linalg.qr(torch.arange(14.0, dtype=torch.float64).reshape(7, 2) + torch.eye(7, 2))[0]
    with stx.use_backend("torch"):
        if feature == "rowwise_kron":
            a = stx.tensor_ops.rowwise_kron(t * u, u)
            actual = stx.compute(
                stx.diagonal(a.H @ a), limits=stx.Limits(max_dense_entries=0)
            ).sum()
            ref = ((t * u)[:, :, None] * u[:, None, :]).square().sum()
        else:
            basis = stx.orthonormal(u) if feature == "spectral" else stx.dense(u)
            a = (1 + t) * stx.identity(7) + basis @ stx.diag(torch.stack((t, 2 * t))) @ basis.H
            matrix = (1 + t) * torch.eye(7, dtype=torch.float64) + (
                u * torch.stack((t, 2 * t))
            ) @ u.T
            if feature == "spectral":
                answer = stx.compute(
                    (
                        stx.solve(a, torch.ones(7, dtype=torch.float64)),
                        stx.logdet(a),
                        stx.diagonal(stx.inv(a)),
                    ),
                    limits=stx.Limits(max_dense_entries=0),
                )
                actual = sum(p.sum() for p in answer)
                ref = (
                    torch.linalg.solve(matrix, torch.ones(7, dtype=torch.float64)).sum()
                    + torch.linalg.slogdet(matrix)[1]
                    + torch.linalg.inv(matrix).diagonal().sum()
                )
            else:
                actual = stx.compute(
                    stx.inv(a) @ basis @ torch.ones(2, dtype=torch.float64),
                    limits=stx.Limits(max_dense_entries=4),
                ).sum()
                ref = torch.linalg.solve(matrix, u @ torch.ones(2, dtype=torch.float64)).sum()
        np.testing.assert_allclose(actual.detach(), ref.detach(), atol=2e-11)
        np.testing.assert_allclose(
            torch.autograd.grad(actual, t, retain_graph=True)[0],
            torch.autograd.grad(ref, t)[0],
            atol=2e-10,
        )


def test_rowwise_kron_contractions_do_not_allocate_score_matrix():
    rng = np.random.default_rng(5)
    left, right = rng.normal(size=(17, 3)), rng.normal(size=(17, 4))
    weights = np.arange(1.0, 18)
    a = stx.tensor_ops.rowwise_kron(left, right)
    q = stx.kron(stx.orthonormal(np.eye(3)), stx.orthonormal(np.eye(4)))
    gram = q.H @ a.H @ stx.diag(weights) @ a @ q
    queries = gram @ np.ones(12), stx.diagonal(gram)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    shapes = {tuple(map(int, v.shape)) for ins in plan._program.body for v in ins.outputs}
    assert shapes.isdisjoint({(17, 12), (17, 3, 4), (12, 12)})
    basis = np.einsum("ij,ik->ijk", left, right).reshape(17, 12)
    reference = basis.T @ (weights[:, None] * basis)
    action, diagonal = plan.results(queries)
    assert_ok_value(action, reference.sum(axis=1), rtol=1e-12, atol=1e-12)
    assert_ok_value(diagonal, np.diag(reference), rtol=1e-12, atol=1e-12)


def test_push_through_checks_original_operator_and_keeps_column_status():
    u = stx.dense(np.arange(15.0).reshape(5, 3) / 10)
    a = stx.diag(np.arange(1.0, 6), stx.positive_definite) + u @ u.H
    rhs = np.array([[1.0, np.nan], [2.0, 1.0], [3.0, 2.0]])
    with stx.use_backend("numpy"):
        result = stx.results(stx.inv(a) @ u @ rhs)
    assert result.status[0] == stx.Status.OK
    assert result.status[1] == stx.Status.UNRESOLVED
    assert np.isfinite(result.value[:, 0]).all() and np.isnan(result.value[:, 1]).all()
    assert np.isfinite(result.diagnostics.backward_error[0])


def test_rowwise_kron_complex_basis_change_jax_grad():
    left = jnp.array([[1.0 + 2j, 0.2], [-0.5j, 2], [0.3, 1j]])
    right = jnp.array([[0.2j, 1], [1.2, 0.5j], [2, 0.3]])
    q1 = jnp.array([[1, 1j], [1j, 1]]) / jnp.sqrt(2.0)
    weights = jnp.array([1.0, -0.2, 2.0])

    def actual(t):
        a = stx.tensor_ops.rowwise_kron(left * t, right)
        q = stx.kron(stx.orthonormal(q1), stx.identity(2, dtype=left.dtype))
        answer = stx.compute(
            stx.diagonal(q.H @ a.H @ stx.diag(weights) @ a @ q),
            limits=stx.Limits(max_dense_entries=0),
        )
        return jnp.real(jnp.sum(answer * jnp.arange(1.0, 5)))

    def expected(t):
        score = jnp.reshape((left * t)[:, :, None] * right[:, None, :], (3, 4)) @ jnp.kron(
            q1, jnp.eye(2)
        )
        return jnp.sum(weights[:, None] * abs(score) ** 2 * jnp.arange(1.0, 5))

    with stx.use_backend("jax"):
        np.testing.assert_allclose(
            jax.jit(jax.grad(actual))(0.7), jax.grad(expected)(0.7), rtol=2e-12
        )


@pytest.mark.torch
def test_shifted_thin_torch_sample_autograd():
    torch = pytest.importorskip("torch")
    t = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    u = torch.linalg.qr(torch.arange(15.0, dtype=torch.float64).reshape(5, 3) + torch.eye(5, 3))[0]
    basis = stx.orthonormal(u)
    d = torch.tensor([-0.3, 0.0, 2.0], dtype=torch.float64)
    key = torch.tensor(11)
    with stx.use_backend("torch"):
        a = t * stx.identity(5) + basis @ stx.diag(d) @ basis.H
        actual = stx.compute(stx.sample(a, key), limits=stx.Limits(max_dense_entries=0)).sum()
        noise = stx.compute(stx.sample(stx.identity(5, dtype=np.float64), key))
    expected = (t.sqrt() * noise + u @ (((t + d).sqrt() - t.sqrt()) * (u.T @ noise))).sum()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, t, retain_graph=True)[0], torch.autograd.grad(expected, t)[0]
    )


def test_shifted_thin_preserves_complex_dtype_with_real_basis(backend):
    array = backend.array
    u = stx.orthonormal(array(np.eye(5)[:, :2]))
    a = 0.8 * stx.identity(5) + u @ stx.diag(array(np.array([-0.3, 2.0], complex))) @ u.H
    solve, diagonal = stx.results(
        (stx.solve(a, array(np.ones(5))), stx.diagonal(stx.inv(a))),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert_ok_value(solve, [2.0, 1 / 2.8, 1.25, 1.25, 1.25], rtol=2e-12, atol=2e-12)
    assert_ok_value(diagonal, [2.0, 1 / 2.8, 1.25, 1.25, 1.25], rtol=2e-12, atol=2e-12)
    assert np.iscomplexobj(to_host_array(solve.value)) and np.iscomplexobj(
        to_host_array(diagonal.value)
    )


def test_shifted_thin_complex_spectrum_solve(backend):
    array = backend.array
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(5, 2)))[0]
    basis = stx.orthonormal(array(u))
    d = np.array([-1.2 + 0.4j, 2.0 - 0.1j])
    a = 0.8 * stx.identity(5) + basis @ stx.diag(array(d)) @ basis.H
    matrix = 0.8 * np.eye(5) + (u * d) @ u.T
    answers = stx.results(
        (stx.solve(a, array(np.ones(5))), stx.diagonal(stx.inv(a))),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert_ok_value(answers[0], np.linalg.solve(matrix, np.ones(5)), rtol=2e-12, atol=2e-12)
    assert_ok_value(answers[1], np.diag(np.linalg.inv(matrix)), rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_push_through_implicit_basis_norm(backend, check, complex_):
    array = backend.array
    rng = np.random.default_rng(5)
    n, r = 8, 3
    u = rng.normal(size=(n, r))
    if complex_:
        u = u + 1j * rng.normal(size=(n, r))
    d = np.diag(np.arange(1.0, r + 1)).astype(u.dtype)
    basis = stx.block(((stx.dense(array(u)) @ stx.inv(stx.dense(array(d))),),))
    coefficient = stx.identity(n) + basis @ basis.H
    assert coefficient.norm_bound() is None
    b = rng.normal(size=(r, 2)).astype(u.dtype)
    query = stx.inv(coefficient) @ basis @ array(b)
    plan = stx.plan(query, verify_residuals=check, limits=stx.Limits(max_dense_entries=r * r))
    assert "apply_push_through" in plan.explain()
    answer = plan.results(query)
    v = u @ np.linalg.inv(d)
    matrix = np.eye(n) + v @ v.conj().T
    rhs = v @ b
    assert_ok_value(answer, np.linalg.solve(matrix, rhs), rtol=2e-12, atol=2e-12)
    if check:
        lower = np.linalg.norm(matrix, "fro") / np.sqrt(n)
        denominator = lower * np.linalg.norm(to_host_array(answer.value), axis=0)
        denominator += np.linalg.norm(rhs, axis=0)
        np.testing.assert_allclose(
            to_host_array(answer.diagnostics.backward_error),
            to_host_array(answer.diagnostics.residual_norm) / denominator,
            atol=0,
        )
    else:
        assert np.isnan(to_host_array(answer.diagnostics.backward_error)).all()
        assert np.isnan(to_host_array(answer.diagnostics.residual_norm)).all()
        assert np.isnan(to_host_array(answer.diagnostics.rhs_norm)).all()


def test_checked_push_through_implicit_basis_vmap_grad():
    design = jnp.asarray(np.random.default_rng(18).normal(size=(8, 3)))
    diagonal = jnp.diag(jnp.array([0.7, 1.2, 1.8]))
    rhs = jnp.array([1.1, -0.6, 0.3])

    def solve(scale):
        basis = stx.block(((stx.dense(design * scale) @ stx.inv(stx.dense(diagonal)),),))
        query = stx.inv(stx.identity(8) + basis @ basis.H) @ basis @ rhs
        return stx.compute(query, limits=stx.Limits(max_dense_entries=9)).sum()

    def reference(scale):
        u = (design * scale) @ jnp.linalg.inv(diagonal)
        return jnp.linalg.solve(jnp.eye(8) + u @ u.T, u @ rhs).sum()

    scales = jnp.array([0.6, 1.4])
    actual = jax.jit(jax.vmap(jax.value_and_grad(solve)))(scales)
    expected = jax.vmap(jax.value_and_grad(reference))(scales)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_push_through_large_float32_core_norm(backend):
    array = backend.array
    u = np.float32(1e10) * np.eye(5, 1, dtype=np.float32)
    # The inverse makes the structural bound unknown even though it acts as one.
    unit = stx.dense(array(np.ones((1, 1), dtype=u.dtype)))
    basis = stx.block(((stx.dense(array(u)) @ stx.inv(unit),),))
    coefficient = stx.identity(5, dtype=u.dtype) + basis @ basis.H
    assert coefficient.norm_bound() is None
    query = stx.inv(coefficient) @ basis @ array(np.ones(1, dtype=u.dtype))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
    assert "apply_push_through" in plan.explain()
    answer = plan.results(query)
    value = to_host_array(answer.unwrap())
    assert value.dtype == np.float32
    np.testing.assert_allclose(value, u[:, 0].astype(float) / (1 + 1e20), rtol=2e-6)
    assert np.isfinite(to_host_array(answer.diagnostics.backward_error))


def test_rowwise_woodbury_streams_the_compound_bond():
    with stx.use_backend("numpy"):
        rng = np.random.default_rng(18)
        left, right = (rng.normal(size=(47, d)) for d in (2, 3))
        basis = stx.tensor_ops.rowwise_kron(left, right)
        term = stx.low_rank(basis)
        diagonal = np.linspace(1, 2, 47)
        coefficient = stx.diag(diagonal, stx.positive_definite) + term
        rhs = rng.normal(size=(6, 2))
        query = (stx.inv(coefficient) @ basis) @ rhs
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=36, max_column_loops=0))
        assert "woodbury" in plan.explain()
        assert all(
            int(np.prod(v.shape[1:])) < 6
            for ins in plan._program.body
            for v in ins.outputs
            if v.shape and int(v.shape[0]) == 47
        )
        r = np.einsum("ij,ik->ijk", left, right).reshape(47, 6)
        assert_ok_value(
            plan.results(query),
            np.linalg.solve(np.diag(diagonal) + r @ r.T, r @ rhs),
            rtol=2e-12,
            atol=2e-12,
        )


def test_multiple_rhs_keep_rowwise_factors_implicit():
    with stx.use_backend("numpy"):
        rng = np.random.default_rng(64)
        left, right = rng.normal(size=(7, 2)), rng.normal(size=(7, 3))
        rhs = rng.normal(size=(6, 16))
        query = stx.tensor_ops.rowwise_kron(left, right) @ rhs
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert_ok_value(
            plan.results(query),
            np.einsum("ij,ik,jkl->il", left, right, rhs.reshape(2, 3, 16)),
            rtol=2e-12,
            atol=2e-12,
        )
