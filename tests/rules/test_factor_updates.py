"""Factor modification identities, failures, costs, planner integration and AD."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax import factor_updates as updates
from structax.api import default_rules
from structax.kernels.factor_updates import (
    cholesky_append,
    cholesky_delete,
    cholesky_update,
    qr_update,
)
from structax.operators import Banded, Factored, dense, orthonormal, triangular


@pytest.fixture
def registered_backend(backend):
    return backend


def random_matrix(rng, shape, complex_):
    a = rng.normal(size=shape)
    return a + 1j * rng.normal(size=shape) if complex_ else a


def lower_case(convert, complex_=False, n=7):
    rng = np.random.default_rng(1)
    a = random_matrix(rng, (n, n), complex_)
    a = a @ a.conj().T + 3 * np.eye(n)
    lower = np.linalg.cholesky(a)
    u = random_matrix(rng, (n, 3), complex_) * 0.12
    return a, lower, u, triangular(convert(lower))


def root_values(f):
    root = f.factorization.factors[0]
    if isinstance(root, Banded):
        n = root.shape[0]
        result = np.zeros((n, n), dtype=root.dtype)
        for offset, band in zip(root.offsets, root.bands, strict=True):
            result += np.diag(to_host_array(band), k=offset)
        return result
    return to_host_array(root.matrix)


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
def test_cholesky_signed_rank_k(registered_backend, complex_):
    convert = registered_backend.array
    a, _, u, lower = lower_case(convert, complex_)
    weights = np.array([1.5, -0.4, 0.0])
    result = updates.update_cholesky(lower, convert(u), weights=convert(weights))
    expected = a + (u * weights) @ u.conj().T
    assert int(result.status) == stx.Status.OK
    root = root_values(result)
    np.testing.assert_allclose(root @ root.conj().T, expected, atol=2e-13)
    np.testing.assert_array_equal(np.triu(root, 1), 0)
    rhs = convert(np.arange(7.0) + 1)
    answer = stx.results(stx.solve(result, rhs))
    assert answer.ok
    np.testing.assert_allclose(
        to_host_array(answer.value), np.linalg.solve(expected, to_host_array(rhs)), atol=1e-12
    )
    det = stx.results(stx.logdet(result))
    assert det.ok
    np.testing.assert_allclose(to_host_array(det.value), np.linalg.slogdet(expected)[1], atol=1e-12)
    restored = updates.update_cholesky(
        updates.update_cholesky(lower, convert(u)), convert(u), weights=-1
    )
    np.testing.assert_allclose(
        root_values(restored),
        root_values(updates.update_cholesky(lower, convert(u * 0))),
        atol=2e-13,
    )


@pytest.mark.parametrize("value,status", [(1.0, 3), (1.1, 3), (np.inf, 2), (np.nan, 2)])
def test_downdate_breakdown(registered_backend, value, status):
    convert = registered_backend.array
    lower = triangular(convert(np.eye(3)))
    u = convert(np.array([value, 0.0, 0.0]))
    result = updates.update_cholesky(lower, u, weights=-1)
    assert int(result.status) == status
    assert np.isnan(root_values(result)).all()
    answer = stx.results(stx.solve(result, convert(np.ones(3))), verify_residuals=False)
    assert int(answer.status) == status
    assert np.isnan(to_host_array(answer.value)).all()


def test_inherited_status_and_strict_tolerance(registered_backend):
    convert = registered_backend.array
    a, lower_array, u, lower = lower_case(convert)
    old = Factored(dense(convert(a)), lower @ lower.H, convert(np.array(3, dtype=np.int32)))
    result = updates.update_cholesky(old, convert(u))
    assert int(result.status) == 3
    assert np.isnan(root_values(result)).all()
    bad = updates.update_cholesky(
        triangular(convert(np.eye(2))), convert(np.array([1 - 1e-10, 0.0])), weights=-1, rtol=1e-8
    )
    assert int(bad.status) == 2
    assert np.isnan(root_values(bad)).all()
    np.testing.assert_array_equal(to_host_array(lower.matrix), lower_array)


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("m,n", [(5, 5), (9, 5), (4, 1)])
def test_qr_rank_k(registered_backend, complex_, m, n):
    convert = registered_backend.array
    rng = np.random.default_rng(8)
    a = random_matrix(rng, (m, n), complex_)
    q, r = np.linalg.qr(a)
    u, v = random_matrix(rng, (m, 3), complex_), random_matrix(rng, (n, 3), complex_)
    form = orthonormal(convert(q)) @ triangular(convert(r), lower=False)
    old = Factored(dense(convert(a)), form, convert(np.array(0, dtype=np.int32)))
    result = updates.update_qr(old, convert(u), convert(v))
    assert int(result.status) == 0
    q1, r1 = (to_host_array(part.matrix) for part in result.factorization.factors)
    np.testing.assert_allclose(q1 @ r1, a + u @ v.conj().T, atol=3e-13)
    np.testing.assert_allclose(q1.conj().T @ q1, np.eye(n), atol=3e-13)
    np.testing.assert_array_equal(np.tril(r1, -1), 0)
    rhs = convert(np.arange(float(m)) + 1)
    answer = stx.results(stx.lstsq(result, rhs))
    assert answer.ok
    expected = np.linalg.lstsq(a + u @ v.conj().T, to_host_array(rhs), rcond=None)[0]
    np.testing.assert_allclose(to_host_array(answer.value), expected, atol=1e-11)


def test_qr_zero_and_span_updates(registered_backend):
    convert = registered_backend.array
    rng = np.random.default_rng(2)
    q, r = np.linalg.qr(rng.normal(size=(7, 4)))
    for u in (np.zeros((7, 1)), q[:, :1], q[:, :1] + 1e-14):
        q1, r1, code = qr_update(convert(q), convert(r), convert(u), convert(np.ones((4, 1))))
        assert int(code) == 0
        np.testing.assert_allclose(
            to_host_array(q1) @ to_host_array(r1), q @ r + u @ np.ones((1, 4)), atol=2e-13
        )
        np.testing.assert_allclose(
            to_host_array(q1).conj().T @ to_host_array(q1), np.eye(4), atol=2e-13
        )


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("width", [0, 1, 3])
def test_banded_cholesky(registered_backend, complex_, width):
    convert = registered_backend.array
    rng, n = np.random.default_rng(3), 9
    lower = np.eye(n) * 2
    if complex_:
        lower = lower.astype(complex)
    for d in range(1, width + 1):
        lower += np.diag(0.1 * random_matrix(rng, (n - d,), complex_), k=-d)
    factor = Banded(
        tuple(convert(np.diag(lower, k=-d)) for d in range(width + 1)),
        tuple(-d for d in range(width + 1)),
    )
    u = np.zeros((n, 3), dtype=lower.dtype)
    for col, start in enumerate((0, 2, 5)):
        u[start : start + width + 1, col] = 0.1 * random_matrix(rng, (width + 1,), complex_)
    weights = np.array([1.0, -1.0, 0.5])
    result = updates.update_cholesky(
        factor, convert(u), weights=convert(weights), limits=stx.Limits(max_dense_entries=0)
    )
    assert int(result.status) == 0
    assert isinstance(result.factorization.factors[0], Banded)
    l1 = root_values(result)
    np.testing.assert_allclose(
        l1 @ l1.conj().T, lower @ lower.conj().T + (u * weights) @ u.conj().T, atol=2e-13
    )
    answer = stx.results(
        stx.solve(result, convert(np.ones(n))), limits=stx.Limits(max_dense_entries=0)
    )
    assert answer.ok
    np.testing.assert_allclose(
        to_host_array(answer.value), np.linalg.solve(l1 @ l1.conj().T, np.ones(n)), atol=2e-13
    )
    outside = np.zeros((n, 1), dtype=lower.dtype)
    outside[0] = outside[-1] = 0.1
    failed = updates.update_cholesky(factor, convert(outside))
    assert int(failed.status) == 3
    assert all(
        np.isnan(to_host_array(band)).all() for band in failed.factorization.factors[0].bands
    )


def test_banded_qr_envelope_and_limits(registered_backend):
    convert = registered_backend.array
    n = 5
    q = orthonormal(convert(np.eye(n)))
    r = Banded((convert(np.full(n, 2.0)), convert(np.full(n - 1, 0.1))), (0, 1))
    form = q @ r
    old = Factored(form, form, convert(np.array(0, dtype=np.int32)))
    u = np.eye(n)[:, :1] * 0.1
    v = np.eye(n)[:, 1:2]
    result = updates.update_qr(old, convert(u), convert(v))
    assert int(result.status) == 0
    assert isinstance(result.factorization.factors[1], Banded)
    bad = updates.update_qr(old, convert(u), convert(np.eye(n)[:, -1:]))
    assert int(bad.status) == 3
    expanded = updates.update_qr(old, convert(u), convert(np.eye(n)[:, -1:]), bandwidth=n - 1)
    assert int(expanded.status) == 0
    with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries"):
        updates.update_qr(old, convert(u), convert(v), limits=stx.Limits(max_dense_entries=0))


def test_unified_api_and_cost_limits(registered_backend):
    convert = registered_backend.array
    a, _, u, lower = lower_case(convert)
    old = Factored(dense(convert(a)), lower @ lower.H, convert(np.array(0, dtype=np.int32)))
    result = updates.update_factor(old, -0.5 * stx.low_rank(convert(u)))
    np.testing.assert_allclose(
        root_values(result) @ root_values(result).T, a - 0.5 * u @ u.T, atol=2e-13
    )
    for limits in (stx.Limits(max_flops=1), stx.Limits(max_stored_entries=1)):
        with pytest.raises(stx.Unsupported):
            updates.update_cholesky(old, convert(u), limits=limits)
    with pytest.raises(TypeError, match="real"):
        updates.update_cholesky(old, convert(u), weights=convert(np.ones(3, dtype=complex)))
    with pytest.raises(ValueError):
        updates.update_cholesky(old, convert(u[:-1]))


def test_planner_rule(registered_backend):
    convert = registered_backend.array
    a, _, u, lower = lower_case(convert, n=7)
    old = Factored(dense(convert(a)), lower @ lower.H, convert(np.array(0, dtype=np.int32)))
    expression = old - 0.25 * stx.low_rank(convert(u[:, :1]))
    rules = default_rules
    key = (
        jax.random.key(5)
        if registered_backend.name == "jax"
        else convert(np.array(5, dtype=np.int64))
    )
    query = stx.sample(expression, key)
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert any(rule.name == "updated_cholesky" for rule in plan.rules_used)
    result = plan.results(query)
    assert result.ok
    assert any(i.op == "cholesky_update" for i in plan._program.body)


def test_jax_jit_vmap_and_derivatives():
    lower_array = jnp.linalg.cholesky(jnp.eye(4) * 2 + jnp.ones((4, 4)))
    u = jnp.arange(8.0, dtype=jnp.float64).reshape(4, 2) / 30
    weights = jnp.array([1.0, -0.5])
    run = jax.jit(lambda x: cholesky_update(lower_array, x, weights)[0])
    np.testing.assert_allclose(
        to_host_array(run(u)) @ to_host_array(run(u)).T,
        to_host_array(lower_array @ lower_array.T + (u * weights) @ u.T),
        atol=1e-13,
    )
    batch = jax.jit(jax.vmap(run))(jnp.stack((u, 2 * u)))
    assert batch.shape == (2, 4, 4)
    loss = lambda x: jnp.sum(run(x) ** 2)  # noqa: E731
    np.testing.assert_allclose(
        to_host_array(jax.grad(loss)(u)), to_host_array(2 * u * weights), atol=2e-12
    )
    q, r = jnp.linalg.qr(jnp.arange(24.0, dtype=jnp.float64).reshape(6, 4) + 3 * jnp.eye(6, 4))
    u = jnp.arange(12.0, dtype=jnp.float64).reshape(6, 2) / 20
    v = jnp.arange(8.0, dtype=jnp.float64).reshape(4, 2) / 20

    def qr_loss(x):
        q1, r1, _ = qr_update(q, r, x, v)
        return jnp.sum((q1 @ r1) ** 2)

    np.testing.assert_allclose(
        to_host_array(jax.jit(jax.grad(qr_loss))(u)),
        to_host_array(2 * (q @ r + u @ v.T) @ v),
        atol=2e-10,
    )
    batched = jax.jit(jax.vmap(lambda x: qr_update(q, r, x, v)))(jnp.stack((u, 2 * u)))
    assert batched[0].shape == (2, 6, 4)


@pytest.mark.parametrize("backend", ["torch"], indirect=True)
def test_torch_autograd(registered_backend):
    convert = registered_backend.array
    torch = pytest.importorskip("torch")

    _, lower_array, u, _ = lower_case(convert)
    x = convert(u).requires_grad_()
    weights = convert(np.array([1.0, -0.5, 0.0]))
    result, code = cholesky_update(convert(lower_array), x, weights)
    assert int(code) == 0
    (result**2).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x * weights)
    q, r = np.linalg.qr(np.random.default_rng(3).normal(size=(7, 4)))
    x = convert(u).requires_grad_()
    v = convert(np.random.default_rng(4).normal(size=(4, 3)))
    q1, r1, code = qr_update(convert(q), convert(r), x, v)
    assert int(code) == 0
    ((q1 @ r1) ** 2).sum().backward()
    torch.testing.assert_close(x.grad, 2 * (convert(q @ r) + x @ v.T) @ v)


def test_empty_rank(registered_backend):
    convert = registered_backend.array
    lower = triangular(convert(np.eye(3)))
    result = updates.update_cholesky(lower, convert(np.empty((3, 0))))
    np.testing.assert_array_equal(root_values(result), np.eye(3))
    assert int(result.status) == 0
    failed = replace(result, status=convert(np.array(2, dtype=np.int32)))
    inherited = updates.update_cholesky(failed, convert(np.empty((3, 0))))
    assert int(inherited.status) == 2


def test_qr_planner_and_banded_fit(registered_backend):
    convert = registered_backend.array
    rng = np.random.default_rng(18)
    q, r = np.linalg.qr(rng.normal(size=(9, 4)))
    u, v = rng.normal(size=(9, 1)) * 0.1, rng.normal(size=(4, 1))
    form = orthonormal(convert(q)) @ triangular(convert(r), lower=False)
    old = Factored(dense(convert(q @ r)), form, convert(np.array(0, dtype=np.int32)))
    rules = default_rules
    query = stx.lstsq(old + stx.low_rank(convert(u), convert(v)), convert(np.ones(9)))
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert any(rule.name == "updated_qr" for rule in plan.rules_used)
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(
        to_host_array(result.value),
        np.linalg.lstsq(q @ r + u @ v.T, np.ones(9), rcond=None)[0],
        atol=1e-12,
    )
    band = Banded((convert(np.ones(4) * 2), convert(np.ones(3) * 0.1)), (0, 1))
    form = orthonormal(convert(q)) @ band
    old = Factored(form, form, convert(np.array(0, dtype=np.int32)))
    updated = updates.update_qr(
        old, convert(q[:, :1] * 0.1), convert(np.eye(4)[:, 1:2]), bandwidth=3
    )
    assert int(updated.status) == 0
    query = stx.lstsq(updated, convert(np.ones(9)))
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert any(rule.name == "banded_qr_lstsq" for rule in plan.rules_used)
    assert plan.results(query).ok


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("backend", ["jax"], indirect=True)
def test_jax_complex_and_weight_derivatives(registered_backend, complex_):
    _, lower, u, _ = lower_case(jnp.asarray, complex_)
    lower, u = jnp.asarray(lower), jnp.asarray(u)
    weights = jnp.array([0.3, -0.2, 0.0])

    def objective(x, w):
        result, _ = cholesky_update(lower, x, w)
        return jnp.real(jnp.sum(result * result.conj()))

    du, dw = jax.jit(jax.grad(objective, (0, 1)))(u, weights)
    np.testing.assert_allclose(to_host_array(du), to_host_array(2 * u.conj() * weights), atol=2e-12)
    np.testing.assert_allclose(
        to_host_array(dw), to_host_array(jnp.sum(jnp.abs(u) ** 2, axis=0)), atol=2e-12
    )
    rng = np.random.default_rng(20)
    q, r = np.linalg.qr(random_matrix(rng, (7, 4), complex_))
    v = jnp.asarray(random_matrix(rng, (4, 3), complex_))
    q, r = jnp.asarray(q), jnp.asarray(r)

    def objective_qr(x):
        new_q, new_r, _ = qr_update(q, r, x, v)
        return jnp.sum(jnp.abs(new_q @ new_r) ** 2)

    reference = lambda x: jnp.sum(jnp.abs(q @ r + x @ v.conj().T) ** 2)  # noqa: E731
    np.testing.assert_allclose(
        to_host_array(jax.jit(jax.grad(objective_qr))(u)),
        to_host_array(jax.grad(reference)(u)),
        atol=2e-11,
    )


@pytest.mark.parametrize("backend", ["jax"], indirect=True)
def test_banded_jax_transformations(registered_backend):
    bands = jnp.stack((jnp.full(7, 2.0), jnp.full(7, 0.1)))
    u = jnp.zeros((7, 2)).at[1:3, 0].set(0.1).at[4:6, 1].set(0.2)
    weights = jnp.array([1.0, -0.5])
    run = jax.jit(lambda x: cholesky_update(bands, x, weights, bandwidth=1)[0])
    result = jax.jit(jax.vmap(run))(jnp.stack((u, 2 * u)))
    assert result.shape == (2, 2, 7)
    # Only declared support coordinates may vary in a fixed-envelope update.
    objective = lambda t: jnp.sum(run(t * u) ** 2)  # noqa: E731
    np.testing.assert_allclose(
        to_host_array(jax.grad(objective)(1.0)),
        to_host_array(2 * jnp.sum(u**2 * weights)),
        atol=2e-12,
    )


def test_mixed_precision_and_zero_weight(registered_backend):
    convert = registered_backend.array
    lower = convert(np.eye(3, dtype=np.float32))
    u = convert(np.ones((3, 1), dtype=np.float32) * 1e8)
    out, code = cholesky_update(lower, u, convert(np.array([0.0], dtype=np.float64)))
    assert int(code) == 0
    np.testing.assert_array_equal(to_host_array(out), np.eye(3))
    assert to_host_array(out).dtype == np.float64


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("in_span", [False, True])
def test_qr_derivative_at_zero_residual(autodiff_backend, complex_, in_span):
    name, convert = autodiff_backend.name, autodiff_backend.array
    rng = np.random.default_rng(42)
    q, r = np.linalg.qr(random_matrix(rng, (6, 3), complex_))
    u = q[:, :1] * 0.2 if in_span else np.zeros((6, 1), dtype=q.dtype)
    v = random_matrix(rng, (3, 1), complex_)
    cotangent = random_matrix(rng, (6, 3), complex_)
    q, r, u, v, cotangent = map(convert, (q, r, u, v, cotangent))
    if name == "jax":

        def loss(x):
            new_q, new_r, _ = qr_update(q, r, x, v)
            return jnp.real(jnp.sum(cotangent.conj() * (new_q @ new_r)))

        derivative = jax.jit(jax.grad(loss))(u)
        expected = (cotangent @ v).conj()
    else:
        u.requires_grad_()
        new_q, new_r, _ = qr_update(q, r, u, v)
        (cotangent.conj() * (new_q @ new_r)).sum().real.backward()
        derivative, expected = u.grad, cotangent @ v
    np.testing.assert_allclose(to_host_array(derivative), to_host_array(expected), atol=2e-12)


def test_public_working_precision(registered_backend):
    convert = registered_backend.array
    lower = triangular(convert(np.eye(3, dtype=np.float32)))
    u = convert(np.full((3, 1), 0.1, dtype=np.float32))
    result = updates.update_cholesky(lower, u, limits=stx.Limits(working_dtype="float64"))
    assert root_values(result).dtype == np.float64
    assert int(result.status) == 0
    expected = np.eye(3) + to_host_array(u).astype(float) @ to_host_array(u).astype(float).T
    np.testing.assert_allclose(root_values(result) @ root_values(result).T, expected, atol=2e-14)


@pytest.mark.parametrize(
    *representative_cases(("m,n", [(5, 5), (9, 5), (4, 1)]), ("complex_", [False, True]))
)
def test_qr_rank_k_smoke(registered_backend, complex_, m, n):
    test_qr_rank_k(registered_backend, complex_, m, n)


@pytest.mark.parametrize(*representative_cases(("width", [0, 1, 3]), ("complex_", [False, True])))
def test_banded_cholesky_smoke(registered_backend, complex_, width):
    test_banded_cholesky(registered_backend, complex_, width)


@pytest.mark.parametrize(*representative_cases(("complex_", [False, True])))
def test_cholesky_signed_rank_k_smoke(registered_backend, complex_):
    test_cholesky_signed_rank_k(registered_backend, complex_)


@pytest.mark.parametrize(*representative_cases(("complex_", [False, True])))
@pytest.mark.parametrize("backend", ["jax"], indirect=True)
def test_jax_complex_and_weight_derivatives_smoke(registered_backend, complex_):
    test_jax_complex_and_weight_derivatives(registered_backend, complex_)


def test_qr_lower_triangle_is_inactive_in_value_and_pullback(autodiff_backend):
    """R stores only its upper triangle even when the buffer contains other entries."""
    array = autodiff_backend.array
    q = array(np.eye(3, 2))
    r = array(np.array([[2.0, 1.0], [7.0, 3.0]]))
    u, v = array(np.array([[0.0], [0.0], [1.0]])), array(np.array([[0.3], [0.2]]))

    def evaluate(core):
        left, right, _ = qr_update(q, core, u, v)
        return (left @ right).sum()

    clean = array(np.triu(to_host_array(r)))
    np.testing.assert_allclose(to_host_array(evaluate(r)), to_host_array(evaluate(clean)))
    if autodiff_backend.name == "jax":
        gradient = jax.grad(evaluate)(r)
    else:
        torch = pytest.importorskip("torch")
        (gradient,) = torch.autograd.grad(evaluate(r.requires_grad_()), r)
    np.testing.assert_allclose(to_host_array(gradient), np.triu(np.ones((2, 2))), atol=1e-12)


def test_qr_tangent_and_second_derivative_at_zero_update(autodiff_backend):
    """The orthogonal residual vanishes here while the matrix derivative is nonzero."""
    array = autodiff_backend.array
    q = array(np.eye(3, 2))
    r = array(np.diag([2.0, 3.0]))
    u = array(np.zeros((3, 1)))
    v = array(np.array([[1.0], [2.0]]))
    du = array(np.array([[0.5], [-0.5], [1.5]]))

    def factors(x):
        return qr_update(q, r, x, v)[:2]

    def objective(x):
        left, right = factors(x)
        return ((left @ right) ** 2).sum()

    if autodiff_backend.name == "jax":
        (left, right), (dl, dr) = jax.jvp(factors, (u,), (du,))
        hvp = jax.jvp(jax.grad(objective), (u,), (du,))[1]
    else:
        torch = pytest.importorskip("torch")
        (left, right), (dl, dr) = torch.func.jvp(factors, (u,), (du,))
        (gradient,) = torch.autograd.grad(objective(u.requires_grad_()), u, create_graph=True)
        (hvp,) = torch.autograd.grad(gradient, u, du)
    np.testing.assert_allclose(
        to_host_array(dl @ right + left @ dr), to_host_array(du @ v.T), atol=1e-12
    )
    # Solve the triangular and orthogonality constraints for these two columns.
    np.testing.assert_allclose(to_host_array(dl), [[0, 0.25], [-0.25, 0], [0.75, 1]], atol=1e-12)
    np.testing.assert_allclose(to_host_array(dr), [[0.5, 0.25], [0, -1]], atol=1e-12)
    np.testing.assert_allclose(to_host_array(hvp), to_host_array(2 * du @ v.T @ v), atol=1e-12)


def test_update_promotion_agrees_with_inexact_kernel_signature(registered_backend):
    array = registered_backend.array
    q, r = array(np.eye(3, 2, dtype=np.float32)), array(np.eye(2, dtype=np.float32))
    u, v = array(np.ones((3, 1), dtype=np.int32)), array(np.ones((2, 1), dtype=np.float32))
    left, right, status = qr_update(q, r, u, v)
    assert to_host_array(left).dtype == to_host_array(right).dtype == np.float32
    assert int(status) == 0
    np.testing.assert_allclose(to_host_array(left @ right), np.eye(3, 2) + 1, atol=1e-6)
    lower, status = cholesky_update(r, v, array(np.array([1], dtype=np.int32)))
    assert to_host_array(lower).dtype == np.float32
    assert int(status) == 0
    np.testing.assert_allclose(to_host_array(lower @ lower.T), np.eye(2) + 1, atol=1e-6)


@pytest.mark.torch
def test_torch_bound_qr_and_pullback_compile_in_one_graph():
    torch = pytest.importorskip("torch")
    from structax.backends import by_name
    from structax.kernels.factor_updates import KERNELS

    operation = KERNELS.bind(by_name("torch")).table["qr_update"]
    compiled = torch.compile(
        operation, backend="aot_eager", fullgraph=True, isolate_recompiles=True
    )
    q = torch.eye(3, 2, dtype=torch.float64)
    r = torch.tensor([[2.0, 1.0], [7.0, 3.0]], dtype=q.dtype, requires_grad=True)
    u = torch.tensor([[0.0], [0.0], [1.0]], dtype=q.dtype, requires_grad=True)
    v = torch.tensor([[0.3], [0.2]], dtype=q.dtype)
    left, right, status = compiled(q, r, u, v)
    assert status == 0
    torch.testing.assert_close(left @ right, q @ r.triu() + u @ v.T)
    dr, du = torch.autograd.grad((left @ right).sum(), (r, u))
    torch.testing.assert_close(dr, torch.ones_like(r).triu())
    torch.testing.assert_close(du, torch.ones_like(u) * v.sum())


@pytest.mark.torch
def test_qr_rank_threshold_tracks_dynamic_rows_in_one_compiled_caller():
    torch = pytest.importorskip("torch")
    from structax.backends import by_name
    from structax.kernels.factor_updates import KERNELS

    operation = KERNELS.bind(by_name("torch")).table["qr_update"]
    compiled = torch.compile(
        operation, backend="aot_eager", fullgraph=True, isolate_recompiles=True, dynamic=True
    )
    dtype = torch.float64
    # With no change to the matrix, the last pivot lies between the two
    # rank cutoffs of 8 * rows * eps. A frozen cutoff gives a false success.
    r = torch.diag(torch.tensor([1.0, 40 * torch.finfo(dtype).eps], dtype=dtype))
    r.requires_grad_()
    v = torch.zeros(2, 1, dtype=dtype)

    def run(rows):
        q = torch.eye(rows, 2, dtype=dtype)
        u = torch.zeros(rows, 1, dtype=dtype)
        return compiled(q, r, u, v)

    left, right, status = run(3)
    assert status == stx.Status.OK
    torch.testing.assert_close(left @ right, torch.eye(3, 2, dtype=dtype) @ r, atol=0, rtol=1e-13)
    (dr,) = torch.autograd.grad((left @ right).sum(), r)
    torch.testing.assert_close(dr, torch.ones_like(r).triu())
    left, right, status = run(8)
    assert status == stx.Status.UNRESOLVED
    assert left.isnan().all() and right.isnan().all()


@pytest.mark.parametrize("rtol", [-1, np.inf, np.nan])
def test_update_tolerances_reject_invalid_scalars(rtol):
    with stx.use_backend("numpy"):
        a = np.eye(2)
        u = np.ones((2, 1))
        with pytest.raises(ValueError, match="rtol"):
            qr_update(a, a, u, u, rtol=rtol)
        with pytest.raises(ValueError, match="rtol"):
            cholesky_update(a, u, np.ones(1), rtol=rtol)
        with pytest.raises(ValueError, match="rtol"):
            cholesky_append(a, u, np.array([[2.0]]), rtol=rtol)
        with pytest.raises(ValueError, match="rtol"):
            cholesky_delete(a, indices=(0,), rtol=rtol)


def _bordered_case(rng, n, k, dtype):
    is_complex = np.issubdtype(dtype, np.complexfloating)
    raw = random_matrix(rng, (n + k, n + k), is_complex)
    full = (raw @ raw.conj().T + (n + k + 2) * np.eye(n + k)).astype(dtype)
    full = 0.5 * (full + full.conj().T)
    a = full[:n, :n]
    b = full[:n, n:]
    d = full[n:, n:]
    lower = np.linalg.cholesky(a).astype(dtype)
    return full, a, lower, b, d


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("k", [1, 3])
def test_append_cholesky_parity_all_dtypes(registered_backend, dtype, k):
    convert = registered_backend.array
    rng = np.random.default_rng(101 + k)
    n = 5
    full, a, lower, b, d = _bordered_case(rng, n, k, dtype)
    expected_l = np.linalg.cholesky(full)
    atol = 2e-5 if dtype in (np.float32, np.complex64) else 2e-12
    rtol = 2e-5 if dtype in (np.float32, np.complex64) else 2e-12

    l_op = triangular(convert(lower))
    factored_a = Factored(dense(convert(a)), l_op @ l_op.H, convert(np.array(0, dtype=np.int32)))

    candidates = [
        updates.append_cholesky(l_op, convert(b), convert(d)),
        updates.append_cholesky(factored_a, convert(b), convert(d)),
    ]
    if k == 1:
        # Verify 1-D border and scalar corner (both host scalar and 0-D array).
        candidates.append(updates.append_cholesky(l_op, convert(b[:, 0]), d[0, 0].item()))
        candidates.append(
            updates.append_cholesky(l_op, convert(b[:, 0]), convert(np.asarray(d[0, 0])))
        )

    rhs_np = (np.arange(n + k) + 1).astype(dtype)
    rhs = convert(rhs_np)
    expected_x = np.linalg.solve(full, rhs_np)
    expected_logdet = np.linalg.slogdet(full)[1]

    for appended in candidates:
        assert int(appended.status) == stx.Status.OK
        root = root_values(appended)
        assert root.dtype == dtype
        np.testing.assert_array_equal(np.triu(root, 1), 0)
        np.testing.assert_allclose(root, expected_l, rtol=rtol, atol=atol)
        np.testing.assert_allclose(root @ root.conj().T, full, rtol=rtol, atol=atol)

        solved = stx.results(stx.solve(appended, rhs))
        assert solved.ok
        np.testing.assert_allclose(to_host_array(solved.value), expected_x, rtol=rtol, atol=atol)

        det = stx.results(stx.logdet(appended))
        assert det.ok
        np.testing.assert_allclose(to_host_array(det.value), expected_logdet, rtol=rtol, atol=atol)

    # Round-trip: deleting the appended rows/columns restores L.
    restored = updates.delete_cholesky(candidates[0], list(range(n, n + k)))
    assert int(restored.status) == stx.Status.OK
    np.testing.assert_allclose(root_values(restored), lower, rtol=rtol, atol=atol)


def test_append_cholesky_edge_shapes_limits_and_banded(registered_backend):
    convert = registered_backend.array
    rng = np.random.default_rng(109)
    full, a, lower, b, d = _bordered_case(rng, 4, 2, np.float64)
    l_op = triangular(convert(lower))

    # Empty append (k = 0) leaves factor unchanged.
    same_l = updates.append_cholesky(
        l_op,
        convert(np.empty((4, 0), dtype=np.float64)),
        convert(np.empty((0, 0), dtype=np.float64)),
    )
    assert int(same_l.status) == stx.Status.OK
    np.testing.assert_allclose(root_values(same_l), lower, atol=1e-14)

    # Append to empty factor (n = 0) factors D directly.
    empty_l = triangular(convert(np.empty((0, 0), dtype=np.float64)))
    from_empty = updates.append_cholesky(
        empty_l, convert(np.empty((0, 2), dtype=np.float64)), convert(d)
    )
    assert int(from_empty.status) == stx.Status.OK
    np.testing.assert_allclose(root_values(from_empty), np.linalg.cholesky(d), atol=1e-13)

    # Limits enforcement (formation limit on S, flops, memory, working_dtype).
    with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries"):
        updates.append_cholesky(
            l_op, convert(b), convert(d), limits=stx.Limits(max_dense_entries=3)
        )
    ok_exact_limit = updates.append_cholesky(
        l_op, convert(b), convert(d), limits=stx.Limits(max_dense_entries=4)
    )
    assert int(ok_exact_limit.status) == stx.Status.OK
    for lim in (stx.Limits(max_flops=1), stx.Limits(max_stored_entries=1)):
        with pytest.raises(stx.Unsupported):
            updates.append_cholesky(l_op, convert(b), convert(d), limits=lim)

    promoted = updates.append_cholesky(
        triangular(convert(lower.astype(np.float32))),
        convert(b.astype(np.float32)),
        convert(d.astype(np.float32)),
        limits=stx.Limits(working_dtype="float64"),
    )
    assert int(promoted.status) == stx.Status.OK
    assert root_values(promoted).dtype == np.float64

    # Banded lower factor respects max_dense_entries.
    band = Banded((convert(np.full(3, 2.0)), convert(np.full(2, 0.2))), (0, -1))
    with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries"):
        updates.append_cholesky(
            band,
            convert(np.array([[0.1], [0.2], [0.3]])),
            convert(np.array([[2.0]])),
            limits=stx.Limits(max_dense_entries=0),
        )
    banded_ok = updates.append_cholesky(
        band,
        convert(np.array([[0.1], [0.2], [0.3]])),
        convert(np.array([[2.0]])),
        limits=stx.Limits(max_dense_entries=16),
    )
    assert int(banded_ok.status) == stx.Status.OK
    dense_band = np.diag([2.0, 2.0, 2.0]) + np.diag([0.2, 0.2], k=-1)
    expected = np.block(
        [
            [dense_band @ dense_band.T, np.array([[0.1], [0.2], [0.3]])],
            [np.array([[0.1, 0.2, 0.3]]), np.array([[2.0]])],
        ]
    )
    np.testing.assert_allclose(root_values(banded_ok), np.linalg.cholesky(expected), atol=1e-13)

    # Validation errors.
    with pytest.raises(TypeError, match="lower Cholesky"):
        updates.append_cholesky(dense(convert(a)), convert(b), convert(d))
    with pytest.raises(ValueError, match="scalar corner"):
        updates.append_cholesky(l_op, convert(b), 5.0)
    with pytest.raises(ValueError, match="corner block"):
        updates.append_cholesky(l_op, convert(b), convert(np.eye(3)))
    with pytest.raises(ValueError, match="one row per factor row"):
        updates.append_cholesky(l_op, convert(b[:-1]), convert(d))


def test_append_cholesky_failures_and_status_parity(registered_backend):
    convert = registered_backend.array
    eye2 = triangular(convert(np.eye(2)))
    b_unit = convert(np.array([[1.0], [0.0]]))

    # Singular Schur complement (S = 0) -> VIOLATED.
    singular = updates.append_cholesky(eye2, b_unit, convert(np.array([[1.0]])))
    assert int(singular.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(singular)).all()

    # Indefinite Schur complement (S = -0.5) -> VIOLATED.
    indefinite = updates.append_cholesky(eye2, b_unit, convert(np.array([[0.5]])))
    assert int(indefinite.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(indefinite)).all()

    # Near-singular Schur complement below rtol -> UNRESOLVED.
    near = updates.append_cholesky(
        eye2, convert(np.array([[1.0 - 1e-10], [0.0]])), convert(np.array([[1.0]])), rtol=1e-8
    )
    assert int(near.status) == stx.Status.UNRESOLVED
    assert np.isnan(root_values(near)).all()

    # Non-Hermitian corner D (real asymmetric and complex diagonal imag) -> VIOLATED.
    non_sym = updates.append_cholesky(
        eye2, convert(np.zeros((2, 2))), convert(np.array([[3.0, 1.0], [0.0, 3.0]]))
    )
    assert int(non_sym.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(non_sym)).all()

    complex_non_herm = updates.append_cholesky(
        triangular(convert(np.eye(2, dtype=np.complex128))),
        convert(np.zeros((2, 1), dtype=np.complex128)),
        convert(np.array([[2.0 + 0.5j]], dtype=np.complex128)),
    )
    assert int(complex_non_herm.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(complex_non_herm)).all()

    # Nonfinite inputs -> UNRESOLVED.
    for bad_l, bad_b, bad_d in (
        (np.array([[np.nan, 0.0], [0.0, 1.0]]), np.zeros((2, 1)), np.array([[2.0]])),
        (np.eye(2), np.array([[np.inf], [0.0]]), np.array([[2.0]])),
        (np.eye(2), np.zeros((2, 1)), np.array([[np.nan]])),
    ):
        res = updates.append_cholesky(triangular(convert(bad_l)), convert(bad_b), convert(bad_d))
        assert int(res.status) == stx.Status.UNRESOLVED
        assert np.isnan(root_values(res)).all()

    # Invalid lower factor diagonal -> VIOLATED.
    bad_diag = updates.append_cholesky(
        triangular(convert(np.array([[-1.0, 0.0], [0.0, 1.0]]))),
        convert(np.zeros((2, 1))),
        convert(np.array([[2.0]])),
    )
    assert int(bad_diag.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(bad_diag)).all()

    # Overflow in triangular solve L W = B -> UNRESOLVED.
    overflow = updates.append_cholesky(
        triangular(convert(np.diag([1e-200, 1.0]))),
        convert(np.array([[1e200], [0.0]])),
        convert(np.array([[2.0]])),
    )
    assert int(overflow.status) == stx.Status.UNRESOLVED
    assert np.isnan(root_values(overflow)).all()

    # Inherited failure status from an already-failed Factored.
    old_failed = Factored(
        dense(convert(np.eye(2))), eye2 @ eye2.H, convert(np.array(3, dtype=np.int32))
    )
    inherited = updates.append_cholesky(
        old_failed, convert(np.zeros((2, 1))), convert(np.array([[2.0]]))
    )
    assert int(inherited.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(inherited)).all()

    # Strict upper triangle of L is inactive (even if NaN).
    dirty_l = np.array([[2.0, np.nan], [0.5, 1.5]])
    clean_l = np.tril(dirty_l)
    r_dirty = updates.append_cholesky(
        triangular(convert(dirty_l)), convert(np.array([[0.3], [0.2]])), convert(np.array([[3.0]]))
    )
    r_clean = updates.append_cholesky(
        triangular(convert(clean_l)), convert(np.array([[0.3], [0.2]])), convert(np.array([[3.0]]))
    )
    assert int(r_dirty.status) == stx.Status.OK
    np.testing.assert_allclose(root_values(r_dirty), root_values(r_clean), atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("indices", [0, 2, 5, [1, 2], [4, 1, 3], []])
def test_delete_cholesky_parity_all_dtypes(registered_backend, dtype, indices):
    convert = registered_backend.array
    rng = np.random.default_rng(202)
    n = 6
    is_complex = np.issubdtype(dtype, np.complexfloating)
    raw = random_matrix(rng, (n, n), is_complex)
    a = (raw @ raw.conj().T + (n + 2) * np.eye(n)).astype(dtype)
    a = 0.5 * (a + a.conj().T)
    lower = np.linalg.cholesky(a).astype(dtype)
    atol = 2e-5 if dtype in (np.float32, np.complex64) else 2e-12
    rtol = 2e-5 if dtype in (np.float32, np.complex64) else 2e-12

    deleted_set = {indices} if isinstance(indices, int) else set(indices)
    kept = [i for i in range(n) if i not in deleted_set]
    sub = a[np.ix_(kept, kept)]
    expected_l = np.linalg.cholesky(sub)

    l_op = triangular(convert(lower))
    factored_a = Factored(dense(convert(a)), l_op @ l_op.H, convert(np.array(0, dtype=np.int32)))

    rhs_np = (np.arange(len(kept)) + 1).astype(dtype)
    rhs = convert(rhs_np)
    expected_x = np.linalg.solve(sub, rhs_np)
    expected_logdet = np.linalg.slogdet(sub)[1]

    for source in (l_op, factored_a):
        result = updates.delete_cholesky(source, indices)
        assert int(result.status) == stx.Status.OK
        root = root_values(result)
        assert root.dtype == dtype
        np.testing.assert_array_equal(np.triu(root, 1), 0)
        np.testing.assert_allclose(root, expected_l, rtol=rtol, atol=atol)
        np.testing.assert_allclose(root @ root.conj().T, sub, rtol=rtol, atol=atol)

        solved = stx.results(stx.solve(result, rhs))
        assert solved.ok
        np.testing.assert_allclose(to_host_array(solved.value), expected_x, rtol=rtol, atol=atol)

        det = stx.results(stx.logdet(result))
        assert det.ok
        np.testing.assert_allclose(to_host_array(det.value), expected_logdet, rtol=rtol, atol=atol)


def test_delete_cholesky_validation_limits_and_failures(registered_backend):
    convert = registered_backend.array
    l_op = triangular(convert(np.eye(4)))

    # Invalid indices rejected loudly.
    for bad in (-1, 4, [0, 4], [-1, 2], [1, 1], [2, 0, 2], [0, 1, 2, 3], np.array([[0]])):
        with pytest.raises(ValueError):
            updates.delete_cholesky(l_op, bad)
    for bad_type in (True, [False], 1.5, "0"):
        with pytest.raises(TypeError):
            updates.delete_cholesky(l_op, bad_type)
    with pytest.raises(ValueError, match="empty"):
        updates.delete_cholesky(triangular(convert(np.empty((0, 0)))), [])
    with pytest.raises(ValueError, match="all rows"):
        updates.delete_cholesky(triangular(convert(np.eye(1))), 0)

    # Limits enforcement.
    with pytest.raises(stx.Unsupported, match="Limits.max_flops"):
        updates.delete_cholesky(l_op, 0, limits=stx.Limits(max_flops=1))
    with pytest.raises(stx.Unsupported, match="Limits.max_stored_entries"):
        updates.delete_cholesky(l_op, 0, limits=stx.Limits(max_stored_entries=1))
    promoted = updates.delete_cholesky(
        triangular(convert(np.eye(4, dtype=np.float32))),
        1,
        limits=stx.Limits(working_dtype="float64"),
    )
    assert int(promoted.status) == stx.Status.OK
    assert root_values(promoted).dtype == np.float64

    # Banded factor respects max_dense_entries.
    band = Banded((convert(np.full(4, 2.0)), convert(np.full(3, 0.2))), (0, -1))
    with pytest.raises(stx.Unsupported, match="Limits.max_dense_entries"):
        updates.delete_cholesky(band, 1, limits=stx.Limits(max_dense_entries=0))
    banded_ok = updates.delete_cholesky(band, 1, limits=stx.Limits(max_dense_entries=16))
    assert int(banded_ok.status) == stx.Status.OK

    # Failure cases: invalid diagonal -> VIOLATED, nonfinite -> UNRESOLVED, inherited status.
    bad_diag = updates.delete_cholesky(triangular(convert(np.diag([1.0, -2.0, 1.0, 1.0]))), 1)
    assert int(bad_diag.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(bad_diag)).all()

    bad_nan = updates.delete_cholesky(triangular(convert(np.diag([1.0, np.nan, 1.0, 1.0]))), 2)
    assert int(bad_nan.status) == stx.Status.UNRESOLVED
    assert np.isnan(root_values(bad_nan)).all()

    old_failed = Factored(
        dense(convert(np.eye(4))), l_op @ l_op.H, convert(np.array(3, dtype=np.int32))
    )
    inherited = updates.delete_cholesky(old_failed, 1)
    assert int(inherited.status) == stx.Status.VIOLATED
    assert np.isnan(root_values(inherited)).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("backend", ["jax"], indirect=True)
def test_bordered_cholesky_jax_ad_vmap_and_recover(registered_backend, dtype):
    rng = np.random.default_rng(303)
    n, k = 4, 2
    full, _, lower_np, b_np, d_np = _bordered_case(rng, n, k, dtype)
    lower = jnp.asarray(lower_np)
    b = jnp.asarray(b_np)
    d = jnp.asarray(d_np)
    cotangent = jnp.asarray(
        random_matrix(rng, (n + k, n + k), np.iscomplexobj(lower_np)).astype(dtype)
    )
    atol = 2e-4 if dtype in (np.float32, np.complex64) else 2e-11
    rtol = 2e-4 if dtype in (np.float32, np.complex64) else 2e-11

    def _real_diag_lower(l_arg):
        return jnp.tril(l_arg, -1) + jnp.diag(jnp.real(jnp.diag(l_arg)).astype(dtype))

    def append_loss(l_arg, b_arg, d_arg):
        out, _ = cholesky_append(_real_diag_lower(l_arg), b_arg, d_arg)
        return jnp.real(jnp.sum(cotangent.conj() * out))

    def append_ref(l_arg, b_arg, d_arg):
        lt = _real_diag_lower(l_arg)
        a_blk = lt @ lt.conj().T
        mat = jnp.block([[a_blk, b_arg], [b_arg.conj().T, d_arg]])
        out = jnp.linalg.cholesky(mat)
        return jnp.real(jnp.sum(cotangent.conj() * out))

    # VJP parity under jit.
    grads = jax.jit(jax.grad(append_loss, (0, 1, 2)))(lower, b, d)
    ref_grads = jax.jit(jax.grad(append_ref, (0, 1, 2)))(lower, b, d)
    for g, rg in zip(grads, ref_grads, strict=True):
        np.testing.assert_allclose(to_host_array(g), to_host_array(rg), rtol=rtol, atol=atol)
    # Inactive upper triangle of raw L has exact zero gradient.
    raw_gl = jax.jit(
        jax.grad(lambda x: jnp.real(jnp.sum(cotangent.conj() * cholesky_append(x, b, d)[0])))
    )(lower)
    np.testing.assert_array_equal(np.triu(to_host_array(raw_gl), 1), 0)

    # JVP parity under jit.
    dl = jnp.asarray(np.tril(random_matrix(rng, (n, n), np.iscomplexobj(lower_np))).astype(dtype))
    db = jnp.asarray(random_matrix(rng, (n, k), np.iscomplexobj(lower_np)).astype(dtype))
    dd_raw = random_matrix(rng, (k, k), np.iscomplexobj(lower_np)).astype(dtype)
    dd = jnp.asarray(0.5 * (dd_raw + dd_raw.conj().T))
    val, dval = jax.jit(lambda: jax.jvp(append_loss, (lower, b, d), (dl, db, dd)))()
    ref_val, ref_dval = jax.jit(lambda: jax.jvp(append_ref, (lower, b, d), (dl, db, dd)))()
    np.testing.assert_allclose(to_host_array(val), to_host_array(ref_val), rtol=rtol, atol=atol)
    np.testing.assert_allclose(to_host_array(dval), to_host_array(ref_dval), rtol=rtol, atol=atol)

    # vmap over batch.
    batched_out, batched_code = jax.jit(jax.vmap(cholesky_append))(
        jnp.stack((lower, 1.5 * lower)),
        jnp.stack((b, 0.5 * b)),
        jnp.stack((d, 2.0 * d)),
    )
    assert batched_out.shape == (2, n + k, n + k)
    assert np.all(to_host_array(batched_code) == 0)

    # Delete AD parity (VJP + JVP + vmap) for non-contiguous indices (1, 3).
    kept = (0, 2)
    del_cot = jnp.asarray(random_matrix(rng, (2, 2), np.iscomplexobj(lower_np)).astype(dtype))

    def delete_loss(l_arg):
        out, _ = cholesky_delete(_real_diag_lower(l_arg), indices=(1, 3))
        return jnp.real(jnp.sum(del_cot.conj() * out))

    def delete_ref(l_arg):
        lt = _real_diag_lower(l_arg)
        a_blk = lt @ lt.conj().T
        idx = jnp.array(kept)
        sub = a_blk[jnp.ix_(idx, idx)]
        out = jnp.linalg.cholesky(sub)
        return jnp.real(jnp.sum(del_cot.conj() * out))

    np.testing.assert_allclose(
        to_host_array(jax.jit(jax.grad(delete_loss))(lower)),
        to_host_array(jax.jit(jax.grad(delete_ref))(lower)),
        rtol=rtol,
        atol=atol,
    )
    dv_val, dv_tan = jax.jit(lambda: jax.jvp(delete_loss, (lower,), (dl,)))()
    rv_val, rv_tan = jax.jit(lambda: jax.jvp(delete_ref, (lower,), (dl,)))()
    np.testing.assert_allclose(to_host_array(dv_val), to_host_array(rv_val), rtol=rtol, atol=atol)
    np.testing.assert_allclose(to_host_array(dv_tan), to_host_array(rv_tan), rtol=rtol, atol=atol)

    # stx.recover must leak zero NaNs in VJP/JVP on failed lanes.
    fallback_d = d
    bad_d_indef = jnp.asarray((-5.0 * np.eye(k)).astype(dtype))
    bad_d_nonherm = jnp.asarray(np.array([[4.0, 2.0], [0.0, 4.0]], dtype=dtype))
    bad_d_nan = jnp.asarray(np.array([[np.nan, 0.0], [0.0, 4.0]], dtype=dtype))

    for bad_d in (bad_d_indef, bad_d_nonherm, bad_d_nan):

        def recover_append(d_arg):
            trial = updates.append_cholesky(triangular(lower), b, d_arg)
            fb = updates.append_cholesky(triangular(lower), b, fallback_d)
            rec = stx.recover(trial, fb)
            return jnp.real(jnp.sum(rec.factorization.factors[0].matrix ** 2))

        g_rec = jax.jit(jax.grad(recover_append))(bad_d)
        assert np.all(np.isfinite(to_host_array(g_rec)))
        np.testing.assert_array_equal(to_host_array(g_rec), 0)

        p_rec, t_rec = jax.jit(lambda: jax.jvp(recover_append, (bad_d,), (dd,)))()
        assert np.isfinite(to_host_array(p_rec)) and np.isfinite(to_host_array(t_rec))
        assert float(to_host_array(t_rec)) == 0.0

    # Mixed batch vmap + recover: lane 0 succeeds, lane 1 fails (indefinite).
    d_batch = jnp.stack((d, bad_d_indef))

    def batch_recover_append(d_batch_arg):
        def one(d_one):
            trial = updates.append_cholesky(triangular(lower), b, d_one)
            fb = updates.append_cholesky(triangular(lower), b, fallback_d)
            rec = stx.recover(trial, fb)
            return jnp.real(jnp.sum(rec.factorization.factors[0].matrix ** 2))

        return jnp.sum(jax.vmap(one)(d_batch_arg))

    g_batch = jax.jit(jax.grad(batch_recover_append))(d_batch)
    assert np.all(np.isfinite(to_host_array(g_batch)))
    np.testing.assert_array_equal(to_host_array(g_batch[1]), 0)

    # stx.recover ZERO NaN gradient leaks for delete_cholesky on invalid L.
    bad_l = lower.at[0, 0].set(-1.0)

    def recover_delete(l_arg):
        trial = updates.delete_cholesky(triangular(l_arg), 1)
        fb = updates.delete_cholesky(triangular(lower), 1)
        rec = stx.recover(trial, fb)
        return jnp.real(jnp.sum(rec.factorization.factors[0].matrix ** 2))

    g_del = jax.jit(jax.grad(recover_delete))(bad_l)
    assert np.all(np.isfinite(to_host_array(g_del)))
    np.testing.assert_array_equal(to_host_array(g_del), 0)
    _, t_del = jax.jit(lambda: jax.jvp(recover_delete, (bad_l,), (dl,)))()
    assert np.isfinite(to_host_array(t_del)) and float(to_host_array(t_del)) == 0.0


@pytest.mark.torch
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_bordered_cholesky_torch_ad_recover_and_compile(dtype):
    torch = pytest.importorskip("torch")
    from structax.backends import by_name
    from structax.kernels.factor_updates import KERNELS

    rng = np.random.default_rng(404)
    n, k = 4, 2
    _, _, lower_np, b_np, d_np = _bordered_case(rng, n, k, dtype)
    atol = 2e-4 if dtype in (np.float32, np.complex64) else 2e-11
    rtol = 2e-4 if dtype in (np.float32, np.complex64) else 2e-11
    cot_np = random_matrix(rng, (n + k, n + k), np.iscomplexobj(lower_np)).astype(dtype)

    with stx.use_backend("torch"):
        cot = torch.tensor(cot_np)

        def _torch_real_diag_lower(x):
            return torch.tril(x, -1) + torch.diag(torch.diagonal(x).real.to(x.dtype))

        # Autograd VJP parity for cholesky_append.
        l_t = torch.tensor(lower_np, requires_grad=True)
        b_t = torch.tensor(b_np, requires_grad=True)
        d_t = torch.tensor(d_np, requires_grad=True)
        out, code = cholesky_append(_torch_real_diag_lower(l_t), b_t, d_t)
        assert int(code) == 0
        loss = (cot.conj() * out).sum().real
        gl, gb, gd = torch.autograd.grad(loss, (l_t, b_t, d_t))

        l_r = torch.tensor(lower_np, requires_grad=True)
        b_r = torch.tensor(b_np, requires_grad=True)
        d_r = torch.tensor(d_np, requires_grad=True)
        lt = _torch_real_diag_lower(l_r)
        d_sym = 0.5 * (d_r + d_r.mH)
        mat = torch.cat(
            [torch.cat([lt @ lt.mH, b_r], dim=1), torch.cat([b_r.mH, d_sym], dim=1)], dim=0
        )
        ref_loss = (cot.conj() * torch.linalg.cholesky(mat)).sum().real
        rgl, rgb, rgd = torch.autograd.grad(ref_loss, (l_r, b_r, d_r))
        torch.testing.assert_close(gl, rgl, rtol=rtol, atol=atol)
        torch.testing.assert_close(gb, rgb, rtol=rtol, atol=atol)
        torch.testing.assert_close(gd, rgd, rtol=rtol, atol=atol)
        torch.testing.assert_close(gd, gd.mH, rtol=rtol, atol=atol)

        # Autograd VJP parity for cholesky_delete.
        del_cot = torch.tensor(random_matrix(rng, (2, 2), np.iscomplexobj(lower_np)).astype(dtype))
        l_d = torch.tensor(lower_np, requires_grad=True)
        d_out, d_code = cholesky_delete(_torch_real_diag_lower(l_d), indices=(1, 3))
        assert int(d_code) == 0
        (g_del,) = torch.autograd.grad((del_cot.conj() * d_out).sum().real, l_d)

        l_dr = torch.tensor(lower_np, requires_grad=True)
        lt_d = _torch_real_diag_lower(l_dr)
        a_d = lt_d @ lt_d.mH
        idx = torch.tensor([0, 2])
        sub = a_d.index_select(0, idx).index_select(1, idx)
        (rg_del,) = torch.autograd.grad(
            (del_cot.conj() * torch.linalg.cholesky(sub)).sum().real, l_dr
        )
        torch.testing.assert_close(g_del, rg_del, rtol=rtol, atol=atol)

        # JVP parity for real dtypes via torch.func.jvp.
        if not np.iscomplexobj(lower_np):
            dl = torch.tensor(np.tril(random_matrix(rng, (n, n), False)).astype(dtype))
            db = torch.tensor(random_matrix(rng, (n, k), False).astype(dtype))
            dd_raw = random_matrix(rng, (k, k), False).astype(dtype)
            dd = torch.tensor(0.5 * (dd_raw + dd_raw.T))
            _, tan_app = torch.func.jvp(
                lambda x, y, z: cholesky_append(x, y, z)[0],
                (torch.tensor(lower_np), torch.tensor(b_np), torch.tensor(d_np)),
                (dl, db, dd),
            )
            _, ref_tan_app = torch.func.jvp(
                lambda x, y, z: torch.linalg.cholesky(
                    torch.cat(
                        [
                            torch.cat([torch.tril(x) @ torch.tril(x).T, y], dim=1),
                            torch.cat([y.T, z], dim=1),
                        ],
                        dim=0,
                    )
                ),
                (torch.tensor(lower_np), torch.tensor(b_np), torch.tensor(d_np)),
                (dl, db, dd),
            )
            torch.testing.assert_close(tan_app, ref_tan_app, rtol=rtol, atol=atol)

        # stx.recover ZERO NaN gradient leaks on failed append and delete.
        l_fixed = torch.tensor(lower_np)
        b_fixed = torch.tensor(b_np)
        d_good = torch.tensor(d_np)
        bad_d = torch.tensor((-4.0 * np.eye(k)).astype(dtype), requires_grad=True)
        trial = updates.append_cholesky(triangular(l_fixed), b_fixed, bad_d)
        fb = updates.append_cholesky(triangular(l_fixed), b_fixed, d_good)
        rec = stx.recover(trial, fb)
        (g_rec,) = torch.autograd.grad(
            (rec.factorization.factors[0].matrix.abs() ** 2).sum(), bad_d
        )
        assert torch.isfinite(g_rec).all()
        torch.testing.assert_close(g_rec, torch.zeros_like(bad_d))

        bad_l_np = lower_np.copy()
        bad_l_np[0, 0] = -1.0
        bad_l = torch.tensor(bad_l_np, requires_grad=True)
        trial_del = updates.delete_cholesky(triangular(bad_l), 1)
        fb_del = updates.delete_cholesky(triangular(l_fixed), 1)
        rec_del = stx.recover(trial_del, fb_del)
        (g_rec_del,) = torch.autograd.grad(
            (rec_del.factorization.factors[0].matrix.abs() ** 2).sum(), bad_l
        )
        assert torch.isfinite(g_rec_del).all()
        torch.testing.assert_close(g_rec_del, torch.zeros_like(bad_l))

    # torch.compile fullgraph forward + backward for float64.
    if dtype is np.float64:
        table = KERNELS.bind(by_name("torch")).table
        compiled_append = torch.compile(
            table["cholesky_append"], backend="aot_eager", fullgraph=True, isolate_recompiles=True
        )
        compiled_delete = torch.compile(
            table["cholesky_delete"], backend="aot_eager", fullgraph=True, isolate_recompiles=True
        )
        l_c = torch.tensor(lower_np, requires_grad=True)
        b_c = torch.tensor(b_np, requires_grad=True)
        d_c = torch.tensor(d_np, requires_grad=True)
        out_c, code_c = compiled_append(l_c, b_c, d_c)
        assert int(code_c) == 0
        gl_c, gb_c, gd_c = torch.autograd.grad(out_c.sum(), (l_c, b_c, d_c))
        assert all(torch.isfinite(g).all() for g in (gl_c, gb_c, gd_c))

        l_dc = torch.tensor(lower_np, requires_grad=True)
        out_dc, code_dc = compiled_delete(l_dc, indices=(1, 3))
        assert int(code_dc) == 0
        (g_dc,) = torch.autograd.grad(out_dc.sum(), l_dc)
        assert torch.isfinite(g_dc).all()


@pytest.mark.torch
def test_delete_cholesky_torch_sliding_window_without_context_manager():
    """Deleting first/last index on Torch must not mix backends when default backend is JAX."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(505)
    raw = rng.normal(size=(5, 5))
    a_np = raw @ raw.T + 6.0 * np.eye(5)
    l_np = np.linalg.cholesky(a_np)
    l_t = torch.tensor(l_np, dtype=torch.float64)
    rhs_t = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)

    for idx, kept in ((0, [1, 2, 3, 4]), (4, [0, 1, 2, 3])):
        deleted = updates.delete_cholesky(triangular(l_t), idx)
        assert int(deleted.status) == stx.Status.OK
        sub = a_np[np.ix_(kept, kept)]
        sol = stx.results(stx.solve(deleted, rhs_t))
        assert sol.ok
        np.testing.assert_allclose(
            to_host_array(sol.value), np.linalg.solve(sub, to_host_array(rhs_t)), rtol=1e-12
        )
        det = stx.results(stx.logdet(deleted))
        assert det.ok
        np.testing.assert_allclose(to_host_array(det.value), np.linalg.slogdet(sub)[1], rtol=1e-12)
        applied = stx.results(stx.apply(deleted, rhs_t))
        assert applied.ok
        np.testing.assert_allclose(
            to_host_array(applied.value), sub @ to_host_array(rhs_t), rtol=1e-12
        )


def test_delete_cholesky_extreme_pivot_ratio_logdet(registered_backend):
    """Deleting index 0 when L[1,1] << L[1,0] must preserve logdet = log(2) without cancellation."""
    convert = registered_backend.array
    l_np = np.array([[1.0, 0.0, 0.0], [1.0, 1e-18, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    deleted = updates.delete_cholesky(triangular(convert(l_np)), 0)
    assert int(deleted.status) == stx.Status.OK
    root = root_values(deleted)
    expected_sub = (l_np @ l_np.T)[1:, 1:]
    np.testing.assert_allclose(root @ root.T, expected_sub, rtol=1e-12, atol=1e-14)
    det = stx.results(stx.logdet(deleted))
    assert det.ok
    np.testing.assert_allclose(to_host_array(det.value), np.log(2.0), rtol=1e-12, atol=1e-12)


def test_delete_and_update_cholesky_nan_free_recover_vjp_extreme_cases(autodiff_backend):
    """Extreme ratios, subnormal diagonals, and near-max columns leak zero NaNs via stx.recover."""
    name = autodiff_backend.name
    cases = [
        # Huge ratio L[1, 0] / L[1, 1] in float32.
        (np.array([[1.0, 0.0], [1e15, 1e-30]], dtype=np.float32), np.float32),
        # Subnormal diagonal in float32 and float64.
        (np.array([[1.0, 0.0], [0.5, 1e-39]], dtype=np.float32), np.float32),
        (np.array([[1.0, 0.0], [0.5, 1e-309]], dtype=np.float64), np.float64),
        # Near-max column entries that overflow arithmetic in float32.
        (
            np.array([[1.0, 0.0, 0.0], [3e38, 3e38, 0.0], [3e38, 3e38, 1.0]], dtype=np.float32),
            np.float32,
        ),
    ]
    for l_np, dtype in cases:
        n = l_np.shape[0]
        fb_np = np.eye(n, dtype=dtype)
        u_np = np.ones((n, 1), dtype=dtype) * np.array(3e38 if n == 3 else 1.0, dtype=dtype)
        if name == "jax":
            l_arr = jnp.asarray(l_np)
            fb_arr = jnp.asarray(fb_np)
            u_arr = jnp.asarray(u_np)

            def del_loss(x):
                trial = updates.delete_cholesky(triangular(x), 0)
                fb = updates.delete_cholesky(triangular(fb_arr), 0)
                rec = stx.recover(trial, fb)
                return jnp.sum(rec.factorization.factors[0].matrix)

            def upd_loss(x):
                trial = updates.update_cholesky(triangular(x), u_arr)
                fb = updates.update_cholesky(triangular(fb_arr), jnp.zeros_like(u_arr))
                rec = stx.recover(trial, fb)
                return jnp.sum(rec.factorization.factors[0].matrix)

            g_del = jax.jit(jax.grad(del_loss))(l_arr)
            g_upd = jax.jit(jax.grad(upd_loss))(l_arr)
            assert np.all(np.isfinite(to_host_array(g_del)))
            assert np.all(np.isfinite(to_host_array(g_upd)))
        else:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np, requires_grad=True)
                fb_t = torch.tensor(fb_np)
                trial = updates.delete_cholesky(triangular(l_t), 0)
                fb = updates.delete_cholesky(triangular(fb_t), 0)
                rec = stx.recover(trial, fb)
                (g_del,) = torch.autograd.grad(rec.factorization.factors[0].matrix.sum(), l_t)
                assert torch.isfinite(g_del).all()

                l_u = torch.tensor(l_np, requires_grad=True)
                u_t = torch.tensor(u_np)
                trial_u = updates.update_cholesky(triangular(l_u), u_t)
                fb_u = updates.update_cholesky(triangular(fb_t), torch.zeros_like(u_t))
                rec_u = stx.recover(trial_u, fb_u)
                (g_upd,) = torch.autograd.grad(rec_u.factorization.factors[0].matrix.sum(), l_u)
                assert torch.isfinite(g_upd).all()


def test_delete_cholesky_complex_hessian_at_zero(autodiff_backend):
    """Complex deletion sqrt(1 + |x|^2) must have exact Hessian 1.0 at x = 0."""
    if autodiff_backend.name == "jax":

        def f(x):
            l_mat = jnp.array([[1.0 + 0j, 0.0 + 0j], [x + 0j, 1.0 + 0j]], dtype=jnp.complex128)
            out, _ = cholesky_delete(l_mat, indices=(0,))
            return jnp.real(out[0, 0])

        val, hess = jax.jvp(jax.grad(f), (0.0,), (1.0,))
        np.testing.assert_allclose(to_host_array(val), 0.0, atol=1e-14)
        np.testing.assert_allclose(to_host_array(hess), 1.0, rtol=1e-12, atol=1e-12)
    else:
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            zero = torch.zeros((), dtype=torch.complex128)
            one = torch.ones((), dtype=torch.complex128)
            l_mat = torch.stack(
                [torch.stack([one, zero]), torch.stack([x.to(torch.complex128), one])]
            )
            out, code = cholesky_delete(l_mat, indices=(0,))
            assert int(code) == 0
            (g1,) = torch.autograd.grad(out[0, 0].real, x, create_graph=True)
            (g2,) = torch.autograd.grad(g1, x)
            np.testing.assert_allclose(g1.item(), 0.0, atol=1e-14)
            np.testing.assert_allclose(g2.item(), 1.0, rtol=1e-12, atol=1e-12)


def test_delete_cholesky_storage_limit_charges_working_buffers(registered_backend):
    """Deleting 128 of 129 indices must charge temporary O(n^2) working storage against Limits."""
    convert = registered_backend.array
    l_op = triangular(convert(np.eye(129, dtype=np.float64)))
    with pytest.raises(stx.Unsupported, match="Limits.max_stored_entries"):
        updates.delete_cholesky(l_op, list(range(128)), limits=stx.Limits(max_stored_entries=5))


def test_append_cholesky_f32_singular_schur_and_subnormal_gram_loss(registered_backend):
    """Guard float32 Gram summation rounding (exact S=0) and subnormal Gram underflow."""
    convert = registered_backend.array
    # Exact singular S = (1 + 2^-17) - (1^2 + 128 * 2^-24) = 0 in float32.
    l_id = triangular(convert(np.eye(129, dtype=np.float32)))
    b_sing = np.full((129, 1), np.float32(2.0**-12), dtype=np.float32)
    b_sing[0, 0] = np.float32(1.0)
    d_sing = np.array([[np.float32(1.0 + 2.0**-17)]], dtype=np.float32)
    res_sing = updates.append_cholesky(l_id, convert(b_sing), convert(d_sing))
    assert int(res_sing.status) != stx.Status.OK
    assert np.isnan(root_values(res_sing)).all()

    # Subnormal Gram product B^2 = 1e-38 < float32.tiny while D = 4e-38 is normal:
    # scaled Gram must compute exact L_S = sqrt(3) * 1e-19 (0% error, never 15.47%).
    l1 = triangular(convert(np.ones((1, 1), dtype=np.float32)))
    b_sub = convert(np.array([[np.float32(1e-19)]], dtype=np.float32))
    d_sub = convert(np.array([[np.float32(4e-38)]], dtype=np.float32))
    res_sub = updates.append_cholesky(l1, b_sub, d_sub)
    assert int(res_sub.status) == stx.Status.OK
    np.testing.assert_allclose(
        root_values(res_sub)[1, 1], np.sqrt(3.0) * 1e-19, rtol=1e-5, atol=0.0
    )

    # Subnormal final Cholesky diagonal must fail closed as UNRESOLVED.
    l_tiny_d = updates.append_cholesky(
        triangular(convert(np.ones((1, 1), dtype=np.float32))),
        convert(np.zeros((1, 1), dtype=np.float32)),
        convert(np.array([[np.float32(1e-42)]], dtype=np.float32)),
    )
    assert int(l_tiny_d.status) != stx.Status.OK
    assert np.isnan(root_values(l_tiny_d)).all()


def test_append_cholesky_jvp_extreme_scale_no_overflow(autodiff_backend):
    """JVP for L=1, B=0, D=1e-300, dD=1e20 must give finite 5e169 without L_S^{-2} overflow."""
    expected = 5e169
    if autodiff_backend.name == "jax":
        l_j = jnp.ones((1, 1), dtype=jnp.float64)
        b_j = jnp.zeros((1, 1), dtype=jnp.float64)
        d_j = jnp.array([[1e-300]], dtype=jnp.float64)
        dd_j = jnp.array([[1e20]], dtype=jnp.float64)

        val, tan = jax.jit(
            lambda: jax.jvp(
                lambda d_arg: cholesky_append(l_j, b_j, d_arg)[0],
                (d_j,),
                (dd_j,),
            )
        )()
        assert np.all(np.isfinite(to_host_array(val)))
        assert np.all(np.isfinite(to_host_array(tan)))
        np.testing.assert_allclose(to_host_array(tan)[1, 1], expected, rtol=1e-12)
    else:
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            l_t = torch.ones((1, 1), dtype=torch.float64)
            b_t = torch.zeros((1, 1), dtype=torch.float64)
            d_t = torch.tensor([[1e-300]], dtype=torch.float64)
            dd_t = torch.tensor([[1e20]], dtype=torch.float64)
            val, tan = torch.func.jvp(
                lambda d_arg: cholesky_append(l_t, b_t, d_arg)[0],
                (d_t,),
                (dd_t,),
            )
            assert torch.isfinite(val).all() and torch.isfinite(tan).all()
            np.testing.assert_allclose(tan[1, 1].item(), expected, rtol=1e-12)


def test_append_cholesky_multi_column_unequal_scales(registered_backend):
    """Multi-column append with unequal column scales (x0.003) must stay per-column."""
    convert = registered_backend.array
    rng = np.random.default_rng(707)
    n, k = 20, 3
    raw = rng.normal(size=(n + k, n + k))
    full_f64 = raw @ raw.T + (n + k) * np.eye(n + k)
    col_scale = np.ones(n + k, dtype=np.float64)
    col_scale[-1] = 0.003
    scaled_f64 = (col_scale[:, None] * full_f64) * col_scale[None, :]
    a_f32 = scaled_f64[:n, :n].astype(np.float32)
    b_f32 = scaled_f64[:n, n:].astype(np.float32)
    d_f32 = scaled_f64[n:, n:].astype(np.float32)
    l_f32 = np.linalg.cholesky(a_f32)
    ref_f64 = np.linalg.cholesky(scaled_f64)

    appended = updates.append_cholesky(triangular(convert(l_f32)), convert(b_f32), convert(d_f32))
    assert int(appended.status) == stx.Status.OK
    got = root_values(appended)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, ref_f64.astype(np.float32), rtol=1e-4, atol=1e-5)


def test_append_cholesky_multiscale_diagonal_corner(registered_backend):
    """Per-column congruent scaling preserves exact roots on extreme multi-scale diagonal D."""
    convert = registered_backend.array
    cases = [
        (np.float32, 2.0**100, 1.25 * (2.0**-48), 1e-6),
        (np.float64, 2.0**900, 1.25 * (2.0**-173), 1e-14),
    ]
    for dtype, d0, d1, rtol in cases:
        l_arr = convert(np.ones((1, 1), dtype=dtype))
        b_arr = convert(np.zeros((1, 2), dtype=dtype))
        d_arr = convert(np.diag([dtype(d0), dtype(d1)]))
        res = updates.append_cholesky(triangular(l_arr), b_arr, d_arr)
        assert int(res.status) == stx.Status.OK
        got = root_values(res)
        expected = np.diag([1.0, np.sqrt(d0), np.sqrt(d1)]).astype(dtype)
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=0.0)


def test_append_cholesky_jvp_near_max_and_multiscale_l(autodiff_backend):
    """JVP must not overflow on near-fmax dD or multi-scale L = diag(2^60, 2^-60)."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        dd_val = dtype(0.375 * fmax)
        expected_dd = dtype(0.1875 * fmax)
        if autodiff_backend.name == "jax":
            l_j = jnp.ones((1, 1), dtype=dtype)
            b_j = jnp.zeros((1, 1), dtype=dtype)
            d_j = jnp.ones((1, 1), dtype=dtype)
            dd_j = jnp.array([[dd_val]], dtype=dtype)
            val, tan = jax.jit(
                lambda: jax.jvp(
                    lambda d_arg: cholesky_append(l_j, b_j, d_arg)[0],
                    (d_j,),
                    (dd_j,),
                )
            )()
            assert np.all(np.isfinite(to_host_array(val)))
            assert np.all(np.isfinite(to_host_array(tan)))
            np.testing.assert_allclose(to_host_array(tan)[1, 1], expected_dd, rtol=1e-6)
        else:
            torch = pytest.importorskip("torch")
            tdtype = torch.float32 if dtype is np.float32 else torch.float64
            with stx.use_backend("torch"):
                l_t = torch.ones((1, 1), dtype=tdtype)
                b_t = torch.zeros((1, 1), dtype=tdtype)
                d_t = torch.ones((1, 1), dtype=tdtype)
                dd_t = torch.tensor([[float(dd_val)]], dtype=tdtype)
                val, tan = torch.func.jvp(
                    lambda d_arg: cholesky_append(l_t, b_t, d_arg)[0],
                    (d_t,),
                    (dd_t,),
                )
                assert torch.isfinite(val).all() and torch.isfinite(tan).all()
                np.testing.assert_allclose(tan[1, 1].item(), expected_dd, rtol=1e-6)

    # float32 multi-scale L = diag(2^60, 2^-60), B = 0, D = 1, dB = [0, 2^10] -> dW = [0, 2^70].
    l_ms = np.diag([np.float32(2.0**60), np.float32(2.0**-60)])
    b_ms = np.zeros((2, 1), dtype=np.float32)
    d_ms = np.ones((1, 1), dtype=np.float32)
    db_ms = np.array([[np.float32(0.0)], [np.float32(2.0**10)]], dtype=np.float32)
    expected_dw = np.float32(2.0**70)
    if autodiff_backend.name == "jax":
        val, tan = jax.jit(
            lambda: jax.jvp(
                lambda b_arg: cholesky_append(jnp.asarray(l_ms), b_arg, jnp.asarray(d_ms))[0],
                (jnp.asarray(b_ms),),
                (jnp.asarray(db_ms),),
            )
        )()
        assert np.all(np.isfinite(to_host_array(val)))
        assert np.all(np.isfinite(to_host_array(tan)))
        np.testing.assert_allclose(to_host_array(tan)[2, 1], expected_dw, rtol=1e-6)
    else:
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            val, tan = torch.func.jvp(
                lambda b_arg: cholesky_append(torch.tensor(l_ms), b_arg, torch.tensor(d_ms))[0],
                (torch.tensor(b_ms),),
                (torch.tensor(db_ms),),
            )
            assert torch.isfinite(val).all() and torch.isfinite(tan).all()
            np.testing.assert_allclose(tan[2, 1].item(), expected_dw, rtol=1e-6)


def test_append_cholesky_multiscale_d_near_fmax_jvp_and_vjp(autodiff_backend):
    """Multi-scale diagonal D near-fmax JVP and VJP must not overflow or produce NaN."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        half_val = dtype(0.1875 * fmax)
        dd_val = dtype(0.375 * fmax)
        l_np = np.ones((1, 1), dtype=dtype)
        b_np = np.zeros((1, 2), dtype=dtype)
        d_jvp_np = np.diag([dtype(256.0), dtype(1.0)])
        dd_jvp_np = np.diag([dtype(0.0), dd_val])
        d_vjp_np = np.diag([dtype(1.0), dtype(0.0625)])
        cot_out_np = np.zeros((3, 3), dtype=dtype)
        cot_out_np[1, 1] = dd_val

        if autodiff_backend.name == "jax":
            val_j, tan_j = jax.jit(
                lambda: jax.jvp(
                    lambda d_arg: cholesky_append(jnp.asarray(l_np), jnp.asarray(b_np), d_arg)[0],
                    (jnp.asarray(d_jvp_np),),
                    (jnp.asarray(dd_jvp_np),),
                )
            )()
            assert np.all(np.isfinite(to_host_array(val_j)))
            assert np.all(np.isfinite(to_host_array(tan_j)))
            np.testing.assert_allclose(to_host_array(tan_j)[2, 2], half_val, rtol=1e-6)

            def _vjp_fn(d_arg):
                _, vjp_fun = jax.vjp(
                    lambda x: cholesky_append(jnp.asarray(l_np), jnp.asarray(b_np), x)[0],
                    d_arg,
                )
                return vjp_fun(jnp.asarray(cot_out_np))[0]

            cot_d_j = jax.jit(_vjp_fn)(jnp.asarray(d_vjp_np))
            assert np.all(np.isfinite(to_host_array(cot_d_j)))
            np.testing.assert_allclose(to_host_array(cot_d_j)[0, 0], half_val, rtol=1e-6)
        else:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np)
                b_t = torch.tensor(b_np)
                val_t, tan_t = torch.func.jvp(
                    lambda d_arg: cholesky_append(l_t, b_t, d_arg)[0],
                    (torch.tensor(d_jvp_np),),
                    (torch.tensor(dd_jvp_np),),
                )
                assert torch.isfinite(val_t).all() and torch.isfinite(tan_t).all()
                np.testing.assert_allclose(tan_t[2, 2].item(), half_val, rtol=1e-6)

                d_req = torch.tensor(d_vjp_np, requires_grad=True)
                out_t, code_t = cholesky_append(l_t, b_t, d_req)
                assert int(code_t) == 0
                (cot_d_t,) = torch.autograd.grad(
                    out_t, d_req, grad_outputs=torch.tensor(cot_out_np)
                )
                assert torch.isfinite(cot_d_t).all()
                np.testing.assert_allclose(cot_d_t[0, 0].item(), half_val, rtol=1e-6)


def test_append_cholesky_tiny_d_subnormal_tangent_jax_jit():
    """Tiny D with dD = tiny under JAX JIT must preserve exact non-zero tangent."""
    cases = [
        (np.float32, np.float32(2.0**-100), np.float32(2.0**-77)),
        (np.float64, np.float64(2.0**-900), np.float64(2.0**-573)),
    ]
    for dtype, d_val, expected in cases:
        tiny = np.finfo(dtype).tiny
        l_j = jnp.ones((1, 1), dtype=dtype)
        b_j = jnp.zeros((1, 1), dtype=dtype)
        d_j = jnp.array([[d_val]], dtype=dtype)
        dd_j = jnp.array([[tiny]], dtype=dtype)
        val, tan = jax.jit(
            lambda: jax.jvp(
                lambda d_arg: cholesky_append(l_j, b_j, d_arg)[0],
                (d_j,),
                (dd_j,),
            )
        )()
        assert np.all(np.isfinite(to_host_array(val)))
        assert np.all(np.isfinite(to_host_array(tan)))
        np.testing.assert_allclose(to_host_array(tan)[1, 1], expected, rtol=1e-6, atol=0.0)


def test_cholesky_update_large_scale_no_numpy_errstate_overflow():
    """Large d = 1e200 under np.errstate(over='raise') must not overflow scale_det**2."""
    with stx.use_backend("numpy"), np.errstate(over="raise"):
        l_arr = np.array([[1e200]], dtype=np.float64)
        u_arr = np.array([[0.0]], dtype=np.float64)
        w_arr = np.array([1.0], dtype=np.float64)
        out, code = cholesky_update(l_arr, u_arr, w_arr)
        assert int(code) == 0
        np.testing.assert_allclose(out[0, 0], 1e200, rtol=1e-14)


def test_append_cholesky_second_order_hessian_and_hvp(autodiff_backend):
    """Live pivot mantissa must preserve exact 2nd-order derivatives and multi-column HVPs."""
    # Scalar d2 sqrt(D) / dD2 = -0.25 * D^(-3/2) at D=1 (-0.25) and D=4 (-0.03125).
    for dtype, rtol in ((np.float32, 1e-5), (np.float64, 1e-11)):
        for d_val, expected in ((1.0, -0.25), (4.0, -0.03125)):
            if autodiff_backend.name == "jax":
                l_j = jnp.ones((1, 1), dtype=dtype)
                b_j = jnp.zeros((1, 1), dtype=dtype)

                def _f(x):
                    return cholesky_append(l_j, b_j, jnp.reshape(x, (1, 1)))[0][1, 1]

                _, h_val = jax.jit(
                    lambda: jax.jvp(
                        jax.grad(_f),
                        (jnp.asarray(d_val, dtype=dtype),),
                        (jnp.asarray(1.0, dtype=dtype),),
                    )
                )()
                np.testing.assert_allclose(to_host_array(h_val), expected, rtol=rtol, atol=0.0)
            else:
                torch = pytest.importorskip("torch")
                tdtype = torch.float32 if dtype is np.float32 else torch.float64
                with stx.use_backend("torch"):
                    l_t = torch.ones((1, 1), dtype=tdtype)
                    b_t = torch.zeros((1, 1), dtype=tdtype)
                    x = torch.tensor(d_val, dtype=tdtype, requires_grad=True)
                    y = cholesky_append(l_t, b_t, x.reshape(1, 1))[0][1, 1]
                    (g1,) = torch.autograd.grad(y, x, create_graph=True)
                    (g2,) = torch.autograd.grad(g1, x)
                    np.testing.assert_allclose(g2.item(), expected, rtol=rtol, atol=0.0)

    # Multi-column k=3 real & complex HVP parity against dense Cholesky rebuild.
    rng = np.random.default_rng(909)
    n, k = 2, 3
    for is_complex in (False, True):
        raw = rng.normal(size=(n + k, n + k))
        if is_complex:
            raw = raw + 1j * rng.normal(size=(n + k, n + k))
        full = raw @ raw.conj().T + 6.0 * np.eye(n + k)
        l_np = np.linalg.cholesky(full[:n, :n])
        b_np = full[:n, n:]
        d_np = full[n:, n:]
        v_raw = rng.normal(size=(k, k))
        if is_complex:
            v_raw = v_raw + 1j * rng.normal(size=(k, k))
        v_np = 0.5 * (v_raw + v_raw.conj().T)
        w_np = rng.normal(size=(n + k, n + k))

        if autodiff_backend.name == "jax":
            l_j = jnp.asarray(l_np)
            b_j = jnp.asarray(b_np)
            a_j = l_j @ l_j.conj().T
            w_j = jnp.asarray(w_np)
            d_j = jnp.asarray(d_np)
            v_j = jnp.asarray(v_np)

            def _app_loss(d_arg):
                out, _ = cholesky_append(l_j, b_j, d_arg)
                return jnp.sum(w_j * jnp.real(out) + 0.5 * jnp.abs(out) ** 2)

            def _ref_loss(d_arg):
                mat = jnp.block([[a_j, b_j], [b_j.conj().T, d_arg]])
                out = jnp.linalg.cholesky(mat)
                return jnp.sum(w_j * jnp.real(out) + 0.5 * jnp.abs(out) ** 2)

            _, hvp_got = jax.jit(lambda: jax.jvp(jax.grad(_app_loss), (d_j,), (v_j,)))()
            _, hvp_ref = jax.jit(lambda: jax.jvp(jax.grad(_ref_loss), (d_j,), (v_j,)))()
            np.testing.assert_allclose(
                to_host_array(hvp_got), to_host_array(hvp_ref), rtol=1e-10, atol=1e-10
            )
        elif not is_complex:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np)
                b_t = torch.tensor(b_np)
                a_t = l_t @ l_t.T
                w_t = torch.tensor(w_np)
                v_t = torch.tensor(v_np)

                d1 = torch.tensor(d_np, requires_grad=True)
                out1, _ = cholesky_append(l_t, b_t, d1)
                loss1 = (w_t * out1 + 0.5 * out1 * out1).sum()
                (g1,) = torch.autograd.grad(loss1, d1, create_graph=True)
                (hvp1,) = torch.autograd.grad((g1 * v_t).sum(), d1)

                d2 = torch.tensor(d_np, requires_grad=True)
                mat2 = torch.cat(
                    [torch.cat([a_t, b_t], dim=1), torch.cat([b_t.T, d2], dim=1)], dim=0
                )
                out2 = torch.linalg.cholesky(mat2)
                loss2 = (w_t * out2 + 0.5 * out2 * out2).sum()
                (g2,) = torch.autograd.grad(loss2, d2, create_graph=True)
                (hvp2,) = torch.autograd.grad((g2 * v_t).sum(), d2)
                torch.testing.assert_close(hvp1, hvp2, rtol=1e-10, atol=1e-10)


def test_append_cholesky_jvp_fractional_scale_near_fmax(autodiff_backend):
    """D = (7/32)^2, dD = 0.375 * fmax must give exact (6/7) * fmax without overflow."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        d_val = dtype((7.0 / 32.0) ** 2)
        dd_val = dtype(0.375 * fmax)
        expected = dtype((6.0 / 7.0) * fmax)
        if autodiff_backend.name == "jax":
            l_j = jnp.ones((1, 1), dtype=dtype)
            b_j = jnp.zeros((1, 1), dtype=dtype)
            d_j = jnp.array([[d_val]], dtype=dtype)
            dd_j = jnp.array([[dd_val]], dtype=dtype)
            val, tan = jax.jit(
                lambda: jax.jvp(
                    lambda d_arg: cholesky_append(l_j, b_j, d_arg)[0],
                    (d_j,),
                    (dd_j,),
                )
            )()
            assert np.all(np.isfinite(to_host_array(val)))
            assert np.all(np.isfinite(to_host_array(tan)))
            np.testing.assert_allclose(to_host_array(tan)[1, 1], expected, rtol=1e-6)
        else:
            torch = pytest.importorskip("torch")
            tdtype = torch.float32 if dtype is np.float32 else torch.float64
            with stx.use_backend("torch"):
                l_t = torch.ones((1, 1), dtype=tdtype)
                b_t = torch.zeros((1, 1), dtype=tdtype)
                d_t = torch.tensor([[float(d_val)]], dtype=tdtype)
                dd_t = torch.tensor([[float(dd_val)]], dtype=tdtype)
                val, tan = torch.func.jvp(
                    lambda d_arg: cholesky_append(l_t, b_t, d_arg)[0],
                    (d_t,),
                    (dd_t,),
                )
                assert torch.isfinite(val).all() and torch.isfinite(tan).all()
                np.testing.assert_allclose(tan[1, 1].item(), expected, rtol=1e-6)


def test_append_cholesky_vjp_tiny_seed_small_d(autodiff_backend):
    """VJP with seed = tiny and D = 2.25 * 2^-100 (f32) / 2^-900 (f64) must not flush to zero."""
    cases = [
        (np.float32, np.float32(2.25 * (2.0**-100)), np.float32(1.5 * (2.0**-50))),
        (np.float64, np.float64(2.25 * (2.0**-900)), np.float64(1.5 * (2.0**-450))),
    ]
    for dtype, d_val, root_val in cases:
        tiny = np.finfo(dtype).tiny
        expected = dtype(tiny / (2.0 * root_val))
        cot_np = np.zeros((2, 2), dtype=dtype)
        cot_np[1, 1] = tiny
        if autodiff_backend.name == "jax":
            l_j = jnp.ones((1, 1), dtype=dtype)
            b_j = jnp.zeros((1, 1), dtype=dtype)

            def _vjp_fn(d_arg):
                _, vjp_fun = jax.vjp(lambda x: cholesky_append(l_j, b_j, x)[0], d_arg)
                return vjp_fun(jnp.asarray(cot_np))[0]

            cot_d = jax.jit(_vjp_fn)(jnp.array([[d_val]], dtype=dtype))
            assert np.all(np.isfinite(to_host_array(cot_d)))
            np.testing.assert_allclose(to_host_array(cot_d)[0, 0], expected, rtol=1e-6, atol=0.0)
        else:
            torch = pytest.importorskip("torch")
            tdtype = torch.float32 if dtype is np.float32 else torch.float64
            with stx.use_backend("torch"):
                l_t = torch.ones((1, 1), dtype=tdtype)
                b_t = torch.zeros((1, 1), dtype=tdtype)
                d_req = torch.tensor([[float(d_val)]], dtype=tdtype, requires_grad=True)
                out_t, code_t = cholesky_append(l_t, b_t, d_req)
                assert int(code_t) == 0
                (cot_d_t,) = torch.autograd.grad(
                    out_t, d_req, grad_outputs=torch.tensor(cot_np, dtype=tdtype)
                )
                assert torch.isfinite(cot_d_t).all()
                np.testing.assert_allclose(cot_d_t[0, 0].item(), expected, rtol=1e-6, atol=0.0)


def test_append_cholesky_offdiag_near_fmax_and_tiny_jvp_vjp(autodiff_backend):
    """Off-diagonal near-fmax JVP/VJP and 2*tiny JVP must cancel pivot ratios cleanly."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        tiny = float(np.finfo(dtype).tiny)
        m_val = dtype(0.375 * fmax)
        l_np = np.ones((1, 1), dtype=dtype)
        b_np = np.zeros((1, 2), dtype=dtype)

        # Case 1: D = [[1, 2], [2, 8]], dD = [[0, M], [M, 0]] -> dL_S[1, 1] = -M.
        d1_np = np.array([[1.0, 2.0], [2.0, 8.0]], dtype=dtype)
        dd1_np = np.array([[0.0, m_val], [m_val, 0.0]], dtype=dtype)

        # Case 2: D = [[16, 16], [16, 17]], root cotangent diag(0, M) -> (M/2)*[[1,-1],[-1,1]].
        d2_np = np.array([[16.0, 16.0], [16.0, 17.0]], dtype=dtype)
        cot2_np = np.zeros((3, 3), dtype=dtype)
        cot2_np[2, 2] = m_val
        exp2_np = (dtype(0.5) * m_val) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=dtype)

        # Case 3: D = [[1, 0.25], [0.25, 0.125]], dD = [[0, 2*tiny], [2*tiny, 0]] -> -2*tiny.
        d3_np = np.array([[1.0, 0.25], [0.25, 0.125]], dtype=dtype)
        two_tiny = dtype(2.0 * tiny)
        dd3_np = np.array([[0.0, two_tiny], [two_tiny, 0.0]], dtype=dtype)

        if autodiff_backend.name == "jax":
            l_j = jnp.asarray(l_np)
            b_j = jnp.asarray(b_np)

            val1, tan1 = jax.jit(
                lambda: jax.jvp(
                    lambda x: cholesky_append(l_j, b_j, x)[0],
                    (jnp.asarray(d1_np),),
                    (jnp.asarray(dd1_np),),
                )
            )()
            assert np.all(np.isfinite(to_host_array(val1)))
            assert np.all(np.isfinite(to_host_array(tan1)))
            np.testing.assert_allclose(to_host_array(tan1)[2, 2], -m_val, rtol=1e-6)

            def _vjp2(d_arg):
                _, vjp_fun = jax.vjp(lambda x: cholesky_append(l_j, b_j, x)[0], d_arg)
                return vjp_fun(jnp.asarray(cot2_np))[0]

            cot_d2 = jax.jit(_vjp2)(jnp.asarray(d2_np))
            assert np.all(np.isfinite(to_host_array(cot_d2)))
            np.testing.assert_allclose(to_host_array(cot_d2), exp2_np, rtol=1e-6)

            val3, tan3 = jax.jit(
                lambda: jax.jvp(
                    lambda x: cholesky_append(l_j, b_j, x)[0],
                    (jnp.asarray(d3_np),),
                    (jnp.asarray(dd3_np),),
                )
            )()
            assert np.all(np.isfinite(to_host_array(val3)))
            assert np.all(np.isfinite(to_host_array(tan3)))
            np.testing.assert_allclose(to_host_array(tan3)[2, 2], -two_tiny, rtol=1e-6, atol=0.0)
        else:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np)
                b_t = torch.tensor(b_np)

                val1, tan1 = torch.func.jvp(
                    lambda x: cholesky_append(l_t, b_t, x)[0],
                    (torch.tensor(d1_np),),
                    (torch.tensor(dd1_np),),
                )
                assert torch.isfinite(val1).all() and torch.isfinite(tan1).all()
                np.testing.assert_allclose(tan1[2, 2].item(), -m_val, rtol=1e-6)

                d2_req = torch.tensor(d2_np, requires_grad=True)
                out2, code2 = cholesky_append(l_t, b_t, d2_req)
                assert int(code2) == 0
                (cot_d2,) = torch.autograd.grad(out2, d2_req, grad_outputs=torch.tensor(cot2_np))
                assert torch.isfinite(cot_d2).all()
                np.testing.assert_allclose(to_host_array(cot_d2), exp2_np, rtol=1e-6)

                val3, tan3 = torch.func.jvp(
                    lambda x: cholesky_append(l_t, b_t, x)[0],
                    (torch.tensor(d3_np),),
                    (torch.tensor(dd3_np),),
                )
                assert torch.isfinite(val3).all() and torch.isfinite(tan3).all()
                np.testing.assert_allclose(tan3[2, 2].item(), -two_tiny, rtol=1e-6, atol=0.0)


def test_append_cholesky_r6_factor2_and_upper_triangle_jvp_vjp(autodiff_backend):
    """Verify all 5 R6 controls (C1-C3 factor-of-2 & O1-O2 upper-triangle K^H) across f32/f64."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        tiny = float(np.finfo(dtype).tiny)
        l_np = np.ones((1, 1), dtype=dtype)
        b_np = np.zeros((1, 2), dtype=dtype)

        # C1: D = [[1, 1], [1, 5]] / 16, dD = diag(0.375 * F, 0) -> F * [[0.75, 0], [-0.75, 0.375]].
        d_c1 = np.array([[1.0, 1.0], [1.0, 5.0]], dtype=dtype) / dtype(16.0)
        dd_c1 = np.diag([dtype(0.375 * fmax), dtype(0.0)])
        exp_c1 = np.array(
            [[dtype(0.75 * fmax), dtype(0.0)], [dtype(-0.75 * fmax), dtype(0.375 * fmax)]],
            dtype=dtype,
        )

        # C2: D = I_2, root cotangent G[1, 0] = 0.75 * F -> symmetric 0.375 * F off-diagonal.
        d_c2 = np.eye(2, dtype=dtype)
        cot_c2 = np.zeros((3, 3), dtype=dtype)
        cot_c2[2, 1] = dtype(0.75 * fmax)
        exp_c2 = np.array(
            [[dtype(0.0), dtype(0.375 * fmax)], [dtype(0.375 * fmax), dtype(0.0)]], dtype=dtype
        )

        # C3: D = 4 * I_2, symmetric dD off-diagonal = 2 * tiny -> tiny at [1, 0].
        d_c3 = dtype(4.0) * np.eye(2, dtype=dtype)
        dd_c3 = np.array([[0.0, 2.0 * tiny], [2.0 * tiny, 0.0]], dtype=dtype)
        exp_c3 = dtype(tiny)

        # O1: D = [[1, 8], [8, 320]], dD01 = 4*tiny (and 8*tiny, 16*tiny) -> -dD01 / 2 at [1, 1].
        d_o1 = np.array([[1.0, 8.0], [8.0, 320.0]], dtype=dtype)
        o1_cases = [(dtype(mult * tiny), dtype(-0.5 * mult * tiny)) for mult in (4.0, 8.0, 16.0)]

        # O2: D = [[1, 1/32], [1/32, 5/1024]], dD01 = 0.375 * fmax -> -0.1875 * fmax at [1, 1].
        d_o2 = np.array([[1.0, 1.0 / 32.0], [1.0 / 32.0, 5.0 / 1024.0]], dtype=dtype)
        dd_o2 = np.array([[0.0, 0.375 * fmax], [0.375 * fmax, 0.0]], dtype=dtype)
        exp_o2 = dtype(-0.1875 * fmax)

        if autodiff_backend.name == "jax":
            l_j = jnp.asarray(l_np)
            b_j = jnp.asarray(b_np)

            def _jvp(d_arg, dd_arg):
                return jax.jit(
                    lambda: jax.jvp(
                        lambda x: cholesky_append(l_j, b_j, x)[0],
                        (jnp.asarray(d_arg),),
                        (jnp.asarray(dd_arg),),
                    )
                )()

            val_c1, tan_c1 = _jvp(d_c1, dd_c1)
            assert np.all(np.isfinite(to_host_array(val_c1)))
            assert np.all(np.isfinite(to_host_array(tan_c1)))
            np.testing.assert_allclose(to_host_array(tan_c1)[1:, 1:], exp_c1, rtol=1e-6)

            def _vjp_c2(d_arg):
                _, vjp_fun = jax.vjp(lambda x: cholesky_append(l_j, b_j, x)[0], d_arg)
                return vjp_fun(jnp.asarray(cot_c2))[0]

            cot_got = jax.jit(_vjp_c2)(jnp.asarray(d_c2))
            assert np.all(np.isfinite(to_host_array(cot_got)))
            np.testing.assert_allclose(to_host_array(cot_got), exp_c2, rtol=1e-6)

            _, tan_c3 = _jvp(d_c3, dd_c3)
            assert np.all(np.isfinite(to_host_array(tan_c3)))
            np.testing.assert_allclose(to_host_array(tan_c3)[2, 1], exp_c3, rtol=1e-6, atol=0.0)

            for dd01, exp_o1 in o1_cases:
                dd_o1 = np.array([[0.0, dd01], [dd01, 0.0]], dtype=dtype)
                _, tan_o1 = _jvp(d_o1, dd_o1)
                assert np.all(np.isfinite(to_host_array(tan_o1)))
                np.testing.assert_allclose(to_host_array(tan_o1)[2, 2], exp_o1, rtol=1e-6, atol=0.0)

            _, tan_o2 = _jvp(d_o2, dd_o2)
            assert np.all(np.isfinite(to_host_array(tan_o2)))
            np.testing.assert_allclose(to_host_array(tan_o2)[2, 2], exp_o2, rtol=1e-6)
        else:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np)
                b_t = torch.tensor(b_np)

                val_c1, tan_c1 = torch.func.jvp(
                    lambda x: cholesky_append(l_t, b_t, x)[0],
                    (torch.tensor(d_c1),),
                    (torch.tensor(dd_c1),),
                )
                assert torch.isfinite(val_c1).all() and torch.isfinite(tan_c1).all()
                np.testing.assert_allclose(to_host_array(tan_c1)[1:, 1:], exp_c1, rtol=1e-6)

                d_c2_req = torch.tensor(d_c2, requires_grad=True)
                out_c2, code_c2 = cholesky_append(l_t, b_t, d_c2_req)
                assert int(code_c2) == 0
                (cot_got,) = torch.autograd.grad(
                    out_c2, d_c2_req, grad_outputs=torch.tensor(cot_c2)
                )
                assert torch.isfinite(cot_got).all()
                np.testing.assert_allclose(to_host_array(cot_got), exp_c2, rtol=1e-6)

                _, tan_c3 = torch.func.jvp(
                    lambda x: cholesky_append(l_t, b_t, x)[0],
                    (torch.tensor(d_c3),),
                    (torch.tensor(dd_c3),),
                )
                assert torch.isfinite(tan_c3).all()
                np.testing.assert_allclose(tan_c3[2, 1].item(), exp_c3, rtol=1e-6, atol=0.0)

                for dd01, exp_o1 in o1_cases:
                    dd_o1 = np.array([[0.0, dd01], [dd01, 0.0]], dtype=dtype)
                    _, tan_o1 = torch.func.jvp(
                        lambda x: cholesky_append(l_t, b_t, x)[0],
                        (torch.tensor(d_o1),),
                        (torch.tensor(dd_o1),),
                    )
                    assert torch.isfinite(tan_o1).all()
                    np.testing.assert_allclose(tan_o1[2, 2].item(), exp_o1, rtol=1e-6, atol=0.0)

                _, tan_o2 = torch.func.jvp(
                    lambda x: cholesky_append(l_t, b_t, x)[0],
                    (torch.tensor(d_o2),),
                    (torch.tensor(dd_o2),),
                )
                assert torch.isfinite(tan_o2).all()
                np.testing.assert_allclose(tan_o2[2, 2].item(), exp_o2, rtol=1e-6)


def test_append_cholesky_r7_associativity_and_k3_mirror(autodiff_backend):
    """Verify R7/R8 k>=2 S_diag JVP/VJP, k=3 Z_2 mirror & non-poisoning, and k=4 triu guard."""
    for dtype in (np.float32, np.float64):
        fmax = float(np.finfo(dtype).max)
        tiny = float(np.finfo(dtype).tiny)
        m_val = dtype(0.375 * fmax)
        l_np = np.ones((1, 1), dtype=dtype)
        b2_np = np.zeros((1, 2), dtype=dtype)
        b3_np = np.zeros((1, 3), dtype=dtype)
        b4_np = np.zeros((1, 4), dtype=dtype)

        # 1. R8 k=2 JVP & VJP controls (O1 at M/8 & tiny, tiny-scale, Opus D=[[16,64],[64,272]]).
        d_o1 = np.array([[1.0, 8.0], [8.0, 320.0]], dtype=dtype)
        cot_o1 = np.zeros((3, 3), dtype=dtype)
        cot_o1[2, 2] = dtype(0.125) * m_val
        exp_o1_00 = dtype(0.25) * m_val
        dd_o1_jvp = np.diag([dtype((3.0 / 16.0) * fmax), dtype(0.0)])
        exp_o1_jvp = np.array(
            [
                [dtype((3.0 / 32.0) * fmax), dtype(0.0)],
                [dtype(-0.75 * fmax), dtype(0.375 * fmax)],
            ],
            dtype=dtype,
        )
        cot_o1_tiny = np.zeros((3, 3), dtype=dtype)
        cot_o1_tiny[1, 1] = dtype(2.0 * tiny)

        d_t2 = np.array([[8.0, 2.0], [2.0, 1.0]], dtype=dtype) / dtype(512.0)
        dd_t2 = np.diag([dtype(2.0 * tiny), dtype(0.0)])
        exp_t2_row1 = np.array([dtype(-2.0 * tiny), dtype(2.0 * tiny)], dtype=dtype)

        d_op2 = np.array([[16.0, 64.0], [64.0, 272.0]], dtype=dtype)
        dd_op2 = np.diag([m_val, dtype(0.0)])
        exp_op2 = np.array([[0.125, 0.0], [-0.5, 2.0]], dtype=dtype) * m_val

        # 2. Padded O2 & diag(1, 1/256, 1) with symmetric dD01 = M -> finite (no Inf*0 NaN).
        d_pad_o2 = np.array(
            [
                [1.0, 1.0 / 32.0, 0.0],
                [1.0 / 32.0, 5.0 / 1024.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=dtype,
        )
        d_pad_diag = np.diag([dtype(1.0), dtype(1.0 / 256.0), dtype(1.0)])
        dd_pad = np.zeros((3, 3), dtype=dtype)
        dd_pad[0, 1] = dd_pad[1, 0] = m_val

        # 3. D = [[1, 0, 8], [0, 256, 0], [8, 0, 320]]:
        #    G[2, 1] = M VJP (-M/4), dD01 = 4*tiny JVP (-2*tiny), and dD01 = M non-poisoning.
        d_k3 = np.array([[1.0, 0.0, 8.0], [0.0, 256.0, 0.0], [8.0, 0.0, 320.0]], dtype=dtype)
        cot_k3 = np.zeros((4, 4), dtype=dtype)
        cot_k3[3, 2] = m_val
        exp_k3_vjp = dtype(-0.25) * m_val
        dd_k3_tiny = np.zeros((3, 3), dtype=dtype)
        dd_k3_tiny[0, 1] = dd_k3_tiny[1, 0] = dtype(4.0 * tiny)
        exp_k3_tiny = dtype(-2.0 * tiny)

        # 4. Opus P1 & P2.
        d_p1 = np.array(
            [[1.0, 0.0, 1.0 / 16.0], [0.0, 1.0 / 16.0, 0.0], [1.0 / 16.0, 0.0, 1.0 / 128.0]],
            dtype=dtype,
        )
        dd_p1 = np.zeros((3, 3), dtype=dtype)
        dd_p1[0, 1] = dd_p1[1, 0] = m_val
        exp_p1 = dtype(-0.09375 * fmax)

        d_p2 = np.array([[1.0, 0.0, 4.0], [0.0, 16.0, 0.0], [4.0, 0.0, 32.0]], dtype=dtype)
        dd_p2 = np.zeros((3, 3), dtype=dtype)
        dd_p2[0, 1] = dd_p2[1, 0] = dtype(2.0 * tiny)
        exp_p2 = dtype(-2.0 * tiny)

        # 5. Opus R8 k=4: D = I_4 with D[0,2]=D[2,0]=4, D[2,2]=32; dD02=dD20=M -> col 1 exact 0.
        d_k4 = np.eye(4, dtype=dtype)
        d_k4[0, 2] = d_k4[2, 0] = dtype(4.0)
        d_k4[2, 2] = dtype(32.0)
        dd_k4 = np.zeros((4, 4), dtype=dtype)
        dd_k4[0, 2] = dd_k4[2, 0] = m_val

        if autodiff_backend.name == "jax":
            l_j = jnp.asarray(l_np)
            b2_j = jnp.asarray(b2_np)
            b3_j = jnp.asarray(b3_np)
            b4_j = jnp.asarray(b4_np)

            def _jvp2(d_arg, dd_arg):
                return jax.jit(
                    lambda: jax.jvp(
                        lambda y: cholesky_append(l_j, b2_j, y)[0],
                        (jnp.asarray(d_arg),),
                        (jnp.asarray(dd_arg),),
                    )
                )()

            def _vjp2(d_arg, cot_arg):
                return jax.jit(
                    lambda x: jax.vjp(lambda y: cholesky_append(l_j, b2_j, y)[0], x)[1](
                        jnp.asarray(cot_arg)
                    )[0]
                )(jnp.asarray(d_arg))

            def _vjp3(d_arg, cot_arg):
                return jax.jit(
                    lambda x: jax.vjp(lambda y: cholesky_append(l_j, b3_j, y)[0], x)[1](
                        jnp.asarray(cot_arg)
                    )[0]
                )(jnp.asarray(d_arg))

            def _jvp3(d_arg, dd_arg):
                return jax.jit(
                    lambda: jax.jvp(
                        lambda y: cholesky_append(l_j, b3_j, y)[0],
                        (jnp.asarray(d_arg),),
                        (jnp.asarray(dd_arg),),
                    )
                )()

            def _jvp4(d_arg, dd_arg):
                return jax.jit(
                    lambda: jax.jvp(
                        lambda y: cholesky_append(l_j, b4_j, y)[0],
                        (jnp.asarray(d_arg),),
                        (jnp.asarray(dd_arg),),
                    )
                )()

            cot_o1_got = _vjp2(d_o1, cot_o1)
            assert np.all(np.isfinite(to_host_array(cot_o1_got)))
            np.testing.assert_allclose(to_host_array(cot_o1_got)[0, 0], exp_o1_00, rtol=1e-6)

            _, tan_o1 = _jvp2(d_o1, dd_o1_jvp)
            assert np.all(np.isfinite(to_host_array(tan_o1)))
            np.testing.assert_allclose(to_host_array(tan_o1)[1:, 1:], exp_o1_jvp, rtol=1e-6)

            cot_o1_t = _vjp2(d_o1, cot_o1_tiny)
            assert np.all(np.isfinite(to_host_array(cot_o1_t)))
            np.testing.assert_allclose(to_host_array(cot_o1_t)[0, 0], tiny, rtol=1e-6, atol=0.0)

            _, tan_t2 = _jvp2(d_t2, dd_t2)
            assert np.all(np.isfinite(to_host_array(tan_t2)))
            np.testing.assert_allclose(
                to_host_array(tan_t2)[2, 1:], exp_t2_row1, rtol=1e-6, atol=0.0
            )

            _, tan_op2 = _jvp2(d_op2, dd_op2)
            assert np.all(np.isfinite(to_host_array(tan_op2)))
            np.testing.assert_allclose(to_host_array(tan_op2)[1:, 1:], exp_op2, rtol=1e-6)

            for d_pad in (d_pad_o2, d_pad_diag):
                val_p, tan_p = _jvp3(d_pad, dd_pad)
                assert np.all(np.isfinite(to_host_array(val_p)))
                assert np.all(np.isfinite(to_host_array(tan_p)))

            # Critic R8 k=3 non-poisoning: dL_S[1, 1] (index [2, 2]) must stay exact 0.
            _, tan_k3_poison = _jvp3(d_k3, dd_pad)
            np.testing.assert_allclose(to_host_array(tan_k3_poison)[2, 2], 0.0, atol=0.0)

            cot_k3_got = _vjp3(d_k3, cot_k3)
            np.testing.assert_allclose(to_host_array(cot_k3_got)[0, 1], exp_k3_vjp, rtol=1e-6)
            cot_k3_safe = _vjp3(d_k3, dtype(0.125) * cot_k3)
            assert np.all(np.isfinite(to_host_array(cot_k3_safe)))
            np.testing.assert_allclose(
                to_host_array(cot_k3_safe)[0, 1], dtype(0.125) * exp_k3_vjp, rtol=1e-6
            )

            _, tan_k3_tiny = _jvp3(d_k3, dd_k3_tiny)
            assert np.all(np.isfinite(to_host_array(tan_k3_tiny)))
            np.testing.assert_allclose(
                to_host_array(tan_k3_tiny)[3, 2], exp_k3_tiny, rtol=1e-6, atol=0.0
            )

            _, tan_p1 = _jvp3(d_p1, dd_p1)
            assert np.all(np.isfinite(to_host_array(tan_p1)))
            np.testing.assert_allclose(to_host_array(tan_p1)[3, 2], exp_p1, rtol=1e-6)

            _, tan_p2 = _jvp3(d_p2, dd_p2)
            assert np.all(np.isfinite(to_host_array(tan_p2)))
            np.testing.assert_allclose(to_host_array(tan_p2)[3, 2], exp_p2, rtol=1e-6, atol=0.0)

            _, tan_k4 = _jvp4(d_k4, dd_k4)
            tan_k4_ls = to_host_array(tan_k4)[1:, 1:]
            np.testing.assert_allclose(tan_k4_ls[1:, 1], np.zeros(3, dtype=dtype), atol=0.0)
        else:
            torch = pytest.importorskip("torch")
            with stx.use_backend("torch"):
                l_t = torch.tensor(l_np)
                b2_t = torch.tensor(b2_np)
                b3_t = torch.tensor(b3_np)
                b4_t = torch.tensor(b4_np)

                _, tan_o1 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b2_t, y)[0],
                    (torch.tensor(d_o1),),
                    (torch.tensor(dd_o1_jvp),),
                )
                assert torch.isfinite(tan_o1).all()
                np.testing.assert_allclose(to_host_array(tan_o1)[1:, 1:], exp_o1_jvp, rtol=1e-6)

                d_o1_req = torch.tensor(d_o1, requires_grad=True)
                out_o1, code_o1 = cholesky_append(l_t, b2_t, d_o1_req)
                assert int(code_o1) == 0
                (cot_o1_got,) = torch.autograd.grad(
                    out_o1, d_o1_req, grad_outputs=torch.tensor(cot_o1), retain_graph=True
                )
                assert torch.isfinite(cot_o1_got).all()
                np.testing.assert_allclose(cot_o1_got[0, 0].item(), exp_o1_00, rtol=1e-6)
                (cot_o1_t,) = torch.autograd.grad(
                    out_o1, d_o1_req, grad_outputs=torch.tensor(cot_o1_tiny)
                )
                assert torch.isfinite(cot_o1_t).all()
                np.testing.assert_allclose(cot_o1_t[0, 0].item(), tiny, rtol=1e-6, atol=0.0)

                _, tan_t2 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b2_t, y)[0],
                    (torch.tensor(d_t2),),
                    (torch.tensor(dd_t2),),
                )
                assert torch.isfinite(tan_t2).all()
                np.testing.assert_allclose(
                    to_host_array(tan_t2)[2, 1:], exp_t2_row1, rtol=1e-6, atol=0.0
                )

                _, tan_op2 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b2_t, y)[0],
                    (torch.tensor(d_op2),),
                    (torch.tensor(dd_op2),),
                )
                assert torch.isfinite(tan_op2).all()
                np.testing.assert_allclose(to_host_array(tan_op2)[1:, 1:], exp_op2, rtol=1e-6)

                for d_pad in (d_pad_o2, d_pad_diag):
                    val_p, tan_p = torch.func.jvp(
                        lambda y: cholesky_append(l_t, b3_t, y)[0],
                        (torch.tensor(d_pad),),
                        (torch.tensor(dd_pad),),
                    )
                    assert torch.isfinite(val_p).all() and torch.isfinite(tan_p).all()

                _, tan_k3_poison = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b3_t, y)[0],
                    (torch.tensor(d_k3),),
                    (torch.tensor(dd_pad),),
                )
                np.testing.assert_allclose(tan_k3_poison[2, 2].item(), 0.0, atol=0.0)

                d_k3_req = torch.tensor(d_k3, requires_grad=True)
                out_k3, code_k3 = cholesky_append(l_t, b3_t, d_k3_req)
                assert int(code_k3) == 0
                (cot_k3_got,) = torch.autograd.grad(
                    out_k3, d_k3_req, grad_outputs=torch.tensor(cot_k3)
                )
                np.testing.assert_allclose(cot_k3_got[0, 1].item(), exp_k3_vjp, rtol=1e-6)
                d_k3_req2 = torch.tensor(d_k3, requires_grad=True)
                out_k3_2, code_k3_2 = cholesky_append(l_t, b3_t, d_k3_req2)
                assert int(code_k3_2) == 0
                (cot_k3_safe,) = torch.autograd.grad(
                    out_k3_2, d_k3_req2, grad_outputs=torch.tensor(dtype(0.125) * cot_k3)
                )
                assert torch.isfinite(cot_k3_safe).all()
                np.testing.assert_allclose(
                    cot_k3_safe[0, 1].item(), dtype(0.125) * exp_k3_vjp, rtol=1e-6
                )

                _, tan_k3_tiny = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b3_t, y)[0],
                    (torch.tensor(d_k3),),
                    (torch.tensor(dd_k3_tiny),),
                )
                assert torch.isfinite(tan_k3_tiny).all()
                np.testing.assert_allclose(
                    tan_k3_tiny[3, 2].item(), exp_k3_tiny, rtol=1e-6, atol=0.0
                )

                _, tan_p1 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b3_t, y)[0],
                    (torch.tensor(d_p1),),
                    (torch.tensor(dd_p1),),
                )
                assert torch.isfinite(tan_p1).all()
                np.testing.assert_allclose(tan_p1[3, 2].item(), exp_p1, rtol=1e-6)

                _, tan_p2 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b3_t, y)[0],
                    (torch.tensor(d_p2),),
                    (torch.tensor(dd_p2),),
                )
                assert torch.isfinite(tan_p2).all()
                np.testing.assert_allclose(tan_p2[3, 2].item(), exp_p2, rtol=1e-6, atol=0.0)

                _, tan_k4 = torch.func.jvp(
                    lambda y: cholesky_append(l_t, b4_t, y)[0],
                    (torch.tensor(d_k4),),
                    (torch.tensor(dd_k4),),
                )
                tan_k4_ls = to_host_array(tan_k4)[1:, 1:]
                np.testing.assert_allclose(tan_k4_ls[1:, 1], np.zeros(3, dtype=dtype), atol=0.0)
