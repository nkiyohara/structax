"""Factor modification identities, failures, costs, planner integration and AD."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, canonical_dtype
from structax.backends.factor_updates import register_factor_updates
from structax.kernels.factor_updates import cholesky_update, qr_update
from structax.operators import Banded, Factored, dense, orthonormal, triangular
from structax.rules import default_rules
from structax.rules import factor_updates as updates


@pytest.fixture
def registered_backend(backend):
    register_factor_updates(by_name(backend.name), canonical_dtype)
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
    answer = stx.compute(stx.solve(result, rhs), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(
        to_host_array(answer.value), np.linalg.solve(expected, to_host_array(rhs)), atol=1e-12
    )
    det = stx.compute(stx.logdet(result), return_result=True)
    assert det.ok
    np.testing.assert_allclose(to_host_array(det.value), np.linalg.slogdet(expected)[1], atol=1e-12)
    restored = updates.downdate_cholesky(updates.update_cholesky(lower, convert(u)), convert(u))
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
    result = updates.downdate_cholesky(lower, u)
    assert int(result.status) == status
    assert np.isnan(root_values(result)).all()
    answer = stx.compute(stx.solve(result, convert(np.ones(3))), check=False, return_result=True)
    assert int(answer.status) == status
    assert np.isnan(to_host_array(answer.value)).all()


def test_inherited_status_and_strict_tolerance(registered_backend):
    convert = registered_backend.array
    a, lower_array, u, lower = lower_case(convert)
    old = Factored(dense(convert(a)), lower @ lower.H, convert(np.array(3, dtype=np.int32)))
    result = updates.update_cholesky(old, convert(u))
    assert int(result.status) == 3
    assert np.isnan(root_values(result)).all()
    bad = updates.downdate_cholesky(
        triangular(convert(np.eye(2))), convert(np.array([1 - 1e-10, 0.0])), rtol=1e-8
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
    answer = stx.compute(stx.lstsq(result, rhs), return_result=True)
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
        factor, convert(u), weights=convert(weights), limits=stx.Limits(form=0)
    )
    assert int(result.status) == 0
    assert isinstance(result.factorization.factors[0], Banded)
    l1 = root_values(result)
    np.testing.assert_allclose(
        l1 @ l1.conj().T, lower @ lower.conj().T + (u * weights) @ u.conj().T, atol=2e-13
    )
    answer = stx.compute(
        stx.solve(result, convert(np.ones(n))), limits=stx.Limits(form=0), return_result=True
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
    with pytest.raises(stx.Unsupported, match="Limits.form"):
        updates.update_qr(old, convert(u), convert(v), limits=stx.Limits(form=0))


def test_unified_api_and_cost_limits(registered_backend):
    convert = registered_backend.array
    a, _, u, lower = lower_case(convert)
    old = Factored(dense(convert(a)), lower @ lower.H, convert(np.array(0, dtype=np.int32)))
    result = updates.update_factor(old, -0.5 * stx.low_rank(convert(u)))
    np.testing.assert_allclose(
        root_values(result) @ root_values(result).T, a - 0.5 * u @ u.T, atol=2e-13
    )
    for limits in (stx.Limits(flops=1), stx.Limits(memory=1)):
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
    plan = stx.plan(query, rules=rules, limits=stx.Limits(form=0))
    assert any(rule.name == "updated_cholesky" for rule in plan.rules_used)
    result = plan(query, return_result=True)
    assert result.ok
    assert any(i.op == "cholesky_update" for i in plan._program.body)


def test_jax_jit_vmap_and_derivatives(registered_backend):
    name = registered_backend.name
    if name != "jax":
        return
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


def test_torch_autograd(registered_backend):
    name, convert = registered_backend.name, registered_backend.array
    if name != "torch":
        return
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
    plan = stx.plan(query, rules=rules, limits=stx.Limits(form=0))
    assert any(rule.name == "updated_qr" for rule in plan.rules_used)
    result = plan(query, return_result=True)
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
    plan = stx.plan(query, rules=rules, limits=stx.Limits(form=0))
    assert any(rule.name == "banded_qr_lstsq" for rule in plan.rules_used)
    assert plan(query, return_result=True).ok


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
def test_jax_complex_and_weight_derivatives(registered_backend, complex_):
    if registered_backend.name != "jax":
        return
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


def test_banded_jax_transformations(registered_backend):
    if registered_backend.name != "jax":
        return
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
def test_qr_derivative_at_zero_residual(registered_backend, complex_, in_span):
    name, convert = registered_backend.name, registered_backend.array
    if name == "numpy":
        return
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
def test_jax_complex_and_weight_derivatives_smoke(registered_backend, complex_):
    test_jax_complex_and_weight_derivatives(registered_backend, complex_)
