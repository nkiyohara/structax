"""Whitened precision forms and QR alternatives to normal equations."""

import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.families.block_banded import block_tridiagonal
from structax.families.low_rank.lowrank import lstsq_ridge
from structax.generic.factorizations import normal_equations

pytestmark = pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)


def _prior(convert, kind, first):
    second = np.array([[1.6, 0.2], [0.2, 1.4]])
    if kind == "kron":
        return stx.kron(
            stx.dense(convert(first), stx.positive_definite),
            stx.dense(convert(second), stx.positive_definite),
        ), np.kron(first, second)
    off = np.array([[0.0, 0.0], [0.0, 0.1]])
    return block_tridiagonal(
        convert(np.stack((first, second))), convert(off[None]), stx.positive_definite, upper=None
    ), np.block([[first, off], [off, second]])


@pytest.mark.parametrize("kind", ["kron", "block"])
def test_whiten_precision(backend, kind):
    convert = backend.array
    prior, matrix = _prior(convert, kind, np.array([[2.0, 0.3], [0.3, 1.5]]))
    g = np.eye(4) + 0.2 * np.ones((4, 4))
    coefficient = stx.inv(prior) + stx.dense(convert(g), stx.positive_definite)
    b = np.arange(1.0, 5.0)
    query = stx.solve(coefficient, convert(b)), stx.logdet(coefficient)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    text = plan.explain()
    assert "whiten_precision" in text, text
    assert "materialize_dense" not in text
    assert "precision_entries" not in text
    fit, logdet = plan.results(query)
    assert fit.ok
    assert logdet.ok
    reference = np.linalg.inv(matrix) + g
    np.testing.assert_allclose(to_host_array(fit.value), np.linalg.solve(reference, b), rtol=1e-12)
    np.testing.assert_allclose(
        to_host_array(logdet.value), np.linalg.slogdet(reference)[1], rtol=1e-12
    )


@pytest.mark.parametrize("kind", ["kron", "block"])
@pytest.mark.parametrize(
    "bad", [[[0.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, 1.0]], [[1.0, 0.7], [0.0, 1.0]]]
)
def test_false_prior_promise(backend, kind, bad):
    prior, _ = _prior(backend.array, kind, np.array(bad))
    # A large positive update can hide an indefinite inverse in the sum.
    g = stx.dense(backend.array(5 * np.eye(4)), stx.positive_definite)
    a = stx.inv(prior) + g
    results = stx.results((stx.solve(a, backend.array(np.ones(4))), stx.logdet(a)))
    for result in results:
        assert result.status != stx.Status.OK


@pytest.mark.parametrize("inverse", [False, True])
def test_pencil_uses_metric_root(backend, inverse):
    convert = backend.array
    d = np.array([1.0, 2.0, 3.0])
    metric = stx.diag(convert(d), stx.positive_definite)
    if inverse:
        metric = stx.inv(metric)
        d = 1 / d
    b = np.array([[2.0, 0.1j, 0.0], [-0.1j, 1.0, 0.3], [0.0, 0.3, 1.2]])
    update = stx.dense(convert(b), stx.positive_definite)
    a = stx.kron(metric, metric) + stx.kron(update, update)
    query = stx.solve(a, convert(np.arange(9.0)))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "pencil" in plan.explain()
    assert "materialize_dense" not in plan.explain()
    assert "cholesky" not in {step.op for step in plan._program.body}
    result = plan.results(query)
    assert result.ok
    reference = np.diag(np.kron(d, d)) + np.kron(b, b)
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.solve(reference, np.arange(9.0)), atol=2e-12
    )


def _design():
    rng = np.random.default_rng(73)
    q = np.linalg.qr(rng.normal(size=(40, 3)))[0]
    v = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return q @ np.diag([1.0, 0.25, 2e-7]) @ v.T


def test_unsquared_ridge_route(backend):
    x = _design()
    penalty = np.full(3, 1e-10)
    design = stx.block(
        [
            [stx.dense(backend.array(x), stx.properties.full_column_rank)],
            [stx.diag(backend.array(penalty))],
        ]
    )
    exact = np.array([2.0, -3.0, 1.0])
    rhs = np.vstack((x, np.diag(penalty))) @ exact
    query = stx.lstsq(design, backend.array(rhs))
    default = stx.plan(query, limits=stx.Limits(stability="any", max_dense_entries=9))
    limits = stx.Limits(stability="unsquared", max_dense_entries=9)
    stable = stx.plan(query, limits=limits)
    with pytest.raises(stx.PlanningError):
        stx.plan(query, rules=stx.api.default_rules.without("stacked_qr_ridge"), limits=limits)
    assert lstsq_ridge.squares_condition
    assert "lstsq_ridge" in default.explain()
    assert "lstsq_ridge" not in stable.explain()
    assert "stacked_qr_ridge" in stable.explain()
    normal = default.results(query)
    qr = stable.results(query)
    assert normal.ok
    assert qr.ok
    error = np.linalg.norm(to_host_array(qr.value) - exact)
    assert error < 1e-8
    assert np.linalg.norm(to_host_array(normal.value) - exact) > 1000 * error


def test_rank_deficient_ridge(backend):
    x = _design()
    x[:, 2] = x[:, 1]
    design = stx.block([[stx.dense(backend.array(x))], [stx.diag(backend.array(np.zeros(3)))]])
    b = np.arange(43.0)
    query = stx.lstsq(design, backend.array(b), rtol=1e-12)
    plan = stx.plan(query, limits=stx.Limits(stability="unsquared", max_dense_entries=9))
    assert "stacked_qr_ridge" in plan.explain()
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.lstsq(x, b[:40], rcond=1e-12)[0], rtol=1e-11
    )


@pytest.mark.parametrize("penalized", [True, False])
def test_unsquared_gram_solve(backend, penalized):
    x = _design()
    design = stx.dense(backend.array(x), stx.properties.full_column_rank)
    a = design.H @ design
    if penalized:
        a = a + stx.diag(backend.array(np.full(3, 1e-18)), stx.positive_definite)
    query = stx.solve(a, backend.array(np.ones(3)))
    plan = stx.plan(query, limits=stx.Limits(stability="unsquared"))
    assert normal_equations.squares_condition
    route = "qr_lowrank_sqrt_factor" if penalized else "qr_stored_gram"
    assert route in plan.explain(), plan.explain()
    assert "normal_equations" not in plan.explain()
    assert plan.results(query).ok


def test_condition_from_design(backend):
    x = _design()
    design = stx.dense(backend.array(x))
    query = stx.linalg.cond(design.H @ design)
    plan = stx.plan(query, limits=stx.Limits(stability="unsquared"))
    assert "eigen_stored_gram" in plan.explain()
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(to_host_array(result.value), np.linalg.cond(x) ** 2, rtol=1e-8)


def test_no_identity_for_thin_update(backend):
    u = backend.array(np.arange(48.0).reshape(24, 2) / 24)
    a = stx.identity(24) + stx.low_rank(u)
    query = stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky())
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=576))
    assert {"eye", "diag"}.isdisjoint(step.op for step in plan._program.body)
    result = plan.results(query)
    assert result.ok
    root = to_host_array(result.value)
    np.testing.assert_allclose(root @ root.T, np.eye(24) + to_host_array(u @ u.T), atol=1e-13)


def test_whiten_hermitian_update(backend):
    convert = backend.array
    prior, matrix = _prior(convert, "kron", np.array([[2.0, 0.3], [0.3, 1.5]]))
    update = np.diag([-2.0, 0.5, 0.75, 1.0])
    a = stx.inv(prior) + stx.dense(convert(update), stx.hermitian)
    b = np.arange(1.0, 5.0)
    query = stx.solve(a, convert(b))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "whiten_hermitian" in plan.explain()
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.solve(np.linalg.inv(matrix) + update, b), rtol=1e-12
    )


@pytest.mark.parametrize("bad", ["skew", "indefinite"])
def test_whiten_rejects_false_sum(backend, bad):
    convert = backend.array
    prior, _ = _prior(convert, "kron", np.array([[2.0, 0.3], [0.3, 1.5]]))
    update = np.eye(4)
    if bad == "skew":
        update[0, 2] = 0.5
    else:
        update[0, 0] = -2.0
    a = stx.assume(stx.inv(prior) + stx.dense(convert(update)), stx.positive_definite)
    assert stx.results(stx.logdet(a)).status != stx.Status.OK


def _identity_prior(convert, kind, dtype):
    axis = np.eye(2, dtype=dtype)
    if kind == "dense":
        return stx.dense(convert(np.eye(4, dtype=dtype)), stx.positive_definite)
    if kind == "diagonal":
        return stx.diag(convert(np.ones(4, dtype=dtype)), stx.positive_definite)
    if kind == "kron":
        factor = stx.dense(convert(axis), stx.positive_definite)
        return stx.kron(factor, factor)
    return block_tridiagonal(
        convert(np.stack([axis, axis])),
        convert(np.zeros((1, 2, 2), dtype=dtype)),
        stx.positive_definite,
        upper=None,
    )


@pytest.mark.parametrize("kind", ["dense", "diagonal", "kron", "block"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_whitening_local_checks(backend, kind, dtype):
    prior = _identity_prior(backend.array, kind, dtype)

    def query(g):
        a = stx.assume(stx.inv(prior) + stx.dense(backend.array(g)), stx.positive_definite)
        return stx.logdet(a)

    g = np.eye(4, dtype=dtype)
    g[0, 1] = g[1, 0] = 2
    singular = query(g)
    plan = stx.plan(singular, limits=stx.Limits(max_dense_entries=0))
    assert "whiten_precision" in plan.explain()
    assert plan.results(singular).status != stx.Status.OK
    g[0, 1], g[1, 0] = 1, -1
    g[3, 3] = 2 ** (26 if dtype == np.float32 else 56)
    assert plan.results(query(g)).status == stx.Status.VIOLATED
    g[1, 0] = 1
    result = plan.results(query(g))
    assert result.ok
    expected = np.linalg.slogdet(g.astype(np.float64) + np.eye(4))[1]
    np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-6)


def test_stacked_qr_duplicate_columns(backend):
    x = np.random.default_rng(0).normal(size=(10, 2))
    x[:, 1] = x[:, 0]
    design = stx.dense(backend.array(x), stx.properties.full_column_rank)

    def query(penalty):
        d = stx.diag(backend.array(np.full(2, penalty)), stx.positive_semidefinite)
        return stx.logdet(design.H @ design + d)

    singular = query(0.0)
    plan = stx.plan(singular, limits=stx.Limits(stability="unsquared", max_dense_entries=4))
    assert "qr_lowrank_sqrt_factor" in plan.explain()
    assert plan.results(singular).status != stx.Status.OK
    penalty = 1e-20
    regularized = plan.results(query(penalty))
    assert regularized.ok
    expected = np.log(penalty) + np.log(2 * np.sum(x[:, 0] ** 2) + penalty)
    np.testing.assert_allclose(to_host_array(regularized.value), expected, atol=1e-8)


def test_stacked_ridge_derivatives(backend):
    if backend.name != "jax":
        pytest.skip("JAX transformations require the JAX backend")
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(15)
    x = jnp.asarray(rng.normal(size=(20, 13)))
    penalty = jnp.linspace(0.1, 0.5, 13)
    b = jnp.asarray(rng.normal(size=33))
    weights = jnp.asarray(rng.normal(size=13))
    limits = stx.Limits(stability="unsquared", max_dense_entries=169)

    def fit(x, d, b):
        a = stx.block([[stx.dense(x, stx.properties.full_column_rank)], [stx.diag(d)]])
        return weights @ stx.compute(stx.lstsq(a, b), limits=limits)

    def reference(x, d, b):
        design = jnp.concatenate([x, jnp.diag(d)])
        return weights @ jnp.linalg.lstsq(design, b, rcond=None)[0]

    args = (x, penalty, b)
    directions = tuple(jnp.asarray(rng.normal(size=p.shape)) for p in args)
    expected = jax.grad(reference, argnums=(0, 1, 2))(*args)
    actual = jax.grad(fit, argnums=(0, 1, 2))(*args)
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, target, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        jax.jvp(fit, args, directions), jax.jvp(reference, args, directions), rtol=1e-10, atol=1e-11
    )


@pytest.mark.parametrize(
    "dtype,swamped,resolved",
    [(np.float32, 1e-20, 1e-5), (np.float64, 1e-40, 1e-12)],
)
def test_stacked_qr_penalty_resolution(backend, dtype, swamped, resolved):
    x = np.random.default_rng(0).normal(size=(10, 2)).astype(dtype)
    x[:, 1] = x[:, 0]
    design = stx.dense(backend.array(x))

    def query(penalty):
        d = stx.diag(backend.array(np.full(2, penalty, dtype=dtype)), stx.positive_definite)
        return stx.logdet(design.H @ design + d)

    tiny = query(swamped)
    plan = stx.plan(tiny, limits=stx.Limits(stability="unsquared", max_dense_entries=4))
    assert "qr_lowrank_sqrt_factor" in plan.explain()
    assert plan.results(tiny).status == stx.Status.UNRESOLVED
    result = plan.results(query(resolved))
    assert result.ok
    expected = np.log(resolved) + np.log(2 * np.sum(x[:, 0].astype(float) ** 2) + resolved)
    np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "limits", [stx.Limits(max_dense_entries=0), stx.Limits()], ids=["zero", "default"]
)
def test_whitening_rotated_null(backend, dtype, limits):
    rng = np.random.default_rng(7)
    z = rng.normal(size=(4, 4))
    k = z @ z.T + 4 * np.eye(4)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    m = q @ np.diag([0.0, 1, 2, 3]) @ q.T
    m = (m + m.T) / 2
    g = m - np.diag(1 / np.diag(k))
    g = (g + g.T) / 2
    prior = stx.diag(backend.array(np.diag(k).astype(dtype)), stx.positive_definite)

    def query(update):
        a = stx.inv(prior) + stx.dense(backend.array(update.astype(dtype)))
        return stx.logdet(stx.assume(a, stx.positive_definite))

    singular = query(g)
    plan = stx.plan(singular, limits=limits)
    assert "whiten_precision" in plan.explain()
    assert plan.results(singular).status != stx.Status.OK
    result = plan.results(query(g + np.eye(4)))
    assert result.ok
    np.testing.assert_allclose(to_host_array(result.value), np.log(24), rtol=1e-6)


@pytest.mark.parametrize("dtype,small", [(np.float32, 1e-3), (np.float64, 1e-6)])
@pytest.mark.parametrize(
    "limits", [stx.Limits(max_dense_entries=0), stx.Limits()], ids=["zero", "default"]
)
def test_whitening_amplified_pivot(backend, dtype, small, limits):
    t = 1 / 16
    m = np.array([[2, 2, 0, 0], [2, 2 + t * t, t, 0], [0, t, 1, 0], [0, 0, 0, 1]], dtype=dtype)
    np.testing.assert_array_equal(m @ [1, -1, t, 0], np.zeros(4))
    prior = stx.diag(backend.array(np.ones(4, dtype=dtype)), stx.positive_definite)
    eye = np.eye(4, dtype=dtype)

    def query(matrix):
        a = stx.inv(prior) + stx.dense(backend.array(matrix - eye))
        return stx.logdet(stx.assume(a, stx.positive_definite))

    singular = query(m)
    plan = stx.plan(singular, limits=limits)
    assert "whiten_precision" in plan.explain()
    assert plan.results(singular).status != stx.Status.OK
    for shift in (1.0, small):
        shifted = m + shift * eye
        result = plan.results(query(shifted))
        assert result.ok
        expected = np.linalg.slogdet(shifted.astype(np.float64))[1]
        np.testing.assert_allclose(
            to_host_array(result.value), expected, rtol=1e-5 if dtype == np.float32 else 1e-9
        )


@pytest.mark.parametrize("dtype,small", [(np.float32, 1e-3), (np.float64, 1e-6)])
@pytest.mark.parametrize(
    "limits", [stx.Limits(max_dense_entries=0), stx.Limits()], ids=["zero", "default"]
)
@pytest.mark.parametrize("steps", [2, 3])
def test_whitening_pivot_chain(backend, dtype, small, limits, steps):
    t = 1 / 32
    n = steps + 2
    diagonal = [2, 2 + t * t] + [2] * (steps - 1) + [1]
    off = np.diag([2, t] + [1] * (steps - 1), 1)
    m = (np.diag(diagonal) + off + off.T).astype(dtype)
    null = [1, -1] + [(-1) ** j * t for j in range(steps)]
    np.testing.assert_array_equal(m @ null, np.zeros(n))
    prior = stx.diag(backend.array(np.ones(n, dtype=dtype)), stx.positive_definite)
    eye = np.eye(n, dtype=dtype)

    def query(matrix):
        a = stx.inv(prior) + stx.dense(backend.array(matrix - eye))
        return stx.logdet(stx.assume(a, stx.positive_definite))

    singular = query(m)
    plan = stx.plan(singular, limits=limits)
    assert "whiten_precision" in plan.explain()
    assert plan.results(singular).status != stx.Status.OK
    for shift in (1.0, small):
        shifted = m + shift * eye
        result = plan.results(query(shifted))
        assert result.ok
        expected = np.linalg.slogdet(shifted.astype(np.float64))[1]
        np.testing.assert_allclose(
            to_host_array(result.value), expected, rtol=1e-5 if dtype == np.float32 else 1e-9
        )


@pytest.mark.parametrize("dtype,large", [(np.float32, 1e15), (np.float64, 1e100)])
@pytest.mark.parametrize(
    "limits", [stx.Limits(max_dense_entries=0), stx.Limits()], ids=["zero", "default"]
)
def test_whitening_extreme_scales(backend, dtype, large, limits):
    d = np.array([large, 1 / large, large, 1 / large], dtype=dtype)
    g = np.array([1 / large, large, large, 1 / large], dtype=dtype)
    prior = stx.diag(backend.array(d), stx.positive_definite)
    update = stx.dense(backend.array(np.diag(g)), stx.positive_definite)
    query = stx.logdet(stx.inv(prior) + update)
    plan = stx.plan(query, limits=limits)
    assert "whiten_precision" in plan.explain()
    result = plan.results(query)
    assert result.ok
    expected = np.log(1 / d.astype(float) + g).sum()
    np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-6)
