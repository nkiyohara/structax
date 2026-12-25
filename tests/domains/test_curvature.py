"""Curvature builders use exact operator algebra and share work across columns."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import gammaln, polygamma
from support.arrays import assert_ok_value

import structax as stx
from structax import curvature as cx


def _check_action(operator, expected):
    query = stx.apply(operator, jnp.eye(operator.shape[1], dtype=expected.dtype))
    assert_ok_value(
        stx.results(query, limits=stx.Limits(max_dense_entries=0)),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.fixture
def factors():
    a = jnp.array([[2.0, -0.5], [-0.5, 1.5]])
    g = jnp.array([[1.0, 0.2, 0.3], [0.2, 2.0, -0.2], [0.3, -0.2, 1.5]])
    return a, g


def test_kfac_shared_eigensolve_and_logdet(factors):
    a, g = factors
    damping = 0.4
    # The undamped factor is singular, so the full shift must act on every mode.
    a = jnp.outer(a[:, 0], a[:, 0])
    h = cx.kfac(a, stx.dense(g, stx.positive_definite), damping=damping)
    expected = jnp.kron(a, g) + damping * jnp.eye(6)
    assert stx.positive_definite in h.properties
    _check_action(h, expected)
    _check_action(cx.kfac(a, g), jnp.kron(a, g))

    rhs = jnp.sin(jnp.arange(18.0).reshape(6, 3))
    queries = stx.solve(h, rhs), stx.logdet(h)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=9))
    # One eigendecomposition per axis, shared across columns and logdet.
    assert sum(i.op == "eigh" for i in plan._program.body) == 2
    solution, logdet = plan.results(queries)
    assert_ok_value(solution, jnp.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)
    assert_ok_value(logdet, jnp.linalg.slogdet(expected)[1], rtol=1e-12, atol=1e-12)


def test_kfac_sample_uses_small_positive_definite_factors(factors):
    a, g = factors
    damping = 0.4
    h = cx.kfac(
        stx.dense(a, stx.positive_definite), stx.dense(g, stx.positive_definite), damping=damping
    )
    key = jax.random.key(10)
    base_key, shift_key = jax.random.split(key)
    samples = 7
    shape = (6, samples)
    root = jnp.kron(jnp.linalg.cholesky(a), jnp.linalg.cholesky(g))
    expected = root @ jax.random.normal(base_key, shape, dtype=a.dtype)
    expected += jnp.sqrt(damping) * jax.random.normal(shift_key, shape, dtype=a.dtype)
    assert_ok_value(
        stx.results(
            stx.sample(h, key, num_samples=samples), limits=stx.Limits(max_dense_entries=9)
        ),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_factored_kfac_uses_separate_shifts(factors):
    a, g = factors
    h = cx.factored_kfac(a, g, damping_a=0.4, damping_g=0.2)
    expected = jnp.kron(a + 0.4 * jnp.eye(2), g + 0.2 * jnp.eye(3))
    _check_action(h, expected)
    _check_action(cx.factored_kfac(a, g), jnp.kron(a, g))


def test_kfac_preserves_operator_promises(factors):
    a, g = factors
    a = stx.dense(-a, stx.hermitian)
    h = stx.assume(
        cx.kfac(
            a,
            g,
            damping=0.4,
        ),
        stx.hermitian,
    )
    assert h.properties == frozenset((stx.hermitian,))
    assert h.terms[0].factors[0] is a


def test_ekfac_queries_use_supplied_basis_at_form_zero(factors):
    a, g = factors
    qa = jnp.linalg.eigh(a)[1].astype(jnp.complex128)
    qa = qa * jnp.exp(1j * jnp.array([0.2, 0.7]))
    qg = jnp.linalg.eigh(g)[1]
    scale = jnp.array([[0.0, 0.7, 1.4], [0.6, 1.8, 2.4]])
    damping = 0.4
    h = cx.ekfac(
        stx.assume(stx.dense(qa.conj().T).H, stx.properties.unitary), qg, scale, damping=damping
    )
    basis = jnp.kron(qa, qg)
    eigenvalues = scale.ravel() + damping
    expected = (basis * eigenvalues) @ basis.conj().T
    _check_action(h, expected)
    _check_action(cx.ekfac(qa, stx.orthonormal(qg), scale.ravel()), expected - damping * jnp.eye(6))

    rhs = jnp.cos(jnp.arange(18.0).reshape(6, 3)) + 1j
    key = jax.random.key(3)
    queries = stx.solve(h, rhs), stx.logdet(h), stx.diagonal(h), stx.sample(h, key, num_samples=4)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    assert plan.explain(brief=True).count("solve_diagonal") == 1
    assert not any(i.op in {"eigh", "cholesky", "lu"} for i in plan._program.body)
    solution, logdet, diagonal, sample = plan.results(queries)
    assert_ok_value(solution, jnp.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)
    assert_ok_value(logdet, jnp.log(eigenvalues).sum(), rtol=1e-12, atol=1e-12)
    assert_ok_value(diagonal, jnp.diag(expected), rtol=1e-12, atol=1e-12)
    key_real, key_imag = jax.random.split(key)
    draws = jax.random.normal(key_real, (6, 4), dtype=scale.dtype)
    draws = (draws + 1j * jax.random.normal(key_imag, draws.shape, dtype=scale.dtype)) / jnp.sqrt(2)
    assert_ok_value(
        sample, basis @ (jnp.sqrt(eigenvalues)[:, None] * draws), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_gauss_newton_dense(weighted):
    j = jnp.array([[1.0, -0.5], [-0.5, 2.0], [0.1, 0.3]]) + 0.2j
    weight = jnp.array([0.5, 1.5, 0.2]) if weighted else None
    expected = j.conj().T @ (j if weight is None else weight[:, None] * j)
    _check_action(
        cx.gauss_newton(stx.dense(j), weights=weight, damping=0.1), expected + 0.1 * jnp.eye(2)
    )


def test_gauss_newton_jacobian_and_fisher_with_cg():
    x = jnp.linspace(-0.4, 0.5, 6)
    matrix = jnp.cos(jnp.arange(24.0).reshape(4, 6))

    def coordinates(x):
        return jnp.sin(matrix @ x)

    jacobian = stx.jacobian(coordinates, x)
    j = jax.jacfwd(coordinates)(x)
    p = jax.nn.softmax(coordinates(x))
    weight = cx.softmax_jacobian(p)
    h = cx.gauss_newton(jacobian, weights=weight, damping=0.2)
    expected = j.T @ (jnp.diag(p) - jnp.outer(p, p)) @ j + 0.2 * jnp.eye(x.size)
    rhs = jnp.linspace(0.1, 0.5, x.size)
    solution = stx.results(
        stx.solve(h, rhs, method=stx.methods.CG(rtol=1e-13)), limits=stx.Limits(max_dense_entries=0)
    )
    assert_ok_value(solution, jnp.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)


def test_gauss_newton_direct_low_rank_solve():
    u = jnp.sin(jnp.arange(10.0).reshape(5, 2))
    v = jnp.cos(jnp.arange(16.0).reshape(8, 2))
    damping = 0.3
    h = cx.gauss_newton(stx.low_rank(u, v), damping=damping)
    j = u @ v.T
    expected = j.T @ j + damping * jnp.eye(8)
    rhs = jnp.linspace(0.1, 1.0, 8)
    assert_ok_value(
        stx.results(stx.solve(h, rhs), limits=stx.Limits(max_dense_entries=4)),
        jnp.linalg.solve(expected, rhs),
        rtol=1e-12,
        atol=1e-12,
    )


def test_empirical_fisher_shares_woodbury_factor_across_columns():
    grads = jnp.sin(jnp.arange(27.0).reshape(9, 3) ** 2)
    damping = 0.3
    h = cx.empirical_fisher(grads, damping=damping)
    expected = grads @ grads.T / grads.shape[1]
    _check_action(cx.empirical_fisher(grads), expected)
    expected += damping * jnp.eye(9)
    _check_action(h, expected)
    rhs = jnp.cos(jnp.arange(36.0).reshape(9, 4))
    limit = stx.Limits(max_dense_entries=grads.shape[1] ** 2)
    query = stx.solve(h, rhs)
    plan = stx.plan(query, limits=limit)
    assert "woodbury" in plan.explain(brief=True)
    assert sum(i.op == "cholesky" for i in plan._program.body) == 1
    assert_ok_value(plan.results(query), jnp.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)
    assert_ok_value(
        stx.results(stx.logdet(h), limits=limit),
        jnp.linalg.slogdet(expected)[1],
        rtol=1e-12,
        atol=1e-12,
    )


def test_softmax_jacobian_and_fisher_have_constant_null_vector():
    logits = jnp.array([0.4, -0.2, 0.7, 0.1])
    probs = jax.nn.softmax(logits)
    expected = jax.jacfwd(jax.nn.softmax)(logits)
    for h in (cx.softmax_jacobian(probs), cx.softmax_jacobian(probs).H):
        _check_action(h, expected)
        assert {stx.hermitian, stx.positive_semidefinite} <= h.properties
        assert_ok_value(
            stx.results(stx.apply(h, jnp.ones_like(probs)), limits=stx.Limits(max_dense_entries=0)),
            0.0,
            rtol=1e-12,
            atol=1e-12,
        )

    h = cx.softmax_jacobian(probs)
    rhs = logits - logits.mean()
    damped = h + 0.2 * stx.structures.identity_like(h)
    assert_ok_value(
        stx.results(stx.solve(damped, rhs), limits=stx.Limits(max_dense_entries=16)),
        jnp.linalg.solve(expected + 0.2 * jnp.eye(4), rhs),
        rtol=1e-12,
        atol=1e-12,
    )
    assert_ok_value(
        stx.results(stx.apply(stx.pinv(h, rank=3), rhs), limits=stx.Limits(max_dense_entries=16)),
        jnp.linalg.pinv(expected) @ rhs,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("builder", [cx.layer_norm_jacobian, cx.rms_norm_jacobian])
@pytest.mark.parametrize("eps", [1e-5, 0.5])
@pytest.mark.parametrize("weighted", [False, True])
def test_normalization_jacobians_match_jacfwd(builder, eps, weighted):
    x = jnp.array([-0.7, 0.2, 0.5, 1.3, -0.1])
    weight = jnp.array([0.7, 0.5, -1.0, 1.2, 0.3]) if weighted else None

    def normalize(x):
        values = x - jnp.mean(x) if builder is cx.layer_norm_jacobian else x
        normalized = values / jnp.sqrt(jnp.mean(values**2) + eps)
        return normalized if weight is None else weight * normalized

    _check_action(builder(x, eps=eps, weight=weight), jax.jacfwd(normalize)(x))


def _dirichlet_dense(alpha):
    return jnp.diag(polygamma(1, alpha)) - polygamma(1, alpha.sum())


def test_dirichlet_fisher_matches_hessian_and_uses_rank_one_updates():
    alpha = jnp.array([0.6, 1.2, 2.5, 0.9, 3.1])

    def log_normalizer(alpha):
        return gammaln(alpha).sum() - gammaln(alpha.sum())

    h = cx.dirichlet_fisher(alpha)
    expected = jax.hessian(log_normalizer)(alpha)
    _check_action(h, expected)
    _check_action(cx.dirichlet_fisher(alpha[:1]), jnp.zeros((1, 1)))
    rhs = jnp.linspace(0.1, 0.9, alpha.size)
    queries = stx.solve(h, rhs), stx.logdet(h)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=1))
    assert "woodbury" in plan.explain(brief=True)
    assert "logdet_lowrank_update" in plan.explain(brief=True)
    solve, logdet = plan.results(queries)
    assert_ok_value(solve, jnp.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)
    assert_ok_value(logdet, jnp.linalg.slogdet(expected)[1], rtol=1e-12, atol=1e-12)


def test_dirichlet_fisher_solves_and_logdets_under_jit_vmap_and_grad():
    alphas = jnp.array([[1.1, 0.9, 2.2, 1.3], [0.6, 1.7, 2.6, 0.7]])
    rhs = jnp.array([0.3, -0.2, 0.1, 0.6])

    def structured(alpha):
        h = cx.dirichlet_fisher(alpha)
        x, logdet = stx.compute(
            (stx.solve(h, rhs), stx.logdet(h)), limits=stx.Limits(max_dense_entries=1)
        )
        return x, logdet

    def dense(alpha):
        h = _dirichlet_dense(alpha)
        return jnp.linalg.solve(h, rhs), jnp.linalg.slogdet(h)[1]

    for actual, expected in zip(jax.jit(jax.vmap(structured))(alphas), jax.vmap(dense)(alphas)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def objective(function, alpha):
        step, logdet = function(alpha)
        return rhs @ step + logdet

    actual = jax.jit(jax.grad(lambda a: objective(structured, a)))(alphas[0])
    expected = jax.grad(lambda a: objective(dense, a))(alphas[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_ekfac_damping_can_be_differentiated(factors):
    a, g = factors
    qa, qg = jnp.linalg.eigh(a)[1], jnp.linalg.eigh(g)[1]
    scale = jnp.linspace(0.1, 1.1, 6)

    @jax.jit
    def logdet(damping):
        return stx.compute(
            stx.logdet(cx.ekfac(qa, qg, scale, damping=damping)),
            limits=stx.Limits(max_dense_entries=0),
        )

    np.testing.assert_allclose(jax.grad(logdet)(0.4), jnp.sum(1 / (scale + 0.4)), atol=1e-12)


def test_dynamic_damping_failure_reaches_curvature_queries():
    @jax.jit
    def apply(damping):
        operator = cx.gauss_newton(stx.diag(jnp.ones(2)), damping=damping)
        return stx.results(stx.apply(operator, jnp.ones(2)))

    assert_ok_value(apply(0.25), [1.25, 1.25], rtol=0, atol=0)
    failed = apply(-0.25)
    assert failed.status == stx.Status.VIOLATED
    assert np.isnan(failed.value).all()


def test_dirichlet_fisher_numpy():
    alpha = np.array([0.7, 1.3, 2.0])
    rhs = np.array([0.1, 0.2, -0.4])
    with stx.use_backend("numpy"):
        h = cx.dirichlet_fisher(alpha)
        result = stx.results(stx.solve(h, rhs), limits=stx.Limits(max_dense_entries=1))
    assert isinstance(result.value, np.ndarray)
    assert_ok_value(
        result,
        np.linalg.solve(np.asarray(_dirichlet_dense(jnp.asarray(alpha))), rhs),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.torch
def test_dirichlet_fisher_torch():
    torch = pytest.importorskip("torch")
    alpha = torch.tensor([0.7, 1.3, 2.0], dtype=torch.float64)
    rhs = torch.tensor([0.1, 0.2, -0.4], dtype=torch.float64)
    h = cx.dirichlet_fisher(alpha)
    result = stx.results(stx.solve(h, rhs), limits=stx.Limits(max_dense_entries=1))
    assert isinstance(result.value, torch.Tensor)

    def log_normalizer(alpha):
        return torch.lgamma(alpha).sum() - torch.lgamma(alpha.sum())

    expected = torch.autograd.functional.hessian(log_normalizer, alpha)
    assert_ok_value(result, torch.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("damping", [-1.0, np.float64(-0.1), np.inf, np.nan])
def test_invalid_static_damping(damping):
    a = jnp.eye(2)
    with pytest.raises(ValueError, match="damping must be finite and nonnegative"):
        cx.kfac(a, a, damping=damping)
    with pytest.raises(ValueError, match="damping_a must be finite and nonnegative"):
        cx.factored_kfac(a, a, damping_a=damping)
    with pytest.raises(ValueError, match="damping_g must be finite and nonnegative"):
        cx.factored_kfac(a, a, damping_g=damping)
    with pytest.raises(ValueError, match="damping must be finite and nonnegative"):
        cx.ekfac(a, a, jnp.ones(4), damping=damping)
    with pytest.raises(ValueError, match="damping must be finite and nonnegative"):
        cx.gauss_newton(stx.dense(a), damping=damping)
    with pytest.raises(ValueError, match="damping must be finite and nonnegative"):
        cx.empirical_fisher(a, damping=damping)
