"""Gaussian conditioning, Laplace cores and factored traces against dense references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops
from structax.planner import differential
from structax.queries import Trace

jax.config.update("jax_enable_x64", True)


def spd(rng, n, complex_values=False):
    a = rng.normal(size=(n, n))
    if complex_values:
        a = a + 1j * rng.normal(size=(n, n))
    return a @ a.conj().T / n + np.eye(n)


def query_flops(plan):
    return sum(int(work.flops) for work in plan.cost().queries.values())


def total_flops(plan):
    cost = plan.cost()
    return int(cost.factor.flops) + query_flops(plan) + int(cost.checks.flops)


def factorizations(plan):
    return [ins.op for ins in plan._program.body if ins.op in ("cholesky", "lu", "eigh", "eig")]


# G4: K − K Xᴴ (X K Xᴴ + R)⁻¹ X K


def conditioning(rng, n=7, m=3, complex_values=False, noise=None):
    k = spd(rng, n, complex_values)
    x = rng.normal(size=(m, n))
    if complex_values:
        x = x + 1j * rng.normal(size=(m, n))
    r = np.diag(np.linspace(0.2, 0.5, m)) if noise is None else noise
    return k, x, r


def downdate(k, x, r):
    prior = stx.dense(jnp.asarray(k), stx.positive_definite)
    basis = stx.dense(jnp.asarray(x))
    noise = stx.dense(jnp.asarray(r), stx.positive_definite)
    return prior - prior @ basis.H @ stx.inv(basis @ prior @ basis.H + noise) @ basis @ prior


def dense_downdate(k, x, r):
    return k - k @ x.conj().T @ np.linalg.solve(x @ k @ x.conj().T + r, x @ k)


def pathwise_reference(k, x, r, key, count):
    """The draw from the same standard normals, through dense Cholesky roots."""
    prior_key, noise_key = jax.random.split(key)
    dtype = jnp.result_type(k, x, r)
    f = np.linalg.cholesky(k) @ np.asarray(jax.random.normal(prior_key, (k.shape[0], count), dtype))
    e = np.linalg.cholesky(r) @ np.asarray(jax.random.normal(noise_key, (r.shape[0], count), dtype))
    return f + k @ x.conj().T @ np.linalg.solve(x @ k @ x.conj().T + r, e - x @ f)


@pytest.mark.parametrize("complex_values", [False, True])
def test_pathwise_sample_is_the_dense_transform_of_the_same_draws(complex_values):
    k, x, r = conditioning(np.random.default_rng(1), complex_values=complex_values)
    key = jax.random.key(3)
    query = stx.sample(downdate(k, x, r), key, num_samples=5)
    plan = stx.plan(query)
    assert "sample_pathwise_conditioning" in plan.explain()
    assert "eigh" not in factorizations(plan)
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, pathwise_reference(k, x, r, key, 5), atol=1e-12)


def test_pathwise_sample_has_the_posterior_covariance():
    k, x, r = conditioning(np.random.default_rng(2), n=5, m=2)
    draws = stx.compute(stx.sample(downdate(k, x, r), jax.random.key(0), num_samples=200_000))
    empirical = np.cov(np.asarray(draws))
    np.testing.assert_allclose(empirical, dense_downdate(k, x, r), atol=0.02)


def test_pathwise_sample_avoids_the_dense_eigendecomposition():
    n, m = 300, 20
    k, x, r = conditioning(np.random.default_rng(4), n=n, m=m)
    query = stx.sample(downdate(k, x, r), jax.random.key(0), num_samples=4)
    plan = stx.plan(query)
    baseline = stx.plan(
        query,
        rules=stx.api.default_rules.without("sample_pathwise_conditioning", "reverse_woodbury"),
    )
    assert "eigh" in factorizations(baseline)
    assert "eigh" not in factorizations(plan)
    assert total_flops(plan) * 10 < total_flops(baseline)


def test_pathwise_sample_under_jit_and_grad():
    rng = np.random.default_rng(5)
    k, x, _ = conditioning(rng)
    key = jax.random.key(9)

    def draw(scale, noise):
        r = noise * jnp.eye(x.shape[0])
        return stx.compute(stx.sample(downdate(scale * k, x, r), key, num_samples=3))

    def reference(scale, noise):
        prior, r = scale * k, noise * jnp.eye(x.shape[0])
        prior_key, noise_key = jax.random.split(key)
        f = jnp.linalg.cholesky(prior) @ jax.random.normal(prior_key, (k.shape[0], 3))
        e = jnp.linalg.cholesky(r) @ jax.random.normal(noise_key, (x.shape[0], 3))
        gain = prior @ x.T @ jnp.linalg.inv(x @ prior @ x.T + r)
        return f + gain @ (e - x @ f)

    np.testing.assert_allclose(jax.jit(draw)(1.3, 0.4), reference(1.3, 0.4), atol=1e-12)

    def loss(function):
        return lambda s, v: jnp.sum(jnp.sin(function(s, v)))

    actual = jax.grad(loss(draw), argnums=(0, 1))(1.3, 0.4)
    expected = jax.grad(loss(reference), argnums=(0, 1))(1.3, 0.4)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_pathwise_sample_with_numpy_arrays():
    k, x, r = conditioning(np.random.default_rng(6), n=30, m=3)
    # The NumPy backend splits an integer seed through SeedSequence.spawn.
    seed = np.asarray(2)
    prior_key, noise_key = (
        np.asarray(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(int(seed)).spawn(2)
    )
    with stx.use_backend("numpy"):
        prior = stx.dense(k, stx.positive_definite)
        basis, noise = stx.dense(x), stx.dense(r, stx.positive_definite)
        post = prior - prior @ basis.H @ stx.inv(basis @ prior @ basis.H + noise) @ basis @ prior
        query = stx.sample(post, seed, num_samples=4)
        plan = stx.plan(query)
        answer = plan.results(query)
        f = stx.compute(stx.sample(prior, prior_key, num_samples=4))
        e = stx.compute(stx.sample(noise, noise_key, num_samples=4))
    assert "sample_pathwise_conditioning" in plan.explain()
    assert answer.ok
    assert isinstance(answer.value, np.ndarray)
    expected = f + k @ x.T @ np.linalg.solve(x @ k @ x.T + r, e - x @ f)
    np.testing.assert_allclose(answer.value, expected, atol=1e-12)


@pytest.mark.parametrize("broken", ["prior", "noise"])
def test_pathwise_sample_reports_an_indefinite_covariance(broken):
    k, x, r = conditioning(np.random.default_rng(7))
    if broken == "prior":
        k = k - 2 * np.linalg.eigvalsh(k)[-1] * np.eye(k.shape[0])
    else:
        r = -r
    answer = stx.results(stx.sample(downdate(k, x, r), jax.random.key(0), num_samples=2))
    assert answer.status == stx.Status.VIOLATED


def test_pathwise_sample_needs_the_same_prior_on_both_sides():
    rng = np.random.default_rng(8)
    k, x, r = conditioning(rng)
    prior = stx.dense(jnp.asarray(k), stx.positive_definite)
    other = stx.dense(jnp.asarray(spd(rng, k.shape[0])), stx.positive_definite)
    basis, noise = stx.dense(jnp.asarray(x)), stx.dense(jnp.asarray(r), stx.positive_definite)
    gram = basis @ prior @ basis.H + noise
    mismatched = prior - prior @ basis.H @ stx.inv(gram) @ basis @ other
    query = stx.sample(stx.assume(mismatched, stx.hermitian), jax.random.key(0))
    assert "sample_pathwise_conditioning" not in stx.plan(query).explain()


def test_precision_sample_keeps_perturb_and_map():
    # Woodbury expands inv(D + U Uᴴ) into a downdate of inv(D); its draw stays on the
    # precision so it keeps the key of a draw from D + U Uᴴ.
    d, u = jnp.arange(2.0, 10.0), jnp.linspace(0.0, 1.0, 8)[:, None]
    precision = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    rules = stx.api.default_rules.without("sqrt_factor_inverse", "sample_inverse_whitened_update")
    query = stx.sample(stx.inv(precision), jax.random.key(5), num_samples=3)
    explanation = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=2)).explain()
    assert "sample_precision" in explanation
    assert "sample_pathwise_conditioning" not in explanation


@pytest.mark.parametrize("scaled_noise", [False, True])
def test_reverse_woodbury_log_determinant(scaled_noise):
    rng = np.random.default_rng(10)
    # The factors of K and R are checked in O(n²). The saving is O(n³).
    k, x, r = conditioning(rng, n=120, m=6)
    prior = stx.dense(jnp.asarray(k), stx.positive_definite)
    basis = stx.dense(jnp.asarray(x))
    if scaled_noise:
        r = 0.3 * np.eye(x.shape[0])
        noise = 0.3 * stx.identity(x.shape[0])
    else:
        noise = stx.dense(jnp.asarray(r), stx.positive_definite)
    post = prior - prior @ basis.H @ stx.inv(basis @ prior @ basis.H + noise) @ basis @ prior
    query = stx.logdet(stx.assume(post, stx.positive_definite))
    plan = stx.plan(query)
    assert "reverse_woodbury" in plan.explain()
    assert "lu" not in factorizations(plan)
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(dense_downdate(k, x, r))[1])
    baseline = stx.plan(query, rules=stx.api.default_rules.without("reverse_woodbury"))
    assert "lu" in factorizations(baseline)
    assert total_flops(plan) * 2 < total_flops(baseline)


def test_reverse_woodbury_refutes_an_indefinite_prior():
    k, x, r = conditioning(np.random.default_rng(11))
    k = k - 2 * np.linalg.eigvalsh(k)[-1] * np.eye(k.shape[0])
    query = stx.logdet(stx.assume(downdate(k, x, r), stx.positive_definite))
    assert "reverse_woodbury" in stx.plan(query).explain()
    assert not stx.results(query).ok


def defective_conditioning(which, defect):
    """K = I₇, R = I₃ and X = I/2 with one stored factor broken: one entry of the
    upper triangle changed, which Cholesky never reads, or a singular leading block."""
    k, r = np.eye(7), np.eye(3)
    broken = k if which == "prior" else r
    if defect == "asymmetric":
        broken[0, 1] = 0.1
    else:
        broken[:2, :2] = 2.0
    return downdate(k, 0.5 * np.eye(3, 7), r)


DEFECTS = {"asymmetric": stx.Status.VIOLATED, "singular": stx.Status.UNRESOLVED}


@pytest.mark.parametrize("which", ["prior", "noise"])
@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_pathwise_sample_checks_the_factors(which, defect):
    query = stx.sample(defective_conditioning(which, defect), jax.random.key(0), num_samples=2)
    plan = stx.plan(query)
    assert "sample_pathwise_conditioning" in plan.explain()
    answer = plan.results(query)
    assert answer.status == DEFECTS[defect]
    assert np.isnan(answer.value).all()


@pytest.mark.parametrize("which", ["prior", "noise"])
@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_reverse_woodbury_checks_the_factors(which, defect):
    query = stx.logdet(stx.assume(defective_conditioning(which, defect), stx.positive_definite))
    plan = stx.plan(query)
    assert "reverse_woodbury" in plan.explain()
    answer = plan.results(query)
    assert answer.status == DEFECTS[defect]
    assert np.isnan(answer.value)


def skew_kronecker_conditioning(which):
    """K − K Xᴴ (X K Xᴴ + R)⁻¹ X K with K = F ⊗ I₂ and R = I₄, or K = I₈ and R = G ⊗ I₂.
    Every stored factor is promised positive definite, and F = I₄ and G = I₂ differ from
    their adjoints in entry (0, 1), which Cholesky never reads."""

    def stored(matrix):
        return stx.dense(jnp.asarray(matrix), stx.positive_definite)

    def skew(n):
        matrix = np.eye(n)
        matrix[0, 1] = 0.1
        return matrix

    if which == "prior":
        prior, noise = stx.kron(stored(skew(4)), stored(np.eye(2))), stored(np.eye(4))
    else:
        prior, noise = stored(np.eye(8)), stx.kron(stored(skew(2)), stored(np.eye(2)))
    x = 0.5 * np.eye(4, 8)
    x[0, 2] = 0.5
    basis = stx.dense(jnp.asarray(x))
    return prior - prior @ basis.H @ stx.inv(basis @ prior @ basis.H + noise) @ basis @ prior


@pytest.mark.parametrize("which", ["prior", "noise"])
def test_pathwise_sample_checks_the_kronecker_factors(which):
    query = stx.sample(skew_kronecker_conditioning(which), jax.random.key(0), num_samples=2)
    plan = stx.plan(query)
    assert "sample_pathwise_conditioning" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value).all()


def test_reverse_woodbury_checks_the_kronecker_factors():
    query = stx.logdet(stx.assume(skew_kronecker_conditioning("prior"), stx.positive_definite))
    plan = stx.plan(query)
    assert "reverse_woodbury" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value)


def test_downdate_log_determinant_checks_the_kronecker_noise():
    # With R = G ⊗ I₂ the determinant lemma on the factored update is chosen.
    query = stx.logdet(stx.assume(skew_kronecker_conditioning("noise"), stx.positive_definite))
    plan = stx.plan(query)
    assert "logdet_factored_update" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value)


# G12: α I + β K W with W = S Sᴴ


def grid(rng, p=(6, 8)):
    factors = [spd(rng, size) for size in p]
    return factors, stx.kron(*(stx.dense(jnp.asarray(f), stx.positive_definite) for f in factors))


def laplace_limits(n):
    return stx.Limits(max_dense_entries=n * n)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("weights", [(1, 1), (2.0, 0.5)])
def test_laplace_determinant_and_solve_on_a_kronecker_kernel(left, weights):
    rng = np.random.default_rng(20)
    factors, kernel = grid(rng)
    n = kernel.shape[0]
    w = rng.uniform(0.0, 2.0, size=n)
    w[3] = 0.0
    weight = stx.diag(jnp.asarray(w), stx.positive_semidefinite)
    alpha, beta = weights
    update = weight @ kernel if left else kernel @ weight
    matrix = alpha * stx.identity(n) + beta * update
    k = np.kron(*factors)
    dense_update = np.diag(w) @ k if left else k @ np.diag(w)
    reference = alpha * np.eye(n) + beta * dense_update
    y = jnp.asarray(rng.normal(size=(n, 2)))
    queries = stx.logabsdet(matrix), stx.slogdet(matrix), stx.solve(matrix, y)
    plan = stx.plan(queries, limits=laplace_limits(n))
    explanation = plan.explain()
    assert "logabsdet_laplace" in explanation
    assert "slogdet_laplace" in explanation
    assert "solve_laplace" in explanation
    assert set(factorizations(plan)) == {"cholesky"}
    logabsdet, signed, solution = plan.results(queries)
    assert logabsdet.ok
    assert signed.ok
    assert solution.ok
    phase, magnitude = np.linalg.slogdet(reference)
    np.testing.assert_allclose(logabsdet.value, magnitude)
    np.testing.assert_allclose(signed.value, (phase, magnitude))
    np.testing.assert_allclose(solution.value, np.linalg.solve(reference, y), atol=1e-12)


def test_laplace_matrix_is_still_not_positive_definite():
    rng = np.random.default_rng(28)
    _, kernel = grid(rng)
    n = kernel.shape[0]
    weight = stx.diag(jnp.asarray(rng.uniform(0.1, 1.0, size=n)), stx.positive_semidefinite)
    query = stx.logdet(stx.identity(n) + kernel @ weight)
    assert stx.results(query, limits=laplace_limits(n)).status == stx.Status.VIOLATED


def test_laplace_core_replaces_the_dense_lu():
    rng = np.random.default_rng(21)
    _, kernel = grid(rng, (12, 15))
    n = kernel.shape[0]
    weight = stx.diag(jnp.asarray(rng.uniform(0.1, 1.0, size=n)), stx.positive_semidefinite)
    query = stx.slogdet(stx.identity(n) + kernel @ weight)
    plan = stx.plan(query, limits=laplace_limits(n))
    baseline = stx.plan(
        query, limits=laplace_limits(n), rules=stx.api.default_rules.without("slogdet_laplace")
    )
    assert factorizations(plan) == ["cholesky"]
    assert factorizations(baseline) == ["lu"]
    assert total_flops(plan) < total_flops(baseline)


@pytest.mark.parametrize("complex_values", [False, True])
def test_laplace_with_a_factored_weight(complex_values):
    rng = np.random.default_rng(22)
    p = (6, 7)
    n = p[0] * p[1]
    k = spd(rng, n, complex_values)
    roots = [spd(rng, size, complex_values) for size in p]
    kernel = stx.dense(jnp.asarray(k), stx.positive_semidefinite)
    weight = stx.kron(*(stx.dense(jnp.asarray(f), stx.positive_definite) for f in roots))
    matrix = stx.identity(n) + kernel @ weight
    y = jnp.asarray(rng.normal(size=n))
    queries = stx.slogdet(matrix), stx.solve(matrix, y)
    # With a dense kernel the shared LU of the formed matrix is priced lower. Check the
    # factored root on its own.
    plan = stx.plan(queries, limits=laplace_limits(n), rules=stx.api.default_rules.without("lu"))
    assert "slogdet_laplace" in plan.explain()
    assert "sqrt_factor_kron" in plan.explain()
    signed, solution = plan.results(queries)
    reference = np.eye(n) + k @ np.kron(*roots)
    np.testing.assert_allclose(signed.value, np.linalg.slogdet(reference))
    np.testing.assert_allclose(solution.value, np.linalg.solve(reference, y), atol=1e-12)


def test_laplace_refutes_a_negative_weight():
    rng = np.random.default_rng(23)
    _, kernel = grid(rng)
    n = kernel.shape[0]
    w = rng.uniform(0.1, 1.0, size=n)
    w[5] = -0.3
    weight = stx.diag(jnp.asarray(w), stx.positive_semidefinite)
    matrix = stx.identity(n) + kernel @ weight
    queries = stx.logabsdet(matrix), stx.solve(matrix, jnp.ones(n))
    plan = stx.plan(queries, limits=laplace_limits(n))
    assert "logabsdet_laplace" in plan.explain()
    assert [answer.status for answer in plan.results(queries)] == [stx.Status.VIOLATED] * 2


def test_laplace_refutes_an_indefinite_kernel():
    rng = np.random.default_rng(24)
    factors = [spd(rng, size) for size in (6, 8)]
    factors[0] = factors[0] - 2 * np.linalg.eigvalsh(factors[0])[-1] * np.eye(6)
    kernel = stx.kron(*(stx.dense(jnp.asarray(f), stx.positive_definite) for f in factors))
    n = kernel.shape[0]
    weight = stx.diag(jnp.asarray(rng.uniform(1.0, 2.0, size=n)), stx.positive_semidefinite)
    query = stx.logabsdet(stx.identity(n) + kernel @ weight)
    assert "logabsdet_laplace" in stx.plan(query, limits=laplace_limits(n)).explain()
    assert stx.results(query, limits=laplace_limits(n)).status == stx.Status.VIOLATED


def laplace_queries(matrix, n):
    return stx.logabsdet(matrix), stx.slogdet(matrix), stx.solve(matrix, jnp.ones(n))


def laplace_names(plan):
    return [
        name for name in ("logabsdet", "slogdet", "solve") if f"{name}_laplace" in plan.explain()
    ]


@pytest.mark.parametrize("structured", [False, True])
def test_laplace_relies_on_the_kernel_promises(structured):
    rng = np.random.default_rng(27)
    if structured:
        _, kernel = grid(rng)
        leaves = 2
    else:
        kernel = stx.dense(jnp.asarray(spd(rng, 30)), stx.positive_definite)
        leaves = 1
    n = kernel.shape[0]
    weight = stx.diag(jnp.asarray(rng.uniform(0.1, 1.0, size=n)), stx.positive_semidefinite)
    queries = laplace_queries(stx.identity(n) + kernel @ weight, n)
    plan = stx.plan(queries, limits=laplace_limits(n), rules=stx.api.default_rules.without("lu"))
    assert laplace_names(plan) == ["logabsdet", "slogdet", "solve"]
    # The core is inferred positive definite from the promises on K, not assumed.
    assert [prop for _, prop in plan.relied_on] == [stx.positive_definite] * leaves


def lower_skew():
    """Hermitian except for one entry below the diagonal, which Cholesky reads."""
    factor = np.eye(6)
    factor[0, 1] = factor[1, 0] = 0.2
    factor[2, 1] = 0.1
    return factor


@pytest.mark.parametrize(
    "factor", [lower_skew(), np.eye(6) + 0.3 * np.random.default_rng(29).normal(size=(6, 6))]
)
def test_laplace_refutes_a_non_hermitian_kernel(factor):
    kernel = stx.kron(
        stx.dense(jnp.asarray(factor), stx.positive_definite),
        stx.dense(jnp.asarray(np.eye(8)), stx.positive_definite),
    )
    weight = stx.diag(jnp.asarray(np.ones(48)), stx.positive_semidefinite)
    queries = laplace_queries(stx.identity(48) + kernel @ weight, 48)
    plan = stx.plan(queries, limits=laplace_limits(48))
    assert laplace_names(plan) == ["logabsdet", "slogdet", "solve"]
    assert [answer.status for answer in plan.results(queries)] == [stx.Status.VIOLATED] * 3
    assert plan.relied_on


def test_laplace_scales_the_root_and_not_the_kernel():
    # β/α = 1e-350 underflows, while the scaled core I + (β/α) Sᴴ K S is of order one.
    rng = np.random.default_rng(37)
    factors = [spd(rng, size) for size in (6, 8)]
    kernel = stx.kron(
        stx.dense(jnp.asarray(1e200 * factors[0]), stx.positive_definite),
        stx.dense(jnp.asarray(factors[1]), stx.positive_definite),
    )
    w = rng.uniform(0.5, 2.0, size=48)
    weight = stx.diag(jnp.asarray(1e150 * w), stx.positive_semidefinite)
    queries = laplace_queries(1e200 * stx.identity(48) + 1e-150 * (kernel @ weight), 48)
    plan = stx.plan(queries, limits=laplace_limits(48))
    assert laplace_names(plan) == ["logabsdet", "slogdet", "solve"]
    logabsdet, signed, solution = plan.results(queries)
    core = np.eye(48) + np.kron(*factors) @ np.diag(w)
    magnitude = 48 * np.log(1e200) + np.linalg.slogdet(core)[1]
    assert logabsdet.ok
    assert signed.ok
    assert solution.ok
    np.testing.assert_allclose(logabsdet.value, magnitude, rtol=1e-14)
    np.testing.assert_allclose(signed.value, (1.0, magnitude), rtol=1e-14)
    np.testing.assert_allclose(1e200 * solution.value, np.linalg.solve(core, np.ones(48)))


def test_laplace_needs_a_semidefinite_weight():
    rng = np.random.default_rng(25)
    _, kernel = grid(rng)
    n = kernel.shape[0]
    weight = stx.diag(jnp.asarray(rng.uniform(0.1, 1.0, size=n)))
    query = stx.logabsdet(stx.identity(n) + kernel @ weight)
    assert "logabsdet_laplace" not in stx.plan(query, limits=laplace_limits(n)).explain()


def test_laplace_leaves_the_core_of_a_low_rank_update_alone():
    # Nested Woodbury solves meet a core I + Vᴴ B⁻¹ V C for each reading of B.
    rng = np.random.default_rng(38)
    base = stx.diag(jnp.asarray(rng.uniform(2, 4, 12)), stx.positive_definite)
    basis = stx.dense(jnp.asarray(rng.normal(size=(12, 3))))
    middle = stx.diag(jnp.asarray(rng.uniform(1, 2, 3)), stx.positive_definite)

    def considered(kernel):
        queries = laplace_queries(stx.identity(3) + kernel @ middle, 3)
        candidates = stx.plan(queries)._graph.candidates.values()
        names = {c.rule.name for found in candidates for c in found if c.rule is not None}
        return {name for name in names if name.endswith("_laplace")}

    assert considered(basis.H @ stx.inv(base) @ basis) == set()
    expected = {"logabsdet_laplace", "slogdet_laplace", "solve_laplace"}
    assert considered(basis.H @ base @ basis) == expected


def test_laplace_derivatives_with_respect_to_the_weights():
    rng = np.random.default_rng(26)
    factors, kernel = grid(rng)
    n = kernel.shape[0]
    k = jnp.asarray(np.kron(*factors))
    y = jnp.asarray(rng.normal(size=n))

    def objective(w):
        matrix = stx.identity(n) + kernel @ stx.diag(w, stx.positive_semidefinite)
        magnitude, solution = stx.compute(
            (stx.logabsdet(matrix), stx.solve(matrix, y)), limits=laplace_limits(n)
        )
        return magnitude + jnp.sum(jnp.sin(solution))

    def reference(w):
        matrix = jnp.eye(n) + k * w[None, :]
        return jnp.linalg.slogdet(matrix)[1] + jnp.sum(jnp.sin(jnp.linalg.solve(matrix, y)))

    w = jnp.asarray(rng.uniform(0.2, 1.5, size=n))
    np.testing.assert_allclose(jax.jit(objective)(w), reference(w))
    np.testing.assert_allclose(jax.grad(objective)(w), jax.grad(reference)(w), atol=1e-10)


def test_laplace_with_numpy_arrays():
    rng = np.random.default_rng(27)
    factors = [spd(rng, size) for size in (6, 8)]
    n = 48
    w = rng.uniform(0.0, 1.0, size=n)
    with stx.use_backend("numpy"):
        kernel = stx.kron(*(stx.dense(f, stx.positive_definite) for f in factors))
        matrix = stx.identity(n) + kernel @ stx.diag(w, stx.positive_semidefinite)
        query = stx.logabsdet(matrix)
        plan = stx.plan(query, limits=laplace_limits(n))
        answer = plan.results(query)
    assert "logabsdet_laplace" in plan.explain()
    reference = np.eye(n) + np.kron(*factors) @ np.diag(w)
    np.testing.assert_allclose(answer.value, np.linalg.slogdet(reference)[1])


# G10: tr(A⁻¹ M)


def kronecker_trace(rng, p=(15, 20), complex_values=False):
    a, b = (spd(rng, size, complex_values) for size in p)
    da, db = (rng.normal(size=(size, size)) for size in p)
    kernel = stx.kron(
        stx.dense(jnp.asarray(a), stx.hermitian), stx.dense(jnp.asarray(b), stx.hermitian)
    )
    shifted = kernel + 0.5 * stx.identity(p[0] * p[1])
    derivative = stx.kron(stx.dense(jnp.asarray(da)), stx.dense(jnp.asarray(db)))
    reference = np.trace(
        np.linalg.solve(np.kron(a, b) + 0.5 * np.eye(p[0] * p[1]), np.kron(da, db))
    )
    return stx.trace(stx.inv(shifted) @ derivative), reference


@pytest.mark.parametrize("complex_values", [False, True])
def test_kronecker_trace_in_the_eigenbasis(complex_values):
    query, reference = kronecker_trace(np.random.default_rng(30), complex_values=complex_values)
    plan = stx.plan(query)
    assert "trace_in_eigenbasis" in plan.explain()
    assert "column loop" not in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, reference, rtol=1e-12)


def test_kronecker_trace_avoids_the_column_loop():
    query, _ = kronecker_trace(np.random.default_rng(31))
    plan = stx.plan(query)
    baseline = stx.plan(query, rules=stx.api.default_rules.without("trace_in_eigenbasis"))
    assert "column loop" in baseline.explain()
    assert total_flops(plan) < 200_000
    assert total_flops(plan) * 50 < total_flops(baseline)


def test_kronecker_trace_under_jit_and_grad():
    rng = np.random.default_rng(32)
    a, b = spd(rng, 4), spd(rng, 5)
    da, db = rng.normal(size=(4, 4)), rng.normal(size=(5, 5))

    def trace(noise):
        kernel = stx.kron(
            stx.dense(jnp.asarray(a), stx.hermitian), stx.dense(jnp.asarray(b), stx.hermitian)
        )
        derivative = stx.kron(stx.dense(jnp.asarray(da)), stx.dense(jnp.asarray(db)))
        return stx.compute(stx.trace(stx.inv(kernel + noise * stx.identity(20)) @ derivative))

    def reference(noise):
        matrix = jnp.kron(a, b) + noise * jnp.eye(20)
        return jnp.trace(jnp.linalg.solve(matrix, jnp.kron(da, db)))

    np.testing.assert_allclose(jax.jit(trace)(0.7), reference(0.7))
    np.testing.assert_allclose(jax.grad(trace)(0.7), jax.grad(reference)(0.7))


def test_eigenbasis_trace_reports_a_singular_matrix():
    rng = np.random.default_rng(36)
    a, b = np.diag(np.arange(1.0, 7.0)), np.diag(np.arange(1.0, 9.0))
    kernel = stx.kron(
        stx.dense(jnp.asarray(a), stx.hermitian), stx.dense(jnp.asarray(b), stx.hermitian)
    )
    singular = kernel - 1.0 * stx.identity(48)
    derivative = stx.kron(*(stx.dense(jnp.asarray(rng.normal(size=(p, p)))) for p in (6, 8)))
    query = stx.trace(stx.inv(singular) @ derivative)
    plan = stx.plan(query)
    assert "trace_in_eigenbasis" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.UNRESOLVED


def test_eigenbasis_trace_reports_a_rounded_zero_eigenvalue():
    # B ⊗ diag(1, …, 8) − I is singular, but its computed eigenvalue is 4e-17, not 0.
    rng = np.random.default_rng(38)
    b = 5 * np.eye(6)
    b[:3, :3] = [[2, -1, 0], [-1, 3, -1], [0, -1, 2]]
    kernel = stx.kron(
        stx.dense(jnp.asarray(b), stx.hermitian),
        stx.dense(jnp.asarray(np.diag(np.arange(1.0, 9.0))), stx.hermitian),
    )
    derivative = stx.kron(*(stx.dense(jnp.asarray(rng.normal(size=(p, p)))) for p in (6, 8)))
    query = stx.trace(stx.inv(kernel - 1.0 * stx.identity(48)) @ derivative)
    plan = stx.plan(query)
    assert "trace_in_eigenbasis" in plan.explain()
    answer = plan.results(query)
    assert answer.status == stx.Status.UNRESOLVED
    assert np.isnan(answer.value)


def test_eigenbasis_trace_leaves_a_network_of_diagonals_alone(monkeypatch):
    # The derivative of log det(diag(x) ⊗ D) is a trace whose inverse is already diagonal.
    # Derivative programs are cached by shape, so no other test plans this one.
    fixed = stx.diag(jnp.asarray([2.0, 3.0, 4.0, 5.0, 6.0]), stx.positive_definite)
    select = differential.select
    sizes = []

    class Expanded(Exception):
        pass

    def stop(graph):
        if not any(getattr(goal, "query", None) is Trace for goal in graph.candidates):
            return select(graph)
        sizes.append(len(graph.candidates))
        raise Expanded

    def logdet(x):
        varying = stx.diag(x, stx.positive_definite)
        query = stx.logdet(stx.einsum("ij,kl->ik|jl", varying, fixed))
        limits = stx.Limits(max_dense_entries=0)
        return stx.compute(query, limits=limits, verify_residuals=False)

    monkeypatch.setattr(differential, "select", stop)
    with pytest.raises(Expanded):
        jax.grad(logdet)(jnp.asarray([2.0, 5.0, 7.0]))
    # 246 goals, and 3672 when the rule also reads the trace in the identity eigenbasis.
    assert len(sizes) == 1
    assert sizes[0] < 500


@pytest.mark.parametrize("wiring", ["swapped", "stored"])
def test_eigenbasis_trace_reads_a_network_that_is_not_diagonal(wiring):
    values = np.array([1.0, 2.0])
    d = stx.diag(jnp.asarray(values), stx.positive_definite)
    if wiring == "swapped":
        # Diagonal nodes, with the two column axes exchanged.
        network = stx.einsum("ij,kl->ik|lj", d, d)
        dense = np.einsum("ij,kl->iklj", np.diag(values), np.diag(values))
    else:
        # An aligned network with a stored array, which is not one of its operands.
        block = np.array([[2.0, 0.5], [0.5, 3.0]])
        network = stx.einsum("ij,kl->ik|jl", d, jnp.asarray(block))
        dense = np.einsum("ij,kl->ikjl", np.diag(values), block)
    right = np.random.default_rng(39).normal(size=(4, 4))
    query = stx.trace(stx.inv(stx.assume(network, stx.hermitian)) @ stx.dense(jnp.asarray(right)))
    # No other rule for a trace, so the plan exists only if this one applies.
    others = [rule.name for rule in stx.api.default_rules.reductions_for(Trace)]
    others.remove("trace_in_eigenbasis")
    answer = stx.results(query, rules=stx.api.default_rules.without(*others))
    assert answer.ok
    reference = np.trace(np.linalg.solve(dense.reshape(4, 4), right))
    np.testing.assert_allclose(answer.value, reference, rtol=1e-12)


@pytest.mark.parametrize("complex_values", [False, True])
def test_cholesky_gram_trace(complex_values):
    rng = np.random.default_rng(33)
    n, r = 60, 4
    k = spd(rng, n, complex_values)
    u = rng.normal(size=(n, r)) + (1j * rng.normal(size=(n, r)) if complex_values else 0)
    factor = stx.dense(jnp.asarray(u))
    query = stx.trace(stx.inv(stx.dense(jnp.asarray(k), stx.positive_definite)) @ factor @ factor.H)
    plan = stx.plan(query)
    assert "trace_cholesky_gram" in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.trace(np.linalg.solve(k, u @ u.conj().T)))
    # Both plans factor the coefficient once. The specialized rule batches
    # the guarded solves instead of looping over the projected columns.
    baseline = stx.plan(query, rules=stx.api.default_rules.without("trace_cholesky_gram"))
    assert factorizations(plan) == ["cholesky"]
    assert factorizations(baseline) == ["cholesky"]
    assert column_loops(plan._program) == 0
    assert column_loops(baseline._program) > 0
    fallback = baseline.results(query)
    assert fallback.ok
    np.testing.assert_allclose(fallback.value, answer.value)
    assert int(plan.cost().factor.flops) == int(baseline.cost().factor.flops)
    assert int(plan.cost().compute.flops) < int(baseline.cost().compute.flops)


def test_cholesky_gram_trace_refutes_an_indefinite_matrix():
    rng = np.random.default_rng(34)
    k = spd(rng, 6)
    k = k - 2 * np.linalg.eigvalsh(k)[-1] * np.eye(6)
    factor = stx.dense(jnp.asarray(rng.normal(size=(6, 2))))
    query = stx.trace(stx.inv(stx.dense(jnp.asarray(k), stx.positive_definite)) @ factor @ factor.H)
    assert "trace_cholesky_gram" in stx.plan(query).explain()
    assert stx.results(query).status == stx.Status.VIOLATED


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_cholesky_gram_trace_checks_the_factor(defect):
    a = np.eye(6)
    if defect == "asymmetric":
        a[0, 1] = 3.0
    else:
        a[:2, :2] = 2.0
    factor = stx.dense(jnp.asarray(np.arange(1.0, 13.0).reshape(6, 2)))
    query = stx.trace(stx.inv(stx.dense(jnp.asarray(a), stx.positive_definite)) @ factor @ factor.H)
    plan = stx.plan(query)
    assert "trace_cholesky_gram" in plan.explain()
    answer = plan.results(query)
    assert answer.status == DEFECTS[defect]
    assert np.isnan(answer.value)


def test_cholesky_gram_trace_needs_one_factor_on_both_sides():
    rng = np.random.default_rng(35)
    k = stx.dense(jnp.asarray(spd(rng, 6)), stx.positive_definite)
    left, right = (stx.dense(jnp.asarray(rng.normal(size=(6, 2)))) for _ in range(2))
    query = stx.trace(stx.inv(k) @ left @ right.H)
    assert "trace_cholesky_gram" not in stx.plan(query).explain()
