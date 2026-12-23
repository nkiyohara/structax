"""A sample from N(0, P⁻¹) through the root of P: P = S Sᴴ gives P⁻¹ = S⁻ᴴ S⁻¹."""

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

rng = np.random.default_rng(11)

n = 6

x = rng.standard_normal((n, n))

p = jnp.asarray(x @ x.T + n * np.eye(n))

b = jnp.asarray(rng.standard_normal(n))

key = jax.random.key(3)


def queries(p):
    P = stx.dense(p, stx.positive_definite)
    return stx.solve(P, b), stx.sample(stx.inv(P), key)


def test_one_cholesky_serves_the_solve_and_the_sample():
    text = stx.explain(queries(p)).split("\n\nRules")[0]
    lines = [line for line in text.splitlines() if "cholesky" in line]
    # One factorization, shown in full once and referred to as shared once.
    assert len(lines) == 2 and "[shared by" in lines[0] and lines[1].endswith("[shared]"), text
    program = stx.plan(queries(p))._program
    assert sum(ins.op == "cholesky" for ins in program.body) == 1
    sample_steps = text.split("\nsample(inv(K))\n")[1]
    assert "sample_from_sqrt_factor  (inv(K))" in sample_steps
    assert "sqrt_factor_inverse  (inv(K))" in sample_steps
    assert "solve_triangular  (the square-root factor of K, adjoint)" in sample_steps
    assert "materialize_dense" not in text, "P⁻¹ must never be formed"


def test_the_sample_is_the_adjoint_solve_with_the_cholesky_factor():
    """x = L⁻ᴴ z for z standard normal from the same key, where P = L Lᴴ."""
    x, sample = stx.results(queries(p))
    assert x.ok and sample.ok
    lower = jnp.linalg.cholesky(p)
    z = jax.random.normal(key, (n,), p.dtype)
    expected = jax.scipy.linalg.solve_triangular(lower.T, z, lower=False)
    np.testing.assert_allclose(sample.value, expected, rtol=1e-12)
    np.testing.assert_allclose(x.value, jnp.linalg.solve(p, b), rtol=1e-12)


def test_explain_distinguishes_the_inverse_root_from_its_triangular_coefficient():
    solve, sample = queries(p)
    roots = (solve, sample, stx.logdet(sample.operator))
    rules = stx.api.default_rules.without("logdet_inverse")
    tree = stx.explain(roots, rules=rules).split("\n\nRules")[0]
    assert "logabsdet_inverse  (the square-root factor of inv(K))" in tree
    assert "logabsdet_leaf  (the square-root factor of K, adjoint)" in tree


def test_the_same_key_gives_the_same_draw_and_the_covariance_is_the_inverse():
    _, first = stx.compute(queries(p))
    _, second = stx.compute(queries(p))
    np.testing.assert_array_equal(first, second)
    P = stx.dense(p, stx.positive_definite)
    draws = stx.compute(stx.sample(stx.inv(P), jax.random.key(4), num_samples=40000))
    np.testing.assert_allclose(
        np.cov(draws), np.linalg.inv(p), atol=0.05 * np.abs(np.linalg.inv(p)).max()
    )


def test_derivatives_in_both_modes():
    """The sample differentiates its root, as every sample does; both modes agree."""

    def draw(p):
        return stx.compute(stx.sample(stx.inv(stx.dense(p, stx.positive_definite)), key))

    def reference(p):
        lower = jnp.linalg.cholesky(p)
        z = jax.random.normal(key, (n,), p.dtype)
        return jax.scipy.linalg.solve_triangular(lower.T, z, lower=False)

    direction = jnp.asarray(rng.standard_normal((n, n)))
    direction = direction + direction.T
    cotangent = jnp.asarray(rng.standard_normal(n))
    tangent = jax.jvp(draw, (p,), (direction,))[1]
    np.testing.assert_allclose(tangent, jax.jvp(reference, (p,), (direction,))[1], rtol=1e-10)
    (pulled,) = jax.vjp(draw, p)[1](cotangent)
    assert np.isclose(jnp.vdot(cotangent, tangent), jnp.vdot(pulled, direction), rtol=1e-10)


def test_sample_derivatives_recompute_the_cholesky_of_the_varied_precision_matrix():
    _, sample = queries(p)
    plan = stx.plan(sample, limits=stx.Limits(max_dense_entries=0))
    (forward,) = (step.inputs[0] for step in plan._forward.program.body if step.op == "directional")
    reverse = plan._reverse.scalar_program
    # The key is fixed. The precision matrix is the sole varied reverse input.
    assert plan._reverse.floating == (0,)
    for body, matrix in ((forward.body, forward.params[0]), (reverse.body, reverse.inputs[-1])):
        (factor,) = (step for step in body if step.op == "cholesky")
        assert factor.inputs == (matrix,)
        (solve,) = (step for step in body if step.op == "solve_triangular")
        assert dict(solve.static)["orientation"] == "adjoint"
        assert solve.inputs[1].shape == (n,)


def test_a_matrix_that_is_not_positive_definite_is_violated():
    q = p.at[0, 0].set(-1.0)
    _, sample = stx.results(queries(q))
    assert int(sample.status) == int(stx.Status.VIOLATED)
    assert np.isnan(sample.value).all()


def check_structured_inverse_sample(precision, matrix):
    rhs = jnp.arange(1.0, matrix.shape[0] + 1)
    queries = stx.solve(precision, rhs), stx.sample(stx.inv(precision), key, num_samples=3)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    solution, sample = plan.results(queries)
    assert solution.ok and sample.ok
    np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-12)
    z = jax.random.normal(key, (matrix.shape[0], 3), matrix.dtype)
    expected = np.linalg.solve(np.linalg.cholesky(matrix).conj().T, z)
    np.testing.assert_allclose(sample.value, expected, rtol=1e-12, atol=1e-12)
    return plan._program


def test_banded_inverse_sample_reuses_the_banded_cholesky():
    diagonal = jnp.linspace(3.0, 4.0, 8)
    upper = jnp.linspace(0.2, 0.65, 7) + 0.4j
    precision = stx.banded((upper.conj(), diagonal, upper), (-1, 0, 1), stx.positive_definite)
    matrix = np.diag(diagonal) + np.diag(upper, 1) + np.diag(upper.conj(), -1)
    program = check_structured_inverse_sample(precision, matrix)
    assert sum(ins.op == "banded_cholesky" for ins in program.body) == 1


def test_kronecker_inverse_sample_reuses_each_axis_cholesky():
    a, b = p[:2, :2], p[2:5, 2:5]
    precision = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    program = check_structured_inverse_sample(precision, np.kron(a, b))
    factored = [
        tuple(map(int, ins.inputs[0].shape)) for ins in program.body if ins.op == "cholesky"
    ]
    assert sorted(factored) == [a.shape, b.shape]
