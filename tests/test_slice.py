"""Phase 0: one thin slice of Structax, end to end, on JAX in float64.

Every test is a composition that no single rule covers, checked against a dense
reference on small synthetic matrices. All of them pass before anything is built on top
of the slice.
"""

from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(0)
m, n = 6, 5


def spd(size):
    x = rng.standard_normal((size, size))
    return x @ x.T + size * np.eye(size)


def general(rows, cols=None):
    return rng.standard_normal((rows, cols or rows))


a, b, c, d, e = spd(m), spd(n), spd(m), spd(n), general(m)
u = general(m * n, 2)


@cache
def operators():
    """The operators of the tests, built on first use. Each case is built only when
    its own test runs, so one kind of operator never blocks the others."""
    A, B = sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite)
    C, D = sx.dense(c, sx.positive_semidefinite), sx.dense(d, sx.positive_semidefinite)
    E = sx.dense(e, sx.invertible)
    cases = {
        "dense": lambda: (A, a),
        "product": lambda: (A @ E, a @ e),
        "inverse": lambda: (sx.inv(A), np.linalg.inv(a)),
        "kron": lambda: (sx.kron(A, B), np.kron(a, b)),
        "two Kronecker terms": lambda: (sx.kron(A, B) + sx.kron(C, D), k),
        "weighted terms": lambda: (
            sx.kron(A, B) + 0.5 * sx.kron(C, D),
            np.kron(a, b) + 0.5 * np.kron(c, d),
        ),
        "three axes": lambda: (
            sx.kron(A, B, A) + sx.kron(C, D, C),
            np.kron(np.kron(a, b), a) + np.kron(np.kron(c, d), c),
        ),
        "common factor": lambda: (
            sx.kron(A, B) + sx.kron(A, D) + sx.kron(C, D),
            np.kron(a, b + d) + np.kron(c, d),
        ),
        "low-rank update": lambda: (kronecker_sum() + sx.low_rank(u), k + u @ u.T),
        "low-rank downdate": lambda: (
            kronecker_sum() - 0.01 * sx.low_rank(u),
            k - 0.01 * u @ u.T,
        ),
        "block elimination": lambda: (sx.block([[A, E], [E.H, A]]), np.block([[a, e], [e.T, a]])),
        "congruence": lambda: (E.H @ A @ E, e.T @ a @ e),
    }
    return SimpleNamespace(A=A, B=B, C=C, D=D, E=E, cases=cases)


k = np.kron(a, b) + np.kron(c, d)


def kronecker_sum():
    """`A ⊗ B + C ⊗ D`, whose dense matrix is `k`."""
    o = operators()
    return sx.kron(o.A, o.B) + sx.kron(o.C, o.D)


def test_explain_locates_triangular_and_unitary_factors_of_the_pencil_bases():
    K = kronecker_sum()
    tree = sx.explain((sx.solve(K, np.ones(m * n)), sx.logdet(K))).split("\nRules\n", 1)[0]
    for axis in range(2):
        basis = f"the common basis of K.terms[0].factors[{axis}] and K.terms[1].factors[{axis}]"
        assert f"solve_triangular  (factor 0 of {basis})" in tree
        assert f"logabsdet_unitary  (factor 1 of {basis})" in tree


def test_explain_distinguishes_the_two_triangular_factors_of_each_block_lu():
    o = operators()
    K = sx.kron(o.A, sx.dense(b)) + sx.kron(o.C, o.D)
    tree = sx.explain(sx.solve(K, np.ones(m * n))).split("\nRules\n", 1)[0]
    solves = [
        step.strip()
        for step in tree.splitlines()
        if "solve_triangular  (" in step and "blocks of K" in step
    ]
    assert sorted(solves) == [
        "solve_triangular  (factor 1 of the factorization of the blocks of K)",
        "solve_triangular  (factor 2 of the factorization of the blocks of K)",
    ]


CASES = [
    "dense",
    "product",
    "inverse",
    "kron",
    "two Kronecker terms",
    "weighted terms",
    "three axes",
    "common factor",
    "low-rank update",
    "low-rank downdate",
    "block elimination",
    "congruence",
]


@pytest.mark.parametrize("name", CASES)
def test_solve_and_determinant_match_the_dense_reference(name):
    operator, reference = operators().cases[name]()
    y = rng.standard_normal(reference.shape[0])
    x, determinant = sx.compute((sx.solve(operator, y), sx.slogdet(operator)))
    phase, magnitude = determinant.value
    assert x.ok and np.allclose(x.value, np.linalg.solve(reference, y))
    assert determinant.ok and np.allclose(magnitude, np.linalg.slogdet(reference)[1])
    assert np.allclose(phase, np.linalg.slogdet(reference)[0])


def test_several_right_hand_sides_share_the_factors():
    operators()
    y1, y2 = rng.standard_normal((m * n, 3)), rng.standard_normal(m * n)
    queries = (sx.solve(kronecker_sum(), y1), sx.solve(kronecker_sum(), y2))
    x1, x2 = sx.compute(queries)
    assert x1.status.shape == (3,) and x1.ok and x2.ok
    assert np.allclose(x1.value, np.linalg.solve(k, y1))
    assert np.allclose(x2.value, np.linalg.solve(k, y2))
    shared = sx.cost(queries).factor.flops.value
    assert shared == pytest.approx(sx.cost(queries[0]).factor.flops.value)


def test_complex_hermitian():
    h = general(m) + 1j * general(m)
    h = h @ h.conj().T + m * np.eye(m)
    H = sx.dense(h, sx.positive_definite)
    y = general(m, 1)[:, 0] + 1j * general(m, 1)[:, 0]
    x, logdet, determinant = sx.compute((sx.solve(H, y), sx.logdet(H), sx.slogdet(H)))
    assert np.allclose(x.value, np.linalg.solve(h, y))
    assert np.allclose(logdet.value, np.linalg.slogdet(h)[1])
    assert np.allclose(determinant.value[0], 1.0)

    def loss(matrix):
        operator = sx.dense(matrix, sx.positive_definite)
        fit, logdet = sx.compute((sx.quad(sx.inv(operator), y), sx.logdet(operator)))
        return fit.value.real + logdet.value

    def dense_loss(matrix):
        return (y.conj() @ jnp.linalg.solve(matrix, y)).real + jnp.linalg.slogdet(matrix)[1]

    assert np.allclose(jax.grad(loss)(h), jax.grad(dense_loss)(h))


def test_three_queries_share_one_factorization():
    operators()
    y = rng.standard_normal(m * n)
    queries = (
        sx.solve(kronecker_sum(), y),
        sx.logdet(kronecker_sum()),
        sx.diagonal(sx.inv(kronecker_sum())),
    )
    x, logdet, variances = sx.compute(queries)
    assert np.allclose(logdet.value, np.linalg.slogdet(k)[1])
    assert np.allclose(variances.value, np.diag(np.linalg.inv(k)))
    together = sx.cost(queries).factor.flops.value
    alone = [sx.cost(query).factor.flops.value for query in queries]
    # The diagonal of the inverse needs the most; the other two queries add nothing to it.
    assert together == pytest.approx(max(alone))
    assert together < sum(alone)


def test_the_plan_is_chosen_for_all_queries_together():
    """Alone, a solve with a dense Hermitian matrix is cheapest by Cholesky. With the
    eigenvalues also asked, one eigendecomposition serves both."""
    operators()
    H = sx.dense(a, sx.positive_definite)
    y = rng.standard_normal(m)
    assert "cholesky" in sx.explain(sx.solve(H, y))
    together = sx.explain((sx.solve(H, y), sx.eigvals(H)))
    assert "eigh" in together and "cholesky" not in together


def test_eigenvalues_need_a_spectrum_not_a_congruence():
    operators()
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.eigvals(kronecker_sum()))


def test_nothing_larger_than_the_inputs_is_formed():
    operators()
    rules = sx.rules.default_rules.without("separate_axes", "separate_one_axis")
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.solve(kronecker_sum(), np.ones(m * n)), rules=rules)


def test_a_refuted_promise_is_violated_and_nan():
    operators()
    indefinite = sx.dense(np.diag([1.0, -1.0, 2.0]), sx.positive_definite)
    answer = sx.compute(sx.logdet(indefinite))
    assert answer.status == sx.Status.VIOLATED and np.isnan(answer.value)


def test_promises_are_reported_as_verified_or_relied_on():
    operators()
    plan = sx.plan((sx.solve(kronecker_sum(), np.ones(m * n)), sx.logdet(kronecker_sum())))
    verified = {(where, p) for where, p in plan.verified}
    relied_on = {(where, p) for where, p in plan.relied_on}
    assert ("K", sx.positive_definite) in verified
    assert ("K.terms[0].factors[0]", sx.positive_definite) in verified
    assert ("K.terms[0].factors[0]", sx.hermitian) in relied_on
    assert ("K.terms[1].factors[0]", sx.positive_semidefinite) in relied_on


def test_cancellation_is_unresolved_not_wrong():
    """A well-conditioned sum that the Woodbury identity cannot resolve in float32."""
    operators()
    base = sx.diag(np.array([2.0**-30, 1.0, 1.0, 1.0], np.float32))
    update = sx.low_rank(np.array([[1.0], [0.0], [0.0], [0.0]], np.float32))
    answer = sx.compute(sx.solve(base + update, np.ones(4, np.float32)))
    exact = np.array([1 / (1 + 2.0**-30), 1, 1, 1])
    assert answer.status in (sx.Status.OK, sx.Status.UNRESOLVED)
    assert bool(answer.ok) == bool(np.allclose(answer.value, exact))


def loss(scale, method=None):
    """A Gaussian fit plus log determinant, or the fit alone by a named iteration."""
    o = operators()
    operator = sx.kron(o.A, o.B) + scale * sx.kron(o.C, o.D)
    y = jnp.ones(m * n)
    if method is None:
        fit, logdet = sx.compute((sx.quad(sx.inv(operator), y), sx.logdet(operator)))
        return fit.value + logdet.value
    operator = sx.assume(operator, sx.positive_definite)
    return y @ sx.compute(sx.solve(operator, y, method=method)).value


def dense_loss(scale):
    operator = jnp.kron(a, b) + scale * jnp.kron(c, d)
    y = jnp.ones(m * n)
    return y @ jnp.linalg.solve(operator, y) + jnp.linalg.slogdet(operator)[1]


def test_gradient_of_solve_and_logdet_under_jit():
    operators()
    assert np.allclose(jax.grad(jax.jit(loss))(0.7), jax.grad(dense_loss)(0.7))


def test_gradient_with_respect_to_the_matrices():
    y = jnp.ones(m * n)

    def loss(a, b, c, d):
        operator = sx.kron(sx.dense(a, sx.positive_definite), sx.dense(b, sx.positive_definite))
        operator = operator + sx.kron(sx.dense(c, sx.hermitian), sx.dense(d, sx.hermitian))
        fit, logdet = sx.compute((sx.quad(sx.inv(operator), y), sx.logdet(operator)))
        return fit.value + logdet.value

    def dense_loss(a, b, c, d):
        operator = jnp.kron(a, b) + jnp.kron(c, d)
        return y @ jnp.linalg.solve(operator, y) + jnp.linalg.slogdet(operator)[1]

    gradients = jax.grad(loss, argnums=(0, 1, 2, 3))(a, b, c, d)
    references = jax.grad(dense_loss, argnums=(0, 1, 2, 3))(a, b, c, d)
    for gradient, reference in zip(gradients, references, strict=True):
        symmetric = (reference + reference.T) / 2
        assert np.allclose((gradient + gradient.T) / 2, symmetric)


def test_gradient_of_a_low_rank_update():
    def loss(a, u):
        operator = sx.dense(a, sx.positive_definite) + sx.low_rank(u)
        return sx.compute(sx.logdet(operator)).value

    def dense_loss(a, u):
        return jnp.linalg.slogdet(a + u @ u.T)[1]

    w = general(m, 2)
    gradients = jax.grad(loss, argnums=(0, 1))(a, w)
    references = jax.grad(dense_loss, argnums=(0, 1))(a, w)
    assert np.allclose((gradients[0] + gradients[0].T) / 2, references[0])
    assert np.allclose(gradients[1], references[1])


def test_gradient_through_conjugate_gradients():
    """The adjoint system is solved by the same iteration; the loop is not differentiated."""
    operators()
    method = sx.CG(rtol=1e-12, preconditioner=None)
    y = jnp.ones(m * n)

    def reference(scale):
        return y @ jnp.linalg.solve(jnp.kron(a, b) + scale * jnp.kron(c, d), y)

    gradient = jax.grad(lambda scale: loss(scale, method))(0.7)
    assert np.allclose(gradient, jax.grad(reference)(0.7))


def test_vmap_over_values():
    operators()
    scales = jnp.array([0.3, 0.7, 1.1])
    assert np.allclose(jax.vmap(loss)(scales), jax.vmap(dense_loss)(scales))


def test_an_iteration_runs_only_when_named():
    operators()
    operator = sx.linear(lambda x: 2.0 * x, (8, 8), np.float64, sx.positive_definite)
    y = np.ones(8)
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.solve(operator, y))
    answer = sx.compute(sx.solve(operator, y, method=sx.CG(preconditioner=None)))
    assert answer.ok and np.allclose(answer.value, 0.5)


def test_inverse_spectrum_derivatives_use_the_forward_eigenbasis():
    def spectrum(matrix):
        a = sx.dense(matrix, sx.positive_definite)
        return sx.compute(sx.eigvals(sx.inv(a))).value

    matrix = jnp.diag(jnp.array([2.0, 4.0]))
    direction = jnp.array([[3.0, 0.5], [0.5, 5.0]])
    weights = jnp.array([7.0, 11.0])
    value, tangent = jax.jvp(spectrum, (matrix,), (direction,))
    _, pullback = jax.vjp(spectrum, matrix)
    (gradient,) = pullback(weights)
    np.testing.assert_allclose(value, [0.25, 0.5])
    np.testing.assert_allclose(tangent, [-5 / 16, -3 / 4])
    np.testing.assert_allclose(gradient, np.diag([-11 / 4, -7 / 16]))
    np.testing.assert_allclose(jnp.vdot(weights, tangent), jnp.vdot(gradient, direction))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_named_solve_checks_the_residual_at_the_solution_precision(dtype):
    entries = np.array([100000, 100001], dtype=np.int64)
    operator = sx.diag(entries, sx.positive_definite)
    rhs = np.ones(2, dtype=dtype)
    method = sx.CG(max_iterations=1, preconditioner=None)
    answer = sx.compute(sx.solve(operator, rhs, method=method))

    if dtype == np.float32:
        assert answer.ok and answer.value.dtype == dtype
        relative_residual = np.linalg.norm(rhs - entries * answer.value) / np.linalg.norm(rhs)
        assert 1e-8 < relative_residual <= 100 * np.finfo(dtype).eps
    else:
        assert answer.status == sx.Status.NOT_CONVERGED
        assert np.isnan(answer.value).all()


def test_a_factored_operator_keeps_its_status_and_is_updated_not_refactored():
    operators()
    y = rng.standard_normal(m * n)
    F = sx.factor(kronecker_sum(), serve=(sx.solve,))
    assert F.ok
    answer = sx.compute(sx.solve(F + sx.low_rank(u), y))
    assert answer.ok and np.allclose(answer.value, np.linalg.solve(k + u @ u.T, y))
    assert "separate_axes" not in sx.explain(sx.solve(F + sx.low_rank(u), y))

    broken = sx.factor(sx.dense(np.diag([1.0, -1.0]), sx.positive_definite), serve=(sx.logdet,))
    assert not broken.ok
    assert sx.compute(sx.logdet(broken)).status == sx.Status.VIOLATED


def test_factor_serves_solve_by_default_and_accepts_a_single_query_function():
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    a = sx.dense(matrix, sx.positive_definite)
    rhs = np.array([2.0, 5.0])
    for saved in (sx.factor(a), sx.factor(a, sx.solve), sx.factor(a, (sx.solve,))):
        query = sx.solve(saved, rhs)
        assert saved.ok and sx.plan(query).cost().factor.flops.value == 0
        np.testing.assert_allclose(sx.compute(query).value, np.linalg.solve(matrix, rhs))
    saved = sx.factor(a, serve=sx.logdet)
    np.testing.assert_allclose(sx.compute(sx.logdet(saved)).value, np.linalg.slogdet(matrix)[1])


def test_cost_is_a_formula_in_the_named_sizes():
    o = operators()
    report = sx.cost(sx.solve(kronecker_sum(), np.ones(m * n)), names=[(o.A, "m"), (o.B, "n")])
    assert {"m^3", "n^3"} <= set(str(report.factor.flops).replace("·", " ").split())


def test_jit_preserves_shared_slots_when_queries_are_built_inside():
    def queries(x):
        k = sx.diag(x, sx.positive_definite)
        return sx.trace(k), sx.logdet(k)

    x = jnp.array([1.0, 2.0])
    plan = sx.plan(queries(x))
    with pytest.raises(ValueError, match="shares one array") as failure:
        jax.jit(plan)(queries(x))
    message = str(failure.value)
    assert "queries[0].operator.values" in message and "queries[1].operator.values" in message
    assert "inside the jitted function" in message
    result = jax.jit(lambda values: plan(queries(values)))(x)
    np.testing.assert_allclose([a.value for a in result], [3, np.log(2)])
    with pytest.raises(ValueError, match="shares one array"):
        plan((queries(x)[0], queries(x + 1)[1]))
    with pytest.raises(ValueError, match="query structure differs"):
        plan(queries(jnp.ones(3)))
