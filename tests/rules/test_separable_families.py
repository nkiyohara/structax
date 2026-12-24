"""Kronecker sums and joint bases with any number of axes or terms."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close
from support.cases import representative_cases

import structax as stx
from structax.operators import Operator
from structax.rules import forms as factored_forms

LIMITS = stx.Limits(max_dense_entries=0)


def stencil(kind, n, shift):
    if kind == "dst":
        return stx.structures.tridiagonal_toeplitz(n, diagonal=shift, off_diagonal=-0.2)
    if kind == "dct":
        return stx.structures.reflective_tridiagonal(n, diagonal=shift, off_diagonal=-0.2)
    if kind == "circulant":
        return stx.circulant(jnp.full(n, -0.2).at[0].set(shift), stx.hermitian)
    return stx.dense(shift * jnp.eye(n) + 0.1, stx.hermitian)


def check_axis_separation(query, expected):
    # Isolate the congruence reduction from the transform and eigenbasis routes.
    rules = stx.api.default_rules.without("factor_transform_algebra", "separate_eigen_axes")
    plan = stx.plan(query, rules=rules, limits=LIMITS)
    assert "separate_axes" in {r.name for r in plan.rules_used}
    assert_close(plan.results(query).unwrap(), expected, rtol=3e-11, atol=3e-11)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("dst", "dct", "circulant", "dense"))
@pytest.mark.parametrize(
    "sizes",
    [
        (2, 3),
        pytest.param((2, 3, 4), marks=pytest.mark.slow),
        pytest.param((2, 2, 2, 2), marks=pytest.mark.slow),
    ],
)
def test_shifted_kronecker_sum_queries(kind, sizes):
    operators = tuple(stencil(kind, n, 2.0 + i) for i, n in enumerate(sizes))
    a = stx.kron_sum(*operators) + 0.7 * stx.identity(np.prod(sizes))
    rhs = jnp.cos(jnp.arange(a.shape[0], dtype=float))
    matrix = a.matvec(jnp.eye(a.shape[0]))
    queries = (
        stx.solve(a, rhs),
        stx.logdet(a),
        stx.diagonal(a),
        stx.diagonal(stx.inv(a)),
        stx.eigvals(a),
    )
    plan = stx.plan(queries, limits=LIMITS)
    assert "materialize_dense" not in {rule.name for rule in plan.rules_used}
    check_axis_separation(queries[0], jnp.linalg.solve(matrix, rhs))
    results = plan.results(queries)
    assert all(result.ok for result in results)
    expected = (
        jnp.linalg.solve(matrix, rhs),
        jnp.linalg.slogdet(matrix)[1],
        jnp.diag(matrix),
        jnp.diag(jnp.linalg.inv(matrix)),
    )
    for result, value in zip(results[:-1], expected, strict=True):
        assert_close(result.value, value, rtol=3e-11, atol=3e-11)
    assert_close(jnp.sort(results[-1].value), jnp.linalg.eigvalsh(matrix), rtol=3e-11, atol=3e-11)
    sample = stx.sample(stx.assume(a, stx.positive_definite), jax.random.key(5), num_samples=3)
    result = stx.results(sample, limits=LIMITS)
    assert result.ok and result.value.shape == (a.shape[0], 3)
    assert_close(result.value, stx.compute(sample, limits=LIMITS), rtol=3e-11, atol=3e-11)


def test_joint_weighted_identities_and_repeated_pencil():
    from dataclasses import dataclass

    from structax.ir import ask
    from structax.queries import working_precision
    from structax.rules.core import reduction

    @dataclass(frozen=True, repr=False, kw_only=True)
    class JointTrace(stx.api.Query):
        def output_spec(self, properties):
            return (), working_precision(self.operator)

    @reduction(
        JointTrace,
        forms=lambda a: (factored_forms.FormRequest(a.factors, factored_forms.separated),),
    )
    def joint_trace(a: stx.operators.Kronecker, forms):
        result = 1
        for form in forms[0]:
            result = result * ask(stx.trace(form))
        return result

    a = stx.dense(jnp.array([[3.0, 0.3], [0.3, 2.0]]), stx.positive_definite)
    b = stx.dense(jnp.array([[1.0, 0.4], [0.4, 4.0]]), stx.hermitian)
    for family in ((2 * stx.identity(2), a, a, 3 * stx.identity(2)), (a, b, a, b)):
        query = JointTrace(operator=stx.kron(*family))
        # Only the root trace uses the joint family; its factors use ordinary trace rules.
        rules = stx.api.default_rules.extend(joint_trace)
        plan = stx.plan(query, rules=rules, limits=LIMITS)
        result = plan.results(query)
        assert result.ok
        assert_close(
            result.value,
            np.prod([np.trace(p.matvec(jnp.eye(2))) for p in family]),
            rtol=3e-11,
            atol=3e-11,
        )
        assert "separate_repeated" in plan.explain() or "separate_with_identity" in plan.explain()
    # A general pencil and an identity need not admit joint diagonalization.
    with pytest.raises(stx.PlanningError):
        stx.plan(JointTrace(operator=stx.kron(a, b, stx.identity(2))), rules=rules, limits=LIMITS)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("dst", "dct", "circulant", "dense"))
def test_separable_differentials(kind):
    sizes = (2, 3, 2)

    def operator(theta):
        return stx.kron_sum(*(stencil(kind, n, theta[i]) for i, n in enumerate(sizes))) + theta[
            3
        ] * stx.identity(12)

    def actual(theta):
        return stx.compute(stx.logdet(operator(theta)), limits=LIMITS)

    def expected(theta):
        return jnp.linalg.slogdet(operator(theta).matvec(jnp.eye(12)))[1]

    theta = jnp.array([2.0, 3.0, 4.0, 0.4])
    direction = jnp.array([0.2, -0.1, 0.4, 0.3])
    assert_close(
        jax.jit(jax.grad(actual))(theta), jax.grad(expected)(theta), rtol=3e-11, atol=3e-11
    )
    assert_close(
        jax.jvp(actual, (theta,), (direction,))[1],
        jax.jvp(expected, (theta,), (direction,))[1],
        rtol=3e-11,
        atol=3e-11,
    )


def test_builders_validate_structure():
    for operators in ((), (stx.identity(2),)):
        with pytest.raises(ValueError, match="at least two"):
            stx.kron_sum(*operators)
    with pytest.raises(TypeError, match="operator"):
        stx.kron_sum(stx.identity(2), np.eye(2))
    with pytest.raises(ValueError, match="square"):
        stx.kron_sum(stx.identity(2), stx.dense(np.ones((2, 3))))
    for n in (0, -1):
        with pytest.raises(ValueError, match="positive order"):
            stx.structures.tridiagonal_toeplitz(n)
    with pytest.raises(ValueError, match="rank 0"):
        stx.structures.tridiagonal_toeplitz(3, diagonal=np.ones(2), off_diagonal=-1.0)
    with pytest.raises(ValueError, match="real coefficients"):
        stx.structures.tridiagonal_toeplitz(3, diagonal=2.0, off_diagonal=1j)
    assert isinstance(stx.structures.tridiagonal_toeplitz(1), Operator)
    assert_close(
        stx.structures.tridiagonal_toeplitz(1).matvec(jnp.ones(1)), [2.0], rtol=3e-11, atol=3e-11
    )
    assert_close(
        stx.compute(stx.solve(stx.structures.tridiagonal_toeplitz(1), jnp.ones(1)), limits=LIMITS),
        [0.5],
        rtol=3e-11,
        atol=3e-11,
    )


@pytest.mark.parametrize("backend", ("numpy", "torch"))
@pytest.mark.parametrize("variable", (0, 1))
@pytest.mark.parametrize("x64", (False, True))
def test_tridiagonal_scalar_literals_match_backend(backend, variable, x64):
    coefficients = [3.0, -0.2]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        parameter = torch.tensor(coefficients[variable], dtype=torch.float64, requires_grad=True)
        eye = torch.eye(6, dtype=torch.float64)
    else:
        parameter = np.asarray(coefficients[variable])
        eye = np.eye(6)
    coefficients[variable] = parameter
    rhs = eye[:, 0]
    with jax.enable_x64(x64), stx.use_backend(backend):
        a = stx.kron_sum(
            stx.structures.tridiagonal_toeplitz(
                3, diagonal=coefficients[0], off_diagonal=coefficients[1]
            ),
            stx.structures.tridiagonal_toeplitz(2, diagonal=2.0, off_diagonal=-0.1),
        ) + 0.4 * stx.identity(6)
        solution, result = stx.results((stx.solve(a, rhs), stx.logdet(a)), limits=LIMITS)
        matrix = a.matvec(eye)
    assert solution.ok and result.ok
    if backend == "torch":
        torch.testing.assert_close(
            solution.value, torch.linalg.solve(matrix, rhs), rtol=1e-11, atol=1e-11
        )
        expected = torch.linalg.slogdet(matrix)[1]
        torch.testing.assert_close(result.value, expected, rtol=1e-11, atol=1e-11)
        with jax.enable_x64(x64):
            actual_grad = torch.autograd.grad(result.value, parameter, retain_graph=True)[0]
            expected_grad = torch.autograd.grad(expected, parameter)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=1e-11)
    else:
        assert_close(solution.value, np.linalg.solve(matrix, rhs), rtol=3e-11, atol=3e-11)
        assert_close(result.value, np.linalg.slogdet(matrix)[1], rtol=3e-11, atol=3e-11)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("dst", "dct", "circulant"))
def test_distinct_stencils_share_one_family(kind):
    a, b = stencil(kind, 3, 2.0), stencil(kind, 3, 3.0)
    c, d = stencil(kind, 4, 4.0), stencil(kind, 4, 5.0)
    operator = stx.kron(a, c) + 0.4 * stx.kron(b, d) + 0.7 * stx.identity(12)
    query = stx.solve(operator, jnp.arange(12.0))
    plan = stx.plan(query, limits=LIMITS)
    assert "factor_transform_algebra" in {rule.name for rule in plan.rules_used}
    expected = jnp.linalg.solve(operator.matvec(jnp.eye(12)), jnp.arange(12.0))
    assert_close(plan.results(query).unwrap(), expected, rtol=3e-11, atol=3e-11)
    check_axis_separation(query, expected)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("dst", "circulant"))
def test_separable_sample_covariance_and_derivative(kind):
    def operator(theta):
        return stx.assume(
            stx.kron_sum(stencil(kind, 2, theta), stencil(kind, 3, 3.0)) + 0.4 * stx.identity(6),
            stx.positive_definite,
        )

    key = jax.random.key(23)
    a = operator(jnp.array(2.0))
    queries = (stx.solve(a, jnp.ones(6)), stx.sample(a, key, num_samples=16000))
    plan = stx.plan(queries, limits=LIMITS)
    solve, draw = plan.results(queries)
    assert solve.ok and draw.ok
    np.testing.assert_allclose(np.cov(draw.value), a.matvec(jnp.eye(6)), rtol=0.04, atol=0.12)

    def sample(theta):
        return stx.compute(stx.sample(operator(theta), key), limits=LIMITS)

    theta = jnp.array(2.0)
    direction = jnp.array(0.2)
    tangent = jax.jvp(sample, (theta,), (direction,))[1]
    epsilon = 1e-5
    np.testing.assert_allclose(
        tangent,
        (sample(theta + epsilon * direction) - sample(theta - epsilon * direction)) / (2 * epsilon),
        rtol=1e-7,
        atol=1e-8,
    )
    assert_close(
        jax.grad(lambda t: sample(t).sum())(theta) * direction,
        tangent.sum(),
        rtol=3e-11,
        atol=3e-11,
    )


def test_two_axis_builder_uses_schur_adi_and_exponential():
    from scipy.linalg import expm

    a = jnp.array([[2.0, 0.3], [0.0, 3.0]])
    b = jnp.array([[3.0, 0.4], [-0.2, 2.0]])
    operator = stx.kron_sum(stx.dense(a), stx.dense(b))
    matrix = jnp.kron(a, jnp.eye(2)) + jnp.kron(jnp.eye(2), b)
    rhs = jnp.arange(4.0)
    for query, rule, expected in (
        (stx.solve(operator, rhs), "sylvester", jnp.linalg.solve(matrix, rhs)),
        (stx.expm(operator) @ rhs, "exponential_kronecker_sum", expm(matrix) @ rhs),
    ):
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
        assert rule in plan.explain()
        answer = plan.results(query)
        assert answer.ok
        assert_close(answer.value, expected, rtol=3e-11, atol=3e-11)
    a = stx.banded((jnp.full(2, -0.2), jnp.full(3, 2.0), jnp.full(2, -0.2)), (-1, 0, 1))
    operator = stx.kron_sum(a, a)
    rhs = jnp.arange(9.0)
    query = stx.solve(
        operator, rhs, method=stx.methods.ADI(bounds=((1.5, 2.5), (1.5, 2.5)), rtol=1e-10)
    )
    plan = stx.plan(query, limits=LIMITS)
    assert "solve_adi" in plan.explain()
    answer = plan.results(query)
    assert answer.ok
    assert_close(operator.matvec(answer.value), rhs, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "sizes",
            [
                (2, 3),
                pytest.param((2, 3, 4), marks=pytest.mark.slow),
                pytest.param((2, 2, 2, 2), marks=pytest.mark.slow),
            ],
        ),
        ("kind", ("dst", "dct", "circulant", "dense")),
    )
)
def test_shifted_kronecker_sum_queries_smoke(kind, sizes):
    test_shifted_kronecker_sum_queries(kind, sizes)


@pytest.mark.parametrize(*representative_cases(("kind", ("dst", "dct", "circulant", "dense"))))
def test_separable_differentials_smoke(kind):
    test_separable_differentials(kind)


@pytest.mark.parametrize(*representative_cases(("kind", ("dst", "dct", "circulant"))))
def test_distinct_stencils_share_one_family_smoke(kind):
    test_distinct_stencils_share_one_family(kind)


@pytest.mark.parametrize(*representative_cases(("kind", ("dst", "circulant"))))
def test_separable_sample_covariance_and_derivative_smoke(kind):
    test_separable_sample_covariance_and_derivative(kind)
