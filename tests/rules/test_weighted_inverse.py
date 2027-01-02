"""The inverse of a weighted operator keeps its weight, and plans as if it were divided out."""

import signal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.operators import Inverse, Sum, same
from structax.operators.builders import computed_inverse

PD = stx.positive_definite
EXACT = (1.0, -1, 2, -4, 0.5, 2j, 1 + 1j, 2**70)
ROUNDED = (3, -3, 5, 0.3, 1 + 2j, 2**60 + 1, 2**2000)
# A reciprocal that is zero, subnormal or not finite is not a usable exact reciprocal.
UNUSABLE = (2.0**1023, 5e-324, float("inf"), float("nan"))


def _matrix(dtype=np.float64, n=6):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(n, n)) + 5 * np.eye(n)
    return (a + 0.5j * rng.normal(size=(n, n)) if np.dtype(dtype).kind == "c" else a).astype(dtype)


def _band(n=6):
    return stx.banded((4 * np.ones(n), -np.ones(n - 1), -np.ones(n - 1)), (0, -1, 1), PD)


def _spd():
    return stx.dense(_matrix() @ _matrix().T / 20 + np.eye(6), PD)


@pytest.mark.parametrize("weight", EXACT)
def test_an_exact_reciprocal_leaves_the_inverse(weight):
    a = stx.dense(_matrix())
    result = stx.inv(weight * a) if weight != 1 else stx.inv(Sum((weight,), (a,)))
    assert type(result) is Sum
    assert result.weights == (1 / weight,) and same(result.terms[0], stx.inv(a))


@pytest.mark.parametrize("weight", ROUNDED + UNUSABLE)
def test_any_other_literal_stays_in_the_inverse(weight):
    a = stx.dense(_matrix())
    for part in (a, stx.inv(a), stx.identity(6)):
        scaled = Sum((weight,), (part,))
        result = stx.inv(scaled)
        assert type(result) is Inverse and result.operand is scaled


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_array_weight_stays_in_the_inverse(dtype):
    a, weight = stx.dense(_matrix(dtype)), np.array(2.0, dtype)
    for part in (a, stx.inv(a)):
        result = stx.inv(weight * part)
        assert type(result) is Inverse and result.operand.weights[0] is weight


def test_nested_inverses_and_products():
    a, b = stx.dense(_matrix()), stx.diag(np.arange(1.0, 7.0))
    assert same(stx.inv(stx.inv(3 * a)), 3 * a)
    assert same(stx.inv(stx.inv(3 * stx.inv(a))), 3 * stx.inv(a))
    assert same((3 * a).H, stx.inv(stx.inv(3 * a).H))
    # The user wrote this rounded weight, so it is the exact one.
    explicit = (1 / 3) * stx.inv(a)
    assert explicit.weights == (1 / 3,) and same(explicit.terms[0], stx.inv(a))
    product = stx.inv((3 * a) @ b)
    with stx.use_backend("numpy"):
        actual = stx.to_dense(product)
    np.testing.assert_allclose(
        actual, np.linalg.inv(3 * _matrix() @ np.diag(np.arange(1.0, 7.0))), rtol=1e-12
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("weight", [3, -3, 0.3, 2, 0.5, -4, 1 + 2j, "array"])
def test_queries_agree_with_dense_algebra(backend, dtype, weight):
    a = _matrix(dtype)
    if isinstance(weight, complex) and a.dtype.kind != "c":
        pytest.skip("a complex weight needs a complex operator for a fixed result dtype")
    value = 3.0 if weight == "array" else weight
    w = backend.array(np.array(3.0, dtype)) if weight == "array" else weight
    op, b = stx.dense(backend.array(a)), backend.array(np.ones(6, dtype))
    tolerance = 200 * np.finfo(dtype).eps
    wide = a.astype(np.complex128)
    for inverse, dense in (
        (stx.inv(w * op), np.linalg.inv(value * wide)),
        (stx.inv(stx.inv(w * op)), value * wide),
        (stx.inv(w * stx.inv(op)), wide / value),
    ):
        sign, logdet = np.linalg.slogdet(dense)
        queries = (
            inverse @ b,
            stx.diagonal(inverse),
            stx.trace(inverse @ op),
            stx.solve(inverse + op, b),
            stx.slogdet(inverse),
        )
        *answers, determinant = stx.compute(queries)
        expected = (
            dense.sum(axis=1),
            np.diag(dense),
            np.trace(dense @ wide),
            np.linalg.solve(dense + wide, np.ones(6)),
        )
        for answer, reference in zip(answers, expected, strict=True):
            answer = to_host_array(answer)
            assert answer.dtype == dtype
            np.testing.assert_allclose(
                answer, reference, atol=tolerance * np.abs(reference).max(), rtol=0
            )
        np.testing.assert_allclose(to_host_array(determinant[0]), sign, atol=tolerance)
        np.testing.assert_allclose(to_host_array(determinant[1]), logdet, atol=tolerance * 20)


def _cancelled_trace(a, weight):
    return stx.trace(stx.inv(weight * a) @ a)


# Each query has a structured plan only if A⁻¹ itself is exposed.
STRUCTURED = {
    "cancelled product": lambda w: _cancelled_trace(_spd(), w),
    "block sum": lambda w: stx.solve(
        stx.inv(w * stx.block_diag(stx.dense(_matrix(n=3)), stx.diag(np.ones(3))))
        + stx.diag(np.arange(1.0, 7.0)),
        np.ones(6),
    ),
    "updated diagonal": lambda w: stx.solve(
        stx.inv(w * (stx.diag(np.arange(1.0, 7.0), PD) + stx.low_rank(np.ones((6, 1)))))
        + stx.diag(np.arange(2.0, 8.0)),
        np.ones(6),
    ),
}


def _flops(query, **options):
    return stx.plan(query, **options).cost().compute.flops


@pytest.mark.parametrize("name", STRUCTURED)
@pytest.mark.parametrize("weight", [3, 0.3])
def test_a_rounded_reciprocal_plans_like_an_exact_one(name, weight):
    build = STRUCTURED[name]
    with stx.use_backend("numpy"):
        assert _flops(build(weight)) <= 1.1 * _flops(build(2))


def test_without_the_rewrite_the_structure_is_lost():
    rules = stx.api.default_rules.without("distribute_weighted_inverse")
    query = STRUCTURED["cancelled product"](3)
    with stx.use_backend("numpy"):
        assert _flops(query, rules=rules) > 1.5 * _flops(query)


@pytest.mark.parametrize("weight", [3, 2, np.array(3.0)])
def test_an_inverted_inverse_keeps_its_check(weight):
    a, b = stx.dense(_matrix()), stx.diag(np.arange(1.0, 7.0))
    for part in (stx.inv(a), stx.inv(a) @ b, stx.kron(stx.inv(a), b)):
        scaled = Sum((weight,), (part,))
        result = computed_inverse(scaled)
        assert type(result) is Inverse and result.operand is scaled
    # Nothing is dropped here, so a rounded literal leaves the inverse.
    distributed = computed_inverse(3 * a)
    assert distributed.weights == (1 / 3,) and same(distributed.terms[0], stx.inv(a))


@pytest.fixture
def deadline():
    """Fail a plan that never ends, far above the few seconds that it needs."""

    def expire(*_):
        pytest.fail("the plan did not end in 60 s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("weight", [3, np.array(3.0)], ids=["literal", "array"])
def test_an_inverted_low_rank_update_ends(weight, deadline):
    """An expanded inverse under another inverse equals the update that it came from."""
    d, u = np.arange(1.0, 7.0), np.ones((6, 1))
    updated = stx.diag(d, PD) + stx.low_rank(u)
    query = stx.solve(stx.inv(weight * stx.inv(updated)) + stx.diag(d + 1), np.ones(6))
    expected = np.linalg.solve((np.diag(d) + u @ u.T) / 3 + np.diag(d + 1), np.ones(6))
    with stx.use_backend("numpy"):
        if isinstance(weight, np.ndarray):
            with pytest.raises(stx.PlanningError, match="max_dense_entries"):
                stx.plan(query)
        limits = stx.Limits(max_dense_entries=36)
        answer = stx.results(query, limits=limits)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected, rtol=1e-12)


@pytest.mark.parametrize("weight", [3, 2])
def test_a_scaled_solve_shares_the_factorization(weight):
    spd = _matrix() @ _matrix().T
    a, b = stx.dense(spd, PD), np.ones(6)
    queries = stx.solve(a, b), stx.solve(weight * a, b), stx.logdet(stx.inv(weight * a))
    with stx.use_backend("numpy"):
        plan = stx.plan(queries)
        x, y, logdet = (r.value for r in plan.results(queries))
    assert sum(ins.op == "cholesky" for ins in plan._program.body) == 1
    np.testing.assert_allclose(x, np.linalg.solve(spd, b), rtol=1e-10)
    np.testing.assert_allclose(y, x / weight, rtol=1e-14)
    np.testing.assert_allclose(logdet, -np.linalg.slogdet(weight * spd)[1], rtol=1e-12)


@pytest.mark.parametrize("weight", [3, 2, np.array(3.0)])
def test_a_named_solve_reads_an_inverse_written_apart(weight):
    a, b = _spd(), np.ones(36)
    inverse = stx.assume(stx.kron(weight * stx.inv(a), stx.inv(a)), PD)
    method = stx.methods.CG(rtol=1e-12, preconditioner=None)
    with stx.use_backend("numpy"):
        answer = stx.results(stx.apply(inverse, b, method=method))
    assert answer.ok
    x = np.linalg.solve(a.matrix, np.ones(6))
    np.testing.assert_allclose(answer.value, weight * np.kron(x, x), rtol=1e-9)


CHECKED = {
    "solve": lambda op, b: stx.solve(op, b),
    "logdet": lambda op, b: stx.slogdet(op),
    "solve and trace": lambda op, b: (stx.solve(op, b), stx.trace(op)),
}


def _checked(name, weight, entries):
    """Results for (w A⁻¹)⁻¹ + diag(1, 2)."""
    a = stx.diag(np.array(entries))
    op = stx.inv(weight * stx.inv(a)) + stx.diag(np.array([1.0, 2.0]))
    with stx.use_backend("numpy"):
        answers = stx.results(CHECKED[name](op, np.ones(2)))
    return answers if type(answers) is tuple else (answers,)


@pytest.mark.parametrize("name", CHECKED)
@pytest.mark.parametrize("weight", [3, np.array(3.0)], ids=["literal", "array"])
def test_a_healthy_inverted_inverse_is_ok(name, weight):
    answers = _checked(name, weight, [2.0, 4.0])
    assert all(answer.status == stx.Status.OK for answer in answers)
    expected = {
        "solve": ([0.6, 0.3],),
        "logdet": ((1.0, np.log(50 / 9)),),
        "solve and trace": ([0.6, 0.3], 5.0),
    }
    for answer, value in zip(answers, expected[name], strict=True):
        np.testing.assert_allclose(np.asarray(answer.value), value, rtol=1e-14)


@pytest.mark.parametrize("name", CHECKED)
@pytest.mark.parametrize("weight", [np.inf, 0.0, np.nan])
def test_an_unusable_array_weight_is_reported(name, weight):
    for answer in _checked(name, np.array(weight), [2.0, 4.0]):
        assert answer.status == stx.Status.UNRESOLVED
        assert np.isnan(answer.value[-1] if name == "logdet" else answer.value).all()


@pytest.mark.parametrize("name", CHECKED)
@pytest.mark.parametrize("weight", [3, np.array(3.0)], ids=["literal", "array"])
def test_a_singular_inner_inverse_is_reported(name, weight):
    for answer in _checked(name, weight, [0.0, 4.0]):
        assert answer.status == stx.Status.UNRESOLVED
        assert np.isnan(answer.value[-1] if name == "logdet" else answer.value).all()


@pytest.mark.parametrize("weight", [3, np.array(3.0)], ids=["literal", "array"])
def test_an_inverted_banded_inverse_is_not_cancelled_in_a_sum(weight):
    """Only w⁻¹ A would keep the sum banded, and it would drop the check of A."""
    d = np.arange(1.0, 7.0)
    query = stx.solve(stx.inv(weight * stx.inv(_band())) + stx.diag(d), np.ones(6))
    band = np.diag(4 * np.ones(6)) - np.eye(6, k=1) - np.eye(6, k=-1)
    with stx.use_backend("numpy"):
        with pytest.raises(stx.PlanningError, match="max_dense_entries"):
            stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        answer = stx.results(query, limits=stx.Limits(max_dense_entries=36))
    assert answer.status == stx.Status.OK
    expected = np.linalg.solve(band / 3 + np.diag(d), np.ones(6))
    np.testing.assert_allclose(answer.value, expected, rtol=1e-12)


@pytest.mark.parametrize("entries", [0, 36])
@pytest.mark.parametrize("weight", [3, np.array(3.0)], ids=["literal", "array"])
def test_an_inverted_banded_inverse_reports_a_singular_matrix(weight, entries):
    def results(ends):
        main = np.array([ends, 2.0, 2.0, 2.0, 2.0, ends])
        a = stx.banded((main, -np.ones(5), -np.ones(5)), (0, -1, 1))
        op = stx.inv(weight * stx.inv(a))
        limits = stx.Limits(max_dense_entries=entries)
        with stx.use_backend("numpy"):
            return stx.results((op @ np.ones(6), stx.slogdet(op)), limits=limits)

    # The rows of the path-graph Laplacian sum to zero.
    applied, determinant = results(1.0)
    assert applied.status == determinant.status == stx.Status.UNRESOLVED
    assert np.isnan(applied.value).all() and np.isnan(determinant.value[1])
    assert [answer.status for answer in results(2.0)] == [stx.Status.OK] * 2


@pytest.mark.parametrize("weight", [np.inf, 0.0, np.nan])
def test_an_unusable_array_weight_is_reported_without_a_sum(weight):
    a = stx.diag(np.array([2.0, 4.0]))
    with stx.use_backend("numpy"):
        for inverse in (stx.inv(np.array(weight) * a), stx.inv(np.array(weight) * stx.inv(a))):
            for query in (inverse @ np.ones(2), stx.trace(inverse @ a)):
                answer = stx.results(query)
                assert not answer.ok and np.isnan(answer.value).all()


def test_derivatives_under_compilation():
    b = jnp.arange(1.0, 5.0)

    def literal(d):
        return stx.compute(stx.quadratic_form(stx.inv(3 * stx.diag(d, PD)), b))

    def array(d, w):
        return stx.compute(stx.quadratic_form(stx.inv(w * stx.inv(stx.diag(d, PD))), b))

    d = jnp.array([1.0, 2.0, 3.0, 5.0])
    np.testing.assert_allclose(jax.jit(jax.grad(literal))(d), -(b**2) / (3 * d**2), rtol=1e-6)
    gradient = jax.jit(jax.grad(array, argnums=(0, 1)))(d, jnp.array(3.0))
    np.testing.assert_allclose(gradient[0], b**2 / 3, rtol=1e-6)
    np.testing.assert_allclose(gradient[1], -jnp.sum(b**2 * d) / 9, rtol=1e-6)
