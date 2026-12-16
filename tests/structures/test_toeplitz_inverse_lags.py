"""Lags and entries of a Toeplitz inverse from its first and last columns."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.ir.program import column_loops

PD = stx.positive_definite
NO_DENSE = stx.Limits(max_dense_entries=0)
TURNS = {
    "plain": (lambda a: a, lambda m: m),
    "transpose": (lambda a: a.T, lambda m: m.T),
    "adjoint": (lambda a: a.H, lambda m: m.conj().T),
}


def problem(n, dtype, definite, *, seed=0):
    rng = np.random.default_rng(seed)

    def draw():
        value = rng.normal(size=n)
        return value + 1j * rng.normal(size=n) if dtype is complex else value

    column, row = draw(), draw()
    column[0] = row[0] = 3.0 * n
    if definite:
        row = column.conj()
    lag = np.arange(n)[:, None] - np.arange(n)
    return column, row, np.where(lag >= 0, column[abs(lag)], row[abs(lag)])


def build(column, row, definite):
    return stx.toeplitz(column, PD) if definite else stx.toeplitz(column, row=row)


def check_lags(backend, n, dtype, definite, turn):
    convert = backend.array
    column, row, matrix = problem(n, dtype, definite)
    turned, turned_dense = TURNS[turn]
    inverse = turned(stx.inv(build(convert(column), convert(row), definite)))
    expected = turned_dense(np.linalg.inv(matrix))
    for offset in sorted({0, 1, -2, n - 1, 1 - n, n, -n - 1}):
        result = stx.results(stx.diagonal(inverse, offset), limits=NO_DENSE)
        assert np.all(to_host_array(result.ok)), (offset, result)
        np.testing.assert_allclose(
            to_host_array(result.value), np.diagonal(expected, offset), rtol=1e-12, atol=1e-14
        )
    rows, cols = (index.ravel() for index in np.indices((n, n)))
    query = stx.entries(inverse, convert(rows), convert(cols))
    result = stx.results(query, limits=NO_DENSE)
    assert np.all(to_host_array(result.ok)), result
    np.testing.assert_allclose(
        to_host_array(result.value), expected.ravel(), rtol=1e-12, atol=1e-14
    )


AXES = (
    ("n", (1, 2, 3, 9)),
    ("dtype", (float, complex)),
    ("definite", (True, False)),
    ("turn", tuple(TURNS)),
)


@pytest.mark.slow
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("n", (1, 2, 3, 9))
def test_inverse_lags(float64_backend, n, dtype, definite, turn):
    check_lags(float64_backend, n, dtype, definite, turn)


@pytest.mark.parametrize(*representative_cases(*AXES, count=None))
def test_inverse_lags_smoke(float64_backend, n, dtype, definite, turn):
    check_lags(float64_backend, n, dtype, definite, turn)


@pytest.mark.parametrize("definite,growth", ((True, 6), (False, 17)))
def test_no_column_loop_or_dense_inverse(definite, growth):
    """Past a Levinson factorization the work grows almost linearly with the order. Two
    solves with a general factorization are quadratic. One per column would be cubic."""
    with stx.use_backend("numpy"):
        work = []
        for n in (64, 256):
            column, row, _ = problem(n, float, definite)
            query = stx.diagonal(stx.inv(build(column, row, definite)), 3)
            plan = stx.plan(query, limits=NO_DENSE)
            assert column_loops(plan._program) == 0
            assert "diagonal_inverse_toeplitz" in plan.explain()
            (cost,) = plan.cost().queries.values()
            work.append(cost.flops.value)
    assert work[1] < growth * work[0]


def statuses(column, row, definite, convert):
    inverse = stx.inv(build(convert(column), convert(row), definite))
    index = convert(np.array([0, 2])), convert(np.array([1, 0]))
    codes = []
    for query in (
        stx.diagonal(inverse),
        stx.diagonal(inverse, 1),
        stx.diagonal(inverse, -2),
        stx.entries(inverse, *index),
    ):
        result = stx.results(query, limits=NO_DENSE)
        code = int(np.max(to_host_array(result.status)))
        if code:
            assert np.isnan(to_host_array(result.value)).all()
        codes.append(code)
    return codes


def test_failures_are_reported(float64_backend):
    convert = float64_backend.array
    singular = np.ones(4)
    indefinite = np.array([1.0, 2.0, 0.0, 0.0])
    violated = [int(stx.Status.VIOLATED)] * 4
    assert statuses(indefinite, indefinite, True, convert) == violated
    assert all(statuses(singular, singular, True, convert))
    assert all(statuses(singular, singular, False, convert))
    # A smooth covariance without noise is singular to working precision.
    smooth = np.exp(-0.5 * (np.arange(24) / 6.0) ** 2)
    assert all(statuses(smooth, smooth, True, convert))
    assert all(statuses(smooth, smooth, False, convert))
    nonfinite = np.array([4.0, np.nan, 0.0, 0.0])
    assert all(statuses(nonfinite, nonfinite, True, convert))
    # The formula divides by the corner of the inverse. It is zero for this
    # nonsingular permutation, so the answer must not be reported as valid.
    corner = np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
    lag = np.arange(4)[:, None] - np.arange(4)
    expected = np.linalg.inv(np.where(lag >= 0, corner[0][abs(lag)], corner[1][abs(lag)]))
    for offset in (0, 1, -2):
        query = stx.diagonal(stx.inv(build(convert(corner[0]), convert(corner[1]), False)), offset)
        result = stx.results(query, limits=NO_DENSE)
        value = to_host_array(result.value)
        assert np.isnan(value).all() or np.allclose(value, np.diagonal(expected, offset))


def test_valid_answers_are_accurate():
    """Whenever a nearly singular matrix is accepted, its inverse lags have correct digits."""
    mp = pytest.importorskip("mpmath")
    n, accepted = 16, 0
    lag = abs(np.arange(n)[:, None] - np.arange(n))
    with stx.use_backend("numpy"), mp.workdps(40):
        for noise in 10.0 ** -np.arange(2, 17, 2):
            column = np.exp(-0.5 * (np.arange(n) / 4.0) ** 2)
            column[0] += noise
            exact = np.array((mp.matrix(column[lag].tolist()) ** -1).tolist(), dtype=float)
            for definite in (True, False):
                inverse = stx.inv(build(column, column, definite))
                for offset in (0, 1, -3):
                    result = stx.results(stx.diagonal(inverse, offset), limits=NO_DENSE)
                    if result.ok:
                        accepted += 1
                        expected = np.diagonal(exact, offset)
                        error = np.max(np.abs(result.value - expected)) / np.max(abs(expected))
                        assert error < 5e-3, (noise, definite, offset, error)
    assert accepted >= 24


def test_out_of_range_coordinates_are_refused(float64_backend):
    convert = float64_backend.array
    column, row, _ = problem(5, float, True)
    query = stx.entries(
        stx.inv(build(convert(column), convert(row), True)),
        convert(np.array([0, 5])),
        convert(np.array([1, 1])),
    )
    result = stx.results(query, limits=NO_DENSE)
    assert np.all(to_host_array(result.status) == int(stx.Status.VIOLATED))


@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("definite", (True, False))
def test_lag_derivatives(definite, dtype):
    n = 7
    column, row, _ = problem(n, dtype, definite, seed=4)
    column, row = jnp.asarray(column), jnp.asarray(row)
    rng = np.random.default_rng(9)
    index = jnp.array([0, 3, 6]), jnp.array([5, 3, 1])
    lag = np.arange(n)[:, None] - np.arange(n)

    def dense_inverse(c):
        upper = jnp.conj(c) if definite else row
        return jnp.linalg.inv(jnp.where(lag >= 0, c[abs(lag)], upper[abs(lag)]))

    # The diagonal of a Hermitian matrix is real, so only real changes of it are valid.
    def project(c):
        return jnp.concatenate((jnp.real(c[:1]) + 0 * c[:1], c[1:]))

    def inverse(c):
        return stx.inv(build(c, row, definite))

    cases = [
        (
            lambda c, h=h: stx.diagonal(inverse(c), h),
            lambda c, h=h: jnp.diagonal(dense_inverse(c), h),
        )
        for h in (0, 2, -3)
    ]
    cases.append((lambda c: stx.entries(inverse(c), *index), lambda c: dense_inverse(c)[index]))
    tangent = jnp.asarray(problem(n, dtype, True, seed=5)[0])
    for query, reference in cases:
        shape = reference(column).shape
        weight = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

        def structured(c, query=query):
            return stx.compute(query(project(c)), limits=NO_DENSE)

        def loss(function, weight=weight):
            return lambda c: jnp.real(jnp.sum(weight * function(c)))

        def expected(c, reference=reference):
            return reference(project(c))

        np.testing.assert_allclose(
            jax.jit(jax.grad(loss(structured)))(column),
            jax.grad(loss(expected))(column),
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            jax.jvp(structured, (column,), (tangent,))[1],
            jax.jvp(expected, (column,), (tangent,))[1],
            rtol=1e-10,
            atol=1e-12,
        )


def test_reverse_mode_has_no_column_loop():
    with stx.use_backend("jax"):
        column, row, _ = problem(16, float, True)
        inverse = stx.inv(build(jnp.asarray(column), None, True))
        for offset in (0, 3, -5):
            plan = stx.plan(stx.diagonal(inverse, offset), limits=NO_DENSE)
            assert column_loops(plan._derivative_program("reverse")) == 0


@pytest.mark.torch
def test_torch_lag_gradient():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        column = torch.tensor([5.0, 1.0, 0.5, 0.2], dtype=torch.float64, requires_grad=True)
        value = stx.compute(stx.diagonal(stx.inv(stx.toeplitz(column, PD)), 1), limits=NO_DENSE)
        actual = torch.autograd.grad(value.square().sum(), column)[0]
        lag = torch.abs(torch.arange(4)[:, None] - torch.arange(4))
        expected = torch.diagonal(torch.linalg.inv(column[lag]), 1).square().sum()
        torch.testing.assert_close(actual, torch.autograd.grad(expected, column)[0])


@pytest.mark.parametrize("dtype,exponent", (("f4", 15), ("f8", 120)))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_derivatives_are_homogeneous_at_extreme_scales(definite, complex_data, dtype, exponent):
    """inv(c T) = inv(T) / c, so the derivative along c itself is minus the value. Both end
    columns of the inverse are representable there, while products of them are not."""
    column = np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0])
    if complex_data:
        column = column + 0.2j * np.eye(8)[1]
    signs = np.array([1, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype)
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    queries = {
        "diagonal": lambda t: stx.diagonal(stx.inv(t)),
        "upper": lambda t: stx.diagonal(stx.inv(t), 1),
        "lower": lambda t: stx.diagonal(stx.inv(t), -2),
        "trace": lambda t: stx.trace(stx.inv(t)),
        "entries": lambda t: stx.entries(stx.inv(t), np.array([0, 3]), np.array([2, 3])),
    }
    tolerance = 400 * np.finfo(dtype).eps
    for power in (-exponent, 0, exponent):
        c = jnp.asarray((column * 10.0**power).astype(stored))
        for name, build in queries.items():

            def f(c, build=build):
                t = stx.toeplitz(c, PD) if definite else stx.toeplitz(c, row=c * signs)
                return stx.compute(build(t))

            value, tangent = jax.jvp(f, (c,), (c,))
            assert jnp.isfinite(value).all(), (name, power)
            size = jnp.max(jnp.abs(value))
            assert jnp.max(jnp.abs(tangent + value)) <= tolerance * size, (name, power)
            # The pullback g of w satisfies Re Σ g c = Re Σ w ḟ, with ḟ = −f along c.
            w = jnp.conj(value) / size
            (gradient,) = jax.vjp(f, c)[1](w)
            paired = jnp.sum((gradient * c).real) / size
            expected = -jnp.sum(jnp.abs(w) ** 2)
            assert abs(paired - expected) <= tolerance * abs(expected), (name, power)


@pytest.mark.parametrize("scale", (1e-20, 1.0, 1e18))
def test_logdet_gradient_is_homogeneous_at_extreme_scales(scale):
    """log det(c T) = n log c + log det T, so the derivative along c itself is n."""
    c = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]) * scale, jnp.float32)

    def f(c):
        return stx.compute(stx.logdet(stx.toeplitz(c, PD)))

    np.testing.assert_allclose(jax.jvp(f, (c,), (c,))[1], 8, rtol=1e-5)
    np.testing.assert_allclose(jnp.sum(jax.grad(f)(c) * c), 8, rtol=1e-5)
