"""Lags and entries of a Toeplitz inverse from its first and last columns."""

from itertools import permutations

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


INVERSE_QUERIES = {
    "diagonal": (lambda a: stx.diagonal(a), lambda m: np.diagonal(m)),
    "upper": (lambda a: stx.diagonal(a, 1), lambda m: np.diagonal(m, 1)),
    "lower": (lambda a: stx.diagonal(a, -2), lambda m: np.diagonal(m, -2)),
    "trace": (lambda a: stx.trace(a), lambda m: np.trace(m)),
    "entries": (
        lambda a: stx.entries(a, np.array([0, 3]), np.array([2, 3])),
        lambda m: m[np.array([0, 3]), np.array([2, 3])],
    ),
}


@pytest.mark.parametrize("name", INVERSE_QUERIES)
@pytest.mark.parametrize(
    "scale,dtype", ((1e18, "f4"), (1e-18, "f4"), (1e150, "f8"), (1e-150, "f8"))
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_each_lag_derivative_at_extreme_scales(definite, complex_data, scale, dtype, name):
    """Along one stored entry of t T the derivative is the one of T over t². It can be
    representable while terms of its sum are not, so each entry is checked on its own, in
    both directions. The exact answer comes from the dense inverse at unit scale."""
    n = 8
    column, row = np.zeros(n, complex), np.zeros(n, complex)
    column[:2], row[:2] = (2, 0.25), (2, -0.125)
    if complex_data:
        column[1] += 0.2j
        row[1] += 0.1j
    if definite:
        row = column.conj()
    lag = np.arange(n)[:, None] - np.arange(n)

    def matrix(c, r):
        return np.where(lag >= 0, c[abs(lag)], r[abs(lag)])

    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)

    def store(values):
        values = values if complex_data else values.real
        return jnp.asarray((values * scale).astype(stored))

    query, read = INVERSE_QUERIES[name]
    inverse = np.linalg.inv(matrix(column, row))
    arguments = (store(column),) if definite else (store(column), store(row))

    def f(column, row=None):
        return stx.compute(query(stx.inv(build(column, row, definite))))

    value, pullback = jax.vjp(f, *arguments)
    weight = np.arange(1, value.size + 1).reshape(value.shape) / value.size
    gradients = pullback(jnp.asarray(weight.astype(value.dtype)))
    push = jax.jit(lambda *tangents: jax.jvp(f, arguments, tangents)[1])
    expected, reverse, forward = [], [], []
    for side in range(len(arguments)):
        for k in range(side, n):
            for unit in (1, 1j) if complex_data and not (definite and k == 0) else (1,):
                step = unit * np.eye(n)[k]
                sides = [np.zeros(n, complex), np.zeros(n, complex)]
                sides[side] = step
                change = matrix(*((step, np.conj(step)) if definite else sides))
                expected.append(np.sum(weight * read(-inverse @ change @ inverse)).real)
                # Rescale in double precision, one factor at a time.
                g = complex(gradients[side][k]) * scale * scale
                reverse.append((g * unit).real)
                tangent = np.asarray(push(*map(store, sides[: len(arguments)])), complex)
                forward.append(np.sum(weight * tangent).real * scale)
    expected, reverse, forward = map(np.array, (expected, reverse, forward))
    representable = np.abs(expected) > 4 * float(np.finfo(dtype).tiny) * scale * scale
    assert representable.sum() >= 2
    tolerance = 200 * np.finfo(dtype).eps * np.max(np.abs(expected))
    np.testing.assert_allclose(
        reverse[representable], expected[representable], rtol=0, atol=tolerance
    )
    np.testing.assert_allclose(forward, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("compiled", (False, True))
def test_small_trace_gradient_entries_do_not_underflow(compiled, x64):
    """The gradient entry along the third lag is 2.18e-38, a normal float32 number."""
    with jax.enable_x64(x64):
        t = 1e18
        c = t * jnp.array([2.0, 0.25, 0, 0, 0, 0, 0, 0], jnp.float32)

        def f(c):
            return stx.compute(stx.trace(stx.inv(stx.toeplitz(c, PD))))

        gradient = (jax.jit(jax.grad(f)) if compiled else jax.grad(f))(c)
        for k, expected in ((1, 0.954910), (3, 0.021819829)):
            direction = t * jnp.eye(8, dtype=jnp.float32)[k]
            forward = t * jax.jvp(f, (c,), (direction,))[1]
            np.testing.assert_allclose(forward, expected, rtol=2e-6)
            np.testing.assert_allclose(t * jnp.dot(gradient, direction), forward, rtol=2e-6)


SUMMED_QUERIES = {
    "trace": (lambda a: stx.trace(a), np.trace),
    "diagonal": (lambda a: stx.diagonal(a), lambda m: np.sum(np.diagonal(m))),
    "entries": (
        lambda a: stx.entries(a, np.array([0, 1]), np.array([0, 1])),
        lambda m: m[0, 0] + m[1, 1],
    ),
}


@pytest.mark.parametrize("name", SUMMED_QUERIES)
@pytest.mark.parametrize(
    "scale,dtype", ((1e18, "f4"), (1e-18, "f4"), (1e150, "f8"), (1e-150, "f8"))
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_gradients_with_scaled_cotangents(definite, complex_data, scale, dtype, name):
    """The gradient of w q(inv(t T)) is w/t² times the one at t = 1. With w = t² it is of
    order one, while w times a positive power of t, or over one, can leave the range."""
    n = 8
    column, row = np.zeros(n, complex), np.zeros(n, complex)
    column[:2], row[:2] = (2, 0.25), (2, -0.125)
    if complex_data:
        column[1] += 0.2j
        row[1] += 0.1j
    if definite:
        row = column.conj()
    lag = np.arange(n)[:, None] - np.arange(n)
    inverse = np.linalg.inv(np.where(lag >= 0, column[abs(lag)], row[abs(lag)]))
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    arguments = tuple(
        jnp.asarray(((v if complex_data else v.real) * scale).astype(stored))
        for v in ((column,) if definite else (column, row))
    )
    query, read = SUMMED_QUERIES[name]

    def f(w, column, row=None):
        value = stx.compute(query(stx.inv(build(column, row, definite))))
        return jnp.sum((w * value).real)

    expected = []
    for side in range(len(arguments)):
        for k in range(n):
            sides = [(lag == k) * 1.0, (lag == -k) * (1.0 if k else 0.0)]
            changes = [sides[0] + sides[1]] if definite else [sides[side] * (side == 0 or k > 0)]
            if complex_data:
                odd = (sides[0] - sides[1]) * (k > 0) if definite else changes[0]
                changes.append(1j * odd)
            parts = [np.real(read(-inverse @ change @ inverse)) for change in changes]
            # JAX pairs a gradient g with a step d as Re(g d).
            expected.append(parts[0] - 1j * parts[1] if complex_data else parts[0])
    expected = np.array(expected)
    if (definite, complex_data, name) == (True, False, "trace"):
        np.testing.assert_allclose(expected[1], 0.9549102, rtol=1e-6)
    gradient = jax.grad(f, tuple(range(1, 1 + len(arguments))))
    tolerance = 200 * np.finfo(dtype).eps * np.max(np.abs(expected))
    for differentiate in (gradient, jax.jit(gradient)):
        for size in (1.0, 4.0, 0.125):
            seed = jnp.asarray(size * scale**2, dtype)
            actual = np.concatenate(differentiate(seed, *arguments))
            if definite and complex_data:
                # The promise makes the diagonal real, so only that part is defined.
                actual[0] = actual[0].real
            np.testing.assert_allclose(actual / size, expected, rtol=0, atol=tolerance)
        for zero in differentiate(jnp.zeros((), dtype), *arguments):
            assert not np.any(zero)


@pytest.mark.parametrize("scale", (1e18, 1.0, 1e-18))
def test_gradient_with_one_zero_cotangent(scale):
    """One seed is t² and the other is zero, so the zero must not set the scale."""
    c = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]) * scale, jnp.float32)
    unit = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]))

    def f(c):
        index = np.array([0, 1])
        return stx.compute(stx.entries(stx.inv(stx.toeplitz(c, PD)), index, index))

    (actual,) = jax.vjp(f, c)[1](jnp.asarray([0, scale**2], jnp.float32))
    (expected,) = jax.vjp(f, unit)[1](jnp.array([0.0, 1.0]))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5 * np.max(np.abs(expected)))


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize(
    "scale,dtype,seeds,columns",
    (
        (1e-18, "f4", (1.0, -1.0, 1e-36), (0, 0, 2)),
        (1e-150, "f8", (1.0, -1.0, 1e-300), (0, 0, 2)),
        (1e-8, "f4", (1e22, 0.0, 1e-17), (0, 1, 2)),
        (1.0, "f4", (1e36, 0.0, 1e-30), (0, 1, 2)),
        (1e18, "f4", (1e36, 0.0, 10.0), (0, 1, 2)),
        (1e150, "f8", (1e300, 0.0, 10.0), (0, 1, 2)),
        (1e18, "f4", (1e-2, 0.0, 1.0), (0, 1, 2)),
    ),
)
def test_a_large_cotangent_keeps_a_small_one(scale, dtype, seeds, columns, complex_data, compiled):
    """For t I, the entry (0, k) of the inverse has derivative -1/t² along lag k and none
    along the others. The gradient at lag 2 then depends on the last seed alone."""
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    c = jnp.asarray((scale * np.eye(8)[0]).astype(stored))

    def f(c):
        rows = np.zeros(3, int)
        return stx.compute(stx.entries(stx.inv(stx.toeplitz(c, PD)), rows, np.array(columns)))

    def gradient(c, w):
        return jax.vjp(f, c)[1](w)[0]

    w = jnp.asarray(np.array(seeds).astype(stored))
    actual = (jax.jit(gradient) if compiled else gradient)(c, w)
    np.testing.assert_allclose(actual[2], -seeds[2] / scale / scale, rtol=1e-5)
    direction = jnp.asarray((scale * np.eye(8)[2]).astype(stored))
    forward = jax.jvp(f, (c,), (direction,))[1]
    np.testing.assert_allclose(forward[2], -1 / scale, rtol=1e-6)


@pytest.mark.parametrize("name", ("diagonal", "trace"))
@pytest.mark.parametrize("scale,seed", ((1e18, 1e36), (1e18, 1e4), (1e-18, 1e-36), (1.0, 1e-32)))
def test_scaled_cotangents_at_a_large_order(scale, seed, name):
    """The gradient of a diagonal sums over the order, so a seed that fits by itself must
    also leave room for that sum. The reference is the same gradient in double precision."""
    n = 256
    column = np.r_[3.0, 0.9 * 0.6 ** np.arange(n - 1)]
    query = INVERSE_QUERIES[name][0]

    def gradient(dtype):
        def f(c):
            return seed * jnp.sum(stx.compute(query(stx.inv(stx.toeplitz(c, PD)))))

        return np.asarray(jax.grad(f)(jnp.asarray(column * scale, dtype)), float)

    expected = gradient(jnp.float64)
    np.testing.assert_allclose(
        gradient(jnp.float32), expected, rtol=0, atol=2e-5 * np.max(np.abs(expected))
    )


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "trace"))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize(
    "scale,seed,dtype",
    (
        (2.0, 1e36, "f4"),
        (16.0, 1e36, "f4"),
        # The seed leaves room for its sum, while the seed over the scale does not.
        (0.2, 1e34, "f4"),
        (2.0, 1e306, "f8"),
        (16.0, 1e306, "f8"),
        (2.0, 1e305, "f8"),
    ),
)
def test_cotangents_near_overflow_at_a_large_order(
    scale, seed, dtype, complex_data, name, compiled
):
    """For t I of order n, the gradient of w times the trace of the inverse is -n w/t² at lag
    zero and zero elsewhere. It is finite here, and so is each step on the way to it."""
    n = 256
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    c = jnp.asarray((scale * np.eye(n)[0]).astype(stored))
    query = INVERSE_QUERIES[name][0]

    def f(c):
        value = jnp.sum(stx.compute(query(stx.inv(stx.toeplitz(c, PD)))))
        return jnp.asarray(seed, dtype) * value.real

    gradient = (jax.jit(jax.grad(f)) if compiled else jax.grad(f))(c)
    expected = -n * (seed / scale / scale)
    np.testing.assert_allclose(gradient[0].real, expected, rtol=1e-5)
    np.testing.assert_allclose(gradient[1:], 0, atol=1e-5 * abs(expected))
    unit = jnp.asarray(np.eye(n)[0].astype(stored))
    np.testing.assert_allclose(jax.jvp(f, (c,), (unit,))[1], expected, rtol=1e-5)


@pytest.mark.parametrize("name", ("diagonal", "trace", "upper"))
def test_cotangents_near_overflow_with_conditioning(name):
    """At unit scale the inverse of this correlation matrix has norm 19, and the gradient
    contains it twice. The sums need room for that beyond the order."""
    column = 8 * 0.9 ** np.arange(256)
    query = INVERSE_QUERIES[name][0]

    def gradient(dtype):
        def f(c):
            value = jnp.sum(stx.compute(query(stx.inv(stx.toeplitz(c, PD)))))
            return jnp.asarray(1e35, dtype) * value

        return np.asarray(jax.grad(f)(jnp.asarray(column, dtype)), float)

    expected = gradient(jnp.float64)
    np.testing.assert_allclose(
        gradient(jnp.float32), expected, rtol=0, atol=1e-3 * np.max(np.abs(expected))
    )


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize(
    "dtype,scale,seeds,columns",
    (
        ("f4", 0, (2.0**120, -(2.0**120), 2.0**-122), (0, 0, 2)),
        ("f8", 0, (2.0**1019, -(2.0**1019), 2.0**-1018), (0, 0, 2)),
        ("f4", 0, (2.0**120, 0.0, 2.0**-122), (0, 1, 2)),
        ("f8", 0, (2.0**1019, 0.0, 2.0**-1018), (0, 1, 2)),
        ("f4", -60, (2.0**61, -(2.0**61), 2.0**-120), (0, 0, 2)),
        ("f8", -500, (2.0**501, -(2.0**501), 2.0**-1000), (0, 0, 2)),
        # Three ranges at once: too large, moderate and too small.
        ("f4", 0, (2.0**120, 1.0, 2.0**-122), (0, 1, 2)),
        ("f4", 60, (2.0**120, 1.0, 2.0**-4), (0, 1, 2)),
    ),
)
def test_cotangents_near_both_ends_of_the_range(
    dtype, scale, seeds, columns, complex_data, compiled
):
    """For 2^p I, the gradient at lag k adds the seeds of the entries (0, k), over -2^2p. A
    seed that needs a smaller scale must not take the others with it, and seeds that cancel
    must do so before their quotients overflow."""
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    t = 2.0**scale
    c = jnp.asarray((t * np.eye(8)[0]).astype(stored))

    def f(c):
        rows = np.zeros(3, int)
        return stx.compute(stx.entries(stx.inv(stx.toeplitz(c, PD)), rows, np.array(columns)))

    def gradient(c, w):
        return jax.vjp(f, c)[1](w)[0]

    seeds = np.array(seeds)
    actual = (jax.jit(gradient) if compiled else gradient)(c, jnp.asarray(seeds.astype(stored)))
    for lag in range(3):
        total = float(np.sum(seeds[np.array(columns) == lag]))
        np.testing.assert_allclose(actual[lag], -total / t / t, rtol=1e-5)
    # The derivative along lag 2 agrees in both modes, also where the step is large.
    step = min(t / seeds[2] * t, 2.0**100)
    direction = jnp.asarray((step * np.eye(8)[2]).astype(stored))
    forward = jax.jvp(f, (c,), (direction,))[1][2]
    np.testing.assert_allclose(forward, -step / t / t, rtol=1e-5)
    np.testing.assert_allclose(jnp.dot(actual, direction), seeds[2] * (-step / t / t), rtol=1e-5)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_diagonal_cotangents_near_both_ends_of_the_range(definite, complex_data, compiled):
    """The gradient is linear in the cotangent, so a small seed adds the same amount beside
    large ones that cancel. With T = I the Hermitian path is exact. The general one applies
    transforms, which round to a part in 10⁷ of the large seeds."""
    stored = np.complex64 if complex_data else np.float32
    unit = np.eye(8)[0].astype(stored)
    arguments = (jnp.asarray(unit),) if definite else (jnp.asarray(unit), jnp.asarray(unit))

    def gradient(w, *arguments):
        def f(column, row=None):
            return stx.compute(stx.diagonal(stx.inv(build(column, row, definite))))

        return jax.vjp(f, *arguments)[1](w)[0]

    small = np.zeros(8)
    small[2] = 2.0**-122
    large = np.zeros(8)
    large[:2] = 2.0**120, -(2.0**120)
    run = jax.jit(gradient) if compiled else gradient
    actual = run(jnp.asarray((large + small).astype(stored)), *arguments)
    rounding = 0 if definite else 1e-5 * 2.0**120
    np.testing.assert_allclose(actual[0], -(2.0**-122), rtol=1e-5, atol=rounding)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("name", SUMMED_QUERIES)
def test_gradients_with_zero_and_nonfinite_cotangents(name, definite, compiled):
    """A zero cotangent gives exact zeros at every scale, and NaN or infinity is reported."""
    query = SUMMED_QUERIES[name][0]

    def gradient(w, column, row):
        def f(column):
            return stx.compute(query(stx.inv(build(column, row, definite))))

        value, pull = jax.vjp(f, column)
        return pull(jnp.zeros_like(value).ravel().at[0].set(w).reshape(value.shape))[0]

    run = jax.jit(gradient) if compiled else gradient
    for scale in (1e18, 1.0, 1e-18):
        column = jnp.asarray(scale * np.array([2.0, 0.25, 0.1, 0.05]), jnp.float32)
        np.testing.assert_array_equal(run(jnp.float32(0), column, column), 0)
        for seed in (np.nan, np.inf, -np.inf):
            assert not np.isfinite(run(jnp.float32(seed), column, column)[0])


def check_gradient(gradient, compiled, arguments, expected):
    actual = (jax.jit(gradient) if compiled else gradient)(*arguments)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize(
    "scale,exponent,stored,last",
    (
        (-60, 54, "f4", 1.0),
        (-60, 54, "f4", 0.0),
        (-60, 54, "c8", 1.0),
        (-60, 54, "c8", 0.0),
        (-500, 510, "f8", 1.0),
        (-500, 510, "f8", 0.0),
        (0, 114, "f4", 0.0),
    ),
)
def test_cotangents_that_cancel_across_ranges(scale, exponent, stored, last, name, compiled):
    """The large seeds sum to zero, though the first needs a smaller scale and the others do
    not. Each alone has a gradient w/t² beyond overflow, so a rounding error in the sum would
    be infinite. The last seed, t², then gives -1."""
    t = 2.0**scale
    seeds = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0 ** (exponent - 2)
    seeds[7] = last * t * t
    index = np.arange(8)

    def gradient(c, w):
        def f(c):
            inverse = stx.inv(stx.toeplitz(c, PD))
            if name == "diagonal":
                return stx.compute(stx.diagonal(inverse))
            return stx.compute(stx.entries(inverse, index, index))

        return jax.vjp(f, c)[1](w)[0]

    c = jnp.asarray((t * np.eye(8)[0]).astype(stored))
    w = jnp.asarray(seeds.astype(stored))
    check_gradient(gradient, compiled, (c, w), -last * np.eye(8)[0])


def main_diagonal_gradient(name):
    """The gradient of the main diagonal of an inverse, asked for as a diagonal or by entries."""

    def gradient(c, w):
        def f(c):
            inverse = stx.inv(stx.toeplitz(c, PD))
            if name == "diagonal":
                return stx.compute(stx.diagonal(inverse))
            return stx.compute(stx.entries(inverse, np.arange(8), np.arange(8)))

        return jax.vjp(f, c)[1](w)[0]

    return gradient


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("last", (1.0, 0.0))
@pytest.mark.parametrize("mantissa", (1.5, 1.1))
@pytest.mark.parametrize(
    "scale,exponent,stored", ((-60, 52, "f4"), (-60, 52, "c8"), (-500, 508, "f8"))
)
def test_cotangents_that_cancel_at_any_size(
    scale, exponent, stored, mantissa, last, name, compiled
):
    """4 - 3 - 1 = 0, but the quotients of the three by the size of T do not sum to zero. One
    rounding error of them over t is beyond overflow. The last seed, t², gives -1."""
    t = mantissa * 2.0**scale
    seeds = np.array([4, -3, -1, 0, 0, 0, 0, 0]) * 2.0**exponent
    seeds[7] = last * t * t
    arguments = (
        jnp.asarray((t * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    check_gradient(main_diagonal_gradient(name), compiled, arguments, -last * np.eye(8)[0])


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("position", (7, 5))
@pytest.mark.parametrize(
    "scale,exponent,small,stored",
    (
        (-60, 52, -40, "f4"),
        (-60, 52, -40, "c8"),
        # The large seeds need no smaller scale here.
        (-60, 48, -40, "f4"),
        (-60, 20, -40, "f4"),
        (0, 20, -40, "f4"),
        # All of the large seeds need a smaller scale, or some or all of them a larger one.
        (-38, 108, 48, "f4"),
        (0, -66, -100, "f4"),
        (0, -70, -100, "f4"),
        (-500, 508, 10, "f8"),
    ),
)
def test_a_small_cotangent_beside_large_ones_that_cancel(
    scale, exponent, small, stored, position, name, compiled
):
    """The small seed is below the rounding error of the large ones, which sum to zero. They
    can be on both sides of a limit beyond which a seed needs a scale of its own."""
    seeds = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0**exponent
    seeds[position] = 2.0**small
    arguments = (
        jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    expected = -(2.0 ** (small - 2 * scale)) * np.eye(8)[0]
    check_gradient(main_diagonal_gradient(name), compiled, arguments, expected)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
def test_a_small_cotangent_with_a_finite_large_gradient(name, compiled):
    """The large seeds cancel along lag zero, while the gradient of the small one is 2^120."""
    t = 2.0**-80
    c = jnp.asarray(t * np.eye(8)[0], jnp.float32)
    seeds = np.zeros(8)
    seeds[:3] = 2.0**127, -(2.0**127), 2.0**-40
    lag = 0 if name == "diagonal" else 2
    cols = np.arange(8) if name == "diagonal" else np.array([0, 0, 2, 0, 0, 0, 0, 0])
    rows = np.arange(8) if name == "diagonal" else np.zeros(8, int)

    def gradient(c, w):
        def f(c):
            inverse = stx.inv(stx.toeplitz(c, PD))
            if name == "diagonal":
                return stx.compute(stx.diagonal(inverse))
            return stx.compute(stx.entries(inverse, rows, cols))

        return jax.vjp(f, c)[1](w)[0]

    arguments = c, jnp.asarray(seeds, jnp.float32)
    check_gradient(gradient, compiled, arguments, -(2.0**120) * np.eye(8)[lag])


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("swapped", (False, True))
@pytest.mark.parametrize("dtype,large,small", (("f4", 120, 122), ("f8", 1019, 1018)))
def test_parts_of_a_complex_cotangent_have_their_own_ranges(
    dtype, large, small, swapped, name, compiled
):
    """At T = I the entry (0, 1) of the inverse has derivative -conj(dc) along the first lag.
    One part of its seed is near overflow and the other near underflow."""
    stored = np.result_type(dtype, 1j)
    up = jnp.asarray(2.0**small, dtype)
    sizes = jnp.asarray((2.0**large, 2.0**-small), dtype)

    def loss(x):
        step = x * up
        c = jnp.asarray(np.eye(8)[0].astype(stored))
        c = c.at[1].set(jax.lax.complex(step, jnp.zeros_like(step)) * (1 if swapped else 1j))
        inverse = stx.inv(stx.toeplitz(c, PD))
        if name == "diagonal":
            y = stx.compute(stx.diagonal(inverse, 1))[0]
        else:
            y = stx.compute(stx.entries(inverse, np.array([0]), np.array([1])))[0]
        if swapped:
            return sizes[0] * y.imag + sizes[1] * y.real
        return sizes[0] * y.real - sizes[1] * y.imag

    x = jnp.zeros((), dtype)
    np.testing.assert_allclose(jax.jvp(loss, (x,), (jnp.ones_like(x),))[1], -1, rtol=1e-5)
    check_gradient(jax.grad(loss), compiled, (x,), -1)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("trace", "diagonal", "entries"))
def test_complex_cotangent_parts_of_a_general_inverse(name, compiled):
    """The gradient with a complex seed is the sum of those with its two parts alone."""
    column = jnp.asarray([3.0, 0.5 + 0.2j, 0.1j, -0.2], jnp.complex64)
    row = jnp.asarray([3.0, -0.4j, 0.3, 0.1 + 0.1j], jnp.complex64)
    query = SUMMED_QUERIES[name][0]

    def gradient(w, *arguments):
        def f(column, row):
            return stx.compute(query(stx.inv(stx.toeplitz(column, row=row))))

        value, pull = jax.vjp(f, *arguments)
        return jnp.concatenate(pull(jnp.full(value.shape, w, value.dtype)))

    run = jax.jit(gradient) if compiled else gradient
    unit = np.asarray(run(jnp.complex64(1), column, row))
    turned = np.asarray(run(jnp.complex64(1j), column, row))
    np.testing.assert_allclose(turned, 1j * unit, atol=2e-6)
    for real, imaginary in ((2.0**110, 1.0), (1.0, 2.0**110), (2.0**-100, 1.0)):
        seed = jnp.asarray(real + 1j * imaginary, jnp.complex64)
        size = max(real, imaginary)
        expected = (real * unit + imaginary * turned) / size
        np.testing.assert_allclose(np.asarray(run(seed, column, row)) / size, expected, atol=2e-6)


@pytest.mark.parametrize("compiled", (False, True))
def test_estimated_diagonal_cotangents_that_cancel_across_ranges(compiled):
    """For a multiple of the identity the estimate is exact, with any probes."""
    t = 2.0**-60
    seeds = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0**52
    seeds[7] = t * t
    for method in (stx.Hutchinson(1), stx.Hutchinson(1, inner_method=stx.CG())):

        def gradient(c, w, method=method):
            def f(c):
                inverse = stx.inv(stx.toeplitz(c, PD))
                return stx.compute(stx.diagonal(inverse, method=method, key=jax.random.key(0)))

            return jax.vjp(f, c)[1](w)[0][:1]

        c = jnp.asarray(t * np.eye(8)[0], jnp.float32)
        check_gradient(gradient, compiled, (c, jnp.asarray(seeds, jnp.float32)), [-1])


@pytest.mark.parametrize("scale,seed,expected", ((127, 0, 0.0), (-125, -124, -(2.0**126) / 1.7**2)))
def test_estimated_diagonal_gradient_near_the_ends_of_the_range(scale, seed, expected):
    """The gradient -w/t² underflows to zero for a t close to overflow, and is finite for a
    t and a w close to underflow."""

    def f(c):
        inverse = stx.inv(stx.toeplitz(c, PD))
        query = stx.diagonal(inverse, method=stx.Hutchinson(1), key=jax.random.key(0))
        return stx.compute(query)

    c = jnp.asarray(1.7 * 2.0**scale * np.eye(8)[0], jnp.float32)
    w = jnp.asarray(2.0**seed * np.eye(8)[2], jnp.float32)
    # Only lag zero does not depend on the probe.
    gradient = jax.vjp(f, c)[1](w)[0][0]
    np.testing.assert_allclose(gradient, expected, rtol=1e-5, atol=1e-37)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize(
    "scale,large,small,stored", ((-60, 127, -60, "c8"), (-500, 1023, -510, "c16"))
)
def test_a_large_real_part_keeps_a_small_imaginary_part(
    scale, large, small, stored, name, compiled
):
    """The real seeds cancel along lag one. The imaginary one must not take their scale."""
    seeds = np.zeros(7, complex)
    seeds[:2] = 2.0**large, -(2.0**large)
    seeds[6] = 2.0**small * 1j

    def gradient(c, w):
        def f(c):
            inverse = stx.inv(stx.toeplitz(c, PD))
            if name == "diagonal":
                return stx.compute(stx.diagonal(inverse, 1))
            return stx.compute(stx.entries(inverse, np.arange(7), np.arange(1, 8)))

        return jax.vjp(f, c)[1](w)[0]

    arguments = (
        jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    expected = 2.0 ** (small - 2 * scale) * 1j * np.eye(8)[1]
    check_gradient(gradient, compiled, arguments, expected)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("swapped", (False, True))
def test_parts_of_a_cotangent_on_the_main_diagonal(swapped, name, compiled):
    """One part of the seeds cancels near overflow, and the other part is one small seed."""
    large = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0**124
    small = 1.1234567 * 2.0**-60 * np.eye(8)[0]
    seeds = small + 1j * large if swapped else large + 1j * small
    arguments = (
        jnp.asarray(2.0**-60 * np.eye(8)[0], jnp.complex64),
        jnp.asarray(seeds, jnp.complex64),
    )
    expected = -1.1234567 * 2.0**60 * (1 if swapped else 1j) * np.eye(8)[0]
    check_gradient(main_diagonal_gradient(name), compiled, arguments, expected)


@pytest.mark.parametrize("compiled", (False, True))
def test_a_trace_cotangent_with_one_infinite_part(compiled):
    """The real part of the gradient, 2^303, is infinite and the imaginary part is not."""

    def gradient(c, w):
        def f(c):
            return stx.compute(stx.trace(stx.inv(stx.toeplitz(c, PD))))

        return jax.vjp(f, c)[1](w)[0][0]

    run = jax.jit(gradient) if compiled else gradient
    c = jnp.asarray(2.0**-90 * np.eye(8)[0], jnp.complex64)
    actual = run(c, jnp.asarray(2.0**120 + 2.0**-64 * 1j, jnp.complex64))
    assert np.isneginf(actual.real)
    np.testing.assert_allclose(actual.imag, -(2.0**119), rtol=1e-5)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize(
    "name,scale,seeds,expected",
    (
        ("diagonal", -14, (2.0**99, 0, 0, 2.0**127, *4 * (-(2.0**125),)), -(2.0**127)),
        ("entries", -14, (2.0**127, *4 * (-(2.0**125),), 2.0**99, 0, 0), -(2.0**127)),
        *(
            (name, -60, (2.0**120, -(2.0**120), 2.0**50, 2.0**-40, -(2.0**50), 0, 0, 0), -(2.0**80))
            for name in ("diagonal", "entries")
        ),
        (
            "entries",
            -60,
            (2.0**120, -(2.0**120), 2.0**50, -(2.0**50), 0, 0, 0, 2.0**-40),
            -(2.0**80),
        ),
    ),
)
def test_large_cotangents_that_cancel_in_two_ranges(name, scale, seeds, expected, compiled):
    """Each range of large seeds sums to zero by itself, so the last seed is the whole sum."""
    arguments = (
        jnp.asarray(2.0**scale * np.eye(8)[0], jnp.float32),
        jnp.asarray(np.array(seeds), jnp.float32),
    )
    check_gradient(main_diagonal_gradient(name), compiled, arguments, expected * np.eye(8)[0])


@pytest.mark.parametrize("name", ("diagonal", "entries"))
def test_order_of_cotangents_that_cancel_in_two_ranges(name):
    """No order of the seeds loses the small one."""
    large = 2.0**120, -(2.0**120), 2.0**50, -(2.0**50), 2.0**-40
    orders = np.array(list(permutations(large)))
    seeds = np.concatenate((orders, np.zeros((len(orders), 3))), axis=1)
    c = jnp.asarray(2.0**-60 * np.eye(8)[0], jnp.float32)
    run = jax.jit(jax.vmap(main_diagonal_gradient(name), (None, 0)))
    actual = run(c, jnp.asarray(seeds, jnp.float32))
    expected = np.tile(-(2.0**80) * np.eye(8)[0], (len(orders), 1))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("last", (1.0, 0.0))
@pytest.mark.parametrize("name", ("diagonal", "entries", "mixed"))
@pytest.mark.parametrize(
    "scale,exponents,stored",
    (
        (-60, (127, 100, -40), "f4"),
        (-60, (127, 100, -40), "c8"),
        (-500, (1023, 967, -480), "f8"),
    ),
)
def test_cotangents_that_cancel_across_two_groups(scale, exponents, stored, name, last, mode):
    """Seeds of two sizes cancel, and each alone has a gradient beyond overflow. For the mixed
    entries the two largest seeds are on lag zero and all others are on lag one."""
    first, second, small = exponents
    seeds = np.zeros(8)
    seeds[:2] = 2.0**first, -(2.0**first)
    seeds[2:5] = 2.0**second, -(2.0 ** (second - 1)), -(2.0 ** (second - 1))
    seeds[7] = last * 2.0**small
    cols = np.arange(8) if name != "mixed" else np.array([0, 1, 1, 2, 3, 4, 5, 6])

    def gradient(c, w):
        def f(c):
            inverse = stx.inv(stx.toeplitz(c, PD))
            if name == "diagonal":
                return stx.compute(stx.diagonal(inverse))
            return stx.compute(stx.entries(inverse, np.arange(8), cols))

        return jax.vjp(f, c)[1](w)[0]

    c = jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored))
    w = jnp.asarray(seeds.astype(stored))
    expected = -last * 2.0 ** (small - 2 * scale) * np.eye(8)[1 if name == "mixed" else 0]
    if mode == "vmap":
        c, w, expected = c[None], w[None], expected[None]
        gradient = jax.vmap(gradient)
    check_gradient(gradient, mode != "eager", (c, w), expected)


@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("tiers", (2, 3))
def test_no_boundary_between_groups_of_cotangents_overflows(tiers, name):
    """Seeds that cancel are put at every distance from the larger ones, in several orders, so
    they fall on both sides of each boundary between two groups."""
    rng, seeds = np.random.default_rng(0), []
    for second in range(126, 30, -1):
        row = np.zeros(8)
        row[:2] = 2.0**127, -(2.0**127)
        if tiers == 3:
            row[2:4] = 2.0**100, -(2.0**100)
        row[4:7] = 2.0**second, -(2.0 ** (second - 1)), -(2.0 ** (second - 1))
        small = 2.0**-40 if tiers == 2 else 0.0
        row[7] = small
        seeds += [row, *(rng.permutation(row) for _ in range(5))]
    c = jnp.asarray(2.0**-60 * np.eye(8)[0], jnp.float32)
    run = jax.jit(jax.vmap(main_diagonal_gradient(name), (None, 0)))
    actual = run(c, jnp.asarray(np.array(seeds), jnp.float32))
    expected = np.tile(-small * 2.0**120 * np.eye(8)[0], (len(seeds), 1))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)
