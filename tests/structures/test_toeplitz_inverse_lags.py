"""Lags and entries of a Toeplitz inverse from its first and last columns."""

from functools import cache, partial
from itertools import permutations, product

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


# Compiling one gradient takes 5 to 20 seconds, and running it takes a millisecond. The
# tests below ask for a gradient by a key, its program, and share it with each other:
# whether T is Hermitian, the query, the dtype, the order and the way it runs.
QUERIES = {
    "diagonal": lambda a: stx.diagonal(a),
    "upper": lambda a: stx.diagonal(a, 1),
    "lower": lambda a: stx.diagonal(a, -2),
    "trace": lambda a: stx.trace(a),
    "entries": lambda a, rows, cols: stx.linalg.entries(a, rows, cols),
    "estimate": lambda a: stx.diagonal(a, method=stx.methods.Hutchinson(1), key=jax.random.key(0)),
    "estimate by CG": lambda a: stx.diagonal(
        a, method=stx.methods.Hutchinson(1, inner_method=stx.methods.CG()), key=jax.random.key(0)
    ),
}
MAIN = np.arange(8), np.arange(8)
FIRST = np.r_[:7, 0], np.r_[1:8, 0]


def in_first_row(*columns):
    """Entries (0, k). All requests have eight entries, so that they share a program."""
    return np.zeros(8, int), np.r_[columns, np.zeros(8 - len(columns), int)]


def stepwise(function):
    """Run `function` one primitive at a time, as without jit, but trace it only once."""
    traces = {}

    def run(*arguments):
        leaves, tree = jax.tree.flatten(arguments)
        key = tree, jax.config.jax_enable_x64, *((x.shape, x.dtype) for x in leaves)
        if key not in traces:
            closed, shape = jax.make_jaxpr(function, return_shape=True)(*arguments)
            traces[key] = closed, jax.tree.structure(shape)
        closed, structure = traces[key]
        return structure.unflatten(jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *leaves))

    return run


MODES = {
    "untraced": lambda f: f,
    "eager": stepwise,
    "jit": jax.jit,
    "vmap": lambda f: jax.jit(jax.vmap(f, (0, 0, None, None))),
}


@cache
def shared_gradient(name, definite, mode):
    def gradient(column, w, row, index):
        def f(*arguments):
            query = QUERIES[name](stx.inv(build(*arguments, definite)), *index)
            return stx.compute(query, limits=NO_DENSE)

        if definite:
            return jax.vjp(lambda c: f(c, None), column)[1](w)
        return jax.vjp(f, column, row)[1](w)

    return MODES[mode](gradient)


def gradient(name, mode, column, w, row=None, at=()):
    """The gradients by `column` and, for a general matrix, by `row`, for the cotangent w."""
    mode = {False: "eager", True: "jit"}.get(mode, mode)
    index = tuple(jnp.asarray(i) for i in at) if name == "entries" else ()
    return shared_gradient(name, row is None, mode)(column, w, row, index)


@cache
def shared_derivative(name):
    def run(arguments, tangents, index):
        def f(column, row=None):
            query = QUERIES[name](stx.inv(build(column, row, row is None)), *index)
            return stx.compute(query, limits=NO_DENSE)

        return jax.jvp(f, arguments, tangents)

    return jax.jit(run)


def derivative(name, arguments, tangents, at=()):
    """The answer for these columns and its directional derivative."""
    index = tuple(jnp.asarray(i) for i in at) if name == "entries" else ()
    return shared_derivative(name)(arguments, tangents, index)


# The programs of the default run. They cover each dtype, query and mode, and both kinds of
# matrix. Cases that need another program are in the slow suite. A worker takes the next test
# when it starts its last one, and this order keeps four workers busy until the end.
HERMITIAN, GENERAL = True, False
DEFAULT_PROGRAMS = (
    (HERMITIAN, "logdet", "float32", 8, "eager"),
    (HERMITIAN, "estimate", "float32", 8, "eager"),
    (HERMITIAN, "entries", "float32", 8, "eager"),
    (HERMITIAN, "entries", "float32", 8, "vmap"),
    (HERMITIAN, "diagonal", "float32", 8, "jit"),
    (GENERAL, "diagonal", "complex64", 8, "jit"),
    (HERMITIAN, "entries", "complex128", 8, "jit"),
    (HERMITIAN, "trace", "float32", 256, "jit"),
    (HERMITIAN, "trace", "float64", 256, "jit"),
)
SHARED_CASES = []


def shares_programs(*, diagonal="diagonal", **fixed):
    """Leave the cases of a test to `test_program` and `test_other_program`.

    Each of those runs all cases of one program, so that parallel workers never compile
    it twice. `fixed` names the parts of the program that are not parameters, and `diagonal`
    the query that a test means by that name.
    """

    def program(case):
        case = {"definite": HERMITIAN, "name": "entries", "order": 8, **case, **fixed}
        dtype = np.dtype(case.get("stored") or case["dtype"])
        if case.get("complex_data"):
            dtype = np.result_type(dtype, 1j)
        mode = case.get("mode") or ("jit" if case.get("compiled") else "eager")
        mode += "" if case.get("x64", True) else " without x64"
        name = {"mixed": "entries", "diagonal": diagonal}.get(case["name"], case["name"])
        return case["definite"], name, dtype.name, case["order"], mode

    def collect(test):
        SHARED_CASES.extend((program(case), test, case) for case in cases_of(test))
        test.__test__ = False
        return test

    return collect


BACKENDS = "numpy", "torch", "jax"
BACKEND_CASES = []


def shares_backend(*backends):
    """Leave the cases of a test to `test_backend`, for these backends only.

    One worker then imports each backend and compiles its operations.
    """

    def collect(test):
        BACKEND_CASES.extend((backends, test, case) for case in cases_of(test))
        test.__test__ = False
        return test

    return collect


def cases_of(test):
    """The arguments of each case of a parametrized test."""
    axes = []
    marks = (mark for mark in getattr(test, "pytestmark", ()) if mark.name == "parametrize")
    for names, rows in (mark.args for mark in marks):
        names = names.split(",") if isinstance(names, str) else names
        rows = (getattr(row, "values", row) for row in rows)
        axes.append([dict(zip(names, row if len(names) > 1 else (row,))) for row in rows])
    for parts in product(*axes):
        yield {name: value for part in parts for name, value in part.items()}


def program_id(program):
    return "-".join(map(str, ("hermitian" if program[0] else "general", *program[1:])))


def run_cases(cases):
    """Run every case, and report each one that fails."""
    assert cases
    failures = []
    for test, case in cases:
        try:
            test(**case)
        except Exception as error:
            error.add_note(f"{test.__name__} with {case}")
            failures.append(error)
    if failures:
        raise ExceptionGroup(f"{len(failures)} of {len(cases)} cases fail", failures)


def run_program(program):
    run_cases([(test, case) for key, test, case in SHARED_CASES if key == program])


# JAX takes the longest. As the third test it is the first one of the second worker.
@pytest.mark.parametrize("backend", BACKENDS, indirect=True)
def test_backend(float64_backend):
    run_cases(
        [
            (test, {"float64_backend": float64_backend, **case})
            for backends, test, case in BACKEND_CASES
            if float64_backend.name in backends
        ]
    )


@shares_backend("torch")
@pytest.mark.torch
def test_torch_lag_gradient(float64_backend):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        column = torch.tensor([5.0, 1.0, 0.5, 0.2], dtype=torch.float64, requires_grad=True)
        value = stx.compute(stx.diagonal(stx.inv(stx.toeplitz(column, PD)), 1), limits=NO_DENSE)
        actual = torch.autograd.grad(value.square().sum(), column)[0]
        lag = torch.abs(torch.arange(4)[:, None] - torch.arange(4))
        expected = torch.diagonal(torch.linalg.inv(column[lag]), 1).square().sum()
        torch.testing.assert_close(actual, torch.autograd.grad(expected, column)[0])


@pytest.mark.parametrize("program", DEFAULT_PROGRAMS, ids=program_id)
def test_program(program):
    run_program(program)


def check_lags(backend, n, dtype, definite, turn, *, together=False):
    """Plan the queries one by one, or together with a shared factorization."""
    convert = backend.array
    column, row, matrix = problem(n, dtype, definite)
    turned, turned_dense = TURNS[turn]
    inverse = turned(stx.inv(build(convert(column), convert(row), definite)))
    expected = turned_dense(np.linalg.inv(matrix))
    offsets = sorted({0, 1, -2, n - 1, 1 - n, n, -n - 1})
    rows, cols = (index.ravel() for index in np.indices((n, n)))
    queries = [stx.diagonal(inverse, offset) for offset in offsets]
    queries.append(stx.linalg.entries(inverse, convert(rows), convert(cols)))
    if together:
        *lags, result = stx.results(tuple(queries), limits=NO_DENSE)
    else:
        *lags, result = (stx.results(query, limits=NO_DENSE) for query in queries)
    for offset, found in zip(offsets, lags, strict=True):
        assert np.all(to_host_array(found.ok)), (offset, found)
        np.testing.assert_allclose(
            to_host_array(found.value), np.diagonal(expected, offset), rtol=1e-12, atol=1e-14
        )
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


@shares_backend(*BACKENDS)
@pytest.mark.parametrize(*representative_cases(*AXES, count=None))
def test_inverse_lags_smoke(float64_backend, n, dtype, definite, turn):
    check_lags(float64_backend, n, dtype, definite, turn, together=True)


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
    queries = (
        stx.diagonal(inverse),
        stx.diagonal(inverse, 1),
        stx.diagonal(inverse, -2),
        stx.linalg.entries(inverse, *index),
    )
    for result in stx.results(queries, limits=NO_DENSE):
        code = int(np.max(to_host_array(result.status)))
        if code:
            assert np.isnan(to_host_array(result.value)).all()
        codes.append(code)
    return codes


@shares_backend(*BACKENDS)
def test_failures_are_reported(float64_backend):
    convert = float64_backend.array
    # One order for all of them, so that each kind of matrix compiles once.
    n = 24
    singular = np.ones(n)
    indefinite = np.r_[1.0, 2.0, np.zeros(n - 2)]
    violated = [int(stx.Status.VIOLATED)] * 4
    assert statuses(indefinite, indefinite, True, convert) == violated
    assert all(statuses(singular, singular, True, convert))
    assert all(statuses(singular, singular, False, convert))
    # A smooth covariance without noise is singular to working precision.
    smooth = np.exp(-0.5 * (np.arange(n) / 6.0) ** 2)
    assert all(statuses(smooth, smooth, True, convert))
    assert all(statuses(smooth, smooth, False, convert))
    nonfinite = np.r_[4.0, np.nan, np.zeros(n - 2)]
    assert all(statuses(nonfinite, nonfinite, True, convert))
    # The formula divides by the corner of the inverse. It is zero for this
    # nonsingular permutation, so the answer must not be reported as valid.
    corner = np.eye(n)[1], np.eye(n)[n - 1]
    lag = np.arange(n)[:, None] - np.arange(n)
    expected = np.linalg.inv(np.where(lag >= 0, corner[0][abs(lag)], corner[1][abs(lag)]))
    inverse = stx.inv(build(convert(corner[0]), convert(corner[1]), False))
    offsets = (0, 1, -2)
    queries = tuple(stx.diagonal(inverse, offset) for offset in offsets)
    for offset, result in zip(offsets, stx.results(queries, limits=NO_DENSE), strict=True):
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


@shares_backend(*BACKENDS)
def test_out_of_range_coordinates_are_refused(float64_backend):
    convert = float64_backend.array
    column, row, _ = problem(5, float, True)
    query = stx.linalg.entries(
        stx.inv(build(convert(column), convert(row), True)),
        convert(np.array([0, 5])),
        convert(np.array([1, 1])),
    )
    result = stx.results(query, limits=NO_DENSE)
    assert np.all(to_host_array(result.status) == int(stx.Status.VIOLATED))


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "upper", "lower", "entries"))
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("definite", (True, False))
def test_lag_derivatives(definite, dtype, name, compiled):
    n = 8
    column, row, _ = problem(n, dtype, definite, seed=4)
    column, row = jnp.asarray(column), jnp.asarray(row)
    rng = np.random.default_rng(9)
    lag = np.arange(n)[:, None] - np.arange(n)

    def dense_inverse(c):
        upper = jnp.conj(c) if definite else row
        return jnp.linalg.inv(jnp.where(lag >= 0, c[abs(lag)], upper[abs(lag)]))

    # The diagonal of a Hermitian matrix is real, so only real changes of it are valid.
    def project(c):
        return jnp.concatenate((jnp.real(c[:1]) + 0 * c[:1], c[1:]))

    offset = {"diagonal": 0, "upper": 1, "lower": -2}.get(name)
    reference = (
        (lambda c: dense_inverse(c)[ENTRIES])
        if name == "entries"
        else (lambda c: jnp.diagonal(dense_inverse(c), offset))
    )

    def expected(c):
        return reference(project(c))

    shape = expected(column).shape
    weight = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    def loss(function):
        return lambda c: jnp.real(jnp.sum(weight * function(c)))

    rest = () if definite else (row,)
    w = weight if dtype is complex else weight.real
    np.testing.assert_allclose(
        project(gradient(name, compiled, column, w, *rest, at=ENTRIES)[0]),
        jax.jit(jax.grad(loss(expected)))(column),
        rtol=1e-10,
        atol=1e-12,
    )
    tangent = jnp.asarray(problem(n, dtype, True, seed=5)[0])
    changes = (project(tangent), *(jnp.zeros_like(r) for r in rest))
    np.testing.assert_allclose(
        derivative(name, (column, *rest), changes, at=ENTRIES)[1],
        jax.jit(lambda c, d: jax.jvp(expected, (c,), (d,))[1])(column, tangent),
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


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "upper", "lower", "trace", "entries"))
@pytest.mark.parametrize("dtype,exponent", (("f4", 15), ("f8", 120)))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_derivatives_are_homogeneous_at_extreme_scales(
    definite, complex_data, dtype, exponent, name, compiled
):
    """inv(c T) = inv(T) / c, so the derivative along c itself is minus the value. Both end
    columns of the inverse are representable there, while products of them are not."""
    column = np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0])
    if complex_data:
        column = column + 0.2j * np.eye(8)[1]
    signs = np.array([1, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype)
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)
    tolerance = 400 * np.finfo(dtype).eps
    for power in (-exponent, 0, exponent):
        c = jnp.asarray((column * 10.0**power).astype(stored))
        arguments = (c,) if definite else (c, c * signs)
        value, tangent = derivative(name, arguments, arguments, at=ENTRIES)
        assert jnp.isfinite(value).all(), (name, power)
        size = jnp.max(jnp.abs(value))
        assert jnp.max(jnp.abs(tangent + value)) <= tolerance * size, (name, power)
        # The pullback g of w satisfies Re Σ g c = Re Σ w ḟ, with ḟ = −f along c.
        w = jnp.conj(value) / size
        gradients = gradient(name, compiled, c, w, *arguments[1:], at=ENTRIES)
        paired = sum(jnp.sum((g * x).real) for g, x in zip(gradients, arguments)) / size
        expected = -jnp.sum(jnp.abs(w) ** 2)
        assert abs(paired - expected) <= tolerance * abs(expected), (name, power)


@shares_programs(name="logdet", stored="f4")
@pytest.mark.parametrize("scale", (1e-20, 1.0, 1e18))
def test_logdet_gradient_is_homogeneous_at_extreme_scales(scale):
    """log det(c T) = n log c + log det T, so the derivative along c itself is n."""
    c = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]) * scale, jnp.float32)

    def f(c):
        return stx.compute(stx.logdet(stx.toeplitz(c, PD)))

    np.testing.assert_allclose(jax.jvp(f, (c,), (c,))[1], 8, rtol=1e-5)
    np.testing.assert_allclose(jnp.sum(jax.grad(f)(c) * c), 8, rtol=1e-5)


ENTRIES = np.array([0, 3, 1, 2, 4, 5, 6, 7]), np.array([2, 3, 0, 6, 4, 1, 7, 5])
READ = {
    "diagonal": lambda m: np.diagonal(m),
    "upper": lambda m: np.diagonal(m, 1),
    "lower": lambda m: np.diagonal(m, -2),
    "trace": lambda m: np.trace(m),
    "entries": lambda m: m[ENTRIES],
}


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", READ)
@pytest.mark.parametrize(
    "scale,dtype", ((1e18, "f4"), (1e-18, "f4"), (1e150, "f8"), (1e-150, "f8"))
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_each_lag_derivative_at_extreme_scales(
    definite, complex_data, scale, dtype, name, compiled
):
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

    read = READ[name]
    inverse = np.linalg.inv(matrix(column, row))
    arguments = (store(column),) if definite else (store(column), store(row))

    push = partial(derivative, name, arguments, at=ENTRIES)
    value = push(arguments)[0]
    weight = np.arange(1, value.size + 1).reshape(value.shape) / value.size
    w = jnp.asarray(weight.astype(value.dtype))
    gradients = gradient(name, compiled, arguments[0], w, *arguments[1:], at=ENTRIES)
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
                tangents = tuple(map(store, sides[: len(arguments)]))
                tangent = np.asarray(push(tangents)[1], complex)
                forward.append(np.sum(weight * tangent).real * scale)
    expected, reverse, forward = map(np.array, (expected, reverse, forward))
    representable = np.abs(expected) > 4 * float(np.finfo(dtype).tiny) * scale * scale
    assert representable.sum() >= 2
    tolerance = 200 * np.finfo(dtype).eps * np.max(np.abs(expected))
    np.testing.assert_allclose(
        reverse[representable], expected[representable], rtol=0, atol=tolerance
    )
    np.testing.assert_allclose(forward, expected, rtol=0, atol=tolerance)


@shares_programs(stored="f4")
@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("trace", "diagonal"))
def test_small_trace_gradient_entries_do_not_underflow(name, compiled, x64):
    """The gradient entry along the third lag is 2.18e-38, a normal float32 number. The sum of
    the diagonal has the same gradient."""
    with jax.enable_x64(x64):
        t = 1e18
        c = t * jnp.array([2.0, 0.25, 0, 0, 0, 0, 0, 0], jnp.float32)

        w = jnp.ones(() if name == "trace" else 8, jnp.float32)
        (found,) = gradient(name, compiled, c, w)
        for k, expected in ((1, 0.954910), (3, 0.021819829)):
            direction = t * jnp.eye(8, dtype=jnp.float32)[k]
            forward = t * jnp.sum(derivative(name, (c,), (direction,))[1])
            np.testing.assert_allclose(forward, expected, rtol=2e-6)
            np.testing.assert_allclose(t * jnp.dot(found, direction), forward, rtol=2e-6)


# The sum of a query with these seeds, and the seeds.
SUMMED_QUERIES = {
    "trace": (np.trace, np.ones(())),
    "diagonal": (lambda m: np.sum(np.diagonal(m)), np.ones(8)),
    "entries": (lambda m: m[0, 0] + m[1, 1], np.r_[1, 1, np.zeros(6)]),
}


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", SUMMED_QUERIES)
@pytest.mark.parametrize(
    "scale,dtype", ((1e18, "f4"), (1e-18, "f4"), (1e150, "f8"), (1e-150, "f8"))
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_gradients_with_scaled_cotangents(definite, complex_data, scale, dtype, name, compiled):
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
    read, ones = SUMMED_QUERIES[name]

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

    row = None if definite else arguments[1]
    differentiate = partial(gradient, name, compiled, arguments[0], row=row, at=MAIN)
    tolerance = 200 * np.finfo(dtype).eps * np.max(np.abs(expected))
    for size in (1.0, 4.0, 0.125):
        actual = np.concatenate(differentiate(jnp.asarray(size * scale**2 * ones, stored)))
        if definite and complex_data:
            # The promise makes the diagonal real, so only that part is defined.
            actual[0] = actual[0].real
        np.testing.assert_allclose(actual / size, expected, rtol=0, atol=tolerance)
    for zero in differentiate(jnp.zeros(ones.shape, stored)):
        assert not np.any(zero)


@shares_programs(stored="f4")
@pytest.mark.parametrize("scale", (1e18, 1.0, 1e-18))
def test_gradient_with_one_zero_cotangent(scale):
    """One seed is t² and the other is zero, so the zero must not set the scale."""
    c = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]) * scale, jnp.float32)
    unit = jnp.asarray(np.array([2.0, 0.25, 0, 0, 0, 0, 0, 0]), jnp.float32)
    second = np.eye(8)[1]

    (actual,) = gradient("entries", "eager", c, jnp.asarray(scale**2 * second, "f4"), at=MAIN)
    (expected,) = gradient("entries", "eager", unit, jnp.asarray(second, "f4"), at=MAIN)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5 * np.max(np.abs(expected)))


@shares_programs()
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

    at = in_first_row(*columns)
    w = jnp.asarray(np.r_[seeds, np.zeros(5)].astype(stored))
    (actual,) = gradient("entries", compiled, c, w, at=at)
    np.testing.assert_allclose(actual[2], -seeds[2] / scale / scale, rtol=1e-5)
    direction = jnp.asarray((scale * np.eye(8)[2]).astype(stored))
    forward = derivative("entries", (c,), (direction,), at=at)[1]
    np.testing.assert_allclose(forward[2], -1 / scale, rtol=1e-6)


def gradient_of_sum(name, compiled, column, seed, dtype):
    """The gradient of the sum of a query times this seed, computed with this dtype."""
    n = len(column)
    w = jnp.full({"trace": (), "upper": n - 1}.get(name, n), seed, dtype)
    return np.asarray(gradient(name, compiled, jnp.asarray(column, dtype), w)[0], float)


@shares_programs(stored="f4", order=256)
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "trace"))
@pytest.mark.parametrize("scale,seed", ((1e18, 1e36), (1e18, 1e4), (1e-18, 1e-36), (1.0, 1e-32)))
def test_scaled_cotangents_at_a_large_order(scale, seed, name, compiled):
    """The gradient of a diagonal sums over the order, so a seed that fits by itself must
    also leave room for that sum. The reference is the same gradient in double precision."""
    n = 256
    column = np.r_[3.0, 0.9 * 0.6 ** np.arange(n - 1)]

    found = partial(gradient_of_sum, name, compiled, column * scale, seed)
    expected = found(jnp.float64)
    np.testing.assert_allclose(
        found(jnp.float32), expected, rtol=0, atol=2e-5 * np.max(np.abs(expected))
    )


@shares_programs(order=256)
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
    w = jnp.asarray(np.full(() if name == "trace" else n, seed), stored)
    (found,) = gradient(name, compiled, c, w)
    expected = -n * (seed / scale / scale)
    np.testing.assert_allclose(found[0].real, expected, rtol=1e-5)
    np.testing.assert_allclose(found[1:], 0, atol=1e-5 * abs(expected))
    unit = jnp.asarray(np.eye(n)[0].astype(stored))
    change = derivative(name, (c,), (unit,))[1]
    forward = jnp.asarray(seed, dtype) * jnp.sum(change).real
    np.testing.assert_allclose(forward, expected, rtol=1e-5)


@shares_programs(stored="f4", order=256)
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "trace", "upper"))
def test_cotangents_near_overflow_with_conditioning(name, compiled):
    """At unit scale the inverse of this correlation matrix has norm 19, and the gradient
    contains it twice. The sums need room for that beyond the order."""
    column = 8 * 0.9 ** np.arange(256)
    found = partial(gradient_of_sum, name, compiled, column, 1e35)
    expected = found(jnp.float64)
    np.testing.assert_allclose(
        found(jnp.float32), expected, rtol=0, atol=1e-3 * np.max(np.abs(expected))
    )


@shares_programs()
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

    at = in_first_row(*columns)
    seeds = np.array(seeds)
    w = jnp.asarray(np.r_[seeds, np.zeros(5)].astype(stored))
    (actual,) = gradient("entries", compiled, c, w, at=at)
    for lag in range(3):
        total = float(np.sum(seeds[np.array(columns) == lag]))
        np.testing.assert_allclose(actual[lag], -total / t / t, rtol=1e-5)
    # The derivative along lag 2 agrees in both modes, also where the step is large.
    step = min(t / seeds[2] * t, 2.0**100)
    direction = jnp.asarray((step * np.eye(8)[2]).astype(stored))
    forward = derivative("entries", (c,), (direction,), at=at)[1][2]
    np.testing.assert_allclose(forward, -step / t / t, rtol=1e-5)
    np.testing.assert_allclose(jnp.dot(actual, direction), seeds[2] * (-step / t / t), rtol=1e-5)


@shares_programs(name="diagonal", dtype="f4")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_diagonal_cotangents_near_both_ends_of_the_range(definite, complex_data, compiled):
    """The gradient is linear in the cotangent, so a small seed adds the same amount beside
    large ones that cancel. With T = I the Hermitian path is exact. The general one applies
    transforms, which round to a part in 10⁷ of the large seeds."""
    stored = np.complex64 if complex_data else np.float32
    unit = np.eye(8)[0].astype(stored)
    unit = jnp.asarray(unit)
    small = np.zeros(8)
    small[2] = 2.0**-122
    large = np.zeros(8)
    large[:2] = 2.0**120, -(2.0**120)
    w = jnp.asarray((large + small).astype(stored))
    actual = gradient("diagonal", compiled, unit, w, None if definite else unit)[0]
    rounding = 0 if definite else 1e-5 * 2.0**120
    np.testing.assert_allclose(actual[0], -(2.0**-122), rtol=1e-5, atol=rounding)


@shares_programs(stored="f4")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("name", SUMMED_QUERIES)
def test_gradients_with_zero_and_nonfinite_cotangents(name, definite, compiled):
    """A zero cotangent gives exact zeros at every scale, and NaN or infinity is reported."""

    shape = SUMMED_QUERIES[name][1].shape
    first = np.arange(8 if shape else 1).reshape(shape) == 0
    for scale in (1e18, 1.0, 1e-18):
        column = jnp.asarray(scale * np.array([2.0, 0.25, 0.1, 0.05, 0, 0, 0, 0]), jnp.float32)
        row = None if definite else column
        run = partial(gradient, name, compiled, column, row=row, at=MAIN)
        np.testing.assert_array_equal(run(jnp.zeros(shape, jnp.float32))[0], 0)
        for seed in (np.nan, np.inf, -np.inf):
            found = run(jnp.asarray(np.where(first, seed, 0), jnp.float32))[0]
            assert not np.isfinite(found[0])


def check_gradient(name, mode, arguments, expected, at=MAIN):
    (actual,) = gradient(name, mode, *arguments, at=at)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@shares_programs()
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
        (-500, 510, "c16", 1.0),
        (-500, 510, "c16", 0.0),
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
    c = jnp.asarray((t * np.eye(8)[0]).astype(stored))
    w = jnp.asarray(seeds.astype(stored))
    check_gradient(name, compiled, (c, w), -last * np.eye(8)[0])


@shares_programs(mode="untraced")
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize(
    "scale,exponent,stored",
    ((-60, 54, "f4"), (-60, 54, "c8"), (-500, 510, "f8"), (-500, 510, "c16")),
)
def test_stepwise_gradients_are_eager_ones(scale, exponent, stored, name):
    """The eager cases here repeat a trace. Without one the gradient is the same."""
    t = 2.0**scale
    seeds = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0 ** (exponent - 2)
    seeds[7] = t * t
    arguments = (
        jnp.asarray((t * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    check_gradient(name, "untraced", arguments, -np.eye(8)[0])
    column = jnp.asarray((t * np.array([1, 0.25, 0, 0, 0, 0, 0, 0])).astype(stored))
    w = jnp.asarray((t * t * np.arange(1, 9)).astype(stored))
    (untraced,) = gradient(name, "untraced", column, w, at=MAIN)
    (stepped,) = gradient(name, "eager", column, w, at=MAIN)
    size = np.max(np.abs(untraced))
    np.testing.assert_allclose(stepped, untraced, rtol=0, atol=4 * np.finfo(stored).eps * size)


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("last", (1.0, 0.0))
@pytest.mark.parametrize("mantissa", (1.5, 1.1))
@pytest.mark.parametrize(
    "scale,exponent,stored",
    ((-60, 52, "f4"), (-60, 52, "c8"), (-500, 508, "f8"), (-500, 508, "c16")),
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
    check_gradient(name, compiled, arguments, -last * np.eye(8)[0])


@shares_programs()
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
        (-500, 508, 10, "c16"),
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
    check_gradient(name, compiled, arguments, expected)


@shares_programs(stored="f4")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
def test_a_small_cotangent_with_a_finite_large_gradient(name, compiled):
    """The large seeds cancel along lag zero, while the gradient of the small one is 2^120."""
    t = 2.0**-80
    c = jnp.asarray(t * np.eye(8)[0], jnp.float32)
    seeds = np.zeros(8)
    seeds[:3] = 2.0**127, -(2.0**127), 2.0**-40
    lag = 0 if name == "diagonal" else 2
    arguments = c, jnp.asarray(seeds, jnp.float32)
    at = in_first_row(0, 0, 2)
    check_gradient(name, compiled, arguments, -(2.0**120) * np.eye(8)[lag], at=at)


@shares_programs(diagonal="upper", complex_data=True)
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
    c = jnp.asarray(np.eye(8)[0].astype(stored))
    # The loss Re(w y) reads the part of y along the step by the small seed.
    step = 2.0**small * (1 if swapped else 1j)
    w = complex(2.0**-small, -(2.0**large)) if swapped else complex(2.0**large, 2.0**-small)
    direction = jnp.asarray((step * np.eye(8)[1]).astype(stored))
    query, count = ("upper", 7) if name == "diagonal" else (name, 8)
    change = complex(derivative(query, (c,), (direction,), at=FIRST)[1][0])
    np.testing.assert_allclose(w.real * change.real - w.imag * change.imag, -1, rtol=1e-5)
    seeds = jnp.asarray((w * np.eye(count)[0]).astype(stored))
    found = complex(gradient(query, compiled, c, seeds, at=FIRST)[0][1])
    np.testing.assert_allclose(found.real * step.real - found.imag * step.imag, -1, rtol=1e-5)


@shares_programs(definite=GENERAL, stored="c8")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("trace", "diagonal", "entries"))
def test_complex_cotangent_parts_of_a_general_inverse(name, compiled):
    """The gradient with a complex seed is the sum of those with its two parts alone."""
    column = jnp.asarray([3.0, 0.5 + 0.2j, 0.1j, -0.2, 0, 0, 0, 0], jnp.complex64)
    row = jnp.asarray([3.0, -0.4j, 0.3, 0.1 + 0.1j, 0, 0, 0, 0], jnp.complex64)

    ones = SUMMED_QUERIES[name][1]
    run = partial(gradient, name, compiled, column, row=row, at=MAIN)
    unit = np.concatenate(run(jnp.asarray(ones, jnp.complex64)))
    turned = np.concatenate(run(jnp.asarray(1j * ones, jnp.complex64)))
    np.testing.assert_allclose(turned, 1j * unit, atol=2e-6)
    for real, imaginary in ((2.0**110, 1.0), (1.0, 2.0**110), (2.0**-100, 1.0)):
        found = np.concatenate(run(jnp.asarray((real + 1j * imaginary) * ones, jnp.complex64)))
        size = max(real, imaginary)
        expected = (real * unit + imaginary * turned) / size
        np.testing.assert_allclose(found / size, expected, atol=2e-6)


@shares_programs(name="estimate", stored="f4")
@pytest.mark.parametrize("compiled", (False, True))
def test_estimated_diagonal_cotangents_that_cancel_across_ranges(compiled):
    """For a multiple of the identity the estimate is exact, with any probes."""
    t = 2.0**-60
    seeds = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0**52
    seeds[7] = t * t
    arguments = jnp.asarray(t * np.eye(8)[0], jnp.float32), jnp.asarray(seeds, jnp.float32)
    for name in ("estimate", "estimate by CG"):
        (actual,) = gradient(name, compiled, *arguments)
        np.testing.assert_allclose(actual[:1], [-1], rtol=1e-5, atol=0)


@shares_programs(name="estimate", stored="f4")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("scale,seed,expected", ((127, 0, 0.0), (-125, -124, -(2.0**126) / 1.7**2)))
def test_estimated_diagonal_gradient_near_the_ends_of_the_range(scale, seed, expected, compiled):
    """The gradient -w/t² underflows to zero for a t close to overflow, and is finite for a
    t and a w close to underflow."""

    c = jnp.asarray(1.7 * 2.0**scale * np.eye(8)[0], jnp.float32)
    w = jnp.asarray(2.0**seed * np.eye(8)[2], jnp.float32)
    # Only lag zero does not depend on the probe.
    found = gradient("estimate", compiled, c, w)[0][0]
    np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-37)


@shares_programs(diagonal="upper")
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize(
    "scale,large,small,stored", ((-60, 127, -60, "c8"), (-500, 1023, -510, "c16"))
)
def test_a_large_real_part_keeps_a_small_imaginary_part(
    scale, large, small, stored, name, compiled
):
    """The real seeds cancel along lag one. The imaginary one must not take their scale."""
    query, count = ("upper", 7) if name == "diagonal" else (name, 8)
    seeds = np.zeros(count, complex)
    seeds[:2] = 2.0**large, -(2.0**large)
    seeds[6] = 2.0**small * 1j

    arguments = (
        jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    expected = 2.0 ** (small - 2 * scale) * 1j * np.eye(8)[1]
    check_gradient(query, compiled, arguments, expected, at=FIRST)


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("diagonal", "entries"))
@pytest.mark.parametrize("swapped", (False, True))
@pytest.mark.parametrize(
    "stored,scale,large,small", (("c8", -60, 124, -60), ("c16", -600, 1016, -460))
)
def test_parts_of_a_cotangent_on_the_main_diagonal(
    stored, scale, large, small, swapped, name, compiled
):
    """One part of the seeds cancels near overflow, and the other part is one small seed."""
    cancelling = np.array([4, -1, -1, -1, -1, 0, 0, 0]) * 2.0**large
    single = 1.1234567 * 2.0**small * np.eye(8)[0]
    seeds = single + 1j * cancelling if swapped else cancelling + 1j * single
    arguments = (
        jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored)),
        jnp.asarray(seeds.astype(stored)),
    )
    expected = -1.1234567 * 2.0 ** (small - 2 * scale) * (1 if swapped else 1j) * np.eye(8)[0]
    check_gradient(name, compiled, arguments, expected)


@shares_programs()
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("name", ("trace", "entries"))
@pytest.mark.parametrize(
    "stored,scale,large,small", (("c8", -90, 120, -64), ("c16", -660, 1000, -460))
)
def test_a_trace_cotangent_with_one_infinite_part(stored, scale, large, small, name, compiled):
    """The gradient is -8 w/t². Its real part is infinite and its imaginary part is not. Equal
    seeds of all diagonal entries give the gradient of the trace."""
    c = jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored))
    w = jnp.full(() if name == "trace" else 8, 2.0**large + 2.0**small * 1j, stored)
    actual = gradient(name, compiled, c, w, at=MAIN)[0][0]
    assert np.isneginf(actual.real)
    np.testing.assert_allclose(actual.imag, -(2.0 ** (small + 3 - 2 * scale)), rtol=1e-5)


@shares_programs(stored="f4")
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
    check_gradient(name, compiled, arguments, expected * np.eye(8)[0])


BATCH = 24


def gradient_of_rows(name, c, seeds):
    """The gradient for each row of seeds. One program maps over a batch of them."""
    columns = jnp.tile(c, (BATCH, 1))
    batches = np.split(seeds.astype(c.dtype), len(seeds) // BATCH)
    runs = [gradient(name, "vmap", columns, jnp.asarray(w), at=MAIN)[0] for w in batches]
    return np.concatenate(runs)


@shares_programs(stored="f4", mode="vmap")
@pytest.mark.parametrize("name", ("diagonal", "entries"))
def test_order_of_cotangents_that_cancel_in_two_ranges(name):
    """No order of the seeds loses the small one."""
    large = 2.0**120, -(2.0**120), 2.0**50, -(2.0**50), 2.0**-40
    orders = np.array(list(permutations(large)))
    seeds = np.concatenate((orders, np.zeros((len(orders), 3))), axis=1)
    c = jnp.asarray(2.0**-60 * np.eye(8)[0], jnp.float32)
    actual = gradient_of_rows(name, c, seeds)
    expected = np.tile(-(2.0**80) * np.eye(8)[0], (len(orders), 1))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@shares_programs()
@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("last", (1.0, 0.0))
@pytest.mark.parametrize("name", ("diagonal", "entries", "mixed"))
@pytest.mark.parametrize(
    "scale,exponents,stored",
    (
        (-60, (127, 100, -40), "f4"),
        (-60, (127, 100, -40), "c8"),
        (-500, (1023, 967, -480), "f8"),
        (-500, (1023, 967, -480), "c16"),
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
    at = (MAIN[0], np.array([0, 1, 1, 2, 3, 4, 5, 6])) if name == "mixed" else MAIN

    c = jnp.asarray((2.0**scale * np.eye(8)[0]).astype(stored))
    w = jnp.asarray(seeds.astype(stored))
    expected = -last * 2.0 ** (small - 2 * scale) * np.eye(8)[1 if name == "mixed" else 0]
    if mode == "vmap":
        c, w, expected = (np.tile(x, (BATCH, 1)) for x in (c, w, expected))
        c, w = jnp.asarray(c), jnp.asarray(w)
    query = "entries" if name == "mixed" else name
    check_gradient(query, mode, (c, w), expected, at=at)


@shares_programs(stored="f4", mode="vmap")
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
    actual = gradient_of_rows(name, c, np.array(seeds))
    expected = np.tile(-small * 2.0**120 * np.eye(8)[0], (len(seeds), 1))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


OTHER_PROGRAMS = sorted({program for program, *_ in SHARED_CASES}.difference(DEFAULT_PROGRAMS))


@pytest.mark.slow
@pytest.mark.parametrize("program", OTHER_PROGRAMS, ids=program_id)
def test_other_program(program):
    try:
        run_program(program)
    finally:
        # All these programs together can take more than 4 GB in each worker.
        jax.clear_caches()
