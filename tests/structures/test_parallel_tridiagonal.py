"""Width-one Cholesky and substitution by cyclic reduction, against the sequential scans."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name, jax_parallel
from structax.backends.jax_parallel import _candidate, _cholesky_candidate, _tangent_in_range
from structax.backends.structured import Recurrences
from structax.distributions import Gaussian

SEQUENTIAL = Recurrences(jnp, jax.lax.scan, asarray=jnp.asarray)
CHOLESKY = partial(by_name("jax").kernels["banded_cholesky"], width=1)
REFERENCE = partial(SEQUENTIAL.banded_cholesky, width=1)
SUBSTITUTE = partial(by_name("jax").kernels["banded_substitution"], width=1)

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)
COMPLEX = (np.complex64, np.complex128)


@pytest.fixture(autouse=True)
def force_parallel(monkeypatch):
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)


def pack(diagonal, off, dtype=np.float64):
    off = np.asarray(off)
    if dtype in COMPLEX:
        off = off * np.exp(1j * np.arange(len(off)))
    return jnp.stack((jnp.asarray(diagonal, dtype), jnp.pad(jnp.asarray(off, dtype), (0, 1))))


def dominant(n, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    return pack(rng.uniform(2, 3, n), rng.uniform(-0.9, 0.9, n - 1), dtype)


def poisson(n, dtype=np.float64):
    return pack(np.full(n, 2.0), -np.ones(n - 1), dtype)


def substitution_trial(factor, rhs):
    below = jnp.pad(factor[1, :-1], (1, 0))[:, None]
    solution, in_range, certified = jax.jit(_candidate)(factor[0, :, None], below, rhs[:, None])
    return solution[:, 0], bool(in_range), bool(certified)


# Substitution.


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_decaying_recurrence_is_certified_although_its_products_vanish(dtype):
    n = 4096
    rng = np.random.default_rng(3)
    factor = pack(rng.uniform(1, 2, n), rng.uniform(-0.5, 0.5, n - 1), dtype)
    rhs = jnp.asarray(rng.normal(size=n), dtype)
    solution, in_range, certified = substitution_trial(factor, rhs)
    assert not in_range and certified
    sequential = SEQUENTIAL.banded_substitution(factor, rhs, width=1)
    np.testing.assert_allclose(solution, sequential, rtol=0, atol=32 * np.finfo(dtype).eps)
    for orientation in ("plain", "transpose", "adjoint", "conjugate"):
        np.testing.assert_allclose(
            SUBSTITUTE(factor, rhs, orientation=orientation),
            SEQUENTIAL.banded_substitution(factor, rhs, width=1, orientation=orientation),
            rtol=0,
            atol=32 * np.finfo(dtype).eps,
        )


def unsafe_substitution(name):
    n, tiny = 128, np.finfo(np.float64).tiny
    diagonal, off, rhs = np.ones(n), np.full(n - 1, 0.01), np.ones(n)
    if name == "overflowing product":
        off[:] = -(2.0**22)
    elif name == "zero pivot":
        diagonal[17] = 0
    elif name == "infinite pivot":
        diagonal[17] = np.inf
    elif name == "nan band":
        off[17] = np.nan
    elif name == "nan rhs":
        rhs[17] = np.nan
    elif name == "multiplier near tiny":
        off[17] = 2 * tiny
    elif name == "rhs near tiny":
        rhs[17] = 2 * tiny
    elif name == "lost row term":
        # The third entry of the solution is 1e-400, so its row no longer checks it.
        off[:], rhs[1:] = 1e-200, 0
    elif name == "hidden growth":
        # The vanished product 1e-400 is scaled back up by the next two multipliers.
        off[:4], rhs[:], rhs[0] = (1e-200, 1e-200, 1e200, 1e200), 0, 1
    return pack(diagonal, off), jnp.asarray(rhs)


@pytest.mark.parametrize(
    "name",
    [
        "overflowing product",
        "zero pivot",
        "infinite pivot",
        "nan band",
        "nan rhs",
        "multiplier near tiny",
        "rhs near tiny",
        "lost row term",
        "hidden growth",
    ],
)
def test_vanished_products_do_not_excuse_any_other_failure(name):
    factor, rhs = unsafe_substitution(name)
    _, in_range, certified = substitution_trial(factor, rhs)
    assert not in_range and not certified
    np.testing.assert_array_equal(
        SUBSTITUTE(factor, rhs), SEQUENTIAL.banded_substitution(factor, rhs, width=1)
    )


def test_the_row_check_rejects_a_wrong_solution_with_vanished_products(monkeypatch):
    factor, rhs = pack(np.ones(128), np.full(127, 0.01)), jnp.ones(128)
    reduce_rows = jax_parallel._reduce_rows

    def wrong(*args):
        solution, *verdicts = reduce_rows(*args)
        return solution.at[40].multiply(1 + 1e-13), *verdicts

    assert substitution_trial(factor, rhs)[2]
    monkeypatch.setattr(jax_parallel, "_reduce_rows", wrong)
    below = jnp.pad(factor[1, :-1], (1, 0))[:, None]
    assert not any(_candidate(factor[0, :, None], below, rhs[:, None])[1:])


# Cholesky.


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [64, 65, 1000])
def test_cholesky_matches_the_sequential_factor(dtype, n):
    scale = 10.0 ** np.random.default_rng(1).uniform(-4, 4, n)
    graded = pack(2.5 * scale**2, 0.9 * scale[1:] * scale[:-1], dtype)
    for bands in (dominant(n, dtype), graded, pack(np.ones(n), np.zeros(n - 1), dtype)):
        bands = bands.at[1, -1].set(jnp.nan)  # The last slot is padding.
        factor, valid = jax.jit(_cholesky_candidate)(bands.at[1, -1].set(0))
        assert valid
        expected = REFERENCE(bands)
        eps = np.finfo(dtype).eps
        np.testing.assert_allclose(factor, expected, rtol=32 * eps)
        actual = CHOLESKY(bands)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=32 * eps)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_an_ill_conditioned_factor_keeps_a_small_backward_error(dtype):
    bands = poisson(8192, dtype)
    factor, valid = jax.jit(_cholesky_candidate)(bands)
    assert valid
    root, below = np.abs(np.asarray(factor))
    square = root**2
    square[1:] += below[:-1] ** 2
    np.testing.assert_allclose(square, 2.0, rtol=8 * np.finfo(dtype).eps)
    np.testing.assert_allclose(
        factor[1, :-1] * factor[0, :-1], bands[1, :-1], rtol=8 * np.finfo(dtype).eps
    )


def refused_cholesky(name):
    n, dtype = 200, np.float64
    diagonal, off = np.full(n, 2.0), -np.ones(n - 1)
    if name == "indefinite":
        diagonal[100] = 1.5
    elif name == "singular":
        diagonal[[0, -1]] = 1
    elif name == "zero pivot":
        diagonal[100] = 0
    elif name == "negative pivot":
        diagonal[100] = -2
    elif name == "nan":
        diagonal[100] = np.nan
    elif name == "infinite band":
        off[100] = np.inf
    elif name == "infinite pivot":
        diagonal[100] = np.inf
    elif name == "pivot near tiny":
        diagonal[100], off[99:101] = 2 * np.finfo(dtype).tiny, 0
    elif name == "band near tiny":
        off[100] = 2 * np.finfo(dtype).tiny
    elif name == "marginal":
        # The stored matrix has an eigenvalue near −1e-7. Its pivots stay within a few
        # percent of 1 for thousands of rows before one turns negative.
        n, dtype = 20_000, np.float32
        diagonal, off = np.full(n, 2.0), np.full(n - 1, -(1 + np.finfo(dtype).eps))
    bands = pack(diagonal, off, dtype)
    if name == "complex pivot":
        bands = pack(diagonal, off, np.complex128).at[0, 100].add(1e-3j)
    return bands


REFUSED = (
    "indefinite",
    "singular",
    "zero pivot",
    "negative pivot",
    "nan",
    "infinite band",
    "infinite pivot",
    "pivot near tiny",
    "band near tiny",
    "marginal",
    "complex pivot",
)


@pytest.mark.parametrize("name", REFUSED)
def test_refused_matrices_get_the_sequential_factor(name):
    bands = refused_cholesky(name)
    assert not jax.jit(_cholesky_candidate)(bands)[1]
    expected = REFERENCE(bands)
    np.testing.assert_array_equal(CHOLESKY(bands), expected)
    survives = name in ("infinite pivot", "pivot near tiny", "band near tiny")
    assert np.isnan(expected).any() == (not survives)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_accepted_matrix_never_has_a_sequential_breakdown(dtype):
    """Shift random and Laplacian matrices to eigenvalues around the rounding level."""
    from scipy.linalg import eigvalsh_tridiagonal

    rng, n, count, eps = np.random.default_rng(1), 128, 64, np.finfo(dtype).eps
    diagonal = rng.uniform(0.5, 3, (count, n))
    off = rng.uniform(-1, 1, (count, n - 1))
    diagonal[::2], off[::2] = 2, -1
    smallest = [
        eigvalsh_tridiagonal(d, e, select="i", select_range=(0, 0))[0]
        for d, e in zip(diagonal, off, strict=True)
    ]
    shift = 10 ** rng.uniform(np.log10(eps) - 1, 0, count) * rng.choice([-1, 1], count)
    diagonal += (shift - np.asarray(smallest))[:, None]
    bands = jnp.stack([pack(d, e, dtype) for d, e in zip(diagonal, off, strict=True)])
    accepted = np.asarray(jax.vmap(_cholesky_candidate)(bands)[1])
    sequential = np.isfinite(jax.vmap(REFERENCE)(bands)).all(axis=(1, 2))
    assert accepted.any() and not accepted.all()
    assert not (accepted & ~sequential).any()


@pytest.mark.parametrize("n", [128, 4096])
def test_a_first_order_rounding_bound_would_accept_refuted_matrices(n):
    """Near an eigenvalue of zero the second order term decides the sign of a late pivot."""
    eps = np.finfo(np.complex64).eps
    smallest = 2 - 2 * np.cos(np.pi / (n + 1))
    diagonal = 2 - smallest + np.linspace(-2, 2, 64) * eps
    bands = jnp.stack([pack(np.full(n, d), -np.ones(n - 1), np.complex64) for d in diagonal])
    accepted = np.asarray(jax.vmap(_cholesky_candidate)(bands)[1])
    sequential = np.isfinite(jax.vmap(REFERENCE)(bands)).all(axis=(1, 2))
    assert sequential.any() and not sequential.all()
    assert not (accepted & ~sequential).any()


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_derivatives_match_the_sequential_scan_to_second_order(dtype):
    n = 65
    bands = dominant(n, dtype)
    direction = jnp.asarray(np.random.default_rng(2).normal(size=(2, n)), dtype)
    weights = jnp.asarray(np.random.default_rng(4).normal(size=(2, n)))

    def exercise(cholesky):
        def loss(x):
            factor = cholesky(x)
            return jnp.sum(weights * factor.real**2) + jnp.sum(weights * factor.imag)

        gradient = jax.grad(loss)
        return (
            jax.jit(lambda x: jax.jvp(cholesky, (x,), (direction,)))(bands),
            jax.jit(lambda x: jax.jvp(gradient, (x,), (direction,)))(bands),
            jax.jit(jax.grad(lambda x: jnp.sum(weights * gradient(x).real)))(bands),
        )

    for actual, expected in zip(
        jax.tree.leaves(exercise(CHOLESKY)), jax.tree.leaves(exercise(REFERENCE)), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_a_mixed_batch_keeps_each_lane_of_the_sequential_result():
    good = dominant(65)
    lanes = jnp.stack((good, good.at[0, 20].set(0.01), good.at[0, 64].set(jnp.nan)))

    def exercise(cholesky):
        return jax.jit(jax.vmap(jax.value_and_grad(lambda x: jnp.sum(cholesky(x)))))(lanes)

    for actual, expected in zip(exercise(CHOLESKY), exercise(REFERENCE), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert np.isfinite(actual[0]).all() and np.isnan(actual[1]).any()


# The default plan.


def solve(diagonal, off, rhs):
    operator = stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)
    query = stx.solve(operator, rhs)
    return stx.plan(query, limits=stx.Limits(max_dense_entries=0)).results(query)


def scans_outside_a_fallback(jaxpr):
    found = []
    for equation in jaxpr.eqns:
        if equation.primitive.name in ("scan", "while"):
            found.append(equation.primitive.name)
        if equation.primitive.name != "cond":
            leaves = jax.tree.leaves(
                list(equation.params.values()), is_leaf=lambda x: hasattr(x, "eqns")
            )
            for inner in leaves:
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    found += scans_outside_a_fallback(inner)
    return found


def test_the_default_plan_solves_and_differentiates_without_a_sequential_sweep(monkeypatch):
    bands = dominant(128)
    args = bands[0], bands[1, :-1], jnp.ones(128)

    def program():
        loss = jax.grad(lambda *xs: jnp.sum(solve(*xs).value ** 2), argnums=(0, 1, 2))
        return jax.make_jaxpr(loss)(*args).jaxpr

    assert scans_outside_a_fallback(program()) == []
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    jax.clear_caches()
    assert "scan" in scans_outside_a_fallback(program())


def test_cpu_keeps_the_sequential_factorization(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    jaxpr = jax.make_jaxpr(partial(CHOLESKY.func.__wrapped__, width=1))(dominant(128)).jaxpr
    names = {equation.primitive.name for equation in jaxpr.eqns}
    assert "scan" in names and "cond" not in names


@pytest.mark.parametrize("name", ["indefinite", "singular", "zero pivot", "negative pivot"])
def test_a_broken_promise_is_violated_and_not_merely_unresolved(monkeypatch, name):
    """Block cyclic reduction would report `UNRESOLVED`, which does not refute the promise."""
    bands = refused_cholesky(name)
    diagonal, off, rhs = bands[0], bands[1, :-1], jnp.ones(bands.shape[1])
    operator = stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)
    plan = stx.plan(stx.solve(operator, rhs), limits=stx.Limits(max_dense_entries=0))
    rules = {rule.name for rule in plan.rules_used}
    assert "banded_cholesky" in rules and "solve_banded_cyclic" not in rules
    good = jnp.full_like(diagonal, 3.0)
    lanes = jax.jit(jax.vmap(lambda d: solve(d, off, rhs)))(jnp.stack((diagonal, good)))
    np.testing.assert_array_equal(lanes.status, [stx.Status.VIOLATED, stx.Status.OK])
    parallel = jax.jit(solve)(diagonal, off, rhs)
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    jax.clear_caches()
    sequential = jax.jit(solve)(diagonal, off, rhs)
    assert parallel.status == sequential.status == stx.Status.VIOLATED
    assert np.isnan(parallel.value).all() and np.isnan(sequential.value).all()


def test_public_solve_reports_refutation_and_recovers_a_zero_gradient():
    bands = dominant(128)
    diagonal, off, rhs = bands[0], bands[1, :-1], jnp.ones(128)
    bad = diagonal.at[50].set(-1.0)
    fallback = solve(diagonal, off, rhs)
    matrix = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    assert fallback.ok
    np.testing.assert_allclose(fallback.value, np.linalg.solve(matrix, rhs), rtol=1e-13)
    failed = jax.jit(solve)(bad, off, rhs)
    assert failed.status == stx.Status.VIOLATED and np.isnan(failed.value).all()

    def active(d):
        return jnp.sum(solve(d, off, rhs).value)

    def recovered(d):
        return jnp.sum(stx.recover(solve(d, off, rhs), fallback).value)

    assert np.isnan(jax.jit(jax.grad(active))(bad)).all()
    value, gradient = jax.jit(jax.value_and_grad(recovered))(bad)
    np.testing.assert_allclose(value, jnp.sum(fallback.value), rtol=1e-13)
    np.testing.assert_array_equal(gradient, np.zeros(128))
    np.testing.assert_allclose(
        jax.jit(jax.grad(recovered))(diagonal), jax.jit(jax.grad(active))(diagonal), rtol=1e-12
    )


# Scales at which a small rounding or a vanished product decides the answer.


def amplified_loss(dtype, steps):
    """A cancelled term of 2^lost that `steps` later multipliers scale back up exactly.

    The third row cancels all but the contribution of the first entry through two small
    multipliers. Their product vanishes, and the error fits the tolerance of that row.
    """
    n, single = 64, np.finfo(dtype).eps > 1e-10
    weak, start, side, growth = (80, 40, 20, 5) if single else (540, 450, 41, 30)
    off = jnp.zeros(n - 1, dtype).at[1:3].set(-(2.0**-weak)).at[3 : 3 + steps].set(-(2.0**growth))
    rhs = jnp.zeros(n, dtype).at[1].set(2.0**start).at[2].set(2.0**-side)
    rhs = rhs.at[3].set(-(2.0 ** -(weak + side)))
    return jnp.ones(n, dtype), off, rhs, 2.0 ** (start - 2 * weak + growth * steps)


AMPLIFIERS = {np.float32: 32, np.float64: 36, np.complex64: 32, np.complex128: 36}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_a_vanished_product_is_refused_if_a_later_row_amplifies_it(dtype, upper):
    steps = AMPLIFIERS[dtype]
    diagonal, off, rhs, expected = amplified_loss(dtype, steps)
    row = 3 + steps
    _, in_range, certified = substitution_trial(jnp.stack((diagonal, jnp.pad(off, (0, 1)))), rhs)
    assert not in_range and not certified
    if upper:
        off, rhs, row = off[::-1], rhs[::-1], len(rhs) - 1 - row

    def answer(b):
        query = stx.solve(stx.banded((off, diagonal), (1 if upper else -1, 0)), b)
        return stx.plan(query, limits=stx.Limits(max_dense_entries=0)).results(query)

    result = jax.jit(answer)(rhs)
    assert result.ok and result.value[row] == expected
    tangent = jax.jit(lambda b: jax.jvp(lambda x: answer(x).value, (b,), (b,))[1])(rhs)
    assert tangent[row] == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_certified_solutions_are_exact_over_every_amplification(dtype):
    for steps in range(AMPLIFIERS[dtype] + 1):
        diagonal, off, rhs, expected = amplified_loss(dtype, steps)
        factor = jnp.stack((diagonal, jnp.pad(off, (0, 1))))
        solution, in_range, certified = substitution_trial(factor, rhs)
        assert not (in_range or certified) or solution[3 + steps] == expected
        assert SUBSTITUTE(factor, rhs)[3 + steps] == expected


def test_one_amplified_column_sends_all_columns_to_the_scan():
    diagonal, off, rhs, expected = amplified_loss(np.float64, 36)
    factor = jnp.stack((diagonal, jnp.pad(off, (0, 1))))
    sides = jnp.stack((jnp.zeros_like(rhs), rhs, jnp.zeros_like(rhs)), axis=1)
    value = SUBSTITUTE(factor, sides)
    assert value[39, 1] == expected
    np.testing.assert_array_equal(value, SEQUENTIAL.banded_substitution(factor, sides, width=1))


@pytest.mark.parametrize("dtype", DTYPES)
def test_ordinary_sides_stay_certified_with_leading_zeros_and_zero_columns(dtype):
    n = 4096
    rng = np.random.default_rng(5)
    factor = pack(rng.uniform(1, 2, n), rng.uniform(-0.5, 0.5, n - 1), dtype)
    sides = np.stack((rng.normal(size=n), np.zeros(n), rng.normal(size=n)), axis=1)
    sides[:100, 2] = 0
    below = jnp.pad(factor[1, :-1], (1, 0))[:, None]
    solution, _, certified = _candidate(factor[0, :, None], below, jnp.asarray(sides, dtype))
    assert certified
    expected = SEQUENTIAL.banded_substitution(factor, jnp.asarray(sides, dtype), width=1)
    np.testing.assert_allclose(solution, expected, rtol=0, atol=32 * np.finfo(dtype).eps)


def online(diagonal, off):
    precision = stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)
    prior = Gaussian.from_precision(precision, linear=jnp.zeros_like(diagonal))
    return prior.online(observation_like=stx.diag(jnp.ones_like(diagonal)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_order_one_tangent_survives_a_vanished_slope(dtype):
    n, power = 65, 80 if dtype == np.float32 else 540

    def loss(t):
        diagonal = jnp.ones(n, dtype).at[0].set(1 + t * 2.0**power)
        off = jnp.zeros(n - 1, dtype).at[0].set(2.0**-power)
        return 2.0**power * online(diagonal, off).variance()[1]

    zero = jnp.zeros((), dtype)
    assert (
        online(jnp.ones(n, dtype), jnp.zeros(n - 1, dtype).at[0].set(2.0**-power))
        .variance.results()
        .ok
    )
    assert jax.jit(lambda t: jax.jvp(loss, (t,), (t + 1,))[1])(zero) == -1
    assert jax.jit(jax.grad(loss))(zero) == -1


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lost", ["slope", "leading", "trailing"])
def test_lost_tangent_coefficients_keep_the_sequential_derivative(dtype, lost):
    n, power = 65, 40 if np.finfo(dtype).eps > 1e-10 else 340
    # The coefficients are w / l[i], w / l[i-1] and their product, for l = 2^±power.
    roots = {"slope": (0, 0), "leading": (0, power), "trailing": (power, 0)}[lost]
    weak = 2.0 ** -(2 * power)
    diagonal = jnp.ones(n, dtype).at[30].set(4.0 ** roots[0]).at[31].set(4.0 ** roots[1])
    below = weak if lost == "slope" else weak * 2.0 ** -(power // 4)
    bands = jnp.stack((diagonal, jnp.zeros(n, dtype).at[30].set(below * 2.0 ** roots[0])))
    factor, valid = jax.jit(_cholesky_candidate)(bands)
    assert valid and not _tangent_in_range(factor)
    direction = jnp.zeros_like(bands).at[0, 30].set(4.0 ** roots[0] * 2.0 ** (power // 2))
    direction = direction.at[1, 30].set(2.0 ** (roots[0] + roots[1]))

    def derivatives(cholesky):
        tangent = jax.jit(lambda x: jax.jvp(cholesky, (x,), (direction,))[1])(bands)
        pulled = jax.jit(lambda x: jax.vjp(cholesky, x)[1](direction)[0])(bands)
        return tangent, pulled

    for actual, expected in zip(derivatives(CHOLESKY), derivatives(REFERENCE), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_flushed_final_pivot_is_not_certified(monkeypatch, dtype):
    n, tiny = 65, np.finfo(dtype).tiny
    diagonal = jnp.ones(n, dtype).at[-1].set(4 * tiny)
    edge = jnp.asarray(np.sqrt(tiny) * np.sqrt(3.5), dtype)  # The pivot is tiny / 2.
    off = jnp.zeros(n - 1, dtype).at[-1].set(edge)
    bands = jnp.stack((diagonal, jnp.pad(off, (0, 1))))
    assert not jax.jit(_cholesky_candidate)(bands)[1]
    np.testing.assert_array_equal(CHOLESKY(bands), REFERENCE(bands))
    state = online(diagonal, off)
    answers = state.mean.results(), state.variance.results()
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    jax.clear_caches()
    state = online(diagonal, off)
    for answer, expected in zip(
        answers, (state.mean.results(), state.variance.results()), strict=True
    ):
        assert answer.status == expected.status
        assert not answer.ok or np.isfinite(answer.value).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_accepted_factor_has_normal_positive_pivots(dtype):
    """Scale one matrix through the whole range, down to where its residuals underflow."""
    info = np.finfo(dtype)
    unit = dominant(64, dtype)
    powers = np.arange(info.minexp - 4, info.maxexp - 2, 1 if dtype == np.float32 else 8)
    bands = jnp.stack([jnp.ldexp(unit, int(power)) for power in powers])
    factors, accepted = jax.jit(jax.vmap(_cholesky_candidate))(bands)
    pivots = np.asarray(factors[:, 0])[np.asarray(accepted)]
    assert np.isfinite(pivots).all() and (pivots**2 >= info.tiny).all()
    ordinary = np.abs(powers) < (50 if dtype == np.float32 else 300)
    assert np.asarray(accepted)[ordinary].all() and not np.asarray(accepted)[0]


# Amplified rounding.


def cancelled_then_amplified(dtype):
    """Cancel to half an ulp of the local terms, which four multipliers scale to order one."""
    single = np.finfo(dtype).eps > 1e-10
    n, half_ulp, gain = (128, 2.0**-24, 64.0) if single else (1024, 2.0**-53, 2.0**14)
    off, rhs = np.full(n - 1, -1 / 16), np.ones(n)
    off[0], off[1:3], off[3:7] = 0, -1, -gain
    rhs[0], rhs[2:5], rhs[5:8] = 0, (-0.5, -0.5 - half_ulp, half_ulp), 0
    expected = gain**3 * (half_ulp - gain * half_ulp)
    return jnp.ones(n, dtype), jnp.asarray(off, dtype), jnp.asarray(rhs, dtype), expected


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_an_amplified_rounding_is_not_certified(dtype, upper):
    diagonal, off, rhs, expected = cancelled_then_amplified(dtype)
    factor = jnp.stack((diagonal, jnp.pad(off, (0, 1))))
    solution, in_range, certified = substitution_trial(factor, rhs)
    assert solution[7] != expected and not in_range and not certified

    row = -8 if upper else 7
    if upper:
        off, rhs = off[::-1], rhs[::-1]
    operator = stx.banded((diagonal, off), (0, 1) if upper else (0, -1))

    def value(rhs):
        query = stx.solve(operator, rhs)
        return stx.plan(query, limits=stx.Limits(max_dense_entries=0)).results(query)

    answer = jax.jit(value)(rhs)
    tangent = jax.jit(lambda v: jax.jvp(lambda b: value(b).value, (rhs,), (v,))[1])(rhs)
    assert answer.ok and answer.value[row] == expected and tangent[row] == expected


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_recurrence_without_amplification_stays_certified(dtype):
    """Multipliers of modulus one are allowed, also next to products that vanish."""
    off = np.where(np.arange(4095) % 3 == 0, 1.0, 1e-3)
    factor, rhs = pack(np.ones(4096), off), jnp.ones(4096, dtype)
    _, in_range, certified = substitution_trial(factor.astype(dtype), rhs)
    assert not in_range and certified
    _, in_range, certified = substitution_trial(factor.at[1, 8].set(1.5).astype(dtype), rhs)
    assert not in_range and not certified


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_accepted_factor_has_no_amplified_rounding(dtype):
    """The scan has no rounding at all on factors with few binary digits."""
    n, rng = 65, np.random.default_rng(0)
    factors = np.zeros((300, 2, n))
    for factor in factors:
        powers = rng.integers(-3, 4, n) * (rng.random(n) < 0.3)
        factor[0] = 2.0 ** (np.cumsum(powers) - np.max(np.cumsum(powers)))
        count = rng.integers(2, 9)
        factor[1, :count] = factor[0, :count] * 2.0 ** rng.integers(-3, 6, count)
    root, below = factors[:, 0], factors[:, 1]
    diagonal = root**2
    diagonal[:, 1:] += below[:, :-1] ** 2
    bands = jnp.asarray(np.stack((diagonal, below * root), axis=1), dtype)
    np.testing.assert_array_equal(jax.jit(jax.vmap(REFERENCE))(bands), factors.astype(dtype))
    trial, accepted = jax.jit(jax.vmap(_cholesky_candidate))(bands)
    accepted = np.asarray(accepted)
    assert 10 < accepted.sum() < 200
    np.testing.assert_allclose(
        np.asarray(trial)[accepted], factors[accepted], rtol=32 * np.finfo(dtype).eps, atol=0
    )
    rtol = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(jax.jit(jax.vmap(CHOLESKY))(bands), factors, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_amplified_tangent_rounding_keeps_the_sequential_derivative(dtype):
    """The pivots grow with the tangent here, so that the factor itself is well conditioned."""
    _, off, source, expected = cancelled_then_amplified(dtype)
    source = source.at[8:].set(0)
    below = np.sqrt(-np.asarray(off[:64]).real)
    below[7:] = 0
    root = np.ones(65)
    for i in range(1, 8):
        below[i - 1] *= root[i - 1]
        root[i] = below[i - 1] or 1
    diagonal = root**2 + np.append(0, below) ** 2
    bands = jnp.stack((jnp.asarray(diagonal), jnp.pad(below * root[:-1], (0, 1)))).astype(dtype)
    assert jax.jit(_cholesky_candidate)(bands)[1]
    direction = jnp.zeros_like(bands).at[0].set(source[:65])

    def tangent(cholesky):
        return jax.jit(lambda v: jax.jvp(cholesky, (bands,), (v,))[1])(direction)

    assert tangent(CHOLESKY)[0, 7] == expected / (2 * root[7])
    np.testing.assert_array_equal(tangent(CHOLESKY), tangent(REFERENCE))


# Overflowing tangents.


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cancelling_precision_tangents_do_not_overflow(dtype):
    top = np.finfo(dtype).maxexp

    def variance(t):
        diagonal = jnp.ones(65, dtype).at[1].set(17 / 256 + t * 2.0 ** (top - 3))
        off = jnp.zeros(64, dtype).at[0].set(1 / 4 + t * 2.0 ** (top - 2))
        answer = online(diagonal, off).variance.results()
        return answer.value[1], answer.ok

    zero, one = jnp.zeros((), dtype), jnp.ones((), dtype)
    value, tangent, ok = jax.jit(lambda t, v: jax.jvp(variance, (t,), (v,), has_aux=True))(
        zero, one
    )
    assert ok and np.isfinite(value) and tangent == 0


def small_cholesky(dtype, off, second):
    """The identity of 65 rows, but for the first off-diagonal and the second diagonal entry."""
    bands = pack(np.ones(65), np.zeros(64)).astype(dtype).at[0, 1].set(second)
    bands = bands.at[1, 0].set(off)
    factor, valid = jax.jit(_cholesky_candidate)(bands)
    assert valid and _tangent_in_range(factor)
    return bands


@pytest.mark.parametrize("dtype", DTYPES)
def test_cancelling_factor_tangents_match_the_sequential_scan(dtype):
    top = np.finfo(dtype).maxexp
    bands = small_cholesky(dtype, 1 / 4, 17 / 256)
    direction = jnp.zeros_like(bands).at[0, 1].set(2.0 ** (top - 3))
    direction = direction.at[1, 0].set(2.0 ** (top - 2))

    def tangent(cholesky):
        return jax.jit(lambda v: jax.jvp(cholesky, (bands,), (v,))[1])(direction)

    factor, parts = REFERENCE(bands), (direction[0].real, direction[1, :-1])
    alone = jax_parallel._cholesky_tangent(SUBSTITUTE, factor, parts)
    assert all(np.isfinite(part).all() for part in alone) and alone[0][1] == 0
    assert tangent(CHOLESKY)[0, 1] == 0
    np.testing.assert_array_equal(tangent(CHOLESKY), tangent(REFERENCE))


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_overflowing_tangent_solve_uses_the_sequential_scan(dtype):
    """The scan adds the large tangents of a[0] and b[0] before it doubles their sum."""
    bands, large = small_cholesky(dtype, 1, 5), 2.0 ** (np.finfo(dtype).maxexp - 1)
    direction = jnp.zeros_like(bands).at[0, 0].set(-1.5 * large).at[1, 0].set(-1.125 * large)
    direction = direction.at[0, 1].set(large / 2)

    def tangent(cholesky):
        return jax.jit(lambda v: jax.jvp(cholesky, (bands,), (v,))[1])(direction)

    assert tangent(CHOLESKY)[0, 1] == (0.5 + 2 * 0.375) / 4 * large
    np.testing.assert_array_equal(tangent(CHOLESKY), tangent(REFERENCE))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("extreme", ["large", "small"])
def test_extreme_cotangents_and_tangents_keep_the_range_of_the_scan(dtype, extreme):
    """Neither the halving nor the division of l' = a' / (2 l) may leave the range alone."""
    info = np.finfo(dtype)
    bands = small_cholesky(dtype, 0, 1 / 256)
    vector = (
        jnp.zeros_like(bands)
        .at[0, 1]
        .set(2.0 ** (info.maxexp - 4) if extreme == "large" else info.tiny)
    )

    def derivative(cholesky):
        if extreme == "large":
            return jax.jit(lambda v: jax.vjp(cholesky, bands)[1](v)[0])(vector)
        return jax.jit(lambda v: jax.jvp(cholesky, (bands,), (v,))[1])(vector)

    assert derivative(CHOLESKY)[0, 1] == 8 * vector[0, 1]
    np.testing.assert_array_equal(derivative(CHOLESKY), derivative(REFERENCE))
