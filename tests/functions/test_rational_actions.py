"""Rational matrix actions with fixed poles, per-pole evidence and shared solves."""

from collections import Counter
from collections.abc import Callable
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.linalg import PartialFraction, rational_action, rational_residuals
from structax.methods import RationalKrylov

N = 6
OK, NOT_CONVERGED, UNRESOLVED, VIOLATED = map(int, stx.Status)

PAIRED = PartialFraction(
    (-1.5 + 2j, -0.7, -1.5 - 2j, -3.0), (1 + 1j, 2.0, 1 - 1j, -0.5), constant=0.25
)
UNPAIRED = PartialFraction((-1.5 + 2j, -0.7, -3j), (1 + 1j, 2.0, 1 - 1j), constant=0.25 + 1j)
# One exact pair beside a complex pole without a partner: the answer is complex.
MIXED = PartialFraction((-1.5 + 2j, -1.5 - 2j, -3j), (1 + 1j, 1 - 1j, -0.5))

METHODS = {
    "independent": None,
    "gmres": stx.methods.GMRES(preconditioner=None),
    "rational": RationalKrylov(),
    "one-shift": RationalKrylov(poles=(-1.0,), num_steps=N),
}


@pytest.fixture(autouse=True)
def jax_cpu_device():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def draw(rng, shape, dtype):
    value = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        value = value + 1j * rng.normal(size=shape)
    return value.astype(dtype)


def reference(a, b, fraction, xp=np):
    wide = b.astype(complex)
    terms = (
        w * xp.linalg.solve(a - p * xp.eye(a.shape[0]), wide)
        for p, w in zip(fraction.poles, fraction.weights, strict=True)
    )
    return fraction.constant * wide + sum(terms)


T = TypeVar("T")


def known(value: T | None) -> T:
    """A value the test expects to be present."""
    assert value is not None
    return value


def relative(actual, expected):
    actual, expected = to_host_array(actual), to_host_array(expected)
    return np.abs(actual - expected).max() / np.abs(expected).max()


def operations(plan, name, size=0):
    """Count instructions of one kernel in a program and its regions, from a given order."""

    def count(program):
        total = 0
        for ins in program.body:
            total += str(ins.op) == name and ins.inputs[0].shape[0] >= size
            total += sum(count(v) for v in ins.inputs if hasattr(v, "body"))
        return total

    return count(plan._program)


# Values against dense references.


@pytest.mark.parametrize("method", METHODS.values(), ids=METHODS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_action_matches_dense_reference(backend, dtype, method):
    rng = np.random.default_rng(3)
    a = draw(rng, (N, N), dtype)
    eps = np.finfo(dtype).eps
    for shape in ((N,), (N, 2)):
        b = draw(rng, shape, dtype)
        for fraction in (PAIRED, UNPAIRED, MIXED):
            result = stx.results(
                rational_action(
                    stx.dense(backend.array(a)), backend.array(b), fraction, method=method
                )
            )
            assert result.ok
            value = to_host_array(result.value)
            real = np.dtype(dtype).kind == "f" and fraction is PAIRED
            assert value.dtype == (dtype if real else np.result_type(dtype, np.complex64))
            assert relative(value, reference(a.astype(complex), b, fraction)) < 2000 * eps


def test_real_matrix_with_complex_vector_and_integer_vector():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(N, N))
    for b in (draw(rng, N, complex), np.arange(1, N + 1)):
        for method in METHODS.values():
            value = stx.compute(rational_action(stx.dense(a), b, PAIRED, method=method))
            assert value.dtype.kind == ("c" if b.dtype.kind == "c" else "f")
            assert relative(value, reference(a, b, PAIRED)) < 1e-11


def test_empty_right_hand_sides():
    a = stx.identity(3)
    assert stx.compute(rational_action(a, np.ones((3, 0)), PAIRED)).shape == (3, 0)
    assert stx.compute(rational_residuals(a, np.ones((3, 0)), PAIRED)).shape == (4, 0)


# Chosen approximants and their error bounds.

Approximant = Callable[[tuple[float, float], int], PartialFraction]
APPROXIMANTS: dict[str, tuple[Approximant, Callable[[Any], Any]]] = {
    "inv_sqrt": (PartialFraction.inv_sqrt, lambda x: x**-0.5),
    "power": (lambda interval, n: PartialFraction.power(interval, -0.3, n), lambda x: x**-0.3),
    "log": (PartialFraction.log, np.log),
}


@pytest.mark.parametrize("kind", APPROXIMANTS)
@pytest.mark.parametrize(
    "interval", [(1.0, 1.0), (1.0, 100.0), (1e-6, 1e6), (1e-150, 1e150), (3e4, 5e9)]
)
def test_approximation_bound_covers_the_whole_interval(kind, interval):
    make, function = APPROXIMANTS[kind]
    x = np.geomspace(interval[0], interval[1], 3001)
    x[0], x[-1] = interval
    for count in (2, 5, 12, 40):
        r = make(interval, count)
        assert r.interval == interval and r.branch == "principal" and not r.prescribed
        assert len(r.poles) == len(r.weights) == count and max(p.real for p in r.poles) < 0
        value = r.constant + sum(w / (x - p) for p, w in zip(r.poles, r.weights, strict=True))
        # The bound assumes exact poles and weights, so allow their rounding here.
        rounding = 1e-13 * (1 + np.abs(function(x)).max())
        assert np.abs(value - function(x)).max() <= known(r.error_bound) + rounding


def test_approximants_converge_and_the_bound_is_not_vacuous():
    interval = (1.0, 100.0)
    assert known(PartialFraction.inv_sqrt(interval, 14).error_bound) < 1e-13
    assert known(PartialFraction.log(interval, 60).error_bound) < 1e-8
    x = np.geomspace(interval[0], interval[1], 4001)
    r = PartialFraction.inv_sqrt(interval, 6)
    error = np.abs(sum(w / (x - p) for p, w in zip(r.poles, r.weights, strict=True)) - x**-0.5)
    assert error.max() > 0.5 * known(r.error_bound)


@pytest.mark.parametrize("kind", APPROXIMANTS)
@pytest.mark.parametrize("interval", [(1e-300, 2e-300), (1e300, 2e300)])
def test_approximation_bounds_do_not_underflow_at_extreme_scales(kind, interval):
    # Each bound is a product whose factors may leave the range of a float apart.
    make, function = APPROXIMANTS[kind]
    x = np.linspace(interval[0], interval[1], 1001)
    # More poles of power and log would lie beyond the largest float near 1e300.
    for count in (6, 40, 130) if kind == "inv_sqrt" else (6,):
        r = make(interval, count)
        assert 0 < known(r.error_bound) < np.inf
        value = r.constant + sum(w / (x - p) for p, w in zip(r.poles, r.weights, strict=True))
        rounding = 1e-13 * (1 + np.abs(function(x)).max())
        assert np.abs(value - function(x)).max() <= known(r.error_bound) + rounding


@pytest.mark.parametrize("method", [None, stx.methods.CG(rtol=1e-12), RationalKrylov()])
def test_matrix_functions_of_a_positive_definite_operator(method):
    rng = np.random.default_rng(5)
    q = np.linalg.qr(draw(rng, (N, N), complex))[0]
    spectrum = np.geomspace(1.0, 50.0, N)
    matrix = (q * spectrum) @ q.conj().T
    matrix = (matrix + matrix.conj().T) / 2
    b = draw(rng, (N, 2), complex)
    for make, function in APPROXIMANTS.values():
        r = make((0.9, 51.0), 24)
        value = stx.compute(
            rational_action(stx.dense(matrix, stx.hermitian), b, r, method=method), errors="raise"
        )
        exact = (q * function(spectrum)) @ (q.conj().T @ b)
        columns = np.linalg.norm(value - exact, axis=0)
        assert (columns <= (known(r.error_bound) + 1e-10) * np.linalg.norm(b, axis=0)).all()


@pytest.mark.parametrize("interval", [(0.0, 1.0), (-1.0, 2.0), (1.0, np.inf)])
def test_the_principal_branch_needs_a_positive_interval(interval):
    for make, _ in APPROXIMANTS.values():
        with pytest.raises(ValueError, match="principal branch"):
            make(interval, 8)


def test_invalid_fractions_are_rejected():
    for interval in ((2.0, 1.0), (np.nan, 1.0), (1.0,), (np.inf, np.inf)):
        with pytest.raises(ValueError, match="interval"):
            PartialFraction((-1.0,), (1.0,), interval=interval)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="a pole lies in the spectral interval"):
        PartialFraction((1.5,), (1.0,), interval=(1.0, 2.0))
    with pytest.raises(ValueError, match="distinct"):
        PartialFraction((1.0, 1.0), (1.0, 2.0))
    with pytest.raises(ValueError, match="one weight"):
        PartialFraction((1.0, 2.0), (1.0,))
    with pytest.raises(ValueError, match="finite"):
        PartialFraction((np.nan,), (1.0,))
    with pytest.raises(ValueError, match="together"):
        PartialFraction((-1.0,), (1.0,), interval=(1.0, 2.0), function="f")
    with pytest.raises(ValueError, match="strictly between"):
        PartialFraction.power((1.0, 2.0), 0.5, 8)


# Execution strategies.


def test_only_exact_pairs_over_the_reals_are_folded():
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=(N, N)), rng.normal(size=N)
    nearly = PartialFraction(
        PAIRED.poles, (1 + 1j, 2.0, np.nextafter(1.0, 2.0) - 1j, -0.5), constant=0.25
    )

    def solves(a, b, fraction):
        query = rational_action(stx.dense(a), b, fraction)
        plan = stx.plan(query)
        assert relative(plan(query), reference(a, b, fraction)) < 1e-12
        return operations(plan, "lu")

    assert solves(a, b, PAIRED) == 3
    assert solves(a, b, nearly) == 4
    assert solves(a.astype(complex), b, PAIRED) == 4
    assert solves(a, b.astype(complex), PAIRED) == 4
    assert solves(a, b, MIXED) == 2


def rectangular_product(a):
    """A costly product, so that sharing its actions gives the cheapest plan."""
    left = np.tile(np.eye(len(a)), (1, 200)) / 200
    return stx.dense(left) @ stx.dense(np.tile(a, (200, 1)))


def shares(plan):
    return any(str(ins.op) == "shifted_gmres" for ins in plan._program.body)


def test_gmres_shares_one_basis_only_for_compatible_systems():
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(N, N)) + 4 * np.eye(N)
    a, b = rectangular_product(matrix), rng.normal(size=N)

    def shared(method, b=b, fraction=UNPAIRED):
        query = rational_action(a, b, fraction, method=method)
        plan = stx.plan(query)
        result = plan.results(query)
        assert result.ok
        assert relative(result.value, reference(matrix, b, fraction)) < 1e-9
        return shares(plan)

    def gmres(**options):
        options = {"preconditioner": None, "max_iterations": N, "restart": N, **options}
        return stx.methods.GMRES(rtol=1e-12, **options)

    real = PartialFraction((-1.0, -2.0, -3.0), (1.0, 1.0, 1.0))
    assert shared(gmres(), fraction=real)
    assert shared(gmres())
    assert not shared(gmres(preconditioner=stx.identity(N)))
    assert not shared(gmres(max_iterations=200, restart=N - 1))
    assert not shared(gmres(), b=rng.normal(size=(N, 2)))


def test_shared_gmres_keeps_complex_shifts_of_a_real_operator():
    rng = np.random.default_rng(8)
    matrix, b = rng.normal(size=(N, N)) + 4 * np.eye(N), rng.normal(size=N)
    method = stx.methods.GMRES(preconditioner=None, max_iterations=N, restart=N, rtol=1e-12)
    shifts = (1 + 2j, 2 - 3j)
    a = rectangular_product(matrix)
    queries = tuple(stx.solve(a + s * stx.identity(N), b, method=method) for s in shifts)
    plan = stx.plan(queries)
    assert "shared_shifted_gmres" in plan.explain()
    for shift, result in zip(shifts, plan.results(queries), strict=True):
        expected = np.linalg.solve(matrix + shift * np.eye(N), b)
        np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-10)


def test_cg_shares_one_lanczos_basis_without_a_preconditioner():
    rng = np.random.default_rng(9)
    g = rng.normal(size=(N, N))
    a, b = stx.dense(g @ g.T + np.eye(N), stx.positive_definite), rng.normal(size=N)
    r = PartialFraction((-1.0, -2.0, -5.0), (1.0, 2.0, 3.0))
    for preconditioner, shares in ((None, True), (stx.identity(N), False)):
        query = rational_action(
            a, b, r, method=stx.methods.CG(preconditioner=preconditioner, rtol=1e-13)
        )
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert ("shared_shifted_lanczos" in plan.explain()) is shares
        assert relative(plan(query), reference(to_host_array(g @ g.T + np.eye(N)), b, r)) < 1e-11
    with pytest.raises(stx.errors.PlanningError, match="CG needs real poles"):
        stx.plan(rational_action(a, b, PAIRED, method=stx.methods.CG()))


def test_plans_price_the_work_of_each_strategy():
    n, count = 200, 16
    g = np.random.default_rng(10).normal(size=(n, n))
    matrix = g @ g.T / n + np.eye(n)
    a, b = stx.dense(matrix), np.ones(n)
    r = PartialFraction(PartialFraction.inv_sqrt((1.0, 6.0), count).poles, (1.0,) * count)

    def flops(method, **options):
        query = rational_action(a, b, r, method=method)
        plan = stx.plan(query, **options)
        return int(plan._program.work.flops), operations(plan, "lu", size=n), plan(query)

    each, factors, value = flops(None)
    assert factors == count and each > count * 2 * n**3 / 3
    # One factorization serves every step, so the basis and projected solves are the rest.
    joint, factors, projected = flops(RationalKrylov(poles=(-2.0,), num_steps=24, rtol=1e-9))
    assert factors == 1
    assert 2 * n**3 / 3 < joint < each / 4
    np.testing.assert_allclose(projected, value, rtol=1e-7)
    # All of the poles in the basis cost as many factorizations as independent solves.
    assert flops(RationalKrylov())[0] > each
    # Every residual check is priced too: one matrix action for each system.
    assert each - flops(None, verify_residuals=False)[0] >= count * n**2


def test_action_and_residuals_share_their_solves():
    rng = np.random.default_rng(11)
    a, b = stx.dense(rng.normal(size=(N, N))), rng.normal(size=(N, 2))
    pair = rational_action(a, b, PAIRED), rational_residuals(a, b, PAIRED)
    assert operations(stx.plan(pair), "lu") == 3


def kernel_counts(plan):
    def count(program, total):
        for ins in program.body:
            total[str(ins.op)] += 1
            for value in ins.inputs:
                if hasattr(value, "body"):
                    count(value, total)
        return total

    return count(plan._program, Counter())


@pytest.mark.parametrize(("kind", "count"), [("diagonal", 12), ("diagonal", 24), ("banded", 24)])
def test_residuals_of_many_poles_plan_one_solve_for_each(kind, count):
    # Each pole offers its own forms to both answers. Choosing them for all poles at once
    # doubled the search with every pole, and twelve poles exhausted the default budget.
    n, spectrum = 20, np.linspace(1.0, 1e6, 20)
    if kind == "diagonal":
        a = stx.diag(spectrum, stx.positive_definite)
    else:
        off = -0.1 * np.ones(n - 1)
        a = stx.banded((spectrum, off, off), (0, 1, -1), stx.positive_definite)
    b, r = np.ones(n), PartialFraction.inv_sqrt((1.0, 1e6), count)
    pair = rational_action(a, b, r), rational_residuals(a, b, r)
    together, alone = kernel_counts(stx.plan(pair)), kernel_counts(stx.plan(pair[0]))
    solve = "div" if kind == "diagonal" else "banded_cholesky"
    assert together[solve] == alone[solve]
    if kind == "banded":
        assert together[solve] == count
    value, residuals = stx.compute(pair)
    np.testing.assert_allclose(value, stx.compute(pair[0]), rtol=1e-6)
    assert np.asarray(residuals).shape == (count,) and (np.asarray(residuals) < 1e-4).all()


def test_method_types_are_validated():
    a, b = stx.identity(2), np.ones(2)
    with pytest.raises(TypeError, match="does not solve"):
        rational_action(a, b, PAIRED, method=stx.methods.Lanczos())
    with pytest.raises(TypeError, match="PartialFraction"):
        rational_action(a, b, (1.0, 2.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="square|rows"):
        rational_action(a, np.ones(3), PAIRED)
    with pytest.raises(ValueError, match="steps"):
        RationalKrylov(num_steps=0)


# Separate error evidence.


def test_solve_error_bound_weights_each_residual_before_adding():
    rng = np.random.default_rng(12)
    q = np.linalg.qr(rng.normal(size=(N, N)))[0]
    spectrum = np.linspace(1.0, 9.0, N)
    matrix = (q * spectrum) @ q.T
    matrix = (matrix + matrix.T) / 2
    a, b = stx.dense(matrix, stx.positive_definite), rng.normal(size=(N, 2))
    r = PartialFraction.inv_sqrt((0.99, 9.01), 10)
    loose = stx.methods.CG(rtol=1e-3, preconditioner=None)
    queries = (
        rational_action(a, b, r, method=loose),
        rational_residuals(a, b, r, method=loose),
    )
    answer, residuals = stx.results(queries, limits=stx.Limits(max_dense_entries=0))
    evidence = r.error_bounds(residuals)
    assert evidence.missing == () and evidence.approximation == r.error_bound
    expected = sum(
        abs(w) * np.asarray(residuals.value)[j] / (0.99 - p)
        for j, (p, w) in enumerate(zip(r.poles, r.weights, strict=True))
    )
    np.testing.assert_allclose(known(evidence.solve_error), expected, rtol=1e-12)
    error = np.linalg.norm(answer.value - reference(matrix, b, r), axis=0)
    assert (error > 1e-9).all() and (error <= evidence.solve_error).all()
    assert known(r.error_bound) < 1e-9 * known(evidence.solve_error).min() / 1e-3


def test_missing_resolvent_bounds_are_named():
    a, b = stx.dense(np.array([[1.0, 50.0], [0.0, 2.0]])), np.ones(2)
    residuals = stx.results(rational_residuals(a, b, PAIRED))
    evidence = PAIRED.error_bounds(residuals)
    assert evidence.solve_error is None and evidence.approximation is None
    assert evidence.pole_errors == (None,) * 4
    assert [gap.startswith("resolvent bound") for gap in evidence.missing] == [True] * 4 + [False]
    partial = PAIRED.error_bounds(residuals, resolvent_bounds=(100.0, None, 100.0, 100.0))
    assert partial.solve_error is None and partial.pole_errors[0] is not None
    assert "-0.7" in partial.missing[0] and len(partial.missing) == 2
    full = PAIRED.error_bounds(residuals, resolvent_bounds=(100.0,) * 4)
    assert np.isfinite(known(full.solve_error))
    for invalid in (np.nan, np.inf, -1.0, 0.0):
        bounds = (invalid, 100.0, 100.0, 100.0)
        assert np.isnan(known(PAIRED.error_bounds(residuals, resolvent_bounds=bounds).solve_error))
    with pytest.raises(ValueError, match="one resolvent bound"):
        PAIRED.error_bounds(residuals, resolvent_bounds=(1.0,))


def test_failed_residuals_give_no_finite_bound():
    a = stx.diag(np.array([1.0, 2.0, 3.0]))
    r = PartialFraction((2.0, -1.0), (1.0, 1.0))
    residuals = stx.results(rational_residuals(a, np.ones(3), r))
    assert int(residuals.status) == UNRESOLVED and np.isnan(residuals.value).all()
    assert np.isnan(known(r.error_bounds(residuals, resolvent_bounds=(1.0, 1.0)).solve_error))


@pytest.mark.parametrize(
    ("dtype", "scale", "size"), [(np.float64, 2.0**500, 2.0**-500), (np.float32, 2.0**80, 2.0**-40)]
)
def test_solve_error_bound_does_not_underflow(backend, dtype, scale, size):
    # |w| ‖rⱼ‖ / dist(σⱼ, interval) = ‖rⱼ‖ / 3, though ‖rⱼ‖ / dist(σⱼ, interval) underflows.
    # The solution itself is a normal number.
    a = stx.dense(backend.array(3 * scale * np.eye(2, dtype=dtype)), stx.hermitian)
    b = backend.array(np.array([size, size / 3], dtype))
    r = PartialFraction((0.0,), (scale,), interval=(3 * scale, 3 * scale))
    residuals = stx.results(rational_residuals(a, b, r))
    assert residuals.ok
    norm = float(to_host_array(residuals.value)[0])
    assert norm > 0
    evidence = r.error_bounds(residuals)
    assert float(to_host_array(evidence.solve_error)) == pytest.approx(norm / 3, rel=1e-6)
    assert float(to_host_array(evidence.pole_errors[0])) >= norm / (3 * scale) > 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_weights_outside_the_range_of_the_dtype_are_not_flushed(backend, dtype):
    # Each weight and the constant are below the smallest normal number of the dtype, and
    # the vector is so large that every term is a normal number.
    single = np.finfo(dtype).bits < 64
    scale, weight = (2.0**80, 2.0**-160) if single else (2.0**1000, 2.0**-1060)
    a = stx.dense(backend.array(np.eye(2, dtype=dtype)))
    b = backend.array(np.full(2, scale, dtype))
    for w in (weight, weight * (1 + 1j)):
        r = PartialFraction((0.0,), (w,), constant=weight)
        result = stx.results(rational_action(a, b, r))
        assert result.ok
        np.testing.assert_allclose(to_host_array(result.value), (w + weight) * scale, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("jit", [False, True])
def test_a_normal_weight_keeps_the_smallest_normal_numbers(dtype, jit):
    # Halving the vector before doubling it would flush it to zero on JAX.
    tiny = np.finfo(dtype).tiny
    r = PartialFraction((0.0,), (2.0,))
    wrap = jax.jit if jit else (lambda f: f)
    result = wrap(lambda a, b: stx.results(rational_action(stx.dense(a), b, r)))(
        jnp.eye(2, dtype=dtype), jnp.full(2, tiny, dtype)
    )
    assert int(result.status) == OK
    np.testing.assert_array_equal(np.asarray(result.value), np.full(2, 2 * tiny, dtype))


def test_each_part_of_a_complex_weight_keeps_its_own_scale(backend):
    # One exponent for both parts would flush 2⁻⁸⁰ / 2⁸⁰ in single precision.
    weight = complex(2.0**80, 2.0**-80)
    a = stx.dense(backend.array(np.eye(2, dtype=np.float32)))
    b = backend.array(np.ones(2, np.float32))
    result = stx.results(rational_action(a, b, PartialFraction((0.0,), (weight,))))
    assert result.ok
    value = to_host_array(result.value)
    assert value.dtype == np.complex64
    np.testing.assert_array_equal(value, np.full(2, weight, np.complex64))


@pytest.mark.parametrize("kind", APPROXIMANTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("verify", [True, False])
def test_a_rayleigh_quotient_below_a_positive_interval_refutes_it(backend, kind, dtype, verify):
    # The upper endpoint must not widen the test at the lower one.
    r = APPROXIMANTS[kind][0]((1.0, 1e6), 12)
    b = backend.array(np.array([1.0, 0.0], dtype))
    for spectrum, status in (([0.0, 1e6], VIOLATED), ([1e-3, 1e6], VIOLATED), ([1.0, 1e6], OK)):
        a = stx.dense(backend.array(np.diag(spectrum).astype(dtype)), stx.hermitian)
        result = stx.results(rational_action(a, b, r), verify_residuals=verify)
        assert int(result.status) == status
        assert np.isnan(to_host_array(result.value)).all() == (status == VIOLATED)


def test_a_pole_at_an_eigenvalue_that_b_does_not_excite():
    # A − I is singular, but b lies in the eigenspace of 2, so each Krylov method answers
    # r on the Krylov space of b, as stx.solve does with the same method.
    a, b = stx.diag(np.array([1.0, 2.0])), np.array([0.0, 1.0])
    r = PartialFraction((1.0,), (1.0,))
    direct = stx.results(rational_action(a, b, r))
    assert int(direct.status) == UNRESOLVED and np.isnan(direct.value).all()
    assert int(stx.results(stx.solve(a - stx.identity(2), b)).status) != OK
    for method in (stx.methods.GMRES(preconditioner=None), RationalKrylov(poles=(-1.0,))):
        result = stx.results(rational_action(a, b, r, method=method))
        assert result.ok
        np.testing.assert_allclose(result.value, [0.0, 1.0], atol=1e-14)
    gmres = stx.results(
        stx.solve(a - stx.identity(2), b, method=stx.methods.GMRES(preconditioner=None))
    )
    assert gmres.ok
    np.testing.assert_allclose(gmres.value, [0.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("verify", [True, False])
def test_iterative_methods_hold_a_singular_system_to_its_residual(verify):
    # A − I is singular. GMRES keeps the null-space part of its start, and accepts a part
    # of b along that eigenspace below its tolerance, exactly as stx.solve does.
    a, r = stx.diag(np.array([1.0, 2.0])), PartialFraction((1.0,), (1.0,))
    cases = (
        (np.array([0.0, 1.0]), stx.methods.GMRES(preconditioner=None, x0=np.array([7.0, 0.0]))),
        (np.array([1e-10, 1.0]), stx.methods.GMRES(preconditioner=None)),
    )
    for b, method in cases:
        result = stx.results(rational_action(a, b, r, method=method), verify_residuals=verify)
        solved = stx.results(
            stx.solve(a - stx.identity(2), b, method=method), verify_residuals=verify
        )
        assert result.ok and solved.ok
        np.testing.assert_allclose(result.value, solved.value, rtol=1e-12)
        residual = np.linalg.norm(np.array([0.0, 1.0]) * np.asarray(result.value) - b)
        assert residual <= 1e-8 * np.linalg.norm(b)
    first = stx.compute(rational_action(a, cases[0][0], r, method=cases[0][1]))
    np.testing.assert_allclose(first, [7.0, 1.0], rtol=1e-12)


# Failures. Each case gives the entries of a symmetric matrix and the expected status.


def rotated(spectrum):
    q = np.linalg.qr(np.random.default_rng(13).normal(size=(len(spectrum),) * 2))[0]
    matrix = (q * np.asarray(spectrum)) @ q.T
    return (matrix + matrix.T) / 2


POLE = PartialFraction((2.0, -1.0), (1.0, 3.0), constant=0.5)
ROOT = PartialFraction.inv_sqrt((1.0, 4.0), 6)
FAILURES = {
    "singular-diagonal": (np.diag([1.0, 2.0, 3.0]), POLE, None, {UNRESOLVED}),
    "near-pole": (np.diag([1.0, 2.0 * (1 + 2e-16), 3.0]), POLE, None, {UNRESOLVED}),
    "near-pole-dense": (rotated([1.0, 2.0, 3.0]), POLE, None, {UNRESOLVED}),
    "rational-near-pole": (rotated([1.0, 2.0, 3.0]), POLE, RationalKrylov(), {1, UNRESOLVED}),
    "indefinite-branch": (rotated([-3.0, 2.0, 3.0]), ROOT, None, {VIOLATED}),
    "interval": (rotated([7.0, 8.0, 9.0]), ROOT, None, {VIOLATED}),
    "interval-krylov": (rotated([7.0, 8.0, 9.0]), ROOT, RationalKrylov(), {VIOLATED}),
    "iterations": (
        rotated([5.0, 7.0, 9.0]),
        POLE,
        stx.methods.GMRES(max_iterations=1, restart=1, preconditioner=None),
        {NOT_CONVERGED},
    ),
    "steps": (rotated([5.0, 7.0, 9.0]), POLE, RationalKrylov(num_steps=1), {NOT_CONVERGED}),
    "nan-matrix": (np.diag([1.0, np.nan, 3.0]), PAIRED, None, {UNRESOLVED}),
    "inf-matrix": (np.diag([1.0, np.inf, 3.0]), PAIRED, None, {UNRESOLVED}),
}


def action(a, b, fraction, method):
    operator = stx.dense(a, *((stx.hermitian,) if fraction is ROOT else ()))
    return rational_action(operator, b, fraction, method=method)


@pytest.mark.parametrize("case", FAILURES)
@pytest.mark.parametrize("jit", [False, True])
def test_failures_are_reported_in_values_and_derivatives(case, jit):
    matrix, fraction, method, statuses = FAILURES[case]
    a, b = jnp.asarray(matrix), jnp.array([1.0, -2.0, 0.5])
    wrap = jax.jit if jit else (lambda f: f)
    result = wrap(lambda a, b: stx.results(action(a, b, fraction, method)))(a, b)
    assert int(result.status) in statuses and np.isnan(result.value).all()

    def f(a, b):
        return stx.compute(action(a, b, fraction, method))

    tangent = wrap(lambda a, b: jax.jvp(f, (a, b), (jnp.eye(3), jnp.ones(3)))[1])(a, b)
    assert np.isnan(tangent).all()
    for gradient in wrap(lambda a, b: jax.vjp(f, a, b)[1](jnp.ones(3)))(a, b):
        assert np.isnan(gradient).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_right_hand_side_fails(backend, bad):
    b = np.array([1.0, bad, 2.0])
    a = stx.dense(backend.array(rotated([1.0, 2.0, 3.0])))
    for method in (None, stx.methods.GMRES(preconditioner=None), RationalKrylov()):
        result = stx.results(rational_action(a, backend.array(b), PAIRED, method=method))
        assert int(result.status) != OK and np.isnan(to_host_array(result.value)).all()


def test_failure_without_residual_checks():
    a = stx.dense(rotated([1.0, 2.0, 3.0]))
    b = np.array([1.0, -2.0, 0.5])
    result = stx.results(rational_action(a, b, POLE), verify_residuals=False)
    assert int(result.status) == UNRESOLVED and np.isnan(result.value).all()
    fine = stx.results(rational_action(a, b, PAIRED), verify_residuals=False)
    assert relative(fine.unwrap(), reference(rotated([1.0, 2.0, 3.0]), b, PAIRED)) < 1e-12


def test_vmap_isolates_failed_lanes():
    good = np.diag([1.0, 4.0, 3.0])
    a = jnp.asarray(np.stack([good, np.diag([1.0, 2.0, 3.0]), np.diag([1.0, np.nan, 3.0])]))
    b = jnp.ones((3, 3))

    def f(a, b):
        return stx.compute(rational_action(stx.dense(a), b, POLE))

    def derivatives(a, b):
        value, tangent = jax.jvp(f, (a, b), (jnp.eye(3), b))
        return value, tangent, *jax.vjp(f, a, b)[1](b)

    expected = derivatives(a[0], b[0])
    for batched, one in zip(jax.jit(jax.vmap(derivatives))(a, b), expected, strict=True):
        np.testing.assert_allclose(batched[0], one, rtol=1e-12)
        assert np.isfinite(one).all() and np.isnan(batched[1:]).all()


def test_columns_fail_independently():
    a = jnp.diag(jnp.array([1.0, 4.0, 5.0, 7.0]))
    b = jnp.stack((jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.ones(4)), axis=1)
    method = stx.methods.GMRES(max_iterations=1, restart=1, preconditioner=None)

    def query(a, b):
        return rational_action(stx.dense(a), b, POLE, method=method)

    result = stx.results(query(a, b))
    assert list(np.asarray(result.status)) == [OK, NOT_CONVERGED]
    expected = np.array([0.5 - 1.0 + 1.5, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(result.value[:, 0], expected, atol=1e-13)
    assert np.isnan(result.value[:, 1]).all()
    _, tangent = jax.jvp(lambda b: stx.compute(query(a, b)), (b,), (b,))
    np.testing.assert_allclose(tangent[:, 0], expected, atol=1e-13)
    assert np.isnan(tangent[:, 1]).all()
    # A zero cotangent on the failed column keeps it out of both gradients.
    pullback = jax.vjp(lambda a, b: stx.compute(query(a, b)), a, b)[1]
    seed = jnp.zeros((4, 2)).at[0, 0].set(1.0)
    gradients = pullback(seed)
    single = jax.vjp(lambda a, b: stx.compute(query(a, b)), a, b[:, :1])[1](seed[:, :1])
    np.testing.assert_allclose(gradients[0], single[0], atol=1e-13)
    np.testing.assert_allclose(gradients[1][:, :1], single[1], atol=1e-13)
    assert np.isfinite(gradients[0]).all() and not np.any(gradients[1][:, 1])
    gradients = pullback(seed.at[1, 1].set(1.0))
    assert np.isnan(gradients[0]).all() and np.isnan(gradients[1][:, 1]).all()


def test_interval_needs_a_hermitian_operator():
    with pytest.raises(stx.errors.PlanningError, match="Hermitian"):
        stx.plan(rational_action(stx.dense(np.eye(3)), np.ones(3), ROOT))


@pytest.mark.parametrize("scale", [1e-140, 1.0, 1e140])
def test_checks_are_scale_invariant(scale):
    matrix = rotated([1.0, 2.0, 5.0]) * scale
    b = np.array([1.0, -2.0, 0.5])
    near = PartialFraction((2.0 * scale,), (scale,))
    far = PartialFraction((3.0 * scale, (1 + 1j) * scale), (scale, scale))
    for size in (1e-140, 1.0, 1e140):
        result = stx.results(rational_action(stx.dense(matrix), b * size, near))
        assert int(result.status) == UNRESOLVED
        for method in (None, RationalKrylov()):
            value = stx.compute(
                rational_action(stx.dense(matrix), b * size, far, method=method), errors="raise"
            )
            expected = reference(matrix / scale, b, PartialFraction((3.0, 1 + 1j), (1.0, 1.0)))
            np.testing.assert_allclose(value / size, expected, rtol=1e-12)


# Derivatives.


@pytest.mark.parametrize("method", METHODS.values(), ids=METHODS)
@pytest.mark.parametrize("fraction", [PAIRED, UNPAIRED, MIXED], ids=["paired", "unpaired", "mixed"])
@pytest.mark.parametrize("kinds", [(float, float), (float, complex), (complex, complex)])
def test_derivatives_match_dense_reference(kinds, fraction, method):
    rng = np.random.default_rng(14)
    shape = (N, 2)
    a, da = (jnp.asarray(draw(rng, (N, N), kinds[0])) for _ in range(2))
    b, db = (jnp.asarray(draw(rng, shape, kinds[1])) for _ in range(2))

    def f(a, b):
        return stx.compute(rational_action(stx.dense(a), b, fraction, method=method))

    def dense(a, b):
        value = reference(a, b, fraction, jnp)
        return value if f_dtype.kind == "c" else value.real

    f_dtype = jax.eval_shape(f, a, b).dtype
    cotangent = jnp.asarray(draw(rng, shape, f_dtype))

    def derivatives(f):
        _, tangent = jax.jvp(f, (a, b), (da, db))
        return tangent, *jax.vjp(f, a, b)[1](cotangent)

    for actual, expected in zip(jax.jit(lambda: derivatives(f))(), derivatives(dense), strict=True):
        assert actual.dtype == expected.dtype and relative(actual, expected) < 1e-9


# Weights outside the range of the dtype, and vectors that bring every answer back into it.
EXTREME_WEIGHTS = {
    "single-small": (np.float32, 2.0**-160, 2.0**80),
    "single-large": (np.float32, 2.0**160, 2.0**-80),
    "double-small": (np.float64, 2.0**-1060, 2.0**1000),
}


@pytest.mark.parametrize("case", EXTREME_WEIGHTS)
@pytest.mark.parametrize("jit", [False, True])
def test_reverse_derivative_of_an_extreme_weight_matches_the_forward(case, jit):
    # ∂/∂A Σ w A⁻¹ b = −w 1 (A⁻¹ b)ᵀ is representable, though w times the adjoint
    # solution is not.
    dtype, weight, scale = EXTREME_WEIGHTS[case]
    r, b = PartialFraction((0.0,), (weight,)), np.array([1.0, 1.5]) * scale

    def f(a):
        return stx.compute(rational_action(stx.dense(a), jnp.asarray(b, dtype), r)).sum()

    wrap = jax.jit if jit else (lambda g: g)
    a, da = jnp.eye(2, dtype=dtype), jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype)
    gradient = wrap(jax.grad(f))(a)
    np.testing.assert_allclose(gradient, -weight * np.outer(np.ones(2), b), rtol=1e-6)
    _, tangent = wrap(lambda a, da: jax.jvp(f, (a,), (da,)))(a, da)
    expected = -weight * float(np.sum(np.asarray(da) @ b))
    assert float(tangent) == pytest.approx(float(jnp.sum(gradient * da)), rel=1e-6, abs=0)
    assert float(tangent) == pytest.approx(expected, rel=1e-6, abs=0)


@pytest.mark.torch
@pytest.mark.parametrize("case", EXTREME_WEIGHTS)
def test_torch_reverse_derivative_of_an_extreme_weight(case):
    torch = pytest.importorskip("torch")
    dtype, weight, scale = EXTREME_WEIGHTS[case]
    b = np.array([1.0, 1.5]) * scale
    a = torch.eye(2, dtype=getattr(torch, np.dtype(dtype).name)).requires_grad_()
    r = PartialFraction((0.0,), (weight,))
    vector = torch.from_numpy(b.astype(dtype))
    stx.compute(rational_action(stx.dense(a), vector, r)).sum().backward()
    assert a.grad is not None
    np.testing.assert_allclose(a.grad.numpy(), -weight * np.outer(np.ones(2), b), rtol=1e-6)


# Gradients −w c bᵀ with representable entries, from columns that span the whole range of
# the dtype. Rescaling a whole column would flush or overflow some of its entries. A
# constant can hide a weighted term w b that is not representable on its own. With
# w = 1.5, w b stays finite at the largest binade and normal at the smallest normal number.
TINY = {dtype: float(np.finfo(dtype).tiny) for dtype in (np.float32, np.float64)}
SPREAD = {  # dtype, weight, constant, b, cotangent c
    "single-spread-b": (np.float32, 1.0, 0.0, [2.0**80, 2.0**-80], [1.0, 1.0]),
    "single-spread-c": (np.float32, 1.0, 0.0, [1.0, 1.0], [2.0**80, 2.0**-80]),
    "double-spread-b": (np.float64, 1.0, 0.0, [2.0**550, 2.0**-550], [1.0, 1.0]),
    "double-spread-c": (np.float64, 1.0, 0.0, [1.0, 1.0], [2.0**550, 2.0**-550]),
    "single-largest": (np.float32, 1.0, 0.0, [2.0**127, 0.0], [1.0, 0.0]),
    "double-largest": (np.float64, 1.0, 0.0, [2.0**1023, 0.0], [1.0, 0.0]),
    "single-small-weight": (np.float32, 2.0**-160, 0.0, [1.0, 1.5], [2.0**80, 2.0**80]),
    "small-weight-spread-b": (np.float32, 2.0**-160, 0.0, [2.0**-80, 2.0**120], [2.0**120] * 2),
    "small-weight-spread-c": (np.float32, 2.0**-160, 0.0, [2.0**120] * 2, [2.0**-80, 2.0**120]),
    "single-hidden-term": (np.float32, 2.0**-80, 1.0, [2.0**-80, 0.0], [2.0**80, 0.0]),
    "double-hidden-term": (np.float64, 2.0**-550, 1.0, [2.0**-550, 0.0], [2.0**550, 0.0]),
    "single-no-carry": (np.float32, 1.5, 0.0, [2.0**127, TINY[np.float32]], [0.0, 1.0]),
    "double-no-carry": (np.float64, 1.5, 0.0, [2.0**1023, TINY[np.float64]], [0.0, 1.0]),
}


def _direction_scale(dtype, *factors):
    """The power of two nearest one that keeps itself and its products with each leading
    run of the factors two binades inside the normal range of the dtype. The products
    are taken in logarithms, since they need not be representable in float64."""
    if not all(factors):
        return 1.0
    info = np.finfo(dtype)
    logs = np.cumsum([np.log2(abs(factor)) for factor in factors])
    exponents = [1, *(int(np.floor(size)) + 1 for size in logs)]
    low = max(info.minexp + 3 - e for e in exponents)
    high = min(info.maxexp - 2 - e for e in exponents)
    assert low <= high
    return 2.0 ** min(max(0, low), high)


@pytest.mark.parametrize("case", SPREAD)
@pytest.mark.parametrize("jit", [False, True])
def test_reverse_derivative_keeps_every_entry_of_a_spread_column(case, jit):
    dtype, weight, constant, b, c = SPREAD[case]
    r = PartialFraction((0.0,), (weight,), constant=constant)

    def f(a):
        value = stx.compute(rational_action(stx.dense(a), jnp.asarray(b, dtype), r))
        return jnp.sum(jnp.asarray(c, dtype) * value)

    wrap = jax.jit if jit else (lambda g: g)
    a = jnp.eye(2, dtype=dtype)
    gradient = np.asarray(wrap(jax.grad(f))(a))
    np.testing.assert_allclose(gradient, -weight * np.outer(c, b), rtol=1e-6, atol=0)
    # The tangent of the action along s Eⱼₖ is −w s bₖ eⱼ, with s, s bₖ, w s bₖ and the
    # tangent of the loss each representable.
    jvp = wrap(lambda a, da: jax.jvp(f, (a,), (da,))[1])
    for j, k in np.ndindex(2, 2):
        scale = _direction_scale(dtype, b[k], weight, c[j])
        direction = jnp.zeros((2, 2), dtype).at[j, k].set(scale)
        expected = scale * float(gradient[j, k])
        assert float(jvp(a, direction)) == pytest.approx(expected, rel=1e-6, abs=0)


@pytest.mark.torch
@pytest.mark.parametrize("case", SPREAD)
def test_torch_reverse_derivative_keeps_every_entry_of_a_spread_column(case):
    torch = pytest.importorskip("torch")
    dtype, weight, constant, b, c = SPREAD[case]
    a = torch.eye(2, dtype=getattr(torch, np.dtype(dtype).name)).requires_grad_()
    vector = torch.from_numpy(np.asarray(b, dtype))
    r = PartialFraction((0.0,), (weight,), constant=constant)
    value = stx.compute(rational_action(stx.dense(a), vector, r))
    (torch.from_numpy(np.asarray(c, dtype)) * value).sum().backward()
    assert a.grad is not None
    np.testing.assert_allclose(a.grad.numpy(), -weight * np.outer(c, b), rtol=1e-6, atol=0)


@pytest.mark.torch
def test_torch_gradient_matches_jax():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(15)
    a, b = rng.normal(size=(N, N)), rng.normal(size=N)
    leaves = [torch.from_numpy(x.copy()).requires_grad_() for x in (a, b)]
    stx.compute(rational_action(stx.dense(leaves[0]), leaves[1], PAIRED)).sum().backward()
    expected = jax.grad(
        lambda a, b: stx.compute(rational_action(stx.dense(a), b, PAIRED)).sum(), argnums=(0, 1)
    )(jnp.asarray(a), jnp.asarray(b))
    for leaf, gradient in zip(leaves, expected, strict=True):
        np.testing.assert_allclose(leaf.grad, gradient, rtol=1e-10, atol=1e-12)


def test_matrix_free_operator_keeps_its_promise_to_form_nothing():
    n = 40
    entries = jnp.linspace(1.0, 4.0, n)
    r = PartialFraction.inv_sqrt((1.0, 8.0), 12)
    limits = stx.Limits(max_dense_entries=0)

    def f(entries, b):
        a = stx.linear(
            lambda x, d: d * x, (n, n), entries.dtype, stx.positive_definite, inputs=(entries,)
        )
        method = stx.methods.CG(preconditioner=None, rtol=1e-12)
        return stx.compute(rational_action(a, b, r, method=method), limits=limits)

    b = jnp.ones(n)
    np.testing.assert_allclose(f(entries, b), entries**-0.5, rtol=1e-9)
    _, tangent = jax.jvp(f, (entries, b), (jnp.ones(n), 0 * b))
    np.testing.assert_allclose(tangent, -0.5 * entries**-1.5, rtol=1e-6)
    gradient, response = jax.vjp(f, entries, b)[1](b)
    np.testing.assert_allclose(gradient, -0.5 * entries**-1.5, rtol=1e-6)
    np.testing.assert_allclose(response, entries**-0.5, rtol=1e-9)


def test_reverse_derivative_reuses_the_factorizations_of_a_symmetric_operator():
    a = stx.dense(rotated([3.0, 4.0, 5.0]), stx.hermitian)
    query = rational_action(a, np.ones(3), PartialFraction((-1.0, -2.0), (1.0, 1.0)))
    plan = stx.plan(query)
    assert operations(plan, "cholesky") + operations(plan, "lu") == 2
    reverse = plan._derivative_program("reverse")
    factorizations = {"cholesky", "lu"}
    assert not any(str(ins.op) in factorizations for ins in reverse.body)


@pytest.mark.parametrize(
    "build",
    [
        lambda x: PartialFraction((x,), (1.0,)),
        lambda x: PartialFraction((-1.0,), (x,)),
        lambda x: PartialFraction((-1.0,), (1.0,), constant=x),
        lambda x: PartialFraction.inv_sqrt((x, 4.0), 4),
        lambda x: PartialFraction.power((1.0, 4.0), x, 4),
        lambda x: RationalKrylov(poles=(x,)),
    ],
)
def test_adaptive_poles_are_refused(build):
    def f(x):
        choice = build(x)
        fraction = choice if isinstance(choice, PartialFraction) else PAIRED
        return stx.compute(rational_action(stx.identity(2), jnp.ones(2), fraction)).sum()

    with pytest.raises(stx.Unsupported, match="adaptive"):
        jax.grad(f)(0.5)
    with pytest.raises(stx.Unsupported, match="adaptive"):
        f(jnp.asarray(0.5))


def test_residual_norms_have_no_derivative():
    def f(b):
        return stx.compute(rational_residuals(stx.identity(2), b, PAIRED)).sum()

    with pytest.raises(stx.Unsupported, match="no derivative rule"):
        jax.grad(f)(jnp.ones(2))


def test_plans_round_trip_through_json(tmp_path):
    a, b = stx.dense(rotated([3.0, 4.0, 5.0])), np.ones(3)
    for method in (None, RationalKrylov(poles=(-1.0, 1j), num_steps=3)):
        query = rational_action(a, b, PAIRED, method=method)
        plan = stx.plan(query)
        stx.serialization.save_plan(plan, tmp_path / "plan.json")
        restored = stx.serialization.load_plan(tmp_path / "plan.json")
        np.testing.assert_array_equal(restored(query), plan(query))
