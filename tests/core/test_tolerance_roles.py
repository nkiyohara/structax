"""Boundary controls for independent numerical decisions."""

import numpy as np
import pytest

import structax as stx
from structax import Status, checks, ir, methods
from structax.backends import backend_of
from structax.calculus import differentials


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_only_direct_residual_budget_saturates(dtype):
    info = np.finfo(dtype)
    eps = float(info.eps)
    n = int(1 / (8 * eps))
    assert checks.solve_tolerance(0, dtype) == 0
    assert checks.solve_tolerance(n, dtype) == float(info.dtype.type(1 / (1 + 1 / np.sqrt(eps))))
    for size in (n - 1, n, n + 1):
        assert checks.pivot_tolerance(size, dtype) == 8 * size * eps
        assert checks.gap_tolerance(size, dtype) == 8 * size * eps
        assert 0 < checks.solve_tolerance(size, dtype) <= np.sqrt(eps)


@pytest.mark.parametrize("least_squares", [False, True])
def test_direct_residual_budget_is_inclusive_per_column(least_squares):
    # In float16 at n=4 both reciprocal budgets are 32. In units of the
    # smallest subnormal, all three answers round to 15. The middle
    # column has error (975 - 63 * 15) / (975 + 63 * 15) = 1/64.
    cutoff = checks.solve_tolerance(4, np.float16)
    assert cutoff == 1 / 64
    diagonal = np.full(4, 63, np.float16)
    rhs = np.zeros((4, 3), np.float16)
    rhs[0] = np.ldexp([974.0, 975.0, 976.0], -24)
    with stx.use_backend("numpy"):
        if least_squares:
            query = stx.lstsq(stx.dense(np.diag(diagonal), stx.properties.full_column_rank), rhs)
        else:
            query = stx.solve(stx.diag(diagonal), rhs)
        result = stx.results(query, limits=stx.Limits(working_dtype="float32"))
    below, at, above = result.diagnostics.backward_error
    assert below < at <= cutoff < above < checks.pivot_tolerance(4, rhs.dtype)
    if not least_squares:
        assert at == cutoff
    np.testing.assert_array_equal(result.status, [Status.OK, Status.OK, Status.UNRESOLVED])
    assert np.isnan(result.value[:, 2]).all()


@pytest.mark.parametrize("scale", [2.0**-60, 1.0, 2.0**60])
def test_strict_pivot_boundary_in_traced_helper_and_native_core(scale):
    floor = np.float32(16 * np.finfo(np.float32).eps)
    assert checks.solve_tolerance(2, np.float32) < floor
    with stx.use_backend("numpy"):
        for small, expected in ((floor, False), (np.nextafter(floor, np.float32(1)), True)):
            diagonal = np.array([1, small], np.float32) * scale
            assert bool(checks.resolved(diagonal, scale)) is expected
            solve = backend_of(diagonal).kernels["_core_solve"]
            _, valid = solve(np.diag(diagonal), diagonal)
            assert bool(valid) is expected


def _spectral_statuses(values):
    inactive = np.zeros(values.shape, dtype=bool)
    v = ir.Value(values.shape, values.dtype)
    mask = ir.Value(inactive.shape, inactive.dtype)
    with stx.use_backend("numpy"), ir.Builder((v, mask)) as builder:
        eigen = differentials.eigenvalue_separation(v)
        singular = differentials.singular_value_separation(v, mask, len(values))
        program = builder.finish((eigen, singular))
        results = ir.run(program, (values, inactive), backend_of(values))
    return tuple(result.value for result in results)


@pytest.mark.parametrize("scale", [2.0**-60, 1.0, 2.0**60])
def test_strict_eigenvalue_and_singular_value_gap_boundary(scale):
    eps = np.finfo(np.float64).eps
    for distance, expected in (
        (15 * eps, Status.UNRESOLVED),
        (16 * eps, Status.UNRESOLVED),
        (17 * eps, Status.OK),
    ):
        values = np.array([1, 1 - distance]) * scale
        assert _spectral_statuses(values) == (expected, expected)


def test_singular_rank_and_spacing_can_be_tuned_independently(monkeypatch):
    # Equal production constants would hide a reused threshold in either direction.
    monkeypatch.setattr(differentials, "pivot_tolerance", lambda n, dtype: 0.25)
    monkeypatch.setattr(differentials, "gap_tolerance", lambda n, dtype: 0.125)
    assert _spectral_statuses(np.array([1, 0.25])) == (Status.OK, Status.UNRESOLVED)
    assert _spectral_statuses(np.array([1, 0.8125])) == (Status.OK, Status.OK)
    assert _spectral_statuses(np.array([1, 0.875])) == (Status.UNRESOLVED, Status.UNRESOLVED)


def test_iteration_honours_explicit_zero_and_working_precision():
    assert methods.iteration_tolerance(stx.methods.CG(rtol=0), np.float32) == 0
    assert (
        methods.iteration_tolerance(stx.methods.CG(), np.float32) == 100 * np.finfo(np.float32).eps
    )
    assert methods.iteration_tolerance(stx.methods.CG(), np.float64) == 1e-8


def test_polar_rank_and_mask_use_the_pivot_floor(monkeypatch):
    from structax.functions.polar_wy import _map_weights

    monkeypatch.setattr(checks, "gap_tolerance", lambda n, dtype: 0.25)
    monkeypatch.setattr(checks, "pivot_tolerance", lambda n, dtype: 0.125)
    values = np.array([1.0, 0.1875])
    with stx.use_backend("numpy"):
        polar = stx.linalg.polar(stx.diag(values), rank=1)
        result = stx.results(polar @ np.ones(2))
        assert result.status == Status.VIOLATED
        # Inspect the mask before the failing rank promise hides it.
        s = ir.Value(values.shape, values.dtype)
        with ir.Builder((s,)) as builder:
            program = builder.finish(_map_weights(polar, s, []))
        (weights,) = ir.run(program, (values,), backend_of(values))
        np.testing.assert_array_equal(weights.value, [1, 1])


@pytest.mark.parametrize("singular", [False, True])
def test_midpoint_switch_is_independent_of_spectral_separation(monkeypatch, singular):
    import jax
    import jax.numpy as jnp

    from structax.functions.matrix_functions.derivatives import _divided_difference

    cubic = stx.linalg.matrix_function("cubic", lambda x: x * x * x, derivative=lambda x: 3 * x * x)
    monkeypatch.setattr(checks, "gap_tolerance", lambda n, dtype: 0.0)
    monkeypatch.setattr(checks, "midpoint_tolerance", lambda dtype, **kwargs: 0.125)
    # A cubic distinguishes the midpoint slope from the secant at the boundary.
    nodes = jnp.array([1.0, 0.875])
    if singular:

        def action(x):
            return stx.compute(
                stx.linalg.singular_value_function(stx.dense(x), cubic) @ jnp.ones(2)
            )

        direction = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        _, slope = jax.jvp(action, (jnp.diag(nodes),), (direction,))
    else:
        slope = _divided_difference(cubic, nodes[:1], nodes[:1] ** 3, nodes[1], nodes[1] ** 3)
    np.testing.assert_array_equal(slope, 3 * (0.9375**2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_midpoint_rules_preserve_their_spacing_scales(dtype):
    eps = float(np.finfo(dtype).eps)
    assert checks.midpoint_tolerance(dtype) == eps ** (1 / 3)
    assert checks.midpoint_tolerance(dtype, rule="frechet") == (8 * eps) ** 0.5
    assert checks.midpoint_tolerance(dtype, rule="singular", n=7) == 56 * eps


@pytest.mark.parametrize(
    "values,rank,pivot,gap",
    [
        ([1.0, 0.8125], 1, 0.125, 0.25),  # Cluster straddles the requested cut.
        ([1.0, 0.1875, 0.0], 2, 0.25, 0.125),  # Separated but numerically zero.
    ],
)
def test_polar_needs_both_resolved_retained_values_and_a_gap(monkeypatch, values, rank, pivot, gap):
    monkeypatch.setattr(checks, "pivot_tolerance", lambda n, dtype: pivot)
    monkeypatch.setattr(checks, "gap_tolerance", lambda n, dtype: gap)
    with stx.use_backend("numpy"):
        polar = stx.linalg.polar(stx.diag(np.array(values)), rank=rank)
        assert stx.results(polar @ np.ones(len(values))).status == Status.UNRESOLVED
