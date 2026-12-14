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
            query = stx.lstsq(stx.dense(np.diag(diagonal), stx.full_column_rank), rhs)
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
    assert methods.iteration_tolerance(stx.CG(rtol=0), np.float32) == 0
    assert methods.iteration_tolerance(stx.CG(), np.float32) == 100 * np.finfo(np.float32).eps
    assert methods.iteration_tolerance(stx.CG(), np.float64) == 1e-8
