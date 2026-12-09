from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


@pytest.fixture
def benchmarks(monkeypatch):
    # Benchmarks live in the checkout, outside the installed Structax package.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import cases, measure

    return cases, measure


def test_unchecked_benchmark_keeps_the_factor_status(benchmarks):
    cases, _ = benchmarks
    with jax.enable_x64():
        built = cases.circulant_solve(3, np.random.default_rng(1))
        rhs = jnp.ones(3)
        solve = jax.jit(built.structured, static_argnames=("verify_residuals",))
        for check in (True, False):
            (value,) = solve(jnp.zeros(3), rhs, verify_residuals=check)
            assert np.isnan(value).all()


@pytest.mark.slow
def test_circulant_banded_benchmark_solves_and_takes_the_logdet_on_shared_inputs(benchmarks):
    cases, _ = benchmarks
    case = next(case for case in cases.CASES if case.name == "circulant_banded")
    with jax.enable_x64():
        built = case.build(30, np.random.default_rng(7))
        column, _, diagonal, *_, rhs = built.arrays
        assert column.size * diagonal.size == rhs.size == 30
        assert diagonal.size**2 > rhs.size
        plan = stx.plan(built.queries)
        factorizations = [
            int(dict(step.static)["count"])
            for step in plan._program.body
            if step.op == "map"
            for inner in step.inputs[0].body
            if inner.op == "banded_cholesky"
        ]
        assert factorizations == [column.size]
        values = jax.jit(built.structured)(*built.arrays)
        expected = built.dense(*built.arrays)
        assert tuple(value.shape for value in values) == ((rhs.size,), ())
        for actual, reference in zip(values, expected, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_sparse_laplacian_benchmark_solves_the_shifted_dirichlet_stencil(benchmarks):
    cases, timing = benchmarks
    case = next(case for case in cases.CASES if case.name == "sparse_laplacian")
    height, width = 5, 6
    n = height * width

    def dirichlet(size):
        off_diagonal = np.ones(size - 1)
        return 2 * np.eye(size) - np.diag(off_diagonal, 1) - np.diag(off_diagonal, -1)

    with jax.enable_x64():
        built = case.build(n, np.random.default_rng(0))
        values, rows, cols, rhs = map(np.asarray, built.arrays)
        assert values.size == rows.size == cols.size == 5 * n - 2 * (height + width)
        assert built.limits.max_dense_entries == 0
        vertical = np.kron(dirichlet(height), np.eye(width))
        matrix = vertical + np.kron(np.eye(height), dirichlet(width))
        expected = np.linalg.solve(matrix + np.eye(n), rhs)
        (answer,) = stx.results(built.queries, limits=built.limits)
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, rtol=1e-8, atol=1e-8)
        (dense_solution,) = built.dense(*built.arrays)
        np.testing.assert_allclose(dense_solution, expected, rtol=1e-13, atol=1e-13)
        row = timing.measure(case, n, repeat=1)
        assert 0 < row.iterations == int(answer.diagnostics.iterations) <= 100
        assert row.difference < 3e-8


@pytest.mark.slow
def test_selection_gram_benchmark_matches_an_explicit_selection_matrix(benchmarks):
    cases, _ = benchmarks
    case = next(case for case in cases.CASES if case.name == "selection_gram")
    n = 31
    with jax.enable_x64():
        built = case.build(n, np.random.default_rng(7))
        indices, weights, u, rhs = map(np.asarray, built.arrays)
        assert indices.shape == weights.shape == (5 * n,)
        assert u.shape == (n, 8) and built.limits.max_dense_entries == u.shape[1] ** 2
        selection = np.eye(n)[indices]
        reference = selection.T @ np.diag(weights) @ selection + 0.5 * np.eye(n) + u @ u.T
        expected_solve = np.linalg.solve(reference, rhs)
        expected_logdet = np.linalg.slogdet(reference)[1]
        for evaluate in (built.dense, jax.jit(built.structured)):
            solve, logdet = evaluate(*built.arrays)
            np.testing.assert_allclose(solve, expected_solve, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(logdet, expected_logdet, rtol=1e-12)


def test_check_share_times_both_public_compute_calls(benchmarks, monkeypatch):
    from benchmarks import run

    cases, timing = benchmarks
    checks = []
    calls = []
    times = iter((50, 60, 12, 10, 10, 8, 9, 8))
    compute = stx.compute

    def record(queries, *, verify_residuals, limits):
        checks.append(verify_residuals)
        return compute(queries, verify_residuals=verify_residuals, limits=limits)

    def sample(function, args):
        calls.append(function)
        return next(times), jax.block_until_ready(function(*args))

    monkeypatch.setattr(stx, "compute", record)
    monkeypatch.setattr(timing, "_timed", sample)
    row = timing.measure(
        cases.Case("circulant_solve", cases.circulant_solve), 5, repeat=3, dense_mib=0
    )
    assert checks == [True, False]
    checked, unchecked = calls[:2]
    assert checked is not unchecked
    assert calls[2:] == [checked, unchecked, unchecked, checked, checked, unchecked]
    assert (row.structax.run, row.unchecked_run) == (9, 10)
    assert (row.check_delta, row.check_resolution) == (1, 3)
    assert run._check_share(row) == (None, "unresolved (±33.3 pp)")


@pytest.mark.slow
def test_diagonal_low_rank_sample_benchmark_draws_from_both_roots(benchmarks):
    cases, timing = benchmarks
    case = next(case for case in cases.CASES if case.name == "diagonal_low_rank_sample")
    n, count = 11, 4096
    with jax.enable_x64():
        built = case.build(n, np.random.default_rng(7))
        d, u, key = built.arrays
        assert u.shape == (n, 8) and built.limits.max_dense_entries == 0
        keys = jax.random.split(key, count)
        first, second = jax.random.split(keys[0])
        scales, factor = np.sqrt(np.asarray(d)), np.asarray(u)
        covariance = np.diag(np.asarray(d)) + factor @ factor.T
        diagonal_noise = np.asarray(jax.random.normal(first, (n,), d.dtype))
        update_noise = np.asarray(jax.random.normal(second, (factor.shape[1],), d.dtype))
        independent_draw = scales * diagonal_noise + factor @ update_noise
        dense_draw = np.linalg.cholesky(covariance) @ np.asarray(
            jax.random.normal(keys[0], (n,), d.dtype)
        )
        variances = np.diag(covariance)
        standard_error = np.sqrt((np.outer(variances, variances) + covariance**2) / (count - 1))
        for draw, expected in ((built.structured, independent_draw), (built.dense, dense_draw)):
            (values,) = jax.jit(jax.vmap(draw, in_axes=(None, None, 0)))(d, u, keys)
            np.testing.assert_allclose(values[0], expected, rtol=1e-12, atol=1e-12)
            assert np.max(np.abs(np.cov(values, rowvar=False) - covariance) / standard_error) < 6
        row = timing.measure(case, n, repeat=1)
        assert row.dense is not None and row.difference is None
        assert row.difference_unit == "different_roots"


@pytest.mark.slow
def test_gauss_newton_benchmark_solves_the_damped_step_and_reports_iterations(benchmarks):
    cases, timing = benchmarks
    case = next(case for case in cases.CASES if case.name == "gauss_newton")
    with jax.enable_x64():
        built = case.build(8, np.random.default_rng(0))
        theta, design, targets = map(np.asarray, built.arrays)
        assert design.shape == (40, 8)
        assert built.limits.max_dense_entries == 0
        fitted = np.tanh(design @ theta)
        jacobian = (1 - fitted**2)[:, None] * design
        expected = np.linalg.solve(
            jacobian.T @ jacobian + 0.5 * np.eye(8), jacobian.T @ (targets - fitted)
        )
        (answer,) = stx.results(built.queries, limits=built.limits)
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, rtol=1e-11, atol=1e-12)
        row = timing.measure(case, 8, repeat=1)
        assert 0 < row.iterations == int(answer.diagnostics.iterations) <= 100
        assert row.difference < 1e-11


@pytest.mark.slow
def test_gauss_newton_cli_skips_oversize_design_before_building_it(benchmarks, monkeypatch, capsys):
    from benchmarks import run

    def forbidden(*args, **kwargs):
        pytest.fail("the oversized design would have been built")

    monkeypatch.setattr(run, "measure", forbidden)
    run.main(["--cases", "gauss_newton", "--sizes", "50000"])
    assert "50000 | skipped" in capsys.readouterr().out


@pytest.mark.parametrize("name,n,cap", [("kronecker_sum", 4, 0), ("gauss_newton", 100, 1)])
@pytest.mark.slow
def test_dense_memory_cap_elides_the_reference_before_tracing(benchmarks, name, n, cap):
    cases, timing = benchmarks
    case = next(case for case in cases.CASES if case.name == name)

    def forbidden(*args):
        pytest.fail("the excluded dense reference was traced")

    def build(n, rng):
        return replace(case.build(n, rng), dense=forbidden)

    row = timing.measure(cases.Case(name, build), n, repeat=1, dense_mib=cap)
    assert row.dense is None and row.difference is None
    assert row.predicted_flops > 0


@pytest.mark.slow
def test_estimate_difference_uses_each_reported_standard_error(benchmarks):
    _, timing = benchmarks
    assert timing._difference((101.0, 1008.0), (100.0, 1000.0), errors=(2.0, 4.0)) == 2.0
    assert timing._difference((7.0,), (7.0,), errors=(0.0,)) == 0.0
    assert np.isinf(timing._difference((8.0,), (7.0,), errors=(0.0,)))
