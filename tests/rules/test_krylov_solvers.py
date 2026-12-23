"""Original residuals, runtime initial guesses and shared Krylov spaces."""

import re
from dataclasses import fields, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name
from structax.methods import (
    CG,
    GMRES,
    LSMR,
    MINRES,
    BiCGSTAB,
    BlockCG,
    BlockGMRES,
    Chebyshev,
    FlexibleCG,
    FlexibleGMRES,
)
from structax.queries import lstsq


def system(complex_values=False):
    a = np.array(
        [[5.0, 1.0, 0.0, 0.0], [1.0, 4.0, 1.0, 0.0], [0.0, 1.0, 3.0, 0.5], [0.0, 0.0, 0.5, 2.0]]
    )
    if complex_values:
        a = a.astype(complex)
        a[0, 1] += 0.4j
        a[1, 0] -= 0.4j
    b = np.array([1.0, -2.0, 3.0, 0.5], dtype=a.dtype)
    return a, b


def method(kind, **kwargs):
    if kind is Chebyshev:
        kwargs.update(interval=(1.0, 7.0))
    return kind(rtol=1e-10, max_iterations=100, preconditioner=None, **kwargs)


def query(a, b, m):
    operator = stx.dense(a, stx.positive_definite)
    return lstsq(operator, b, method=m) if isinstance(m, LSMR) else stx.solve(operator, b, method=m)


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES]
)
@pytest.mark.parametrize("complex_values", [False, True])
def test_warm_start_and_exact_early_exit(backend, kind, complex_values):
    convert = backend.array
    a, b = system(complex_values)
    expected = np.linalg.solve(a, b)
    a, b, x = map(convert, (a, b, expected))
    cold = stx.results(query(a, b, method(kind)))
    warm = stx.results(query(a, b, method(kind, x0=x)))
    assert cold.ok and warm.ok
    np.testing.assert_allclose(warm.value, expected, rtol=1e-9, atol=1e-10)
    assert np.all(np.asarray(warm.diagnostics.iterations) == 0)
    assert np.all(np.asarray(cold.diagnostics.iterations) > 0)
    near = stx.results(query(a, b, method(kind, x0=x * (1 - 1e-12))))
    assert near.ok
    assert np.all(np.asarray(near.diagnostics.iterations) == 0)


@pytest.mark.parametrize("kind", [BiCGSTAB, FlexibleGMRES, BlockGMRES])
@pytest.mark.parametrize("complex_values", [False, True])
def test_nonsymmetric_and_preconditioned(backend, kind, complex_values):
    convert = backend.array
    a, b = system(complex_values)
    a[0, 2] = 2 + (1j if complex_values else 0)
    p = np.diag(np.diag(a))
    m = replace(method(kind), preconditioner=stx.dense(convert(p)))
    answer = stx.results(stx.solve(stx.dense(convert(a)), convert(b), method=m))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(a, b), rtol=1e-8, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("kind", [BlockCG, BlockGMRES])
@pytest.mark.parametrize("complex_values", [False, True])
def test_block_shared_space_and_dependent_columns(backend, kind, complex_values):
    convert = backend.array
    a, b = system(complex_values)
    rhs = np.stack((b, b[::-1], 2 * b, np.zeros(4)), axis=1)
    m = replace(method(kind), max_iterations=2)
    answer = stx.results(query(convert(a), convert(rhs), m))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(a, rhs), rtol=1e-8, atol=1e-10)
    assert np.max(np.asarray(answer.diagnostics.iterations)) <= 2
    assert np.asarray(answer.diagnostics.iterations)[-1] == 0


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind", [CG, MINRES, GMRES, BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES, BlockCG, BlockGMRES]
)
def test_per_column_iteration_limit_and_nan(backend, kind):
    convert = backend.array
    a, b = system()
    rhs = np.stack((np.zeros(4), b), axis=1)
    m = replace(method(kind), max_iterations=0, x0=convert(np.zeros_like(rhs)))
    answer = stx.results(query(convert(a), convert(rhs), m))
    np.testing.assert_array_equal(answer.status, [stx.Status.OK, stx.Status.NOT_CONVERGED])
    np.testing.assert_array_equal(np.asarray(answer.value)[:, 0], 0)
    assert np.isnan(np.asarray(answer.value)[:, 1]).all()


@pytest.mark.parametrize("bounds", [(0.0, 2.0), (-1.0, 2.0), (3.0, 2.0), (1.0, np.inf)])
def test_chebyshev_invalid_runtime_bounds(backend, bounds):
    convert = backend.array
    a, b = system()
    m = Chebyshev(
        preconditioner=None,
        interval=(convert(np.asarray(bounds[0])), convert(np.asarray(bounds[1]))),
    )
    answer = stx.results(query(convert(a), convert(b), m))
    assert int(answer.status) == stx.Status.VIOLATED
    assert np.isnan(np.asarray(answer.value)).all()


def test_bicgstab_breakdown(backend):
    convert = backend.array
    a = convert(np.array([[0.0, -1.0], [1.0, 0.0]]))
    answer = stx.results(
        stx.solve(
            stx.dense(a), convert(np.array([1.0, 0.0])), method=BiCGSTAB(preconditioner=None)
        ),
    )
    assert int(answer.status) == stx.Status.UNRESOLVED
    assert np.isnan(np.asarray(answer.value)).all()


@pytest.mark.parametrize("complex_values", [False, True])
def test_right_preconditioned_lsmr(backend, complex_values):
    convert = backend.array
    a, b = system(complex_values)
    a = np.concatenate((a, np.ones((2, 4), dtype=a.dtype)), axis=0)
    b = np.r_[b, 0.4, -0.7].astype(a.dtype)
    p = np.diag([0.2, 1.0, 3.0, 8.0]).astype(a.dtype)
    m = LSMR(rtol=1e-11, max_iterations=100, preconditioner=stx.dense(convert(p)))
    answer = stx.results(lstsq(stx.dense(convert(a)), convert(b), method=m))
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-8)
    residual = a @ np.asarray(answer.value) - b
    np.testing.assert_allclose(a.conj().T @ residual, 0, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev])
def test_jit_plan_reuse_and_implicit_gradients(kind):
    a, b = map(jnp.asarray, system())
    x0 = jnp.zeros_like(b)
    m = method(kind, x0=x0)
    plan = stx.plan(query(a, b, m))

    def loss(a, b, start):
        return plan(query(a, b, replace(m, x0=start))).sum()

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(a, b, x0)
    expected = jax.grad(lambda a, b: jnp.linalg.solve(a, b).sum(), argnums=(0, 1))(a, b)
    np.testing.assert_allclose(gradients[0], expected[0], atol=1e-8)
    np.testing.assert_allclose(gradients[1], expected[1], atol=1e-8)
    np.testing.assert_array_equal(gradients[2], 0)
    exact = jnp.linalg.solve(a, b)
    answer = jax.jit(lambda start: plan.results(query(a, b, replace(m, x0=start))))(exact)
    assert answer.ok and int(answer.diagnostics.iterations) == 0
    assert not next(f for f in fields(m) if f.name == "x0").metadata.get("static")


@pytest.mark.torch
@pytest.mark.parametrize("kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev])
def test_torch_autograd(kind):
    torch = pytest.importorskip("torch")
    a, b = [torch.tensor(x, requires_grad=True) for x in system()]
    start = torch.zeros_like(b, requires_grad=True)
    result = stx.compute(query(a, b, method(kind, x0=start)))
    result.sum().backward()
    expected_b = np.linalg.solve(np.asarray(a.detach()).T, np.ones(4))
    np.testing.assert_allclose(b.grad, expected_b, atol=1e-8)
    assert start.grad is None or torch.count_nonzero(start.grad) == 0


def test_shifted_nonsymmetric_shared_basis(backend):
    name, convert = backend.name, backend.array
    a, b = system()
    a[0, 2] = 2.0
    # An expensive rectangular factorization makes basis sharing the cheapest plan.
    left = np.tile(np.eye(4), (1, 250)) / 250
    right = np.tile(a, (250, 1))
    operator = stx.dense(convert(left)) @ stx.dense(convert(right))
    m = GMRES(rtol=1e-10, max_iterations=4, restart=4, preconditioner=None)
    queries = stx.linalg.shifted_solves(operator, convert(b), (0.0, 1.0, 2.0), method=m)
    plan = stx.plan(queries)
    assert "shared_shifted_gmres" in plan.explain()
    answers = plan.results(queries)
    for shift, answer in zip((0.0, 1.0, 2.0), answers, strict=True):
        assert answer.ok, (name, answer)
        np.testing.assert_allclose(
            answer.value, np.linalg.solve(a + shift * np.eye(4), b), atol=1e-9
        )


@pytest.mark.parametrize("solver", ["flexible_cg", "flexible_gmres"])
def test_nonlinear_preconditioner_kernel(backend, solver):
    name, convert = backend.name, backend.array
    a, b = map(convert, system())
    impl = by_name(name)
    ok = impl.kernels["constant"](value=0, dtype=np.int32)

    def action(x):
        return a @ x, ok

    def nonlinear(x):
        # A positive nonlinear scaling changes at every direction.
        return x / (1 + (x.conj() * x).real.sum()), ok

    value, done, _, status = impl.kernels["iterative_solve"](
        action,
        b,
        b * 0,
        1.0,
        7.0,
        nonlinear,
        solver=solver,
        rtol=1e-10,
        atol=0.0,
        max_iterations=30,
        restart=4,
        history_size=4,
    )
    assert bool(done) and int(status) == 0
    np.testing.assert_allclose(value, np.linalg.solve(*system()), atol=1e-9)


def test_krylov_rules_cite_declared_theorems():
    root = Path(__file__).resolve().parents[2]
    rules = (root / "src/structax/generic/named.py").read_text()
    proofs = (root / "lean/Structax/KrylovSolvers.lean").read_text()
    names = re.findall(r'proof="Structax.KrylovSolvers\.([a-z_]+)"', rules)
    assert len(names) >= 7
    for name in names:
        assert f"theorem {name} " in proofs
    assert not re.search(r"\b(sorry|admit|axiom)\b", proofs)


@pytest.mark.parametrize("kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev])
def test_nontrivial_close_start_reduces_iterations(backend, kind):
    convert = backend.array
    a, b = system()
    expected = np.linalg.solve(a, b)
    _, vectors = np.linalg.eigh(a)
    initial = expected + 1e-4 * vectors[:, 0]
    cold = stx.results(query(convert(a), convert(b), method(kind)))
    warm = stx.results(query(convert(a), convert(b), method(kind, x0=convert(initial))))
    assert cold.ok and warm.ok
    assert int(warm.diagnostics.iterations) < int(cold.diagnostics.iterations)
    np.testing.assert_allclose(warm.value, expected, atol=1e-8)


@pytest.mark.parametrize("name", ["conjugate_gradient", "minres", "gmres", "lsmr"])
def test_backend_and_kernel_warm_start_entry_points(backend, name):
    from structax import kernels

    backend_name, convert = backend.name, backend.array
    a, b = map(convert, system())
    initial = convert(np.linalg.solve(*system()))
    options = dict(rtol=1e-10, atol=0.0, max_iterations=20, x0=initial)
    if name == "gmres":
        options["restart"] = 4
    if name == "lsmr":
        options["columns"] = 4
    api_args = (lambda x: a @ x,)
    if name == "lsmr":
        api_args += (lambda x: a.conj().T @ x,)
    result = getattr(kernels, name)(*api_args, b, **options)
    assert bool(result.converged) and int(result.iterations) == 0
    impl = by_name(backend_name)
    ok = impl.kernels["constant"](value=0, dtype=np.int32)
    args = (lambda x: (a @ x, ok),)
    if name == "lsmr":
        args += (lambda x: (a.conj().T @ x, ok),)
    result = impl.kernels[name](*args, b, **options)
    assert int(result[-2]) == 0 and int(result[-1]) == 0


@pytest.mark.slow
@pytest.mark.parametrize("kind", [BlockCG, BlockGMRES])
def test_block_nonfinite_column_isolation(backend, kind):
    convert = backend.array
    a, b = system()
    rhs = np.stack((b, np.full_like(b, np.nan), b[::-1]), axis=1)
    result = stx.results(query(convert(a), convert(rhs), method(kind)))
    np.testing.assert_array_equal(result.status, [0, 2, 0])
    np.testing.assert_allclose(
        np.asarray(result.value)[:, [0, 2]], np.linalg.solve(a, rhs[:, [0, 2]]), atol=1e-8
    )


def test_chebyshev_runtime_bounds_reuse_one_jit_plan():
    a, b = map(jnp.asarray, system())
    m = Chebyshev(preconditioner=None, interval=(jnp.array(1.0), jnp.array(7.0)))
    plan = stx.plan(query(a, b, m))
    run = jax.jit(lambda lo, hi: plan.results(query(a, b, replace(m, interval=(lo, hi)))))
    assert run(jnp.array(1.0), jnp.array(7.0)).ok
    assert int(run(jnp.array(-1.0), jnp.array(7.0)).status) == stx.Status.VIOLATED


def test_block_gmres_handles_zero_first_projection(backend):
    convert = backend.array
    a = np.array([[0.0, -1.0], [1.0, 0.0]])
    rhs = np.array([[1.0, 2.0], [0.0, 0.0]])
    answer = stx.results(
        stx.solve(
            stx.dense(convert(a)),
            convert(rhs),
            method=BlockGMRES(rtol=1e-12, max_iterations=2, preconditioner=None),
        ),
    )
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(a, rhs), atol=1e-12)


def test_chebyshev_matches_exact_degree_two_polynomial(backend):
    name, convert = backend.name, backend.array
    impl = by_name(name)
    a, b = convert(np.diag([1.0, 4.0, 7.0])), convert(np.ones(3))
    ok = impl.kernels["constant"](value=0, dtype=np.int32)
    value, _, steps, status = impl.kernels["chebyshev"](
        lambda x: (a @ x, ok),
        b,
        low=convert(np.array(1.0)),
        high=convert(np.array(7.0)),
        rtol=0.0,
        atol=0.0,
        max_iterations=2,
    )
    transformed = (4 - np.diag(np.asarray(a))) / 3
    expected_residual = (2 * transformed**2 - 1) / (2 * (4 / 3) ** 2 - 1)
    np.testing.assert_allclose(np.asarray(b - a @ value), expected_residual, atol=1e-12)
    assert int(steps) == 2 and int(status) == 0


@pytest.mark.parametrize(
    *representative_cases(
        ("complex_values", [False, True]),
        ("kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES]),
    )
)
def test_warm_start_and_exact_early_exit_smoke(backend, kind, complex_values):
    test_warm_start_and_exact_early_exit(backend, kind, complex_values)


@pytest.mark.parametrize(
    *representative_cases(("complex_values", [False, True]), ("kind", [BlockCG, BlockGMRES]))
)
def test_block_shared_space_and_dependent_columns_smoke(backend, kind, complex_values):
    test_block_shared_space_and_dependent_columns(backend, kind, complex_values)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "kind",
            [
                CG,
                MINRES,
                GMRES,
                BiCGSTAB,
                Chebyshev,
                FlexibleCG,
                FlexibleGMRES,
                BlockCG,
                BlockGMRES,
            ],
        )
    )
)
def test_per_column_iteration_limit_and_nan_smoke(backend, kind):
    test_per_column_iteration_limit_and_nan(backend, kind)


@pytest.mark.parametrize(
    *representative_cases(("kind", [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev]))
)
def test_jit_plan_reuse_and_implicit_gradients_smoke(kind):
    test_jit_plan_reuse_and_implicit_gradients(kind)


@pytest.mark.parametrize(*representative_cases(("kind", [BlockCG, BlockGMRES])))
def test_block_nonfinite_column_isolation_smoke(backend, kind):
    test_block_nonfinite_column_isolation(backend, kind)


@pytest.mark.parametrize("solver", ["chebyshev", "flexible_cg", "bicgstab"])
@pytest.mark.parametrize("invalid", [np.inf, np.nan])
def test_invalid_rhs_cannot_converge_at_step_zero(backend, solver, invalid):
    impl, array = by_name(backend.name), backend.array
    rhs = array(np.array([[invalid, 0.0], [0.0, 1.0]]))
    ok = impl.kernels["constant"](value=0, dtype=np.int32)
    options = {}
    if solver == "chebyshev":
        options.update(low=array(np.array(1.0)), high=array(np.array(1.0)))
    if solver == "flexible_cg":
        options.update(history_size=2)
    value, converged, steps, status = impl.kernels[solver](
        lambda x: (x, ok), rhs, rtol=1e-6, atol=0.0, max_iterations=3, **options
    )
    np.testing.assert_array_equal(np.asarray(status), [2, 0])
    np.testing.assert_array_equal(np.asarray(converged), [False, True])
    np.testing.assert_array_equal(np.asarray(steps), [0, 1])
    np.testing.assert_array_equal(np.asarray(value)[:, 1], [0, 1])


@pytest.mark.parametrize("solver", ["bicgstab", "block_cg", "block_gmres"])
def test_krylov_loop_reuses_graph_across_column_stopping_times(backend, solver):
    run = by_name(backend.name).kernels["iterative_solve"]
    ok = backend.array(np.int32(0))
    start = backend.array(np.zeros((3, 2)))
    traces = []

    def solve(rhs):
        return run(
            lambda x: (4 * x, ok),
            rhs,
            start,
            1.0,
            1.0,
            solver=solver,
            rtol=0.0,
            atol=0.0,
            max_iterations=2,
        )

    if backend.name == "jax":

        def traced(rhs):
            traces.append(1)
            return solve(rhs)

        evaluators = (jax.jit(traced),)
    elif backend.name == "torch":
        import torch

        def capture(graph, inputs):
            traces.append(1)
            return graph.forward

        compiled = torch.compile(solve, backend=capture, fullgraph=True, isolate_recompiles=True)
        evaluators = (solve, compiled)
    else:
        evaluators = (solve,)

    # For 4I each nonzero coordinate column takes exactly one step.
    for diagonal in ([4.0, 0.0], [0.0, -8.0], [4.0, -8.0], [0.0, 0.0]):
        rhs = np.vstack((np.diag(diagonal), np.zeros(2)))
        expected = (
            rhs / 4,
            np.ones(2, dtype=bool),
            (np.asarray(diagonal) != 0).astype(np.int32),
            np.zeros(2, dtype=np.int32),
        )
        inputs = backend.array(rhs)
        for evaluate in evaluators:
            for actual, reference in zip(evaluate(inputs), expected, strict=True):
                np.testing.assert_array_equal(np.asarray(actual), reference, strict=True)
    if backend.name != "numpy":
        assert len(traces) == 1


@pytest.mark.parametrize("solver,per_step", [("bicgstab", 2), ("flexible_cg", 1)])
def test_krylov_actions_per_iteration(solver, per_step):
    calls = []

    def action(x):
        calls.append(x)
        return np.arange(1.0, 5.0) * x, np.int32(0)

    options = dict(history_size=2) if solver == "flexible_cg" else {}
    x, done, steps, status = by_name("numpy").kernels[solver](
        action, np.ones(4), rtol=0.0, atol=0.0, max_iterations=2, **options
    )
    assert steps == 2 and not done and status == 0
    assert len(calls) == steps * per_step + 1
    np.testing.assert_array_equal(calls[-1], x)


def test_shifted_arnoldi_updates_complex_systems_without_refactoring(monkeypatch):
    a, b = system(True)
    a[0, 3] = 0.5j
    shifts = np.array([1j, -0.5 + 0.1j, 2.0], dtype=b.dtype)
    calls = []

    def action(x):
        calls.append(x)
        return a @ x, np.int32(0)

    def forbidden(*args, **kwargs):
        pytest.fail("an incremental Givens step must not compute an SVD")

    monkeypatch.setattr(np.linalg, "svd", forbidden)
    values, steps, statuses, shared = by_name("numpy").kernels["shifted_gmres"](
        action,
        b,
        shifts,
        limits=(4, 1, 4),
        tolerances=(1e-11,) * 3,
        absolute=(0.0,) * 3,
        max_iterations=4,
    )
    assert shared == 0 and len(calls) == 4 + len(shifts)
    np.testing.assert_array_equal(steps, [4, 1, 4])
    np.testing.assert_array_equal(statuses, [0, 1, 0])
    for j in (0, 2):
        np.testing.assert_allclose(
            (a + shifts[j] * np.eye(4)) @ values[:, j], b, atol=1e-12, rtol=1e-12
        )
