"""Explicit materialization, Hermitian iteration and held-sketch estimators."""

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.ir.trace import variation
from structax.kernels import streams
from structax.planner.structure import separate_inputs


def matrix(n=8, complex=False):
    rng = np.random.default_rng(81)
    q = rng.normal(size=(n, n))
    if complex:
        q = q + 1j * rng.normal(size=q.shape)
    q, _ = np.linalg.qr(q)
    return (
        q * np.concatenate((-np.linspace(1, 3, n // 2), np.linspace(1, 4, n - n // 2)))
    ) @ q.conj().T


def test_unwrap_containers_and_explicit_materialization():
    Pair = namedtuple("Pair", "first second")
    a = stx.identity(8)
    np.testing.assert_array_equal(stx.to_dense(a), np.eye(8))
    result = stx.results(stx.trace(a))
    tree = {"x": Pair(result, [result])}
    values = stx.values(tree, errors="raise")
    assert isinstance(values["x"], Pair)
    assert values["x"].first == 8
    assert values["x"].second[0] == 8
    assert stx.values(([], {}), errors="raise") == ([], {})
    assert stx.values([result, 2], errors="raise") == [8, 2]
    with pytest.raises(stx.PlanningError, match="max_dense_entries="):
        stx.to_dense(stx.identity(10_000))
    with pytest.raises(stx.PlanningError):
        stx.to_dense(a, limits=stx.Limits(max_dense_entries=0))
    assert stx.to_dense(stx.structures.dft(16)).shape == (16, 16)
    assert stx.to_dense(stx.toeplitz(jnp.arange(10.0))).shape == (10, 10)


def test_unwrap_jit_status_check():
    @jax.jit
    def f(x):
        return stx.values([stx.results(stx.trace(stx.diag(x)))], errors="raise")[0]

    assert f(jnp.ones(3)) == 3
    with stx.use_backend("numpy"):
        assert (
            stx.values(stx.results(stx.trace(stx.diag(np.ones(3)))), errors="raise").dtype
            == np.float64
        )


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("complex", [False, True])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_minres_backends(backend, complex, preconditioned):
    a = matrix(complex=complex)
    b = np.arange(16.0).reshape(8, 2) / 8
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = torch.as_tensor
    elif backend == "jax":
        convert = jnp.asarray
    else:
        convert = np.asarray
    with stx.use_backend(backend):
        pre = (
            stx.diag(convert(np.arange(1.0, 9.0)), stx.positive_definite)
            if preconditioned
            else None
        )
        method = stx.methods.MINRES(rtol=1e-10, max_iterations=50, preconditioner=pre)
        query = stx.solve(stx.dense(convert(a), stx.hermitian), convert(b), method=method)
        result = stx.results(query, limits=stx.Limits(max_dense_entries=0))
        assert result.ok
        np.testing.assert_allclose(result.value, np.linalg.solve(a, b), rtol=1e-8, atol=1e-9)
        assert np.all(np.asarray(result.diagnostics.iterations) > 0)


def test_minres_columns_and_violated_preconditioner():
    a = stx.diag(jnp.array([-1.0, 2.0, 4.0]), stx.hermitian)
    b = jnp.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    result = stx.results(
        stx.solve(
            a, b, method=stx.methods.MINRES(max_iterations=1, rtol=1e-12, preconditioner=None)
        ),
    )
    np.testing.assert_array_equal(result.status, [0, 0, 1])
    np.testing.assert_array_equal(result.diagnostics.iterations, [0, 1, 1])
    assert np.isnan(result.value[:, 2]).all()
    for diagonal in [jnp.array([-1.0, -1.0, -1.0]), jnp.array([np.nan, 1.0, 1.0])]:
        pre = stx.diag(diagonal, stx.positive_definite)
        result = stx.results(stx.solve(a, b[:, 2], method=stx.methods.MINRES(preconditioner=pre)))
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()


@pytest.mark.slow
@pytest.mark.parametrize("preconditioned", [False, True])
def test_minres_jax_transformations(preconditioned):
    a = jnp.asarray(matrix(complex=True))
    b = jnp.arange(8.0) + 0.5j
    pre = stx.diag(jnp.arange(1.0, 9.0), stx.positive_definite) if preconditioned else None
    method = stx.methods.MINRES(rtol=1e-11, preconditioner=pre)

    def f(a, b):
        return stx.compute(stx.solve(stx.dense(a, stx.hermitian), b, method=method))

    np.testing.assert_allclose(jax.jit(f)(a, b), jnp.linalg.solve(a, b), rtol=1e-9)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(f, in_axes=(None, 0)))(a, jnp.stack((b, 2 * b))),
        jnp.stack((jnp.linalg.solve(a, b), 2 * jnp.linalg.solve(a, b))),
        rtol=1e-9,
    )
    da = jnp.asarray(matrix(complex=True)) + 0.2j
    db = jnp.ones_like(b)
    np.testing.assert_allclose(
        jax.jvp(f, (a, b), (da, db))[1],
        jax.jvp(jnp.linalg.solve, (a, b), (da, db))[1],
        rtol=1e-8,
        atol=1e-8,
    )

    def loss(a):
        return jnp.sum(jnp.abs(f(a, b)) ** 2)

    def exact(a):
        return jnp.sum(jnp.abs(jnp.linalg.solve(a, b)) ** 2)

    np.testing.assert_allclose(jax.grad(loss)(a), jax.grad(exact)(a), rtol=1e-8, atol=1e-8)


def test_approx_hermitian_solve_uses_minres():
    a = jnp.asarray(matrix(20))
    op = stx.linear(lambda b, a: a @ b, a.shape, a.dtype, stx.hermitian, inputs=(a,))
    query = stx.solve(op, jnp.ones(20), method=stx.methods.Auto(preconditioner=None))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "solve_minres" in plan.explain()
    assert plan.results(query).ok


@pytest.mark.slow
@pytest.mark.parametrize(
    "method,query",
    [
        (stx.methods.HutchPP, stx.trace),
        (stx.methods.XTrace, stx.trace),
        (stx.methods.XDiag, stx.diagonal),
    ],
)
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("complex", [False, True])
def test_sketch_jax_transpose_and_inverse(method, query, inverse, complex):
    a = jnp.asarray(matrix(complex=complex))
    rng = np.random.default_rng(17)
    direction = jnp.asarray(
        rng.normal(size=a.shape) + (1j * rng.normal(size=a.shape) if complex else 0)
    )
    solver = stx.methods.MINRES(rtol=1e-11, preconditioner=None) if inverse else None
    setting = method(6, inner_method=solver)
    key = jax.random.key(32)

    def make(a):
        op = stx.dense(a, stx.hermitian)
        return query(stx.inv(op) if inverse else op, method=setting, key=key)

    plan = stx.plan(make(a), limits=stx.Limits(max_dense_entries=0))

    def f(a):
        return plan(make(a))

    value, tangent = jax.jvp(f, (a,), (direction,))
    seed = jnp.ones_like(value) * (1 + 0.3j if complex else 1)
    _, reverse = jax.vjp(f, a)
    gradient = reverse(seed)[0]
    np.testing.assert_allclose(
        jnp.real(jnp.sum(seed * tangent)),
        jnp.real(jnp.sum(gradient * direction)),
        rtol=1e-8,
        atol=1e-8,
    )
    program = plan._reverse.scalar_program
    assert not variation(program.body, program.inputs[-len(plan._program.inputs) :])[1]
    forward = plan._forward.program
    for instruction in forward.body:
        if instruction.op == "directional":
            region = instruction.inputs[0]
            assert not variation(region.body, region.params)[1]
    assert np.isfinite(value).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "factory,query", [(stx.methods.XTrace, stx.trace), (stx.methods.XDiag, stx.diagonal)]
)
@pytest.mark.parametrize("n,rank,probes", [(12, 2, 10), (4, 1, 16), (0, 0, 4), (8, 0, 8)])
def test_exchangeable_low_rank_and_empty(factory, query, n, rank, probes):
    rng = np.random.default_rng(91)
    u = rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank))
    v = rng.normal(size=(rank, n)) + 1j * rng.normal(size=(rank, n))
    a = jnp.asarray(u @ v)
    result = stx.results(query(stx.dense(a), method=factory(probes), key=jax.random.key(13)))
    expected = np.trace(a) if query is stx.trace else np.diag(a)
    assert result.ok
    np.testing.assert_allclose(result.value, expected, atol=1e-10)
    if probes // 2 >= n:
        np.testing.assert_array_equal(result.diagnostics.standard_error, np.zeros_like(expected))
    else:
        assert np.isnan(result.diagnostics.standard_error).all()


@pytest.mark.parametrize("count", [6, 8])
def test_complete_sketch_uses_the_coordinate_basis(backend, count):
    data = np.array([[2, 1j, 2], [0, 3 - 1j, -1], [1, 1, 0.5]])
    op = stx.dense(backend.array(data))
    key = backend.key(2)
    queries = (
        stx.diagonal(op, method=stx.methods.XDiag(count), key=key),
        stx.trace(op, method=stx.methods.XTrace(count), key=key),
    )
    limits = stx.Limits(max_dense_entries=0)
    for query, shared, expected in zip(
        queries, stx.results(queries, limits=limits), (data.diagonal(), data.trace()), strict=True
    ):
        from structax.ir.program import column_loops

        plan = stx.plan(query, limits=limits)
        assert column_loops(plan._program) == 1
        assert ("trace_xtrace" if expected.ndim == 0 else "diagonal_xdiag") in {
            rule.name for rule in plan.rules_used
        }
        for result in (shared, plan.results(query)):
            np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(
                result.diagnostics.standard_error, np.zeros_like(expected)
            )


def test_dependent_signs_cannot_certify_a_sampling_error():
    with stx.use_backend("numpy"):
        key = np.array(9)
        probes = stx.kernels.rademacher(
            kernels.fold_in(key, tag=streams.EXCHANGEABLE), shape=(4, 2), dtype=np.dtype("float64")
        )
        np.testing.assert_array_equal(probes[:, 0], -probes[:, 1])
        d = np.arange(1.0, 5.0)
        a = stx.diag(d)
        queries = (
            stx.diagonal(a, method=stx.methods.XDiag(4), key=key),
            stx.trace(a, method=stx.methods.XTrace(4), key=key),
        )
        diagonal, trace = stx.results(queries)
        assert np.max(abs(diagonal.unwrap() - d)) > 0.5
        for result in (diagonal, trace, *map(stx.results, queries)):
            assert result.ok
            assert np.isnan(result.diagnostics.standard_error).all()


def test_complete_sketch_inverse_derivatives_use_the_inner_solver():
    def estimate(d):
        op = stx.inv(stx.diag(d, stx.positive_definite))
        method = stx.methods.XDiag(8, inner_method=stx.methods.CG(preconditioner=None))
        return stx.compute(
            stx.diagonal(op, method=method, key=jax.random.key(3)),
            limits=stx.Limits(max_dense_entries=0),
        )

    d = jnp.array([1.0, 2.0, 3.0])
    v = jnp.array([0.5, -1.0, 2.0])
    value, tangent = jax.jit(lambda d: jax.jvp(estimate, (d,), (v,)))(d)
    np.testing.assert_allclose(value, 1 / d, rtol=1e-12)
    np.testing.assert_allclose(tangent, -v / d**2, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(lambda d: v @ estimate(d))(d), -v / d**2, rtol=1e-12)


def test_xdiag_inverse_cg_without_forming():
    d = jnp.arange(1.0, 21.0)
    key = jax.random.key(7)
    query = stx.diagonal(
        stx.inv(stx.diag(d, stx.positive_definite)),
        method=stx.methods.XDiag(20, inner_method=stx.methods.CG(rtol=1e-12, preconditioner=None)),
        key=key,
    )
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    result = plan.results(query)
    # Independently project each held-out inverse action using an SVD.
    probes = np.asarray(
        kernels.rademacher(
            kernels.fold_in(key, tag=streams.EXCHANGEABLE), shape=(20, 10), dtype=d.dtype
        )
    )
    inverse = np.diag(1 / np.asarray(d))
    images = inverse @ probes
    samples = []
    for i, probe in enumerate(probes.T):
        other = np.delete(images, i, axis=1)
        projected = (other @ np.linalg.pinv(other)) @ inverse
        samples.append(np.diag(projected) + probe * ((inverse - projected) @ probe))
    np.testing.assert_allclose(result.unwrap(), np.mean(samples, axis=0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        result.diagnostics.sample_spread, np.std(samples, axis=0, ddof=1), rtol=1e-10, atol=1e-12
    )
    assert np.isnan(result.diagnostics.standard_error).all()
    assert "diagonal_xdiag" in {rule.name for rule in plan.rules_used}


@pytest.mark.parametrize("factory", [stx.methods.XTrace, stx.methods.XDiag])
def test_exchangeable_validation(factory):
    for count in (0, 3, 4.5, True):
        with pytest.raises(ValueError, match="integer >= 4"):
            factory(count)
    with pytest.raises(ValueError):
        factory(4, inner_method="CG")
    if factory is stx.methods.XDiag:
        with pytest.raises(stx.PlanningError, match="main diagonal"):
            stx.compute(
                stx.diagonal(stx.identity(4), offset=1, method=factory(4), key=jax.random.key(2))
            )


def test_held_sketch_derivatives_are_unbiased():
    a = jnp.asarray(matrix(5))
    direction = jnp.arange(25.0).reshape(5, 5) / 20
    keys = jax.random.split(jax.random.key(3), 512)
    for method, query in [
        (stx.methods.HutchPP(6), stx.trace),
        (stx.methods.XTrace(6), stx.trace),
        (stx.methods.XDiag(6), stx.diagonal),
    ]:

        def sample(key):
            def f(a):
                return stx.compute(query(stx.dense(a), method=method, key=key))

            return jax.jvp(f, (a,), (direction,))[1]

        samples = jax.jit(jax.vmap(sample))(keys)
        expected = jnp.diag(direction) if query is stx.diagonal else jnp.trace(direction)
        error = jnp.std(samples, axis=0, ddof=1) / jnp.sqrt(len(keys))
        assert np.all(np.abs(jnp.mean(samples, axis=0) - expected) < 5 * error + 1e-12)


@pytest.mark.torch
def test_torch_minres_autograd_and_compile():
    torch = pytest.importorskip("torch")
    a = torch.tensor(matrix(4), requires_grad=True)
    b = torch.arange(4, dtype=torch.float64)
    for pre in [None, stx.diag(torch.arange(1, 5, dtype=torch.float64), stx.positive_definite)]:
        method = stx.methods.MINRES(rtol=1e-11, preconditioner=pre)

        def make(a):
            return stx.solve(stx.dense(a, stx.hermitian), b, method=method)

        plan = stx.plan(make(a))

        def f(a):
            return plan(make(a))

        value = f(a)
        expected = torch.linalg.solve(a, b)
        torch.testing.assert_close(value, expected)
        actual = torch.autograd.grad(value.square().sum(), a)[0]
        exact = torch.autograd.grad(expected.square().sum(), a)[0]
        torch.testing.assert_close(actual, exact)
        torch._dynamo.reset()
        _, arrays = separate_inputs(make(a.detach()))
        compiled = torch.compile(
            plan._call, backend="eager", fullgraph=True, isolate_recompiles=True
        )
        outputs, _ = compiled(*arrays)
        torch.testing.assert_close(outputs[0][0], expected.detach())
    assert stx.compute(stx.trace(stx.dense(a.detach())), errors="raise").shape == ()


@pytest.mark.torch
@pytest.mark.parametrize(
    "factory,query",
    [
        (stx.methods.HutchPP, stx.trace),
        (stx.methods.XTrace, stx.trace),
        (stx.methods.XDiag, stx.diagonal),
    ],
)
@pytest.mark.parametrize("inverse", [False, True])
def test_torch_sketch_gradient(factory, query, inverse):
    torch = pytest.importorskip("torch")
    a = torch.tensor(matrix(5, complex=True), requires_grad=True)
    method = factory(
        6, inner_method=stx.methods.MINRES(rtol=1e-11, preconditioner=None) if inverse else None
    )

    def f(a):
        op = stx.dense(a, stx.hermitian)
        return stx.compute(
            query(stx.inv(op) if inverse else op, method=method, key=torch.tensor(4)),
            limits=stx.Limits(max_dense_entries=0),
        )

    value = f(a)
    gradient = torch.autograd.grad(value.real.sum(), a)[0]
    assert torch.isfinite(gradient).all()
    _, tangent = torch.func.jvp(f, (a.detach(),), (a.detach(),))
    torch.testing.assert_close(tangent.real.sum(), (gradient.conj() * a.detach()).real.sum())


@pytest.mark.slow
@pytest.mark.parametrize(
    "factory,query",
    [
        (stx.methods.HutchPP, stx.trace),
        (stx.methods.XTrace, stx.trace),
        (stx.methods.XDiag, stx.diagonal),
    ],
)
@pytest.mark.parametrize("solver", [None, stx.methods.CG(rtol=1e-11, preconditioner=None)])
def test_sketch_inverse_exact_and_cg_derivatives(factory, query, solver):
    a = jnp.asarray(matrix(5))
    a = a @ a.T + jnp.eye(5)
    key = jax.random.key(23)

    def f(a):
        return stx.compute(
            query(
                stx.inv(stx.dense(a, stx.positive_definite)),
                method=factory(6, inner_method=solver),
                key=key,
            )
        )

    value, tangent = jax.jvp(f, (a,), (a,))
    np.testing.assert_allclose(tangent, -value, rtol=1e-9, atol=1e-10)
    gradient = jax.grad(lambda a: jnp.sum(f(a)))(a)
    np.testing.assert_allclose(jnp.sum(gradient * a), -jnp.sum(value), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    "factory,query", [(stx.methods.XTrace, stx.trace), (stx.methods.XDiag, stx.diagonal)]
)
def test_exchangeable_backend_low_rank(backend, factory, query):
    a = matrix(6, complex=True)[:, :1]
    a = a @ a.conj().T
    convert = np.asarray if backend == "numpy" else pytest.importorskip("torch").as_tensor
    with stx.use_backend(backend):
        result = stx.results(
            query(stx.dense(convert(a)), method=factory(8), key=convert(np.array(7))),
        )
        expected = np.trace(a) if query is stx.trace else np.diag(a)
        assert result.ok
        np.testing.assert_allclose(result.value, expected, atol=1e-10)


def test_unwrap_jit_failed_status_raises():
    @jax.jit
    def f(values):
        query = stx.solve(stx.diag(values), jnp.ones(2))
        return stx.values({"solution": stx.results(query)}, errors="raise")["solution"]

    with pytest.raises(Exception, match="UNRESOLVED"):
        f(jnp.zeros(2)).block_until_ready()


def test_approx_block_indefinite_solve_with_auto_preconditioner():
    h = stx.diag(jnp.arange(1.0, 11.0), stx.positive_definite)
    j = stx.dense(jnp.ones((1, 10)))
    a = stx.assume(stx.block([[h, j.H], [j, None]]), stx.hermitian)
    query = stx.solve(a, jnp.ones(11), method=stx.methods.Auto())
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert plan.methods == (stx.methods.MINRES,)
    assert plan.results(query).ok


def test_minres_checks_the_rescaled_solution_without_independent_checks():
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        query = stx.solve(
            stx.diag(np.array([1e-300]), stx.hermitian),
            np.array([1e300]),
            method=stx.methods.MINRES(preconditioner=None),
        )
        result = stx.results(query, verify_residuals=False)
        assert result.status == stx.Status.NOT_CONVERGED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_nearly_singular_sketch_projectors_stay_finite(backend):
    r = np.eye(30) * 1e-12 + np.diag(np.ones(29), 1)
    convert = {"numpy": np.asarray, "jax": jnp.asarray}.get(backend)
    if backend == "torch":
        convert = pytest.importorskip("torch").as_tensor
    with stx.use_backend(backend), np.errstate(all="ignore"):
        projectors = np.asarray(kernels.leave_one_out(convert(r)))
    assert np.isfinite(projectors).all()
    np.testing.assert_allclose(projectors @ projectors, projectors, atol=1e-10)


def test_minres_uses_one_operator_action_per_iteration():
    matrix = np.diag([-5.0, -2.0, 1.0, 3.0, 7.0, 11.0])
    rhs = np.array([1.0, -2.0, 0.5, 1.5, -1.0, 2.0])
    calls = 0

    def apply_matrix(v):
        nonlocal calls
        calls += 1
        return matrix @ v

    a = stx.linear(apply_matrix, matrix.shape, matrix.dtype, stx.hermitian)
    with stx.use_backend("numpy"):
        result = stx.results(
            stx.solve(a, rhs, method=stx.methods.MINRES(preconditioner=None, rtol=1e-12)),
            verify_residuals=False,
        )
    assert result.ok
    iterations = int(result.diagnostics.iterations)
    assert calls == iterations + 1


@pytest.mark.parametrize(
    *representative_cases(
        ("complex", [False, True]),
        ("inverse", [False, True]),
        (
            "method,query",
            [
                (stx.methods.HutchPP, stx.trace),
                (stx.methods.XTrace, stx.trace),
                (stx.methods.XDiag, stx.diagonal),
            ],
        ),
    )
)
def test_sketch_jax_transpose_and_inverse_smoke(method, query, inverse, complex):
    test_sketch_jax_transpose_and_inverse(method, query, inverse, complex)


@pytest.mark.parametrize(
    *representative_cases(
        ("n,rank,probes", [(12, 2, 10), (4, 1, 16), (0, 0, 4), (8, 0, 8)]),
        ("factory,query", [(stx.methods.XTrace, stx.trace), (stx.methods.XDiag, stx.diagonal)]),
    )
)
def test_exchangeable_low_rank_and_empty_smoke(factory, query, n, rank, probes):
    test_exchangeable_low_rank_and_empty(factory, query, n, rank, probes)


@pytest.mark.parametrize(
    *representative_cases(
        ("solver", [None, stx.methods.CG(rtol=1e-11, preconditioner=None)]),
        (
            "factory,query",
            [
                (stx.methods.HutchPP, stx.trace),
                (stx.methods.XTrace, stx.trace),
                (stx.methods.XDiag, stx.diagonal),
            ],
        ),
    )
)
def test_sketch_inverse_exact_and_cg_derivatives_smoke(factory, query, solver):
    test_sketch_inverse_exact_and_cg_derivatives(factory, query, solver)


@pytest.mark.parametrize(*representative_cases(("preconditioned", [False, True])))
def test_minres_jax_transformations_smoke(preconditioned):
    test_minres_jax_transformations(preconditioned)


def test_equal_correlated_samples_do_not_establish_zero_error():
    with stx.use_backend("numpy"):
        key = np.array(4)
        a = stx.dense(np.eye(4))
        probes = stx.kernels.rademacher(
            kernels.fold_in(key, tag=streams.EXCHANGEABLE), shape=(4, 2), dtype=np.dtype("float64")
        )
        assert np.linalg.matrix_rank(probes) == 2
        qs = (
            stx.trace(a, method=stx.methods.XTrace(4), key=key),
            stx.diagonal(a, method=stx.methods.XDiag(4), key=key),
        )
        for results in (stx.results(qs), tuple(map(stx.results, qs))):
            for result, truth in zip(results, (4.0, np.ones(4)), strict=True):
                assert np.all(abs(result.unwrap() - truth) > 0.1)
                assert np.isnan(result.diagnostics.standard_error).all()


@pytest.mark.parametrize("n", [1, 2, 3])
def test_no_column_loops_preserves_the_randomized_route(n):
    from structax.ir.program import column_loops

    with stx.use_backend("numpy"):
        a = stx.dense(np.eye(n))
        key = np.array(3)
        limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
        for count in [4, 8]:
            q = stx.diagonal(a, method=stx.methods.XDiag(count), key=key)
            plan = stx.plan(q, limits=limits)
            assert column_loops(plan._program) == 0
            assert "diagonal_xdiag" in {rule.name for rule in plan.rules_used}
            result = plan.results(q)
            # For I, each leave-one-out sample is diag(P) + z * (z - Pz).
            width = min(count // 2, max(1, n - 1))
            z = stx.kernels.rademacher(
                kernels.fold_in(key, tag=streams.EXCHANGEABLE),
                shape=(n, width),
                dtype=np.dtype("float64"),
            )
            samples = []
            for i, column in enumerate(z.T):
                other = np.delete(z, i, axis=1)
                projector = other @ np.linalg.pinv(other)
                samples.append(np.diag(projector) + column * (column - projector @ column))
            np.testing.assert_allclose(result.unwrap(), np.mean(samples, axis=0), atol=2e-14)
            assert np.isnan(result.diagnostics.standard_error).all()
