"""Guard propagation, stable extraction, and bounded work for structured queries."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx
from structax import curvature
from structax.calculus.named import sign_probes
from structax.kernels import streams
from structax.kernels.loops import shifted_gmres
from structax.operators import Dense, operators_in


def chain(array, n):
    rows = tuple(range(n)) + tuple(range(1, n)) + tuple(range(n - 1))
    cols = tuple(range(n)) + tuple(range(n - 1)) + tuple(range(1, n))
    values = np.r_[np.full(n, 3.0), np.full(2 * (n - 1), -1.0)]
    return stx.sparsity.static_sparse(array(values), rows, cols, (n, n), stx.positive_definite)


def work(plan):
    cost = plan.cost()
    stages = (cost.factor, cost.checks, *cost.queries.values())
    return sum(float(s.flops) for s in stages), sum(float(s.stored_entries) for s in stages)


def test_array_damping_cg_keeps_status_dtype(backend):
    array = backend.array
    matrix = np.array([[1.0, 0.2], [-0.3, 0.8], [0.5, -0.1]])
    a = stx.assume(
        curvature.gauss_newton(stx.dense(array(matrix)), damping=array(0.2)),
        stx.positive_definite,
    )
    assert to_host_array(a.status).dtype == np.int32
    query = stx.solve(a, array(np.ones(2)), method=stx.methods.CG(preconditioner=None, rtol=1e-12))
    assert_ok_value(
        stx.results(query, limits=stx.Limits(max_dense_entries=0)),
        np.linalg.solve(matrix.T @ matrix + 0.2 * np.eye(2), np.ones(2)),
        rtol=2e-10,
        atol=2e-11,
    )


def test_array_damping_cg_jit():
    with jax.enable_x64():

        def solve(damping):
            jacobian = stx.jacobian(jnp.sin, jnp.ones(2))
            a = stx.assume(curvature.gauss_newton(jacobian, damping=damping), stx.positive_definite)
            return stx.results(
                stx.solve(a, jnp.ones(2), method=stx.methods.CG(preconditioner=None)),
                limits=stx.Limits(max_dense_entries=0),
            )

        assert_ok_value(
            jax.jit(solve)(jnp.asarray(0.2)),
            np.ones(2) / (np.cos(1.0) ** 2 + 0.2),
            rtol=2e-10,
            atol=2e-11,
        )


@pytest.mark.parametrize("zero_weight", [False, True])
def test_weighted_rank_deficient_precision(backend, zero_weight):
    array = backend.array
    matrix = np.sin(np.arange(120.0)).reshape(6, 20)
    weights = np.arange(1.0, 7.0)
    if zero_weight:
        weights[::2] = 0
    a = curvature.gauss_newton(stx.dense(array(matrix)), weights=array(weights), damping=1.0)
    expected = np.eye(20) + matrix.T @ (weights[:, None] * matrix)
    rhs = np.cos(np.arange(20.0))
    queries = stx.solve(a, array(rhs)), stx.logdet(a)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=36))
    solution, determinant = plan.results(queries)
    assert_ok_value(solution, np.linalg.solve(expected, rhs), rtol=2e-10, atol=2e-11)
    assert_ok_value(determinant, np.linalg.slogdet(expected)[1], rtol=2e-10, atol=2e-11)
    assert "woodbury" in plan.explain()


def test_saved_implicit_gram_keeps_shared_leaves():
    with jax.enable_x64():
        basis = jnp.asarray(np.random.default_rng(8).normal(size=(6, 2)))
        rhs = jnp.arange(1.0, 7.0)
        method = stx.methods.CG(preconditioner=None, rtol=1e-12, max_iterations=30)

        def residual(x, theta):
            return jnp.exp(theta) * x + basis @ (basis.T @ x) - rhs

        def jacobian(x, theta):
            return stx.diag(jnp.full(6, jnp.exp(theta)), stx.positive_definite) + stx.low_rank(
                basis
            )

        def loss(theta):
            result = stx.implicit.find_root(
                residual,
                jnp.zeros(6),
                theta,
                jacobian=jacobian,
                derivative_method=method,
                limits=stx.Limits(max_dense_entries=4),
                atol=1e-11,
            )
            return jnp.sum(result)

        theta = 0.3
        coefficient = np.exp(theta) * np.eye(6) + to_host_array(basis) @ to_host_array(basis).T
        solution = np.linalg.solve(coefficient, to_host_array(rhs))
        expected = -np.exp(theta) * np.linalg.solve(coefficient, solution).sum()
        np.testing.assert_allclose(jax.jit(jax.grad(loss))(theta), expected, rtol=2e-10)
        _, tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (jnp.ones_like(t),)))(theta)
        np.testing.assert_allclose(tangent, expected, rtol=2e-10)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
@pytest.mark.parametrize("correlation", [0.0, 0.3])
def test_inverse_toeplitz_diagonal_extreme_scale(backend, scale, correlation):
    array = backend.array
    column = correlation ** np.arange(5)
    a = stx.toeplitz(array(scale * column), stx.positive_definite)
    reference = np.linalg.inv(correlation ** np.abs(np.arange(5)[:, None] - np.arange(5))) / scale
    limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
    diagonal, trace = stx.results((stx.diagonal(stx.inv(a)), stx.trace(stx.inv(a))), limits=limits)
    assert_ok_value(diagonal, np.diag(reference), rtol=2e-12, atol=0)
    assert_ok_value(trace, np.trace(reference), rtol=2e-12, atol=0)


@pytest.mark.parametrize("invalid", [np.inf, np.nan])
def test_sparse_product_checks_unused_diagonal(backend, invalid):
    array = backend.array
    a = stx.sparsity.static_sparse(array(np.ones(2)), (0, 1), (1, 0), (3, 3), stx.hermitian)
    diagonal = stx.diag(array(np.array([1.0, 1.0, invalid])))
    query = stx.apply(diagonal @ a @ diagonal, array(np.ones(3)))
    result = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert np.all(to_host_array(result.status) == stx.Status.UNRESOLVED)
    assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("rank_deficient", [False, True])
def test_exchangeable_trace_has_two_residual_projections(backend, complex_, rank_deficient):
    array, key = backend.array, backend.key
    rng = np.random.default_rng(19)
    matrix = rng.normal(size=(13, 13))
    if complex_:
        matrix = matrix + 1j * rng.normal(size=(13, 13))
    if rank_deficient:
        matrix = matrix[:, :2] @ matrix[:2]
    a, seed = stx.dense(array(matrix)), key(48)
    probes = to_host_array(sign_probes(a, seed, 4, tag=streams.EXCHANGEABLE))
    images = matrix @ probes
    samples = []
    for i in range(4):
        subset = np.delete(images, i, axis=1)
        basis, singular, _ = np.linalg.svd(subset, full_matrices=False)
        basis = basis[:, singular > max(subset.shape) * np.finfo(float).eps * singular.max()]
        residual = probes[:, i] - basis @ (basis.conj().T @ probes[:, i])
        samples.append(
            np.trace(basis.conj().T @ matrix @ basis) + residual.conj() @ matrix @ residual
        )
    result = stx.results(
        stx.trace(a, method=stx.methods.XTrace(8), key=seed), limits=stx.Limits(max_dense_entries=0)
    )
    assert_ok_value(result, np.mean(samples), rtol=2e-10, atol=2e-11)
    assert np.isnan(to_host_array(result.diagnostics.standard_error))
    np.testing.assert_allclose(
        to_host_array(result.diagnostics.sample_spread),
        np.std(samples, ddof=1),
        rtol=2e-10,
        atol=2e-11,
    )


def test_randomized_svd_preserves_status_under_jit():
    with jax.enable_x64():

        def compress(indices):
            a = stx.selection(indices, 8, distinct=True)
            compressed = stx.randomized.randomized_svd_operator(
                a, 2, key=jax.random.key(13), oversampling=1
            )
            return stx.results(stx.apply(compressed, jnp.ones(8)))

        compiled = jax.jit(compress)
        assert compiled(jnp.asarray([0, 1, 2, 3])).ok
        for indices in ([0, 1, 1, 3], [0, 1, 2, 8]):
            result = compiled(jnp.asarray(indices))
            assert result.status == stx.Status.VIOLATED
            assert np.isnan(result.value).all()


def test_randomized_svd_preserves_diagonal_promise(backend):
    array, key = backend.array, backend.key
    a = stx.diag(array(np.array([1.0, -2.0, 3.0, 4.0])), stx.positive_semidefinite)
    compressed = stx.randomized.randomized_svd_operator(a, 2, key=key(3), oversampling=1)
    result = stx.results(stx.apply(compressed, array(np.ones(4))))
    assert np.all(to_host_array(result.status) == stx.Status.VIOLATED)


@pytest.mark.parametrize("indices", [(0, 1, 1, 3), (0, 1, 2, 12)])
@pytest.mark.parametrize(
    "builder",
    [
        stx.randomized.randomized_svd_operator,
        stx.randomized.interpolative_decomposition,
        stx.randomized.cur_decomposition,
    ],
)
def test_randomized_factors_preserve_selection_failure(backend, indices, builder):
    array, key = backend.array, backend.key
    a = stx.selection(array(np.array(indices)), 12, distinct=True)
    compressed = builder(a, 2, key=key(7), oversampling=1)
    result = stx.results(stx.apply(compressed, array(np.ones(12))))
    assert np.all(to_host_array(result.status) == stx.Status.VIOLATED)
    assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.parametrize(
    "builder", [stx.randomized.interpolative_decomposition, stx.randomized.cur_decomposition]
)
def test_selected_factor_actions_retain_only_thin_arrays(backend, builder):
    array, key = backend.array, backend.key
    costs = []
    for n in (20, 40):
        rng = np.random.default_rng(11)
        matrix = rng.normal(size=(n, 3)) @ rng.normal(size=(3, n))
        compressed = builder(stx.dense(array(matrix)), 3, key=key(9), oversampling=2)
        assert all(
            min(part.shape) <= 3 for part in operators_in(compressed) if isinstance(part, Dense)
        )
        query = stx.apply(compressed, array(np.ones(n)))
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        assert_ok_value(plan.results(query), matrix @ np.ones(n), rtol=2e-10, atol=2e-11)
        costs.append(work(plan)[0])
    assert costs[1] < 2.5 * costs[0]


def test_dynamic_entry_fallback_obeys_column_limit(backend):
    array = backend.array
    a = chain(array, 7)
    query = stx.linalg.entries(stx.inv(a), array(np.array([0, 1])), array(np.array([6, 5])))
    with pytest.raises(stx.PlanningError, match="column_loops"):
        stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))


def test_static_inverse_entries_use_selected_factors(backend):
    array = backend.array
    costs = []
    for n in (12, 24):
        a = chain(array, n)
        rows = tuple(range(n)) + tuple(range(n - 1))
        cols = tuple(range(n)) + tuple(range(1, n))
        query = stx.linalg.entries(stx.inv(a), rows, cols)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
        assert "read_selected_inverse_entries" in plan.explain()
        reference = np.linalg.inv(3 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
        assert_ok_value(plan.results(query), reference[rows, cols], rtol=2e-10, atol=2e-11)
        costs.append(work(plan)[0])
        changed = replace(query, rows=array(np.zeros(len(rows), dtype=np.int64)))
        assert np.all(to_host_array(plan.results(changed).status) == stx.Status.VIOLATED)
    assert costs[1] < 2.5 * costs[0]


def test_static_entries_outside_fill_keep_column_fallback(backend):
    array = backend.array
    a = chain(array, 6)
    query = stx.linalg.entries(stx.inv(a), (0,), (5,))
    assert_ok_value(
        stx.results(query, limits=stx.Limits(max_dense_entries=0)),
        np.linalg.inv(3 * np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1))[[0], [5]],
        rtol=2e-10,
        atol=2e-11,
    )
    with pytest.raises(stx.PlanningError, match="column_loops"):
        stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))


def test_shared_gmres_cost_tracks_subspace_width():
    from structax.ir import Builder, Value

    def cost(n, m):
        vector = Value((n,), np.dtype("float64"))
        shifts = Value((3,), np.dtype("float64"))
        with Builder((vector, shifts)) as builder:
            output = shifted_gmres(
                lambda x: 2 * x,
                vector,
                shifts,
                limits=(m,) * 3,
                tolerances=(1e-10,) * 3,
                absolute=(0.0,) * 3,
                max_iterations=m,
            )
            program = builder.finish(output[0])
        return next(ins.work for ins in program.body if ins.op == "shifted_gmres")

    narrow, wide, larger = cost(120, 8), cost(120, 16), cost(240, 8)
    assert float(narrow.stored_entries) < float(wide.stored_entries)
    assert float(narrow.flops) < float(wide.flops)
    assert float(larger.stored_entries) < 2.1 * float(narrow.stored_entries)
    assert float(larger.flops) < 2.1 * float(narrow.flops)


def test_updated_root_has_quadratic_extraction_cost(backend):
    array = backend.array
    costs = []
    for n in (12, 24):
        lower = stx.triangular(array(np.eye(n)))
        base = stx.operators.Factored(stx.identity(n), lower @ lower.H, array(np.int32(0)))
        update = np.cos(np.arange(n, dtype=float))[:, None] / n
        query = stx.linalg.sqrt_factor(base + stx.low_rank(array(update)))
        plan = stx.plan(query)
        result = plan.results(query)
        assert_ok_value(
            result, np.linalg.cholesky(np.eye(n) + update @ update.T), rtol=2e-10, atol=2e-11
        )
        assert "updated_cholesky" in plan.explain()
        assert not any(
            ins.op == "matmul" and all(v.shape == (n, n) for v in ins.inputs)
            for ins in plan._program.body
        )
        costs.append(work(plan)[0])
    assert costs[1] < 4.5 * costs[0]
