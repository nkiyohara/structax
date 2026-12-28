"""Column independence and arithmetic in two-axis products and shifted solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.operators import Kronecker


@pytest.mark.parametrize("width", [(), (1,), (3,)])
@pytest.mark.parametrize("complex_data", [False, True])
def test_rectangular_grid(backend, width, complex_data):
    rng = np.random.default_rng(41)

    def draw(*shape):
        values = rng.normal(size=shape)
        return values + 1j * rng.normal(size=shape) if complex_data else values

    a, b, rhs = draw(3, 2), draw(4, 5), draw(10, *width)
    matrix = stx.kron(stx.dense(backend.array(a)), stx.dense(backend.array(b)))
    query = stx.apply(matrix, backend.array(rhs))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    result = plan.results(query)
    np.testing.assert_array_equal(result.status, np.zeros(width))
    np.testing.assert_allclose(result.value, np.kron(a, b) @ rhs, atol=1e-13, rtol=1e-13)
    assert not {"moveaxis", "transpose", "conj"}.intersection(i.op for i in plan._program.body)


@pytest.mark.parametrize("guarded", [True, False])
def test_zero_axis_cannot_erase_failure(guarded):
    with stx.use_backend("numpy"):
        bad = stx.permutation(np.array([0, 0])) if guarded else stx.dense(np.full((2, 2), np.nan))
        zero = stx.dense(np.eye(3)).imag
        for factors in ((zero, bad), (bad, zero)):
            result = stx.results(stx.apply(Kronecker(factors), np.ones((6, 2))))
            expected = stx.Status.VIOLATED if guarded else stx.Status.UNRESOLVED
            np.testing.assert_array_equal(result.status, [expected, expected])
            assert np.isnan(result.value).all()


def _data():
    rng = np.random.default_rng(29)

    def pd(n):
        a = rng.normal(size=(n, n))
        return a @ a.T / n + np.eye(n)

    return pd(9), pd(8), rng.normal(size=(72, 3)) / 8, rng.normal(size=(72, 3))


def _queries(a, b, u, rhs):
    product = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    matrix = product + 0.25 * stx.identity(rhs.shape[0]) + stx.low_rank(u)
    return stx.solve(matrix, rhs), stx.logdet(matrix)


LIMITS = stx.Limits(max_dense_entries=81)


@pytest.mark.parametrize("options, expected", [({"verify_residuals": False}, 5), ({}, 7)])
def test_large_products(options, expected):
    a, b, u, rhs = _data()
    with stx.use_backend("numpy"):
        query = _queries(a, b, u, rhs[:, 0])
        plan = stx.plan(query, limits=LIMITS, **options)
        solution, determinant = plan.results(query)
        matrix = np.kron(a, b) + 0.25 * np.eye(len(rhs)) + u @ u.T
        np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs[:, 0]), atol=1e-12)
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix)[1], atol=1e-12)
        products = [
            i
            for i in plan._program.body
            if i.op in ("matmul", "einsum") and int(i.work.flops) > len(rhs) * u.shape[1]
        ]
        assert len(products) == expected
        assert sum(i in plan._assembled.checks for i in products) == expected - 5
        assert any(
            i.op == "concatenate" and i.outputs[0].shape == (72, 4) for i in plan._program.body
        )
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(max_dense_entries=8), **options)


@pytest.mark.parametrize("verify", [True, False])
def test_failed_rhs_isolated_in_both_derivatives(verify):
    a, b, u, rhs = map(jnp.asarray, _data())
    bad = rhs.at[0, 1].set(jnp.nan)

    def evaluate(u, rhs):
        return stx.results(_queries(a, b, u, rhs), limits=LIMITS, verify_residuals=verify)

    answer, determinant = evaluate(u, bad)
    np.testing.assert_array_equal(answer.status, [0, stx.Status.UNRESOLVED, 0])
    assert determinant.ok
    assert jnp.isnan(answer.value[:, 1]).all()

    def healthy(u, rhs):
        solution, logdet = evaluate(u, rhs)
        return solution.value[:, ::2], logdet.value

    directions = jnp.ones_like(u), jnp.ones_like(rhs)

    def derivatives(rhs):
        primals, tangent = jax.jvp(healthy, (u, rhs), directions)
        _, back = jax.vjp(healthy, u, rhs)
        return primals, tangent, back(tuple(map(jnp.ones_like, primals)))

    for got, want in zip(
        jax.tree.leaves(derivatives(bad)), jax.tree.leaves(derivatives(rhs)), strict=True
    ):
        assert jnp.isfinite(got).all()
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


def test_vmap_keeps_update_unmapped():
    a, b, u, rhs = map(jnp.asarray, _data())

    def solve(a, b, u, vector):
        answer, logdet = stx.results(_queries(a, b, u, vector), limits=LIMITS)
        return answer.value, logdet.value

    mapped = jax.jit(jax.vmap(solve, in_axes=(None, None, None, 1), out_axes=(1, None)))
    solution, determinant = mapped(a, b, u, rhs)
    matrix = jnp.kron(a, b) + 0.25 * jnp.eye(len(rhs)) + u @ u.T
    np.testing.assert_allclose(solution, jnp.linalg.solve(matrix, rhs), atol=1e-12)
    np.testing.assert_allclose(determinant, jnp.linalg.slogdet(matrix)[1], atol=1e-12)


def test_jitted_grid_pullback():
    a, b, u, _ = map(jnp.asarray, _data())

    def loss(a, b, rhs):
        grid = stx.kron(stx.dense(a), stx.dense(b))
        return jnp.sum(stx.compute(grid @ rhs) ** 2)

    def reference(a, b, rhs):
        return jnp.sum((jnp.kron(a, b) @ rhs) ** 2)

    args = a, b, u
    got = jax.jit(jax.grad(loss, (0, 1, 2)))(*args)
    for actual, expected in zip(got, jax.grad(reference, (0, 1, 2))(*args), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.torch
def test_torch_compiled_grid_and_woodbury_pullback():
    torch = pytest.importorskip("torch")
    a, b, u, rhs = map(torch.from_numpy, _data())
    u.requires_grad_()
    rhs.requires_grad_()

    @torch.compile(backend="eager", fullgraph=True, isolate_recompiles=True)
    @stx.compute(limits=LIMITS)
    def evaluate(a, b, u, rhs):
        return _queries(a, b, u, rhs)

    actual, logdet = evaluate(a, b, u, rhs)
    matrix = torch.kron(a, b) + 0.25 * torch.eye(len(rhs), dtype=a.dtype) + u @ u.T
    expected = torch.linalg.solve(matrix, rhs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum() + logdet, (u, rhs)),
        torch.autograd.grad(expected.sum() + torch.linalg.slogdet(matrix)[1], (u, rhs)),
    )


@pytest.mark.parametrize("rank", [1, 3])
def test_matrix_rhs_and_basis_share_one_solve(rank):
    a, b, u, rhs = _data()
    u = u[:, :rank]
    with stx.use_backend("numpy"):
        query = _queries(a, b, u, rhs)
        plan = stx.plan(query, limits=LIMITS)
        solution, det = plan.results(query)
        assert solution.ok and det.ok
        assert any(
            i.op == "concatenate" and i.outputs[0].shape == (len(rhs), 3 + rank)
            for i in plan._program.body
        )
        matrix = np.kron(a, b) + 0.25 * np.eye(len(rhs)) + u @ u.T
        np.testing.assert_allclose(
            solution.value, np.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("transform", ["vmap_jit", "nested", "promoted"])
def test_mapped_rhs_preserves_invariant_core(transform):
    dtype = jnp.float32 if transform == "promoted" else jnp.float64
    a, b, u, rhs = (jnp.asarray(x, dtype) for x in _data())
    limits = (
        stx.Limits(max_dense_entries=81, working_dtype="float64")
        if transform == "promoted"
        else LIMITS
    )

    def solve(a, b, u, vector):
        solution, logdet = stx.results(_queries(a, b, u, vector), limits=limits)
        return solution.value, logdet.value

    scalar = jax.jit(solve) if transform == "vmap_jit" else solve
    mapped = jax.vmap(scalar, in_axes=(None, None, None, 1), out_axes=(1, None))
    if transform == "nested":
        # Every argument varies at the outer level, only the RHS at the inner one.
        inputs = tuple(jnp.stack((x, x * 2)) for x in (a, b, u, rhs))
        solution, determinant = jax.vmap(mapped)(*inputs)
        for i in range(2):
            expected = solve(*(x[i] for x in inputs))
            np.testing.assert_allclose(solution[i], expected[0], rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(determinant[i], expected[1], atol=1e-12)
    else:
        if transform == "promoted":
            mapped = jax.jit(mapped)
        solution, determinant = mapped(a, b, u, rhs)
        expected = solve(a, b, u, rhs)
        np.testing.assert_allclose(solution, expected[0], atol=1e-12)
        np.testing.assert_allclose(determinant, expected[1], atol=1e-12)
    assert solution.dtype == determinant.dtype == dtype


@pytest.mark.parametrize("name", ["numpy", "jax"])
def test_batch_hoists_basis_solve(name):
    from structax.api.plans import _partition, _shared_inputs

    a, b, u, rhs = _data()
    with stx.use_backend(name):
        inputs = (a, b, u, rhs.T)
        if name == "jax":
            inputs = tuple(map(jnp.asarray, inputs))
        query = stx.batch(_queries, *inputs, ndims=(0, 0, 0, 1))
        plan = stx.plan(query, limits=LIMITS)
        prefix, lane = _partition(plan._program, _shared_inputs(query))
        assert plan._program.independent is not None

        def products(program):
            return [int(i.work.flops) for i in program.body if i.op in ("matmul", "einsum")]

        # The rank-three projection, reconstruction and Gram matrix run once.
        assert sorted(products(prefix)) == [648, 1728, 1728, 1944, 1944]
        # Two grid actions for the RHS and one for its residual, plus low-rank products.
        assert sorted(products(lane)) == [216] * 4 + [576] * 3 + [648] * 3
        solution, determinant = plan(query)
        matrix = np.kron(a, b) + 0.25 * np.eye(len(rhs)) + u @ u.T
        np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs).T, atol=1e-12)
        np.testing.assert_allclose(determinant, np.linalg.slogdet(matrix)[1], atol=1e-12)


def test_numpy_batch_uses_native_grid_products():
    from structax.api.plans import _partition, _shared_inputs

    a, b, u, rhs = _data()
    with stx.use_backend("numpy"):
        query = stx.batch(_queries, a, b, u, rhs.T, ndims=(0, 0, 0, 1))
        plan = stx.plan(query, limits=LIMITS)
        _, lane = _partition(plan._program, _shared_inputs(query))

    # NumPy batches matmul natively. An einsum here runs once per lane.
    assert all(i.op != "einsum" for i in lane.body)
    products = [i for i in lane.body if i.op == "matmul"]
    assert len(products) == 10
    # Projection and residual broadcast over rows. Reconstruction shares its layout.
    assert sum(i.inputs[1].shape == (len(a), len(b), 1) for i in products) == 2


def test_checkpoint_checks_independent_schedule(tmp_path):
    from dataclasses import replace

    from structax.serialization import load_plan, save_plan

    a, b, u, rhs = _data()
    with stx.use_backend("numpy"):
        query = _queries(a, b, u, rhs[:, 0])
        plan = stx.plan(query, limits=LIMITS)
        path = tmp_path / "packed.json"
        save_plan(plan, path)
        restored = load_plan(path)
        assert restored._program.independent is not None
        for got, want in zip(restored(query), plan(query), strict=True):
            np.testing.assert_array_equal(got, want)

        # Write a valid checksum for a plan whose alternative returns the wrong answers.
        other = plan._program.independent
        swapped = replace(other, results=(other.results[1], other.results[0], *other.results[2:]))
        program = replace(plan._program, independent=swapped)
        save_plan(replace(plan, _assembled=replace(plan._assembled, program=program)), path)
        with pytest.raises(ValueError, match="column schedules"):
            load_plan(path)
