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
    matrix = product + 0.25 * stx.identity(len(rhs)) + stx.low_rank(u)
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
