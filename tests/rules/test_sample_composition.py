"""Samples of direct sums, congruences and positively weighted sums.

A sample is checked by what holds for any correct draw: its covariance within sampling
error, the subspace it lies in, the same draws from the same key, and a derivative that
agrees with a central difference taken with that key.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.matrices import random_spd

import structax as stx
from structax.ir.trace import project

rng = np.random.default_rng(31)

n, r = 6, 2

draws = 40000

d = jnp.asarray(rng.uniform(1, 2, n))

u = jnp.asarray(rng.standard_normal((n, r)))


def covariance_close(z, expected):
    expected = np.asarray(expected)
    assert np.allclose(np.cov(z), expected, atol=0.05 * np.abs(expected).max())


def test_a_block_diagonal_samples_block_by_block():
    a = random_spd(3, seed=rng)
    K = stx.block_diag(stx.dense(a, stx.positive_definite), stx.diag(d[:2], stx.positive_definite))
    query = stx.sample(K, jax.random.key(1), num_samples=draws)
    assert "sqrt_factor_block_diagonal" in stx.explain(
        query, limits=stx.Limits(max_dense_entries=9)
    )
    expected = np.zeros((5, 5))
    expected[:3, :3], expected[3:, 3:] = a, np.diag(d[:2])
    covariance_close(
        stx.compute(query, limits=stx.Limits(max_dense_entries=9), errors="raise"), expected
    )


@pytest.mark.parametrize("compose", [stx.block_diag, stx.kron])
def test_a_mixed_precision_root_returns_the_same_key_draw_in_the_query_dtype(
    sample_backend, compose
):
    array, key = sample_backend
    if isinstance(key, jax.Array):
        normal = jax.random.normal(key, (4, 3), dtype=jnp.float32)
    else:
        import torch

        generator = torch.Generator().manual_seed(int(key))
        normal = torch.randn((4, 3), dtype=torch.float32, generator=generator)
    integers = np.array([4, 9], np.int64)
    singles = np.array([16, 25], np.float32)
    K = compose(
        stx.diag(array(integers), stx.positive_definite),
        stx.diag(array(singles), stx.positive_definite),
    )
    entries = (
        np.concatenate((integers, singles))
        if compose is stx.block_diag
        else np.kron(integers, singles)
    )
    expected = np.sqrt(entries).astype(np.float32)[:, None] * np.asarray(normal)
    answer = stx.results(stx.sample(K, key, num_samples=3), limits=stx.Limits(max_dense_entries=0))
    assert answer.ok and np.asarray(answer.value).dtype == np.float32
    np.testing.assert_allclose(answer.value, expected, rtol=1e-6)


def test_joint_samples_preserve_the_solve_and_factor_each_matrix_once():
    a = stx.dense(jnp.array([[3.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
    b = stx.dense(jnp.diag(jnp.array([4.0, 3.0, 2.0])), stx.positive_definite)
    diagonal = stx.diag(d, stx.positive_definite)
    triangular = stx.triangular(jnp.eye(n) + jnp.tril(u @ u.T, -1) / n)
    chol2, chol3 = ("cholesky", (2, 2)), ("cholesky", (3, 3))
    cases = (
        (stx.block_diag(a, b, a), 0, "apply_block_diagonal", [chol2, chol3]),
        (diagonal + stx.low_rank(u), 4, "woodbury", [chol2]),
        (triangular @ diagonal @ triangular.H, 0, "apply_product", []),
        (
            stx.kron(a, b) + 0.5 * stx.identity(n),
            9,
            "separate_",
            [("eigh", (2, 2)), ("eigh", (3, 3))],
        ),
    )
    for K, cap, solve_rule, factors in cases:
        solve = stx.solve(K, jnp.arange(1.0, K.shape[0] + 1))
        sample = stx.sample(K, jax.random.key(13), num_samples=3)
        limits = stx.Limits(max_dense_entries=cap)
        alone = stx.plan(solve, limits=limits)
        joint = stx.plan((solve, sample), limits=limits)
        solve_steps = joint.explain().split("\nsample(K)\n", 1)[0]
        assert solve_rule in solve_steps
        first, second = (project(p._program, p._program.results[:1]) for p in (alone, joint))
        assert first.work == second.work
        assert sorted(i.op for i in first.body) == sorted(i.op for i in second.body)
        factored = [
            (i.op, tuple(map(int, i.inputs[0].shape)))
            for i in joint._program.body
            if i.op in ("cholesky", "eigh", "lu", "svd")
        ]
        assert sorted(factored) == factors
        solution, draw = joint.results((solve, sample))
        assert solution.ok and draw.ok
        np.testing.assert_array_equal(solution.value, alone(solve))


def test_both_sample_derivatives_include_each_copy_of_a_shared_block():
    matrix = jnp.array([[2.0, 0.25], [0.25, 3.0]])
    direction = jnp.array([[0.4, -0.3], [-0.3, 0.6]])
    cotangent = jnp.arange(8.0).reshape(4, 2) / 7
    key = jax.random.key(23)

    def draw(matrix):
        block = stx.dense(matrix, stx.positive_definite)
        query = stx.sample(stx.block_diag(block, block), key, num_samples=2)
        return stx.compute(query, limits=stx.Limits(max_dense_entries=0))

    step = 1e-5
    difference = (draw(matrix + step * direction) - draw(matrix - step * direction)) / (2 * step)
    tangent = jax.jvp(draw, (matrix,), (direction,))[1]
    gradient = jax.grad(lambda m: jnp.vdot(cotangent, draw(m)))(matrix)
    np.testing.assert_allclose(tangent, difference, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(jnp.vdot(gradient, direction), jnp.vdot(cotangent, difference))


def test_a_low_rank_covariance_samples_in_its_range_without_forming():
    """A draw from N(0, U Uᴴ) is U y, so it lies in the range of U."""
    query = stx.sample(stx.low_rank(u), jax.random.key(2), num_samples=draws)
    assert "sample_congruent" in stx.explain(query, limits=stx.Limits(max_dense_entries=0))
    z = stx.compute(query, errors="raise", limits=stx.Limits(max_dense_entries=0))
    residual = z - u @ np.linalg.lstsq(u, z, rcond=None)[0]
    assert np.abs(residual).max() < 1e-10
    covariance_close(z, u @ u.T)


def test_a_rectangular_congruence_with_a_diagonal_middle():
    x = jnp.asarray(rng.standard_normal((n, 3)))
    m = jnp.asarray(rng.uniform(1, 2, 3))
    K = stx.dense(x) @ stx.diag(m, stx.positive_definite) @ stx.dense(x).H
    covariance_close(
        stx.compute(
            stx.sample(K, jax.random.key(3), num_samples=draws),
            errors="raise",
            limits=stx.Limits(max_dense_entries=0),
        ),
        x @ np.diag(m) @ x.T,
    )


def test_a_diagonal_plus_low_rank_samples_without_forming():
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    query = stx.sample(K, jax.random.key(4), num_samples=draws)
    text = stx.explain(query, limits=stx.Limits(max_dense_entries=0))
    assert "sample_sum" in text and "sample_congruent" in text
    covariance_close(
        stx.compute(query, errors="raise", limits=stx.Limits(max_dense_entries=0)),
        np.diag(d) + u @ u.T,
    )


def test_weights_scale_each_term_by_its_square_root():
    K = 2.0 * stx.diag(d, stx.positive_definite) + 0.5 * stx.low_rank(u)
    z = stx.compute(
        stx.sample(K, jax.random.key(5), num_samples=draws),
        errors="raise",
        limits=stx.Limits(max_dense_entries=0),
    )
    covariance_close(z, 2 * np.diag(d) + 0.5 * u @ u.T)


def test_a_damped_kronecker_product_samples_without_forming_it():
    a, b = random_spd(3, seed=rng), random_spd(2, seed=rng)
    K = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    K = K + 0.5 * stx.identity(6)
    z = stx.compute(
        stx.sample(K, jax.random.key(6), num_samples=draws),
        limits=stx.Limits(max_dense_entries=9),
        errors="raise",
    )
    covariance_close(z, np.kron(a, b) + 0.5 * np.eye(6))


def test_real_terms_use_one_draw_per_split_key_in_term_order():
    entries = jnp.array([1, 4, 9], dtype=jnp.int64)
    factor = jnp.array([[2.0], [0.5], [-1.0]], dtype=jnp.float32)
    key = jax.random.key(15)
    K = 2 * stx.diag(entries, stx.positive_definite) + 0.25 * stx.low_rank(factor)
    query = stx.sample(K, key, num_samples=4)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert sum(i.op == "normal" for i in plan._program.body) == 2
    assert sum(i.op == "split_key" for i in plan._program.body) == 1
    first, second = jax.random.split(key)
    diagonal = jnp.sqrt(entries)[:, None] * jax.random.normal(first, (3, 4), dtype=jnp.float64)
    low_rank = factor @ jax.random.normal(second, (1, 4), dtype=jnp.float32)
    expected = np.sqrt(2.0) * diagonal.astype(jnp.float32) + 0.5 * low_rank
    answer = plan.results(query)
    assert answer.ok and answer.value.dtype == jnp.float32
    np.testing.assert_allclose(answer.value, expected, rtol=2e-6)


def test_derivatives_through_two_subsamples_of_the_same_diagonal_values():
    basis = stx.dense(jnp.arange(8.0).reshape(4, 2) / 4)
    d = jnp.array([0.6, 1.8])
    direction = jnp.array([0.4, -0.6])
    key = jax.random.key(8)
    seed = jnp.arange(12.0).reshape(4, 3) / 9

    def draw(d):
        middle = stx.diag(d, stx.positive_definite)
        diagonal = stx.diag(jnp.tile(d, 2), stx.positive_definite)
        covariance = diagonal + 0.25 * (basis @ middle @ basis.H)
        return stx.compute(
            stx.sample(covariance, key, num_samples=3), limits=stx.Limits(max_dense_entries=0)
        )

    step = 1e-5
    difference = (draw(d + step * direction) - draw(d - step * direction)) / (2 * step)
    tangent = jax.jvp(draw, (d,), (direction,))[1]
    gradient = jax.grad(lambda d: jnp.vdot(seed, draw(d)))(d)
    np.testing.assert_allclose(tangent, difference, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(jnp.vdot(gradient, direction), jnp.vdot(seed, difference), rtol=1e-7)


def test_the_same_key_gives_the_same_draws():
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    first = stx.compute(
        stx.sample(K, jax.random.key(7)), errors="raise", limits=stx.Limits(max_dense_entries=0)
    )
    second = stx.compute(
        stx.sample(K, jax.random.key(7)), errors="raise", limits=stx.Limits(max_dense_entries=0)
    )
    assert first.shape == (n,) and np.array_equal(first, second)
    assert not np.array_equal(
        first,
        stx.compute(
            stx.sample(K, jax.random.key(8)), errors="raise", limits=stx.Limits(max_dense_entries=0)
        ),
    )


def test_a_negative_or_unknown_weight_is_not_sampled_as_a_sum():
    """A weight whose sign is not known from structure gives no square root, so the
    sum rule does not apply, and under form=0 nothing else does."""
    for K in (
        stx.diag(d, stx.positive_definite) - 0.1 * stx.low_rank(u),
        stx.diag(d, stx.positive_definite) + jnp.asarray(0.1) * stx.low_rank(u),
    ):
        with pytest.raises(stx.PlanningError):
            stx.plan(stx.sample(K, jax.random.key(9)), limits=stx.Limits(max_dense_entries=0))


def test_solves_keep_their_own_plan():
    """Adding sample rules does not change how the same operator is solved."""
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    text = stx.explain(stx.solve(K, d), limits=stx.Limits(max_dense_entries=4))
    assert "woodbury" in text and "sample" not in text


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivative_in_the_low_rank_factor(mode):
    """The draws are fixed by the key, so the sample is smooth in U; its derivative
    agrees with a central difference taken with the same key."""
    key = jax.random.key(10)
    v = jnp.asarray(rng.standard_normal((n, r)))
    w = jnp.asarray(rng.standard_normal(n))

    def draw(u):
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
        return stx.compute(stx.sample(K, key), limits=stx.Limits(max_dense_entries=0))

    step = 1e-6
    difference = (draw(u + step * v) - draw(u - step * v)) / (2 * step)
    if mode == "forward":
        tangent = jax.jvp(draw, (u,), (v,))[1]
        np.testing.assert_allclose(tangent, difference, rtol=1e-6, atol=1e-8)
    else:
        gradient = jax.grad(lambda u: jnp.vdot(w, draw(u)))(u)
        np.testing.assert_allclose(jnp.vdot(gradient, v), jnp.vdot(w, difference), rtol=1e-6)


def test_a_false_promise_on_a_term_is_reported():
    K = stx.diag(-d, stx.positive_definite) + stx.low_rank(u)
    answer = stx.results(stx.sample(K, jax.random.key(11)), limits=stx.Limits(max_dense_entries=0))
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value).all()


@pytest.mark.parametrize("kind", ["mapped_direct_sum", "congruence"])
def test_a_bad_block_or_congruence_middle_invalidates_all_draws(kind):
    middle = stx.diag(jnp.array([2.0, -1.0]), stx.positive_definite)
    if kind == "mapped_direct_sum":
        K = stx.block_diag(stx.identity(1), middle)
    else:
        x = stx.dense(jnp.array([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]))
        K = x @ middle @ x.H
    query = stx.sample(K, jax.random.key(14), num_samples=4)
    answer = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    assert answer.status == stx.Status.VIOLATED and answer.value.shape == (3, 4)
    assert np.isnan(answer.value).all()


@pytest.fixture(params=["jax", "torch"])
def sample_backend(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        return torch.as_tensor, torch.tensor(23)
    return jnp.asarray, jax.random.key(23)


@pytest.mark.parametrize("updated", [False, True], ids=["diagonal", "sum"])
def test_an_infinite_diagonal_entry_violates_the_covariance_promise(sample_backend, updated):
    array, key = sample_backend
    diagonal = stx.diag(array(np.array([np.inf])), stx.positive_definite)
    covariance = diagonal + stx.low_rank(array(np.ones((1, 1)))) if updated else diagonal
    query = stx.sample(covariance, key)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert ("K.terms[0]" if updated else "K", stx.positive_definite) in plan.verified
    result = plan.results(query)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.parametrize("operation", ["congruence", "sum"])
def test_complex_samples_remain_circular_with_a_real_subcovariance(sample_backend, operation):
    array, key = sample_backend
    if operation == "congruence":
        x = stx.dense(array(np.array([[1j]])))
        covariance = x @ stx.diag(array(np.ones(1)), stx.positive_definite) @ x.H
        expected = np.eye(1)
    else:
        covariance = stx.diag(array(np.ones(2)), stx.positive_definite) + stx.low_rank(
            array(np.array([[0j], [1j]]))
        )
        expected = np.diag([1.0, 2.0])

    z = np.asarray(
        stx.compute(
            stx.sample(covariance, key, num_samples=draws),
            errors="raise",
            limits=stx.Limits(max_dense_entries=0),
        )
    )
    tolerance = 6 * np.max(expected) / np.sqrt(draws)
    np.testing.assert_allclose(z @ z.conj().T / draws, expected, atol=tolerance)
    np.testing.assert_allclose(z @ z.T / draws, 0, atol=tolerance)
    for part in (z.real, z.imag):
        np.testing.assert_allclose(part.var(axis=1), np.diag(expected) / 2, atol=tolerance)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("count", [None, 4])
def test_torch_weighted_sample_matches_the_two_seeded_draws(dtype, count):
    torch = pytest.importorskip("torch")
    from structax import kernels

    dtype = getattr(torch, dtype)
    diagonal = torch.tensor([1.0, 2.25, 4.0], dtype=dtype)
    factor = torch.tensor([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]], dtype=dtype)
    if dtype.is_complex:
        factor = factor + 1j * factor.flip((0,))
    key = torch.tensor(17)
    covariance = 4.0 * stx.diag(diagonal, stx.positive_definite) + 0.25 * stx.low_rank(factor)
    z = stx.compute(
        stx.sample(covariance, key, num_samples=count),
        errors="raise",
        limits=stx.Limits(max_dense_entries=0),
    )

    left_key, right_key = kernels.split_key(key, count=2)
    columns = () if count is None else (count,)

    def normal(rows, seed):
        generator = torch.Generator().manual_seed(int(seed))
        return torch.randn((rows, *columns), dtype=dtype, generator=generator)

    scale = diagonal.real.sqrt() if count is None else diagonal.real.sqrt()[:, None]
    expected = 2 * scale * normal(3, left_key) + 0.5 * (factor @ normal(2, right_key))
    torch.testing.assert_close(z, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.torch
def test_torch_diagonal_plus_low_rank():
    torch = pytest.importorskip("torch")
    K = stx.diag(torch.tensor(np.asarray(d)), stx.positive_definite) + stx.low_rank(
        torch.tensor(np.asarray(u))
    )
    key = torch.tensor(12)
    first = stx.results(
        stx.sample(K, key, num_samples=draws), limits=stx.Limits(max_dense_entries=0)
    )
    assert first.ok
    second = stx.compute(
        stx.sample(K, key, num_samples=draws), limits=stx.Limits(max_dense_entries=0)
    )
    assert torch.equal(first.value, second)
    covariance_close(first.value.numpy(), np.diag(d) + u @ u.T)
