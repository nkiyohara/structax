"""Stored blocks keep their promises and transformations through a mapped plan."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close

import structax as stx

LIMITS = stx.Limits(max_dense_entries=0)


def blocks():
    a = jnp.arange(12.0).reshape(3, 2, 2) / 8
    return a @ a.mT + 2 * jnp.eye(2)


def test_batched_queries_and_block_verification():
    matrices = blocks()
    a = stx.structures.mapped_direct_sum(
        lambda matrix: stx.dense(matrix, stx.positive_definite), matrices
    )
    rhs = jnp.arange(6.0)
    key = jax.random.key(2)

    def queries(matrices):
        a = stx.structures.mapped_direct_sum(
            lambda matrix: stx.dense(matrix, stx.positive_definite), matrices
        )
        return (
            stx.solve(a, rhs),
            stx.logdet(a),
            stx.diagonal(a),
            stx.sample(a, key, num_samples=2),
        )

    plan = stx.plan(queries(matrices), limits=LIMITS)
    results = jax.jit(lambda m: plan.results(queries(m)))(matrices)
    assert all(result.ok for result in results)
    assert_close(
        results[0].value,
        jnp.linalg.solve(matrices, rhs.reshape(3, 2, 1)).ravel(),
        rtol=1e-11,
        atol=1e-11,
    )
    assert_close(results[1].value, jnp.linalg.slogdet(matrices)[1].sum(), rtol=1e-11, atol=1e-11)
    assert_close(
        results[2].value, jnp.diagonal(matrices, axis1=1, axis2=2).ravel(), rtol=1e-11, atol=1e-11
    )
    assert results[3].value.shape == (6, 2)
    assert_close(results[3].value, plan(queries(matrices))[3], rtol=1e-11, atol=1e-11)
    assert stx.positive_definite in a.bind_block().properties
    assert any(prop == stx.positive_definite for _, prop in plan.verified)
    for block in range(3):
        invalid = matrices.at[block].set(jnp.diag(jnp.array([1.0, -1.0])))
        answer = plan.results(queries(invalid))
        for result in (answer[0], answer[1], answer[3]):
            assert result.status == stx.Status.VIOLATED
            assert jnp.isnan(result.value).all()


def test_batched_differentials():
    matrices = blocks()
    direction = jnp.ones_like(matrices) / 7
    rhs = jnp.arange(6.0)

    def actual(matrices):
        a = stx.structures.mapped_direct_sum(
            lambda matrix: stx.dense(matrix, stx.positive_definite), matrices
        )
        x, logdet = stx.compute((stx.solve(a, rhs), stx.logdet(a)), limits=LIMITS)
        return jnp.sum(x**2) + logdet

    def expected(matrices):
        x = jnp.linalg.solve(matrices, rhs.reshape(3, 2, 1))
        return jnp.sum(x**2) + jnp.linalg.slogdet(matrices)[1].sum()

    assert_close(
        jax.jit(jax.grad(actual))(matrices), jax.grad(expected)(matrices), rtol=1e-11, atol=1e-11
    )
    assert_close(
        jax.jvp(actual, (matrices,), (direction,))[1],
        jax.jvp(expected, (matrices,), (direction,))[1],
        rtol=1e-11,
        atol=1e-11,
    )

    def sample(matrices):
        return stx.compute(
            stx.sample(
                stx.structures.mapped_direct_sum(
                    lambda matrix: stx.dense(matrix, stx.positive_definite), matrices
                ),
                jax.random.key(8),
            ),
            limits=LIMITS,
        )

    tangent = jax.jvp(sample, (matrices,), (direction,))[1]
    epsilon = 1e-5
    np.testing.assert_allclose(
        tangent,
        (sample(matrices + epsilon * direction) - sample(matrices - epsilon * direction))
        / (2 * epsilon),
        rtol=1e-7,
        atol=1e-8,
    )


def test_rectangular_and_indefinite_blocks():
    matrices = jnp.arange(12.0).reshape(2, 2, 3)
    a = stx.structures.mapped_direct_sum(stx.dense, matrices)
    assert a.shape == (4, 6)
    rhs = jnp.arange(6.0)
    answer = stx.results(a @ rhs, limits=LIMITS)
    assert answer.ok
    assert_close(
        answer.value,
        jnp.einsum("bij,bj->bi", matrices, rhs.reshape(2, 3)).ravel(),
        rtol=1e-11,
        atol=1e-11,
    )
    assert_close(
        stx.compute(stx.diagonal(a), limits=LIMITS),
        jnp.diag(a.matvec(jnp.eye(6))),
        rtol=1e-11,
        atol=1e-11,
    )
    with pytest.raises(ValueError, match="square"):
        stx.solve(a, jnp.ones(4))
    indefinite = jnp.array([[[1.0, 2.0], [2.0, 1.0]], [[2.0, 3.0], [1.0, -1.0]]])
    a = stx.structures.mapped_direct_sum(stx.dense, indefinite)
    results = stx.results((stx.solve(a, jnp.ones(4)), stx.slogdet(a)), limits=LIMITS)
    assert all(result.ok for result in results)
    assert_close(
        results[0].value,
        jnp.linalg.solve(indefinite, jnp.ones((2, 2, 1))).ravel(),
        rtol=1e-11,
        atol=1e-11,
    )
    signs, logs = jnp.linalg.slogdet(indefinite)
    assert_close(results[1].value, (signs.prod(), logs.sum()), rtol=1e-11, atol=1e-11)


def test_batched_validation():
    for array in (np.ones((3, 3)), np.ones((2, 3, 3, 3))):
        with pytest.raises(ValueError, match="rank 2"):
            stx.structures.mapped_direct_sum(stx.dense, array)
    with pytest.raises(ValueError, match="nonempty leading axis"):
        stx.structures.mapped_direct_sum(stx.dense, np.empty((0, 2, 2)))


@pytest.mark.torch
def test_batched_torch_grad():
    torch = pytest.importorskip("torch")
    matrices = torch.tensor(np.asarray(blocks()), requires_grad=True)
    with stx.use_backend("torch"):
        answer = stx.results(
            stx.logdet(
                stx.structures.mapped_direct_sum(
                    lambda matrix: stx.dense(matrix, stx.positive_definite), matrices
                )
            ),
            limits=LIMITS,
        )
    assert answer.ok
    answer.value.backward()
    assert_close(matrices.grad, torch.linalg.inv(matrices.detach()).mT, rtol=1e-11, atol=1e-11)
