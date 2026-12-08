"""Stored blocks keep their promises and transformations through a mapped plan."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

LIMITS = sx.Limits(form=0)


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def blocks():
    a = jnp.arange(12.0).reshape(3, 2, 2) / 8
    return a @ a.mT + 2 * jnp.eye(2)


def test_batched_queries_and_block_verification():
    matrices = blocks()
    a = sx.direct_sum(lambda matrix: sx.dense(matrix, sx.positive_definite), matrices)
    rhs = jnp.arange(6.0)
    key = jax.random.key(2)

    def queries(matrices):
        a = sx.direct_sum(lambda matrix: sx.dense(matrix, sx.positive_definite), matrices)
        return (sx.solve(a, rhs), sx.logdet(a), sx.diagonal(a), sx.sample(a, key, count=2))

    plan = sx.plan(queries(matrices), limits=LIMITS)
    results = jax.jit(lambda m: plan(queries(m)))(matrices)
    assert all(result.ok for result in results)
    close(results[0].value, jnp.linalg.solve(matrices, rhs.reshape(3, 2, 1)).ravel())
    close(results[1].value, jnp.linalg.slogdet(matrices)[1].sum())
    close(results[2].value, jnp.diagonal(matrices, axis1=1, axis2=2).ravel())
    assert results[3].value.shape == (6, 2)
    close(results[3].value, plan(queries(matrices))[3].value)
    assert sx.positive_definite in a.block().properties
    assert any(prop == sx.positive_definite for _, prop in plan.verified)
    for block in range(3):
        invalid = matrices.at[block].set(jnp.diag(jnp.array([1.0, -1.0])))
        answer = plan(queries(invalid))
        for result in (answer[0], answer[1], answer[3]):
            assert result.status == sx.Status.VIOLATED
            assert jnp.isnan(result.value).all()


def test_batched_differentials():
    matrices = blocks()
    direction = jnp.ones_like(matrices) / 7
    rhs = jnp.arange(6.0)

    def actual(matrices):
        a = sx.direct_sum(lambda matrix: sx.dense(matrix, sx.positive_definite), matrices)
        x, logdet = sx.compute((sx.solve(a, rhs), sx.logdet(a)), limits=LIMITS)
        return jnp.sum(x.value**2) + logdet.value

    def expected(matrices):
        x = jnp.linalg.solve(matrices, rhs.reshape(3, 2, 1))
        return jnp.sum(x**2) + jnp.linalg.slogdet(matrices)[1].sum()

    close(jax.jit(jax.grad(actual))(matrices), jax.grad(expected)(matrices))
    close(
        jax.jvp(actual, (matrices,), (direction,))[1],
        jax.jvp(expected, (matrices,), (direction,))[1],
    )

    def sample(matrices):
        return sx.compute(
            sx.sample(
                sx.direct_sum(lambda matrix: sx.dense(matrix, sx.positive_definite), matrices),
                jax.random.key(8),
            ),
            limits=LIMITS,
        ).value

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
    a = sx.direct_sum(sx.dense, matrices)
    assert a.shape == (4, 6)
    rhs = jnp.arange(6.0)
    answer = sx.compute(a @ rhs, limits=LIMITS)
    assert answer.ok
    close(answer.value, jnp.einsum("bij,bj->bi", matrices, rhs.reshape(2, 3)).ravel())
    close(sx.compute(sx.diagonal(a), limits=LIMITS).value, jnp.diag(a.matvec(jnp.eye(6))))
    with pytest.raises(ValueError, match="square"):
        sx.solve(a, jnp.ones(4))
    indefinite = jnp.array([[[1.0, 2.0], [2.0, 1.0]], [[2.0, 3.0], [1.0, -1.0]]])
    a = sx.direct_sum(sx.dense, indefinite)
    results = sx.compute((sx.solve(a, jnp.ones(4)), sx.slogdet(a)), limits=LIMITS)
    assert all(result.ok for result in results)
    close(results[0].value, jnp.linalg.solve(indefinite, jnp.ones((2, 2, 1))).ravel())
    signs, logs = jnp.linalg.slogdet(indefinite)
    close(results[1].value, (signs.prod(), logs.sum()))


def test_batched_validation():
    for array in (np.ones((3, 3)), np.ones((2, 3, 3, 3))):
        with pytest.raises(ValueError, match="rank 2"):
            sx.direct_sum(sx.dense, array)
    with pytest.raises(ValueError, match="nonempty leading axis"):
        sx.direct_sum(sx.dense, np.empty((0, 2, 2)))


def test_batched_torch_grad():
    torch = pytest.importorskip("torch")
    matrices = torch.tensor(np.asarray(blocks()), requires_grad=True)
    with sx.use_backend("torch"):
        answer = sx.compute(
            sx.logdet(
                sx.direct_sum(lambda matrix: sx.dense(matrix, sx.positive_definite), matrices)
            ),
            limits=LIMITS,
        )
    assert answer.ok
    answer.value.backward()
    close(matrices.grad, torch.linalg.inv(matrices.detach()).mT)
