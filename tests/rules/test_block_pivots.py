"""Elimination never chooses structural zero pivots in an invertible block system."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.rules.rewrites import eliminate_block

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("zero_first", [False, True])
def test_structural_zero_block_is_not_a_pivot(zero_first):
    h = sx.diag(jnp.array([2.0, 3.0]), sx.positive_definite)
    a = sx.dense(jnp.array([[1.0, 0.5]]))
    operator = sx.block([[None, a], [a.H, h]]) if zero_first else sx.block([[h, a.H], [a, None]])
    query = sx.solve(operator, jnp.ones(3))
    plan = sx.plan(query, limits=sx.Limits(form=1))
    assert any(step.rule is eliminate_block for step in plan.rewrite_steps)
    answer = plan(query)
    assert answer.ok
    reference = (
        np.array([[0.0, 1.0, 0.5], [1.0, 2.0, 0.0], [0.5, 0.0, 3.0]])
        if zero_first
        else np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.5], [1.0, 0.5, 0.0]])
    )
    np.testing.assert_allclose(answer.value, np.linalg.solve(reference, np.ones(3)), atol=1e-12)


def test_unpromised_singular_block_leaves_full_factorization_available():
    h = sx.diag(jnp.array([0.0, 2.0]))
    a = sx.dense(jnp.array([[1.0, 0.0]]))
    operator = sx.block([[h, a.H], [a, None]])
    query = sx.solve(operator, jnp.array([0.0, 0.0, 1.0]))
    plan = sx.plan(query, limits=sx.Limits(form=9))
    assert not any(step.rule is eliminate_block for step in plan.rewrite_steps)
    answer = plan(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, [1.0, 0.0, 0.0], atol=1e-12)
