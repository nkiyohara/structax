"""Elimination never chooses structural zero pivots in an invertible block system."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.rules.identities import eliminate_block

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("zero_first", [False, True])
def test_structural_zero_block_is_not_a_pivot(zero_first):
    h = stx.diag(jnp.array([2.0, 3.0]), stx.positive_definite)
    a = stx.dense(jnp.array([[1.0, 0.5]]))
    operator = stx.block([[None, a], [a.H, h]]) if zero_first else stx.block([[h, a.H], [a, None]])
    query = stx.solve(operator, jnp.ones(3))
    plan = stx.plan(query, limits=stx.Limits(form=1))
    assert any(step.rule is eliminate_block for step in plan.rewrite_steps)
    answer = plan(query, return_result=True)
    assert answer.ok
    reference = (
        np.array([[0.0, 1.0, 0.5], [1.0, 2.0, 0.0], [0.5, 0.0, 3.0]])
        if zero_first
        else np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.5], [1.0, 0.5, 0.0]])
    )
    np.testing.assert_allclose(answer.value, np.linalg.solve(reference, np.ones(3)), atol=1e-12)


def test_unpromised_singular_block_leaves_full_factorization_available():
    h = stx.diag(jnp.array([0.0, 2.0]))
    a = stx.dense(jnp.array([[1.0, 0.0]]))
    operator = stx.block([[h, a.H], [a, None]])
    query = stx.solve(operator, jnp.array([0.0, 0.0, 1.0]))
    plan = stx.plan(query, limits=stx.Limits(form=9))
    assert not any(step.rule is eliminate_block for step in plan.rewrite_steps)
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, [1.0, 0.0, 0.0], atol=1e-12)
