"""Diagonal axes of a Kronecker sum with three or more axes become mapped blocks."""

from functools import reduce
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.families.kronecker.kron_block import kron_diagonal_to_mapped_direct_sum

PD = stx.positive_definite
RULE = kron_diagonal_to_mapped_direct_sum

# A third of the default search budget. An unbounded expansion exhausts any budget.
BUDGET = 3_500


def axis_matrices(rng, pattern):
    """One matrix per letter: D is diagonal and M is full."""
    parts = []
    for letter, n in zip(pattern, (2, 3, 4, 2)[: len(pattern)], strict=True):
        if letter == "D":
            parts.append(np.diag(rng.uniform(1, 2, n)))
        else:
            entries = rng.normal(size=(n, n))
            parts.append(entries @ entries.T / n + np.eye(n))
    return parts


def operator_of(pattern, parts):
    return stx.kron(
        *(
            stx.diag(jnp.diagonal(part), PD) if letter == "D" else stx.dense(part, PD)
            for letter, part in zip(pattern, parts, strict=True)
        )
    )


@pytest.mark.parametrize("pattern", ["DMM", "MDM", "MMD", "DMD", "MDDM", "DMDM"])
def test_diagonal_axes_move_to_the_front_of_mapped_blocks(pattern):
    rng = np.random.default_rng(21)
    parts, others = axis_matrices(rng, pattern), axis_matrices(rng, pattern)
    size = prod(len(part) for part in parts)
    noise, rhs = rng.uniform(0.5, 1, size), rng.normal(size=size)
    operator = (
        operator_of(pattern, parts) + 0.5 * operator_of(pattern, others) + stx.diag(noise, PD)
    )
    matrix = reduce(np.kron, parts) + 0.5 * reduce(np.kron, others) + np.diag(noise)
    block = prod(len(part) for letter, part in zip(pattern, parts, strict=True) if letter == "M")
    # The limit admits one block and refuses a matrix of twice its side.
    limits = stx.Limits(max_dense_entries=block**2, search_budget=BUDGET)
    queries = (
        stx.solve(operator, rhs),
        stx.logdet(operator),
        stx.diagonal(stx.inv(operator)),
    )
    inverse = np.linalg.inv(matrix)
    references = (inverse @ rhs, np.linalg.slogdet(matrix)[1], np.diag(inverse))
    for query, reference in zip(queries, references, strict=True):
        plan = stx.plan(query, limits=limits)
        assert RULE in plan.rules_used
        np.testing.assert_allclose(plan(query), reference, rtol=1e-11, atol=1e-13)


def test_three_axis_blocks_differentiate_and_keep_complex_entries():
    rng = np.random.default_rng(22)
    first, _, last = axis_matrices(rng, "MDM")
    last = last + 0.2j * (np.triu(np.ones((4, 4)), 1) - np.tril(np.ones((4, 4)), -1))
    middle, noise = rng.uniform(1, 2, 3), rng.uniform(0.5, 1, 24)
    limits = stx.Limits(max_dense_entries=64)

    def value(a, d, e):
        product = stx.kron(stx.dense(a, PD), stx.diag(d, PD), stx.dense(last, PD))
        return stx.compute(stx.logdet(product + stx.diag(e, PD)), limits=limits)

    def reference(a, d, e):
        matrix = jnp.kron(jnp.kron(a, jnp.diag(d)), last) + jnp.diag(e)
        return jnp.linalg.slogdet(matrix)[1]

    arguments = first, middle, noise
    np.testing.assert_allclose(value(*arguments), reference(*arguments), rtol=1e-12)
    for actual, expected in zip(
        jax.grad(value, (0, 1, 2))(*arguments),
        jax.grad(reference, (0, 1, 2))(*arguments),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_an_indefinite_block_violates_the_promise_on_three_axes():
    rng = np.random.default_rng(23)
    bad = np.diag([-2.0, 1.0, 3.0, 4.0])
    product = stx.kron(stx.dense(axis_matrices(rng, "M")[0]), stx.diag(np.ones(3)), stx.dense(bad))
    operator = stx.assume(product + stx.diag(np.full(24, 0.25)), PD)
    query = stx.logdet(operator)
    limits = stx.Limits(max_dense_entries=64)
    assert RULE in stx.plan(query, limits=limits).rules_used
    result = stx.results(query, limits=limits)
    assert result.status == stx.Status.VIOLATED and np.isnan(result.value)


def test_a_sum_without_a_common_diagonal_axis_has_no_blocks():
    """Each term has a diagonal axis, but not the same one."""
    rng = np.random.default_rng(24)
    first, second = axis_matrices(rng, "DMM"), axis_matrices(rng, "MDM")
    operator = operator_of("DMM", first) + operator_of("MDM", second) + stx.diag(np.ones(24), PD)
    query = stx.solve(operator, np.ones(24))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=24**2))
    assert RULE not in plan.rules_used
    matrix = reduce(np.kron, first) + reduce(np.kron, second) + np.eye(24)
    np.testing.assert_allclose(plan(query), np.linalg.solve(matrix, np.ones(24)), rtol=1e-12)
