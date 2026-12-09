"""Slice 3s-5: interchangeable producers of a diagonal form.

A diagonal form is defined by its entries, so any producer of it serves every consumer.
The planner then considers every square split of a product without pinning one
bracketing, and products of selection Grams plan in time close to linear in their
length.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

jax.config.update("jax_enable_x64", True)

n = 3


def chain(count, offset=0):
    """A product of `count` selection Grams RᵢᴴRᵢ and its diagonal, the product of the
    pick counts."""
    grams, expected = [], np.ones(n)
    for i in range(count):
        indices = (np.arange(4, dtype=np.int32) + i + offset) % n
        r = stx.select(indices, n)
        grams.append(r.H @ r)
        expected = expected * np.bincount(indices, minlength=n)
    return stx.product(*grams), expected


def candidates(plan):
    return sum(map(len, plan._graph.candidates.values()))


@pytest.mark.parametrize("count", [2, 5, 8])
def test_the_diagonal_of_a_product_of_grams(count):
    product, expected = chain(count)
    query = stx.diagonal(product)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, expected)


def test_a_damped_product_of_two_grams_is_solved_without_forming():
    product, expected = chain(2)
    b = jnp.arange(1.0, n + 1)
    x = stx.compute(
        stx.solve(stx.identity(n) + product, b), limits=stx.Limits(form=0), return_result=True
    )
    assert x.ok
    np.testing.assert_allclose(x.value, b / (1 + expected))


def test_planning_grows_at_most_cubically_in_the_number_of_factors():
    """Goals are the contiguous intervals of the product and candidates their splits,
    so doubling the length multiplies the candidates by at most about eight."""
    small = stx.plan(stx.diagonal(chain(6)[0]), limits=stx.Limits(form=0))
    large = stx.plan(stx.diagonal(chain(12)[0]), limits=stx.Limits(form=0))
    assert candidates(large) <= 10 * candidates(small)


def scatters(plan):
    return sum(step.op == "scatter_add" for step in plan._program.body)


def test_one_producer_serves_every_consumer():
    """A joint diagonal and solve of the same product contract each Gram once. The
    backward-error check applies the original product by its definition, which adds
    two scatters of its own."""
    product, expected = chain(2)
    b = jnp.ones(n)
    queries = stx.diagonal(product), stx.solve(stx.identity(n) + product, b)
    limits = stx.Limits(form=0)
    assert scatters(stx.plan(queries, limits=limits, check=False)) == 2
    plan = stx.plan(queries, limits=limits)
    assert scatters(plan) == 4
    diagonal, x = plan(queries, return_result=True)
    assert diagonal.ok and x.ok and x.diagnostics.backward_error < 1e-14
    np.testing.assert_array_equal(diagonal.value, expected)
    np.testing.assert_allclose(x.value, b / (1 + expected))


@pytest.mark.parametrize("orientation", ["H", "T"])
def test_orientation_and_complex_entries_survive_the_shared_form(orientation):
    indices = jnp.asarray([0, 2, 2, 1])
    R = stx.select(indices, n)
    weights = jnp.asarray([1 + 1j, 2 - 1j, 0.5j, 3.0], dtype=jnp.complex64)
    left = R.H if orientation == "H" else R.T
    weighted = left @ stx.diag(weights) @ R
    other = stx.select(jnp.asarray([1, 1, 0]), n)
    product = weighted @ (other.H @ other)
    expected = np.zeros(n, dtype=np.complex64)
    np.add.at(expected, np.asarray(indices), np.asarray(weights))
    expected *= np.bincount([1, 1, 0], minlength=n)
    if orientation == "H":
        product, expected = product.H, expected.conj()
    else:
        product = product.T
    b = jnp.asarray([1 - 1j, 2, -1], dtype=weights.dtype)
    queries = stx.diagonal(product), stx.solve(stx.identity(n) + product, b)
    diagonal, solve = stx.compute(queries, limits=stx.Limits(form=0), return_result=True)
    assert diagonal.ok and solve.ok
    assert diagonal.value.dtype == solve.value.dtype == weights.dtype
    np.testing.assert_allclose(diagonal.value, expected, rtol=1e-6)
    np.testing.assert_allclose(solve.value, b / (1 + expected), rtol=1e-6)


@pytest.mark.parametrize("check", [False, True])
def test_a_bad_index_in_one_factor_is_violated(check):
    def queries(first, second):
        r, s = stx.select(first, n), stx.select(second, n)
        product = (r.H @ r) @ (s.H @ s)
        return stx.diagonal(product), stx.solve(stx.identity(n) + product, jnp.ones(n))

    first, second = jnp.asarray([0, 1, 2]), jnp.asarray([1, 2, 1])
    valid = queries(first, second)
    plan = stx.plan(valid, limits=stx.Limits(form=0), check=check)
    for broken in (queries(first.at[0].set(-1), second), queries(first, second.at[0].set(n))):
        for answer in plan(broken, return_result=True):
            assert answer.status == stx.Status.VIOLATED
            assert np.isnan(answer.value).all()
    assert all(answer.ok for answer in plan(valid, return_result=True))


def test_dense_forms_are_unchanged():
    """The dense form already worked this way; it keeps its plans and limits."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((5, 5))
    K = stx.dense(a @ a.T + 5 * np.eye(5), stx.positive_definite)
    b = jnp.ones(5)
    queries = stx.solve(K, b), stx.logdet(K)
    plan = stx.plan(queries)
    assert sum(step.op == "cholesky" for step in plan._program.body) == 1
    entrywise = stx.hadamard(K, K)  # solved only by forming it
    with pytest.raises(stx.PlanningError):
        stx.plan(stx.solve(entrywise, b), limits=stx.Limits(form=24))
    assert stx.compute(stx.solve(entrywise, b), limits=stx.Limits(form=25), return_result=True).ok


@pytest.mark.slow
def test_a_product_of_twelve_grams_plans_quickly():
    """Close to the planning time before splits were offered: tens of milliseconds."""
    from time import perf_counter

    product, expected = chain(12)
    query = stx.diagonal(product)
    start = perf_counter()
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert perf_counter() - start < 0.5
    np.testing.assert_array_equal(plan(query), expected)
