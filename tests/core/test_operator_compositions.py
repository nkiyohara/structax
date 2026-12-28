"""Bounded composition fuzzing against independently assembled dense matrices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag
from support.toeplitz import dense_grid

import structax as stx
from structax.families.block_banded import block_banded
from structax.families.semiseparable import BlockSemiseparable
from structax.families.toeplitz import block_circulant, block_toeplitz


@pytest.mark.parametrize("combine, reference", [(stx.kron, np.kron), (stx.block_diag, block_diag)])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.float32])
def test_weighted_compositions(combine, reference, dtype):
    # Keep the grammar small enough to exercise every branch on every CI shard.
    rng = np.random.default_rng(1729)
    entries = 3 * np.eye(2) + rng.normal(size=(2, 2)) / 4
    if dtype is np.complex128:
        entries = entries + 0.25j * rng.normal(size=(2, 2))
    entries = entries.astype(dtype)
    weight = np.array(rng.uniform(0.5, 2.0))
    if dtype is np.float32:
        # Force mixed precision at the composition boundary.
        other = entries.T.astype(np.float64)
    else:
        other = entries.T
    expected = weight * reference(entries, other)
    rhs = rng.normal(size=(len(expected), 2))
    with stx.use_backend("numpy"):
        x = stx.dense(entries)
        y = stx.dense(other) if dtype is np.float32 else x.T
        a = weight * combine(x, y)
        queries = (
            stx.apply(a, rhs),
            stx.solve(a, rhs),
            stx.diagonal(a),
            stx.trace(a),
            stx.slogdet(a),
        )
        if dtype is np.float32:
            # A narrow LU cannot generally satisfy a double precision residual check.
            if combine is stx.kron:
                narrow = stx.results(queries[1])
                np.testing.assert_array_equal(narrow.status, [stx.Status.UNRESOLVED] * 2)
                assert np.isnan(narrow.value).all()
            actual = stx.compute(queries, limits=stx.Limits(working_dtype="float64"))
        else:
            actual = stx.compute(queries)
    targets = (
        expected @ rhs,
        np.linalg.solve(expected, rhs),
        np.diag(expected),
        np.trace(expected),
        np.linalg.slogdet(expected),
    )
    for value, target in zip(actual, targets, strict=True):
        np.testing.assert_allclose(value, target, rtol=1e-12, atol=1e-12)
    assert actual[0].dtype == expected.dtype


def test_logdet_moves_the_conjugate_phase_inside_an_inverse():
    s = np.array([[3.0, 1.0], [1.0, 2.0]])
    with stx.use_backend("numpy"):
        # Store iS directly so the inverse cannot simplify a literal weight.
        query = stx.logdet(1j * stx.inv(stx.dense(1j * s)))
        value = stx.compute(query, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_allclose(value, -np.linalg.slogdet(s)[1], rtol=1e-12)


def test_nested_weighted_views_without_dense_formation():
    entries = np.array([[2.0, 0.5j], [1.0, 3.0]])
    weight = np.array(0.25 - 0.5j)
    with stx.use_backend("numpy"):
        x = stx.dense(entries)
        for outer, inner, outer_ref, inner_ref in (
            (stx.kron, stx.block_diag, np.kron, block_diag),
            (stx.block_diag, stx.kron, block_diag, np.kron),
        ):
            a = outer(weight * inner(x, x.T), x.H)
            dense = outer_ref(weight * inner_ref(entries, entries.T), entries.conj().T)
            rhs = np.arange(2 * len(dense), dtype=float).reshape(-1, 2)
            actual = stx.compute(stx.apply(a, rhs), limits=stx.Limits(max_dense_entries=0))
            np.testing.assert_allclose(actual, dense @ rhs, rtol=1e-12, atol=1e-12)


def test_rectangular_block_orientations():
    rng = np.random.default_rng(2718)
    lags = rng.normal(size=(3, 2, 1)) + 1j * rng.normal(size=(3, 2, 1))
    matrix = dense_grid(lags, (3,), True)
    with stx.use_backend("numpy"):
        x = block_circulant(lags)
        for a in (
            x,
            block_toeplitz(lags, row=lags),
            block_banded((lags,), (0,)),
            BlockSemiseparable(np.ones((3, 1)), np.ones((3, 1, 1)), lags, lags),
        ):
            assert a.oriented_block_shape == a.conj().oriented_block_shape == (2, 1)
            assert a.T.oriented_block_shape == a.H.oriented_block_shape == (1, 2)
            assert a.H.shape == (3, 6)
        weight = np.array(0.5 - 0.25j)
        a = weight * x.H + x.T
        dense = weight * matrix.conj().T + matrix.T
        rhs = rng.normal(size=(6, 2))
        product, diagonal, singular = stx.compute(
            (stx.apply(a, rhs), stx.diagonal(a), stx.svdvals(a))
        )
        np.testing.assert_allclose(product, dense @ rhs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(diagonal, np.diag(dense), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(singular, np.linalg.svdvals(dense), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("combine, reference", [(stx.kron, np.kron), (stx.block_diag, block_diag)])
def test_solve_derivatives_isolate_the_failed_rhs(combine, reference):
    with jax.enable_x64(), stx.use_backend("jax"):
        x = jnp.array([[3.0, -0.5], [0.25, 2.0]])
        good = jnp.arange(1.0, 5.0)
        rhs = jnp.stack((good, jnp.full_like(good, jnp.nan)), axis=1)
        leaf = stx.dense(x)
        operator = combine(leaf, leaf.T)
        matrix = reference(np.asarray(x), np.asarray(x.T))

        def solve(b):
            return stx.compute(stx.solve(operator, b))

        result = stx.results(stx.solve(operator, rhs))
        np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED])
        answer, tangent = jax.jvp(solve, (rhs,), (jnp.ones_like(rhs),))
        gradient = jax.grad(lambda b: solve(b)[:, 0].sum())(rhs)
        assert jnp.isnan(answer[:, 1]).all()
        np.testing.assert_allclose(answer[:, 0], np.linalg.solve(matrix, good), rtol=1e-12)
        np.testing.assert_allclose(tangent[:, 0], np.linalg.solve(matrix, np.ones(4)), rtol=1e-12)
        np.testing.assert_allclose(
            gradient[:, 0], np.linalg.solve(matrix.T, np.ones(4)), rtol=1e-12
        )
