"""Inverse products must resolve each projection before a diagonal or trace reduction."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops


def _matrix(dtype):
    t = np.sqrt(np.finfo(dtype).eps / 2)
    return np.array([[3, 1, 0, 0], [0, t, 1, 0], [1, 1 / 3, t, 0], [0, 0, 0, 1]], dtype)


def _band(matrix):
    offsets = (-2, -1, 0, 1)
    return stx.banded(tuple(matrix.diagonal(i) for i in offsets), offsets)


def _exact_inverse(matrix, *, rounded=False):
    # Eliminate on the original floating-point words. LAPACK also rounds away
    # the Schur complement correction stored(1/3) - 1/3 on this example.
    n = len(matrix)
    aug = np.array(
        [[Fraction(float(x)) for x in row] for row in np.hstack((matrix, np.eye(n)))],
        dtype=object,
    )
    if rounded:
        aug[2, 1] = Fraction(1, 3)
    for i in range(n):
        aug[i] /= aug[i, i]
        for j in range(n):
            if i != j:
                aug[j] -= aug[j, i] * aug[i]
    return aug[:, n:]


def _limits(stream):
    if stream:
        return stx.Limits(max_dense_entries=0)
    return stx.Limits(max_dense_entries=64, max_column_loops=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("kind", ["swap", "rotation", "sandwich", "band", "toeplitz", "scaled"])
def test_projected_inverse(dtype, stream, kind):
    matrix = _matrix(dtype)
    p = np.eye(4, dtype=dtype)[[1, 0, 2, 3]]
    if kind == "rotation":
        p[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    if kind in ("band", "toeplitz"):
        p = 2 * np.eye(4, dtype=dtype)
    scale = 3 if kind == "scaled" else 1

    def build(x):
        right = stx.dense(p)
        if kind == "band":
            right = stx.banded((p.diagonal(),), (0,))
        if kind == "toeplitz":
            right = stx.toeplitz(p[:, 0])
        product = stx.inv(scale * _band(x)) @ right
        return right.T @ product if kind == "sandwich" else product

    multiplier = np.array([[Fraction(float(x)) for x in row] for row in p])

    def reference(rounded):
        product = _exact_inverse(matrix, rounded=rounded) @ multiplier / scale
        return multiplier.T @ product if kind == "sandwich" else product

    exact, rounded = reference(False), reference(True)
    error = rounded - exact
    assert abs(error.trace()) > abs(exact.trace()) / 10
    assert max(abs(error.diagonal())) > max(abs(exact.diagonal())) / 10

    with stx.use_backend("numpy"):
        for query in (stx.diagonal, stx.trace):
            bad = query(build(matrix))
            plan = stx.plan(bad, limits=_limits(stream))
            if not stream:
                assert column_loops(plan._program) == 0
            result = plan.results(bad)
            assert int(result.status) == stx.Status.UNRESOLVED
            assert np.isnan(result.value).all()
            healthy = plan.results(query(build(np.eye(4, dtype=dtype))))
            expected = (p.T @ p if kind == "sandwich" else p) / scale
            assert healthy.ok
            np.testing.assert_allclose(
                healthy.value, np.diag(expected) if query is stx.diagonal else expected.trace()
            )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("stream", [True, False])
def test_adjoint_projection_and_offset(dtype, stream):
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(1j * _matrix(dtype))).H
        for offset in (-1, 0, 1):
            p = stx.dense(np.eye(4, dtype=dtype)[[1, 0, 2, 3]])
            result = stx.results(stx.diagonal(inverse @ p, offset), limits=_limits(stream))
            assert int(result.status) == stx.Status.UNRESOLVED
        h = stx.dense(np.array([[0, 0], [0, 0], [0, 0], [1, 1j]], dtype))
        for query, expected in ((stx.diagonal, [1j, 1j]), (stx.trace, 2j)):
            result = stx.results(query(h.H @ inverse @ h), limits=_limits(stream))
            assert result.ok
            np.testing.assert_allclose(result.value, expected)


@pytest.mark.parametrize("stream", [True, False])
def test_trace_cancellation(stream):
    with stx.use_backend("numpy"):
        a = stx.inv(stx.dense(np.eye(2)))
        for b in (np.diag([1e6, -1e6]), np.array([[0.0, 1.0], [-1.0, 0.0]])):
            result = stx.results(stx.trace(a @ stx.dense(b)), limits=_limits(stream))
            assert result.ok and result.value == 0


@pytest.mark.parametrize("stream", [True, False])
def test_nested_inverse_products(stream):
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(_matrix(np.float64)))
        p = stx.dense(np.eye(4)[[1, 0, 2, 3]])
        for a in (
            stx.block_diag(inverse, stx.identity(4)) @ stx.block_diag(p, p),
            stx.kron(inverse, stx.identity(2)) @ stx.kron(p, stx.identity(2)),
            (inverse + stx.identity(4)) @ p @ stx.diag(np.ones(4)),
        ):
            for query in (stx.diagonal, stx.trace):
                assert (
                    int(stx.results(query(a), limits=_limits(stream)).status)
                    == stx.Status.UNRESOLVED
                )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_compiled_recovery(dtype):
    with stx.use_backend("jax"):
        p = stx.dense(jnp.eye(4, dtype=dtype)[jnp.array([1, 0, 2, 3])])

        def evaluate(x):
            return stx.results(stx.trace(p.T @ stx.inv(_band(x)) @ p))

        good = jnp.eye(4, dtype=dtype)
        fallback = evaluate(good)

        def value(x):
            return stx.recover(evaluate(x), fallback).value

        @jax.jit
        def derivatives(x):
            return evaluate(x).status, jax.grad(value)(x), jax.jvp(value, (x,), (x,))[1]

        status, gradient, tangent = derivatives(jnp.asarray(_matrix(dtype)))
        assert int(status) == stx.Status.UNRESOLVED
        np.testing.assert_array_equal(gradient, np.zeros((4, 4)))
        assert tangent == 0
        status, gradient, tangent = derivatives(good)
        assert int(status) == stx.Status.OK
        np.testing.assert_array_equal(gradient, -np.eye(4))
        assert tangent == -4


@pytest.mark.torch
def test_torch_projection():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        p = stx.dense(torch.eye(4, dtype=torch.float64)[[1, 0, 2, 3]])
        inverse = stx.inv(_band(torch.tensor(_matrix(np.float64))))
        for query in (stx.diagonal, stx.trace):
            result = stx.results(query(p.H @ inverse @ p))
            assert int(result.status) == stx.Status.UNRESOLVED
            assert result.value.isnan().all()


@pytest.mark.parametrize("stream", [False, True])
def test_scaled_diagonal_and_trace_with_diagonal(stream):
    with stx.use_backend("numpy"):
        d = stx.diag(np.arange(1.0, 5.0))
        p = stx.dense(np.eye(4)[[1, 0, 2, 3]])
        bad = stx.inv(3 * _band(_matrix(np.float64)))
        healthy = stx.inv(3 * _band(np.eye(4)))
        for query in (stx.diagonal, stx.trace):
            failed = stx.results(query(d @ bad @ p), limits=_limits(stream))
            assert int(failed.status) == stx.Status.UNRESOLVED
            result = stx.results(query(healthy @ d), limits=_limits(stream))
            assert result.ok
            expected = np.arange(1.0, 5.0) / 3
            np.testing.assert_allclose(
                result.value, expected if query is stx.diagonal else expected.sum()
            )


def test_thin_sandwich_reuses_the_solve():
    with stx.use_backend("numpy"):
        h = stx.dense(np.eye(4)[:, -1:])
        inverse = stx.inv(stx.dense(_matrix(np.float64)))
        limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
        for query in (stx.diagonal, stx.trace):
            q = query(h.H @ inverse @ h)
            plan = stx.plan(q, limits=limits)
            ops = [instruction.op for instruction in plan._program.body]
            assert ops.count("lu") == 1
            assert ops.count("solve_triangular") == 2
            result = plan.results(q)
            assert result.ok
            np.testing.assert_allclose(result.value, 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stream", [True, False])
def test_partial_projection_cannot_hide_the_schur_correction(dtype, stream):
    matrix = _matrix(dtype)
    # The second column grows only as 1/sqrt(eps). Its third entry is
    # rounded to zero, even though the exact entry is of order one.
    assert abs(_exact_inverse(matrix)[2, 1]) > Fraction(1, 10)
    with stx.use_backend("numpy"):
        inverse = stx.inv(_band(matrix))
        second = stx.dense(np.eye(4, dtype=dtype)[:, 1:2])
        fourth = stx.dense(np.eye(4, dtype=dtype)[:, 3:])
        permutation = stx.dense(np.eye(4, dtype=dtype)[[1, 0, 2, 3]])
        for q in (
            stx.diagonal(inverse @ permutation, -2),
            stx.diagonal(inverse @ second, -2),
            stx.trace(second.H @ inverse @ second),
        ):
            assert int(stx.results(q, limits=_limits(stream)).status) == stx.Status.UNRESOLVED
        result = stx.results(stx.diagonal(inverse @ fourth, -3), limits=_limits(stream))
        assert result.ok
        np.testing.assert_array_equal(result.value, [1])


def test_covariance_inverse_diagonal_joint_cost():
    # Cholesky and one triangular solve cost 4n³/3. The reverse pass
    # can reuse that solve to form K⁻¹ once and do one matrix product.
    with stx.use_backend("numpy"):
        n = 32
        k = stx.dense(np.eye(n) + np.ones((n, n)), stx.positive_definite)
        plan = stx.plan(stx.diagonal(stx.inv(k)), optimize="joint")
        assert int(plan.joint_cost.forward.flops) < 2 * n**3
        assert int(plan.joint_cost.reverse.flops) < 6 * n**3
        assert [i.op for i in plan._program.body].count("solve_triangular") == 1
