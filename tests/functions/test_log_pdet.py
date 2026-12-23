"""Fixed-rank log pseudo-determinants of a covariance, read from its factor."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, assert_ok_value, to_host_array

import structax as stx
from structax import Status
from structax.api import experimental


def count_svd(plan):
    return sum(instruction.op == "svd" for instruction in plan._program.body)


def factor_of_rank(rows, columns, rank, *, values=None, complex_=False, seed=3):
    """A factor with the given active singular values, and zeros for the rest."""
    rng = np.random.default_rng(seed)
    values = np.linspace(2.0, 1.0, rank) if values is None else np.asarray(values, float)

    def basis(size):
        x = rng.normal(size=(size, rank))
        return np.linalg.qr(x + 1j * rng.normal(size=x.shape) if complex_ else x)[0]

    return (basis(rows) * values) @ basis(columns).conj().T


def reference(factor, rank):
    values = np.linalg.svd(factor, compute_uv=False)[:rank]
    return 2 * np.sum(np.log(values))


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("shape,rank", [((6, 2), 2), ((6, 4), 2), ((3, 5), 3), ((5, 5), 1)])
def test_value_of_full_and_redundant_factors(backend, shape, rank, complex_):
    b = factor_of_rank(*shape, rank, complex_=complex_)
    answer = stx.results(stx.linalg.log_pdet(stx.dense(backend.array(b)), rank=rank))
    assert_ok_value(answer, reference(b, rank), rtol=1e-12, atol=1e-12)
    eigenvalues = np.linalg.eigvalsh(b @ b.conj().T)[-rank:]
    assert_ok_value(answer, np.sum(np.log(eigenvalues)), rtol=1e-10, atol=1e-10)


def test_value_does_not_square_the_condition_number(backend):
    """The Gram matrix of this factor has condition number 1e24 and loses the rank."""
    values = np.array([1.0, 1e-6, 1e-12])
    b = factor_of_rank(8, 3, 3, values=values)
    answer = stx.results(stx.linalg.log_pdet(stx.dense(backend.array(b)), rank=3))
    assert_ok_value(answer, 2 * np.sum(np.log(values)), rtol=1e-5, atol=0)


def test_pseudoinverse_and_log_pdet_share_one_thin_svd():
    with stx.use_backend("numpy"):
        b = np.eye(17, 3) * np.array([2.0, 2.0, 0.0])
        v = np.arange(17.0)
        factor = stx.dense(b)
        query = {
            "volume": stx.linalg.log_pdet(factor, rank=2),
            "fit": stx.pinv(factor, rank=2) @ v,
            "outside": stx.linalg.null_space(factor.H, rank=2) @ v,
        }
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=b.size))
        assert count_svd(plan) == 1
        answer = plan(query)
        np.testing.assert_allclose(answer["volume"], 4 * np.log(2))
        np.testing.assert_allclose(answer["fit"], np.linalg.pinv(b) @ v)
        np.testing.assert_allclose(answer["outside"], v - b @ np.linalg.pinv(b) @ v)
        # The count detects a second factorization, as two separate plans need.
        other = stx.dense(b.copy())
        apart = stx.linalg.log_pdet(factor, rank=2), stx.pinv(other, rank=2) @ v
        assert count_svd(stx.plan(apart)) == 2


def test_structured_factors_keep_their_structure(backend):
    left, right = factor_of_rank(4, 2, 2, seed=1), factor_of_rank(3, 3, 2, seed=2)
    kron = stx.kron(stx.dense(backend.array(left)), stx.dense(backend.array(right)))
    limits = stx.Limits(max_dense_entries=9)
    answer = stx.results(stx.linalg.log_pdet(kron, rank=4), limits=limits)
    assert_ok_value(answer, reference(np.kron(left, right), 4), rtol=1e-11, atol=1e-11)
    entries = np.array([3.0, 0.0, -2.0, 1e-200])
    diagonal = stx.diag(backend.array(entries))
    answer = stx.results(
        stx.linalg.log_pdet(diagonal, rank=3), limits=stx.Limits(max_dense_entries=0)
    )
    assert answer.status == Status.UNRESOLVED
    assert stx.results(stx.linalg.log_pdet(diagonal, rank=2)).status == Status.VIOLATED


@pytest.mark.parametrize(
    "case,status",
    [
        ("rank drop", {Status.UNRESOLVED, Status.VIOLATED}),
        ("zero", {Status.VIOLATED}),
        ("hidden rank", {Status.VIOLATED}),
        ("tiny active value", {Status.UNRESOLVED}),
        ("nan", {Status.UNRESOLVED}),
        ("inf", {Status.UNRESOLVED}),
    ],
)
def test_failures_mask_values_and_derivatives(autodiff_backend, case, status):
    b = factor_of_rank(5, 3, 2)
    rank = 2
    if case == "rank drop":
        b = factor_of_rank(5, 3, 1)
    elif case == "zero":
        b = np.zeros((5, 3))
    elif case == "hidden rank":
        rank = 1
    elif case == "tiny active value":
        b = factor_of_rank(5, 3, 2, values=[1.0, 1e-17])
    else:
        b[1, 2] = float(case)
    array = autodiff_backend.array(b)
    answer = stx.results(stx.linalg.log_pdet(stx.dense(array), rank=rank))
    assert int(answer.status) in {int(code) for code in status}
    assert np.isnan(to_host_array(answer.value))

    def value(x):
        return stx.compute(stx.linalg.log_pdet(stx.dense(x), rank=rank))

    if autodiff_backend.name == "jax":
        gradient = jax.grad(value)(array)
        tangent = jax.jvp(value, (array,), (jnp.ones_like(array),))[1]
    else:
        import torch

        gradient = torch.func.grad(value)(array)
        tangent = torch.func.jvp(value, (array,), (torch.ones_like(array),))[1]
    assert np.isnan(to_host_array(gradient)).all()
    assert np.isnan(to_host_array(tangent)).all()


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("shape,rank", [((6, 3), 3), ((6, 4), 3), ((3, 5), 3)])
def test_derivative_with_repeated_active_values(autodiff_backend, shape, rank, complex_):
    """2 Re tr(B⁺ dB) needs no gap between singular values and no inverse Gram matrix."""
    b = factor_of_rank(*shape, rank, values=[2.0, 2.0, 2.0], complex_=complex_)
    rng = np.random.default_rng(8)
    # Both one-sided changes keep the rank of B.
    change = rng.normal(size=(shape[0],) * 2) @ b + b @ rng.normal(size=(shape[1],) * 2)
    inverse = np.linalg.pinv(b, rcond=1e-10)
    exact = 2 * np.trace(inverse @ change).real
    start, direction = autodiff_backend.array(b), autodiff_backend.array(change)

    def value(x):
        return stx.compute(stx.linalg.log_pdet(stx.dense(x), rank=rank), errors="nan")

    if autodiff_backend.name == "jax":
        gradient = jax.jit(jax.grad(value))(start)
        tangent = jax.jvp(value, (start,), (direction,))[1]
        expected = 2 * inverse.T
    else:
        import torch

        gradient = torch.func.grad(value)(start)
        tangent = torch.func.jvp(value, (start,), (direction,))[1]
        expected = 2 * inverse.conj().T
    assert_close(gradient, expected, rtol=0, atol=1e-11)
    assert_close(tangent, exact, rtol=1e-11, atol=0)
    step = 1e-5
    finite = reference(b + step * change, rank) - reference(b - step * change, rank)
    np.testing.assert_allclose(finite / (2 * step), exact, rtol=1e-7)


def test_derivative_through_a_structured_factor():
    def value(scales):
        b = stx.dense(jnp.asarray(factor_of_rank(6, 3, 3))) @ stx.diag(scales)
        return stx.compute(stx.linalg.log_pdet(b, rank=3))

    scales = jnp.array([0.5, 2.0, 2.0])
    # log pdet(B D²Bᴴ) adds 2 Σ log dᵢ for an invertible column scale D.
    np.testing.assert_allclose(jax.grad(value)(scales), 2 / scales, rtol=1e-12)


def test_batched_factors_fail_independently():
    good, bad = factor_of_rank(5, 3, 2), factor_of_rank(5, 3, 1)
    batch = jnp.stack([jnp.asarray(good), jnp.asarray(bad)])
    answer = jax.vmap(lambda x: stx.results(stx.linalg.log_pdet(stx.dense(x), rank=2)))(batch)
    assert int(answer.status[0]) == Status.OK and int(answer.status[1]) != Status.OK
    np.testing.assert_allclose(answer.value[0], reference(good, 2), rtol=1e-12)
    assert np.isnan(answer.value[1])


def test_rank_is_a_static_integer_within_the_factor():
    with stx.use_backend("numpy"):
        factor = stx.dense(np.eye(4, 3))
        for rank in (0, -1, True, 4, 1.0):
            with pytest.raises(ValueError, match="rank"):
                stx.linalg.log_pdet(factor, rank=rank)
        with pytest.raises(TypeError):
            stx.linalg.log_pdet(np.eye(4, 3), rank=3)


def test_experimental_name_is_the_public_query():
    assert experimental.log_pdet is stx.linalg.log_pdet
