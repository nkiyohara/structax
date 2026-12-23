"""A stored status follows the operator through planning, tensor algebra and AD."""

import jax
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.operators import Guarded, guard_operator


@pytest.mark.parametrize("code", [stx.Status.OK, stx.Status.VIOLATED, stx.Status.UNRESOLVED])
def test_guarded_queries_share_the_original_structure_and_status(backend, code):
    base = stx.diag(backend.array([2.0, 3.0]), stx.positive_definite)
    status = backend.array(np.int32(code))
    checked = guard_operator(base, status, origin="test")
    assert isinstance(checked, Guarded)
    assert checked.operator is base
    assert checked.stored_statuses[0] is status
    assert checked.shape == base.shape and checked.dtype == base.dtype
    assert checked.properties == base.properties

    rhs = backend.array([4.0, 6.0])
    key = backend.key(7)
    limits = stx.Limits(max_dense_entries=0)

    def queries(op):
        return (
            stx.apply(op, rhs),
            stx.solve(op, rhs),
            stx.apply(stx.inv(op), rhs),
            stx.logdet(op),
            stx.trace(op),
            stx.diagonal(op),
            stx.sample(op, key),
            stx.eigvals(op),
        )

    answers = stx.results(queries(checked), limits=limits)
    if code == stx.Status.OK:
        expected = stx.compute(queries(base), limits=limits)
        for answer, value in zip(answers, expected, strict=True):
            assert np.all(to_host_array(answer.ok))
            assert_close(answer.value, value, atol=1e-12, rtol=1e-12)
        assert_close(stx.to_dense(checked), np.diag([2.0, 3.0]), atol=0, rtol=0)
    else:
        for answer in answers:
            assert np.all(to_host_array(answer.status) == int(code))
            assert np.isnan(to_host_array(answer.value)).all()
        with pytest.raises(stx.NumericalError) as exc:
            stx.to_dense(checked)
        assert exc.value.status == code


@pytest.mark.parametrize("code", [stx.Status.OK, stx.Status.VIOLATED])
def test_guarded_orientations_and_tensor_network(backend, code):
    matrix = np.array([[1 + 2j, 3j, 4], [2 - 1j, 0, 7j]])
    base = stx.dense(backend.array(matrix))
    checked = guard_operator(base, backend.array(np.int32(code)))
    for view, expected in (
        (checked.T, matrix.T),
        (checked.H, matrix.conj().T),
        (checked.conj(), matrix.conj()),
        (stx.tensor_ops.TensorNetwork.from_array(checked), matrix),
    ):
        assert view.shape == expected.shape
        answer = stx.results(stx.linalg.dense_entries(view), limits=stx.Limits(max_dense_entries=6))
        assert np.all(to_host_array(answer.status) == int(code))
        if code == stx.Status.OK:
            assert_close(answer.value, expected, atol=0, rtol=0)
        else:
            assert np.isnan(to_host_array(answer.value)).all()


def test_cancellation_preserves_a_guard_on_an_operator_with_no_arrays():
    with stx.use_backend("numpy"):
        checked = guard_operator(stx.identity(3), np.int32(stx.Status.UNRESOLVED))
        zero = checked - checked
        result = stx.results(stx.apply(zero, np.ones(3)), verify_residuals=False)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


def test_guarded_capabilities_follow_the_wrapped_structure():
    from structax.families.block_banded import block_banded
    from structax.operators.capabilities import (
        is_directly_solvable,
        principal_slice,
        stored_frobenius_parts,
        supports,
    )

    band = np.ones((3, 1, 1))
    with stx.use_backend("numpy"):
        checked = guard_operator(block_banded((band,), (0,)), stx.Status.OK)
        assert supports(checked, principal_slice)
        (entries,) = stored_frobenius_parts(checked)
        np.testing.assert_array_equal(entries, band)

        diagonal = guard_operator(stx.diag(np.ones(3)), stx.Status.OK)
        assert is_directly_solvable(diagonal)
        assert not supports(diagonal, principal_slice)


def test_randomized_approximation_carries_a_guard_after_discarding_input_storage():
    from structax.randomized import randomized_svd_operator

    with stx.use_backend("numpy"):
        base = stx.diag(np.array([2.0, 3.0, 4.0]))
        checked = guard_operator(base, np.int32(stx.Status.VIOLATED))
        approximation = randomized_svd_operator(checked, 1, key=np.int64(2), oversampling=1)
        answer = stx.results(stx.apply(approximation, np.ones(3)))
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value).all()


def test_guarded_tensor_preserves_its_input_axes():
    matrix = np.arange(24.0).reshape(4, 2, 3)
    vector = np.arange(6.0).reshape(2, 3)
    with stx.use_backend("numpy"):
        tensor = stx.einsum("ijk->i|jk", matrix)
        checked = guard_operator(tensor, stx.Status.OK)
        assert checked.signature == tensor.signature
        answer = stx.results(stx.apply(checked, vector))
    assert np.all(answer.ok)
    np.testing.assert_allclose(answer.value, matrix.reshape(4, 6) @ vector.ravel())


def test_guarded_spectrum_inherits_structurally_inferred_properties(backend):
    # The real diagonal implies Hermitian even without a declared property.
    entries = backend.array([3.0, -2.0])
    checked = guard_operator(stx.diag(entries), backend.array(np.int32(0)))
    answer = stx.results(stx.eigvals(checked), limits=stx.Limits(max_dense_entries=0))
    assert np.all(to_host_array(answer.ok)) and answer.value.dtype == entries.dtype
    assert_close(answer.value, [-2.0, 3.0], atol=0, rtol=0)


def test_guarded_spectrum_derivatives_reuse_the_eigenvectors():
    import jax.numpy as jnp

    def largest_eigenvalue(off_diagonal, code):
        matrix = jnp.array([[2.0, off_diagonal], [off_diagonal, 3.0]])
        checked = guard_operator(stx.dense(matrix, stx.hermitian), code)
        return stx.compute(stx.eigvals(checked), limits=stx.Limits(max_dense_entries=4))[-1]

    point = jnp.array(0.5)
    expected = 1 / np.sqrt(2)
    for code in (stx.Status.OK, stx.Status.VIOLATED):

        def value(x):
            return largest_eigenvalue(x, jnp.int32(code))

        grad = jax.grad(value)(point)
        _, tangent = jax.jvp(value, (point,), (jnp.ones_like(point),))
        if code == stx.Status.OK:
            np.testing.assert_allclose([grad, tangent], expected, rtol=1e-12)
        else:
            assert np.isnan(grad) and np.isnan(tangent)


@pytest.mark.parametrize("code", [stx.Status.OK, stx.Status.VIOLATED, stx.Status.UNRESOLVED])
def test_guarded_implicit_derivatives(autodiff_backend, code):
    backend = autodiff_backend
    diagonal = backend.array([2.0, 3.0])
    direction = backend.array([1.0, 1.0])
    rhs = backend.array([4.0, -9.0])
    status = backend.array(np.int32(code))

    def objective(entries):
        op = guard_operator(stx.diag(entries), status)
        return stx.compute(stx.solve(op, rhs), limits=stx.Limits(max_dense_entries=0)).sum()

    if backend.name == "jax":
        grad = jax.jit(jax.grad(objective))(diagonal)
        _, tangent = jax.jvp(objective, (diagonal,), (direction,))
    else:
        torch = pytest.importorskip("torch")

        grad = torch.func.grad(objective)(diagonal)
        _, tangent = torch.func.jvp(objective, (diagonal,), (direction,))

    if code == stx.Status.OK:
        assert_close(grad, [-1.0, 1.0], atol=1e-12, rtol=1e-12)
        assert_close(tangent, 0.0, atol=1e-12, rtol=1e-12)
    else:
        assert np.isnan(to_host_array(grad)).all()
        assert np.isnan(to_host_array(tangent))
