"""SciPy sparse formats become coordinate operators without forming a matrix."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx

sp = pytest.importorskip("scipy.sparse")
from_scipy = pytest.importorskip("structax.interop.scipy").from_scipy
to_scipy = pytest.importorskip("structax.interop.scipy").to_scipy


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "format_name",
    ["csr_matrix", "csc_matrix", "coo_matrix", "csr_array", "csc_array", "coo_array", "lil_matrix"],
)
def test_formats_keep_shape_dtype_and_action(monkeypatch, dtype, format_name):
    reference = np.array([[0, 2, 0], [-3, 0, 4]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        reference[1, 2] += 2j
    matrix = getattr(sp, format_name)(reference)

    def denied(*args, **kwargs):
        pytest.fail("The adapter formed a dense matrix")

    monkeypatch.setattr(matrix, "toarray", denied)
    monkeypatch.setattr(matrix, "todense", denied)
    with jax.enable_x64(True):
        operator = from_scipy(matrix)
        assert operator.shape == matrix.shape
        assert operator.dtype == matrix.dtype
        assert isinstance(operator.values, jax.Array)
        rhs = jnp.array([2, -1], dtype=dtype)
        answer = sx.compute(operator.H @ rhs, limits=sx.Limits(form=0))
        assert answer.ok
        np.testing.assert_allclose(answer.value, reference.conj().T @ rhs)


def test_duplicate_coordinates_and_promises():
    matrix = sp.coo_array(([1.0, 3.0, 5.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    with jax.enable_x64(True):
        operator = from_scipy(matrix, sx.symmetric, sx.positive_definite)
        assert operator.properties == {sx.symmetric, sx.positive_definite}
        assert operator.values.size == matrix.nnz == 3
        assert not matrix.has_canonical_format
        answer = sx.compute(sx.diagonal(operator), limits=sx.Limits(form=0))
        assert answer.ok
        np.testing.assert_array_equal(answer.value, [4.0, 5.0])


@pytest.mark.parametrize("shape", [(3, 4), (0, 3), (3, 0)])
def test_empty_coordinates(shape):
    operator = from_scipy(sp.csr_array(shape, dtype=np.float32))
    assert operator.shape == shape
    assert operator.values.size == 0
    answer = sx.compute(operator @ jnp.ones(shape[1], dtype=jnp.float32), limits=sx.Limits(form=0))
    assert answer.ok
    np.testing.assert_array_equal(answer.value, np.zeros(shape[0]))


def test_explicit_converter_selects_torch_and_preserves_precision():
    torch = pytest.importorskip("torch")
    matrix = sp.csc_matrix([[1 + 2j, 0], [0, 3 - 1j]])
    with jax.enable_x64(False):
        operator = from_scipy(matrix, asarray=torch.as_tensor)
        answer = sx.compute(operator @ torch.ones(2, dtype=torch.complex128))
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex128))


def test_invalid_input_and_jax_narrowing():
    with pytest.raises(TypeError, match="SciPy sparse matrix or array"):
        from_scipy(np.eye(2))
    with pytest.raises(ValueError, match="two-dimensional"):
        from_scipy(sp.coo_array(np.zeros(3)))
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="Enable JAX x64"):
            from_scipy(sp.eye(2, dtype=np.complex128))
        wide = sp.coo_array((np.ones(1, np.float32), ([0], [2**31])), shape=(1, 2**31 + 1))
        with pytest.raises(ValueError, match="Enable JAX x64"):
            from_scipy(wide)


@pytest.mark.parametrize("static_pattern", [False, True])
@pytest.mark.parametrize("format", ["coo", "csr", "csc"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_export_round_trip_without_dense_conversion(
    monkeypatch, static_pattern, format, orientation
):
    source = sp.coo_array(
        (np.array([2 + 1j, -1j, 3 - 2j], np.complex64), ([1, 1, 0], [2, 2, 1])), shape=(2, 3)
    )
    operator = from_scipy(source, static_pattern=static_pattern)
    expected = source.toarray()
    if orientation in ("transpose", "adjoint"):
        operator, expected = operator.T, expected.T
    if orientation in ("adjoint", "conjugate"):
        operator, expected = operator.T.H, expected.conj()

    def denied(*args, **kwargs):
        pytest.fail("Sparse export must not form a dense matrix")

    monkeypatch.setattr(sx, "to_dense", denied)
    exported = to_scipy(operator, format=format)
    assert isinstance(exported, getattr(sp, f"{format}_array"))
    assert exported.dtype == np.complex64 and exported.shape == expected.shape
    np.testing.assert_array_equal(exported.toarray(), expected)
    round_trip = from_scipy(exported, static_pattern=static_pattern)
    vector = jnp.arange(1.0, expected.shape[1] + 1, dtype=jnp.float32)
    answer = sx.compute(round_trip @ vector, limits=sx.Limits(form=0))
    np.testing.assert_array_equal(answer.unwrap(), expected @ vector)


@pytest.mark.parametrize("static_pattern", [False, True])
def test_export_empty_patterns_and_independent_storage(static_pattern):
    operator = from_scipy(sp.coo_array((2, 3), dtype=np.float32), static_pattern=static_pattern)
    assert to_scipy(operator).nnz == 0
    values = np.array([1.0, 2.0], dtype=np.float32)
    operator = from_scipy(sp.diags_array(values), asarray=np.asarray, static_pattern=static_pattern)
    exported = to_scipy(operator)
    exported.data[:] = 7
    np.testing.assert_array_equal(operator.values, values)


def test_export_rejects_nonsparse_and_unknown_format():
    with pytest.raises(TypeError, match="use sx.to_dense"):
        to_scipy(sx.dense(jnp.eye(2)))
    operator = from_scipy(sp.eye(2, dtype=np.float32))
    with pytest.raises(ValueError, match="format"):
        to_scipy(operator, format="lil")


def test_export_torch_values_with_gradients_and_conjugation():
    torch = pytest.importorskip("torch")
    values = torch.tensor([2 + 1j, 3 - 2j], dtype=torch.complex128, requires_grad=True)
    operator = sx.static_sparse(values.conj(), (0, 1), (1, 0), (2, 2)).H
    expected = np.array([[0, 3 - 2j], [2 + 1j, 0]])
    np.testing.assert_array_equal(to_scipy(operator).toarray(), expected)
