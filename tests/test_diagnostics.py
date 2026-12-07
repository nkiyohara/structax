"""Concrete structure suggestions never create operator promises."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import circulant, toeplitz

import structax as sx


def test_diagonal_properties_suggestions_and_display():
    report = sx.diagnose_structure(np.diag([2.0, 3.0, 5.0]))
    assert report.shape == (3, 3) and report.dtype == np.dtype("float64")
    assert report.symmetric and report.hermitian and report.positive_definite
    assert report.is_diagonal and report.is_triangular == "lower"
    assert not report.is_toeplitz and not report.is_circulant and not report.unitary
    assert (report.lower_bandwidth, report.upper_bandwidth) == (0, 0)
    assert report.density == 1 / 3
    assert report.suggestions[0] == "sx.diag(..., sx.positive_definite)"
    assert "density=33.3%" in repr(report)
    assert "check before promising" in str(report)
    assert "sx.dense(..., sx.positive_definite)" in str(report)


def test_tridiagonal_toeplitz_and_banded_spd():
    matrix = toeplitz([3.0, -1.0, 0.0, 0.0, 0.0])
    report = sx.diagnose_structure(matrix)
    assert report.is_toeplitz and not report.is_circulant
    assert report.positive_definite and report.is_triangular is None
    assert (report.lower_bandwidth, report.upper_bandwidth) == (1, 1)
    assert "sx.toeplitz(..., sx.positive_definite)" in report.suggestions
    assert "sx.banded(..., ..., sx.positive_definite)" in report.suggestions
    matrix[2, 2] = 4
    banded = sx.diagnose_structure(matrix)
    assert banded.positive_definite and not banded.is_toeplitz


@pytest.mark.parametrize("column", [[1.0, 2.0, 3.0], [1j, 2.0, 3 - 1j]])
def test_circulant_real_and_complex(column):
    report = sx.diagnose_structure(circulant(column))
    assert report.is_circulant and report.is_toeplitz
    assert report.suggestions[0] == "sx.circulant(...)"


def test_triangular_sparse_and_general_dense():
    lower = np.tril(np.arange(1.0, 17.0).reshape(4, 4))
    for matrix, side in ((lower, "lower"), (lower.T, "upper")):
        report = sx.diagnose_structure(matrix)
        assert report.is_triangular == side and report.positive_definite is None
        assert f"sx.triangular(..., lower={side == 'lower'})" in report.suggestions
    sparse = np.zeros((10, 10))
    sparse[2, 8], sparse[9, 1] = 2, -3
    report = sx.diagnose_structure(sparse)
    assert report.density == 0.02
    assert any("sx.static_sparse(" in snippet for snippet in report.suggestions)
    assert (report.lower_bandwidth, report.upper_bandwidth) == (8, 6)
    general = sx.diagnose_structure(np.array([[1.0, 2, 4], [3, 5, 7]]))
    assert not general.symmetric and not general.hermitian and not general.unitary
    assert general.positive_definite is None and not general.is_toeplitz
    assert general.suggestions == ("sx.dense(...)",)


def test_unitary_and_complex_hermitian_indefinite():
    matrix = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    report = sx.diagnose_structure(matrix)
    assert report.unitary and report.symmetric and not report.hermitian
    assert report.positive_definite is None
    assert "sx.dense(..., sx.unitary)" in report.suggestions
    report = sx.diagnose_structure(np.array([[1, 2j], [-2j, -1]]))
    assert report.hermitian and not report.symmetric
    assert report.positive_definite is False
    assert "sx.dense(..., sx.hermitian)" in report.suggestions


def test_tolerance_scale_empty_and_large_matrices():
    matrix = np.array([[2.0, 1e-10], [0, 3.0]])
    assert sx.diagnose_structure(matrix).is_diagonal
    assert not sx.diagnose_structure(matrix, rtol=0).is_diagonal
    assert sx.diagnose_structure(matrix * 1e-100).is_diagonal
    empty = sx.diagnose_structure(np.zeros((0, 3)))
    assert empty.density == 0 and empty.positive_definite is None
    assert sx.diagnose_structure(np.eye(513)).positive_definite is None


def test_jax_and_torch_arrays_are_concrete_and_not_modified():
    array = jnp.diag(jnp.array([2.0, 3.0]))
    assert sx.diagnose_structure(array).positive_definite
    torch = pytest.importorskip("torch")
    array = torch.tensor([[2.0, 1j], [-1j, 3.0]], requires_grad=True)
    before = array.detach().clone()
    assert sx.diagnose_structure(array.conj()).positive_definite
    torch.testing.assert_close(array, before)


def test_invalid_inputs_and_tracers_fail_clearly():
    with pytest.raises(TypeError, match="concrete array"):
        jax.jit(lambda x: sx.diagnose_structure(x).density)(jnp.eye(2))
    for matrix in (np.ones(3), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="two-dimensional"):
            sx.diagnose_structure(matrix)
    with pytest.raises(TypeError, match="numeric"):
        sx.diagnose_structure(np.array([["x"]]))
    with pytest.raises(ValueError, match="finite entries"):
        sx.diagnose_structure(np.array([[np.nan]]))
    for tolerance in (-1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="rtol"):
            sx.diagnose_structure(np.eye(2), rtol=tolerance)
