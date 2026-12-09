"""Spectra and log determinants of structured operator compositions."""

import numpy as np
import pytest

import structax as stx


@pytest.mark.parametrize("adjoint_first", [False, True], ids=["XXh", "XhX"])
def test_gram_spectrum_from_singular_values(adjoint_first):
    """The eigenvalues of X Xᴴ and Xᴴ X are the squared singular values, padded with zeros."""
    # Seed 31.
    column = np.array([[1.0], [2.0]])
    x = stx.dense(column.T if adjoint_first else column)
    gram = x.H @ x if adjoint_first else x @ x.H
    answer = stx.compute(stx.eigvals(gram), limits=stx.Limits(form=2), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, [0.0, 5.0])


def test_logdet_of_an_inverse():
    """For positive definite A, log det(A⁻¹) = −log det A."""
    # Seed 39.
    d = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
    answer = stx.compute(stx.logdet(stx.inv(d)), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, -np.log(6.0))


def test_spectrum_of_an_inverse():
    """The eigenvalues of A⁻¹ are the reciprocals of the eigenvalues of invertible A."""
    # Seed 39.
    d = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
    answer = stx.compute(stx.eigvals(stx.inv(d)), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, [1.0 / 3.0, 0.5])


def test_spectrum_of_a_direct_sum():
    """The spectrum of a direct sum of square blocks is the multiset union of their spectra."""
    # Seed 91.
    blocks = stx.block_diag(stx.diag(np.array([2.0]), stx.positive_definite), stx.identity(1))
    answer = stx.compute(stx.eigvals(blocks), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, [1.0, 2.0])


@pytest.mark.parametrize("sign", [1, -1], ids=["positive_factors", "negative_factors"])
def test_logdet_of_a_positive_definite_kronecker_product(sign):
    """For positive definite A ⊗ B, log det(A ⊗ B) = n log|det A| + m log|det B|."""
    # Seed 143. Only the product needs to be positive definite.
    column = np.array([3.0, 0.25, 0.125])
    a = stx.toeplitz(column, stx.positive_definite)
    b = stx.diag(sign * np.array([2.0, 4.0]))
    matrix = column[np.abs(np.arange(3)[:, None] - np.arange(3))]
    product = stx.assume(stx.kron(a if sign == 1 else -a, b), stx.positive_definite)
    answer = stx.compute(stx.logdet(product), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, 2 * np.linalg.slogdet(matrix)[1] + 3 * np.log(8.0))


@pytest.mark.parametrize("kind", ["toeplitz", "circulant"])
def test_weighted_sum_preserves_its_matrix_structure(kind):
    """A weighted sum of equal-order Toeplitz or circulant matrices adds their columns and
    rows. It is a choice the planner may take, not part of the normal form."""
    # Seed 382.
    first = np.array([2.0, 0.25 + 0.125j])
    second = np.array([3.0, -0.125 + 0.25j])
    column = first + 1.5 * second
    if kind == "toeplitz":
        a = stx.toeplitz(first, stx.positive_definite)
        b = stx.toeplitz(second, stx.positive_definite)
        operator = stx.assume(a + 1.5 * b, stx.positive_definite)
        upper = column[1].conj()
    else:
        operator = stx.circulant(first) + 1.5 * stx.circulant(second)
        upper = column[1]
    matrix = np.array([[column[0], upper], [column[1], column[0]]])
    rhs = np.array([1.0 + 1.0j, -2.0 + 0.25j])
    answer = stx.compute(stx.solve(operator, rhs), return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs))
