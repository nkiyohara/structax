"""Resolution of complex diagonals before reciprocals and roots."""

import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx


@pytest.mark.parametrize("kind", ["shift", "entries", "tensor"])
def test_imaginary_dominant_diagonal(backend, kind):
    values = np.array([1.0, 2.0])
    shift = 1 + 8j
    axis = stx.diag(backend.array(values))
    if kind == "tensor":
        op = stx.kron_sum(axis, axis) - shift * stx.identity(4)
        values = np.add.outer(values, values).ravel()
    elif kind == "entries":
        op = stx.diag(backend.array(values - 8j)) - stx.identity(2)
    else:
        op = axis - backend.array(shift) * stx.identity(2)
    rhs = np.arange(1.0, len(values) + 1)
    inverse = 1 / (values - shift)
    solution, trace = stx.results((stx.solve(op, backend.array(rhs)), stx.trace(stx.inv(op))))
    assert_ok_value(solution, rhs * inverse, rtol=1e-12, atol=1e-14)
    assert_ok_value(trace, inverse.sum(), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("phase", [1.0, 1j, 1 + 1j])
def test_diagonal_lost_digits(backend, phase):
    def term(x):
        return stx.diag(backend.array(np.full(2, phase * x)))

    total = term(3) + term(2.0**54) - term(2.0**54)
    result = stx.results(stx.trace(stx.inv(total)))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(np.asarray(result.value))


@pytest.mark.parametrize("kind", ["weight", "product", "tensor"])
def test_complex_product_lost_digit(backend, kind):
    # 4097² needs one more bit than float32. Its rounded square cancels exactly.
    axis = stx.diag(backend.array(np.full(2, 4097j, dtype=np.complex64)))
    if kind == "weight":
        product = -4097j * axis
    elif kind == "product":
        product = axis.H @ axis
    else:
        product = stx.kron(axis.H, axis)
    rounded = stx.diag(backend.array(np.full(product.shape[0], 4097**2 - 1.0, dtype=np.float64)))
    op = stx.assume(product - rounded, stx.positive_semidefinite)
    result = stx.results(stx.diagonal(stx.linalg.sqrtm(op)), limits=stx.Limits(max_dense_entries=4))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(np.asarray(result.value)).all()
