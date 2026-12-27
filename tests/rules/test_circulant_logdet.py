"""Real spectra of positive circulant expressions after FFT roundoff."""

import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx


def _logdet(backend, column, kind):
    c = stx.circulant(backend.array(column))
    if kind == "tensor":
        op = stx.kron_sum(c, c)
    elif kind == "sum":
        op = 2 * c + 3 * c
    else:
        op = c @ c
    return stx.results(stx.logdet(stx.assume(op, stx.positive_definite)))


@pytest.mark.parametrize("kind,n", [("sum", 24), ("product", 24), ("tensor", 24), ("tensor", 32)])
def test_roundoff_in_circulant_spectrum(backend, kind, n):
    column = np.zeros(n)
    column[0], column[1], column[-1] = 2.5, -0.5, -0.5
    values = 2.5 - np.cos(2 * np.pi * np.arange(n) / n)
    if kind == "tensor":
        values = np.add.outer(values, values)
    elif kind == "sum":
        values = 5 * values
    else:
        values = values**2
    assert_ok_value(_logdet(backend, column, kind), np.log(values).sum(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["sum", "product", "tensor"])
def test_skew_circulant(backend, kind):
    column = np.zeros(24)
    column[0], column[1], column[-1] = 2.5, -0.5, -0.499
    result = _logdet(backend, column, kind)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


def test_indefinite_circulant(backend):
    column = np.zeros(24)
    column[0], column[1], column[-1] = 0.75, -0.5, -0.5
    result = _logdet(backend, column, "sum")
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))
