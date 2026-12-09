"""Shared spectral basis operations, phase conventions, and accuracy checks."""

from functools import reduce
from operator import and_
from typing import Literal

from ... import checks, kernels
from ...ir import ask
from ...operators import Dense, Identity, Orthonormal, Triangular
from ...properties import Property
from ...queries import apply
from ...rules import shapes
from ...rules.closure import as_original

_positive_metric = Property("positive_metric")
End = Literal["largest", "smallest"]
_GOLUB = "Golub & Van Loan, Matrix Computations, 4th ed."
_KRYLOV_SCHUR = "G. W. Stewart, SIAM J. Matrix Anal. Appl. 23 (2001), pp. 601–614"


def _form(shape):
    return lambda a: (shapes.Request(a, shape),)


def _adjoint(a):
    return a.conj().T


def _action(a, vectors):
    return ask(apply(a, vectors))


def _columns(a, order):
    return kernels.gather(a.T, order).T


def _nonzero(x):
    return kernels.where(kernels.eq(x, 0), 1, x)


def _finite(*arrays):
    return reduce(and_, (kernels.all(kernels.isfinite(array)) for array in arrays))


def _normalize(x):
    exponent, length = checks.scaled_length(x)
    return kernels.ldexp(x, -exponent) / _nonzero(length)


def matrix_array(a, dtype):
    """Materialize an operator in the requested dtype, using stored entries when available."""
    if isinstance(a, (Dense, Orthonormal)):
        return as_original(a.oriented(a.matrix), dtype)
    if isinstance(a, Triangular):
        return as_original(a.entries(), dtype)
    eye = kernels.eye(n=a.shape[1], dtype=dtype)
    return eye if isinstance(a, Identity) else as_original(_action(a, eye), dtype)


def _real_fourier_columns(vectors):
    n = vectors.shape[1]
    frequency = kernels.arange(vectors, n=n)
    edge = kernels.where(kernels.eq(frequency, 0), True, kernels.eq(2 * frequency, int(n)))
    real = kernels.where(2 * frequency > int(n), vectors.imag, vectors.real)
    root_two = kernels.sqrt(kernels.constant(value=2, dtype=real.dtype))
    return real * kernels.where(edge, 1, root_two)


def _orthonormal(vectors):
    if not int(vectors.shape[1]):
        return _finite(vectors)
    gram = _adjoint(vectors) @ vectors
    error = gram - kernels.eye(n=gram.shape[0], dtype=gram.dtype)
    return kernels.all(kernels.abs(error) <= checks.tolerance(vectors.shape[0], vectors.dtype))


def _rounding(a, dtype):
    return checks.tolerance(max(a.shape, key=int), dtype, c=32)


def _accurate(a, images, vectors, targets, rtol):
    if not int(vectors.shape[1]):
        return _finite(images)
    error = checks.backward_error(images, vectors, targets, a.norm_bound())
    return kernels.all(error <= rtol)


def _phase_pivot(vectors):
    # The first entry at least half as large as the largest fixes a stable phase.
    # This avoids switching pivots whenever two large entries exchange order.
    magnitude = kernels.abs(vectors)
    threshold = kernels.max(magnitude, axis=0) / 2
    n = vectors.shape[0]
    rows = kernels.arange(vectors, n=n)[:, None]
    first = -kernels.max(kernels.where(magnitude >= threshold, -rows, -int(n)), axis=0)
    pivot = kernels.eq(rows, first)
    return pivot, magnitude, threshold


def _at_pivot(vectors, pivot):
    return kernels.sum(kernels.where(pivot, vectors, 0), axis=0)


def _phase(vectors):
    if not int(vectors.shape[1]):
        return kernels.ones((0,), dtype=vectors.dtype, like=vectors)
    pivot, _, _ = _phase_pivot(vectors)
    entries = _at_pivot(vectors, pivot)
    return entries.conj() / _nonzero(kernels.abs(entries))


def _algebraic_order(values, count, which):
    order = kernels.argsort(values)
    if count is None:
        return order
    return (kernels.flip(order) if which == "largest" else order)[:count]
