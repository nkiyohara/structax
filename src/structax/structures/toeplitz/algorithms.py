"""Coordinate transformations, exact innovations, and explicit FFT embeddings.

Default sampling uses an O(n²) innovations recurrence, without forming an n by n
root. A circulant embedding is an explicit method: its spectrum is checked at
runtime and an indefinite embedding returns VIOLATED, without selecting a different
algorithm from the values. Inverse samples use the adjoint whitening root; cropping
an inverse embedding would give the wrong covariance.
"""

from math import prod
from typing import Literal

from ... import kernels as k
from ...backends import register_kinds
from ...kernels.toeplitz import toeplitz_grid_precondition
from ...operators import Toeplitz
from ...properties import hermitian, implied, positive_definite, positive_semidefinite, symmetric
from .operators import BCCB, BTTB, BlockCirculant, BlockToeplitz


def toeplitz_coordinates(a: Toeplitz):
    """The full first column and row in the operator's orientation."""
    column = k.pad(k.astype(a.column, dtype=a.dtype), after=a.n - a.column.shape[0])
    row = (
        k.conj(column)
        if a.row is None
        else k.pad(k.astype(a.row, dtype=a.dtype), after=a.n - a.row.shape[0])
    )
    row = k.concatenate((column[:1], row[1:]))
    if a.orientation in ("transpose", "adjoint"):
        column, row = row, column
    if a.orientation in ("conjugate", "adjoint"):
        column, row = k.conj(column), k.conj(row)
    return column, row


def from_spectrum(values, a, *, dtype=None):
    """Recover a periodic kernel from unnormalized frequency blocks."""
    for axis in range(len(a.grid)):
        values = k.fft(values, axis=axis, inverse=True)
    values = values / int(prod(a.grid)) ** 0.5
    if (a.dtype if dtype is None else dtype).kind != "c":
        values = k.real(values)
    if isinstance(a, BlockCirculant):
        return BlockCirculant(values)
    return BCCB(k.reshape(values, shape=a.grid))


def bccb_preconditioner(a: BTTB | BlockToeplitz, *, kind: Literal["chan", "strang"] = "chan"):
    """Return the Chan (nearest in Frobenius norm) or Strang BCCB approximation.

    Pass the result as ``CG(preconditioner=...)``, ``MINRES(preconditioner=...)``
    or ``GMRES(preconditioner=...)``. Chan averaging preserves PD promises;
    Strang truncation does not. Even-grid Strang ties are averaged to preserve
    Hermitian symmetry.
    """
    if not isinstance(a, (BTTB, BlockToeplitz)):
        raise TypeError("BCCB preconditioning needs a BTTB or BlockToeplitz operator")
    if a.shape[0] != a.shape[1]:
        raise ValueError("a preconditioner requires square blocks")
    if kind not in ("chan", "strang"):
        raise ValueError("kind must be 'chan' or 'strang'")
    values = toeplitz_grid_precondition(a.coordinates(), grid=a.grid, method=kind)
    preserved = (
        (hermitian, symmetric, positive_definite, positive_semidefinite)
        if kind == "chan"
        else (hermitian, symmetric)
    )
    properties = implied(a.properties).intersection(preserved)
    if isinstance(a, BlockToeplitz):
        return BlockCirculant(values, orientation=a.orientation, properties=properties)
    return BCCB(k.reshape(values, shape=a.grid), orientation=a.orientation, properties=properties)


register_kinds()
