"""Kernels for transforms, banded matrices and Toeplitz matrices.

Costs that involve a logarithm use `Poly.log2`, so that a named size stays named inside
the logarithm: an FFT of length n costs about n log₂ n.
"""

from math import prod
from typing import Any

import numpy as np

from .cost import Poly
from .declare import inexact, kernel, real_inexact
from .library import Kernels

Array = Any


def _fft_flops(a: Array, *, axis: int = 0, **_: Any) -> Any:
    return prod(a.shape) * Poly.log2(a.shape[axis])


def _fourier_dtype(a):
    dtype = inexact(a)
    return "complex" if isinstance(dtype, str) else np.promote_types(dtype, np.complex64)


def _odd_extension(a, *, axis=0):
    shape = list(a.shape)
    shape[axis] = 2 * (shape[axis] + 1)
    return prod(shape), shape[axis]


def _dst_flops(a, *, axis=0):
    entries, length = _odd_extension(a, axis=axis)
    return entries * Poly.log2(length)


@kernel(result=lambda a, **_: (a.shape, _fourier_dtype(a)), flops=_fft_flops, kernel_class="fft")
def fft(a: Array, *, axis: int = 0, inverse: bool = False, exact: bool = False) -> Array:
    """Unitary DFT by default. For exact mode at m = 2ᵏ > 1, divide the forward sum
    by p = 2^ceil(k/2) and the inverse sum by m/p. The pair need not be adjoints.
    """


@kernel(
    result=lambda a, **_: (a.shape, inexact(a)),
    flops=_dst_flops,
    kernel_class="fft",
    memory=lambda a, **kwargs: prod(a.shape) + _odd_extension(a, **kwargs)[0],
)
def dst(a: Array, *, axis: int = 0) -> Array:
    """The orthogonal discrete sine transform (DST-I) along `axis`. It is its own
    inverse. It is computed by an FFT of the odd extension of length 2(n + 1)."""


@kernel(
    result=lambda bands, *, lower, upper: (
        ((lower + upper + lower + 1, bands.shape[1]), inexact(bands)),
        ((bands.shape[1],), "index"),
    ),
    flops=lambda bands, *, lower, upper: bands.shape[1] * (lower + 1) * (lower + upper + 1),
    depth=lambda a, **_: a.shape[-1],
    kind="factorization",
)
def banded_lu(bands: Array, *, lower: int, upper: int) -> tuple[Array, Array]:
    """LU with partial pivoting of a banded matrix.

    The input is in LAPACK general band storage, ab[upper + i − j, j] = A[i, j]. The
    result is LAPACK's gbtrf layout, ab[lower + upper + i − j, j], with the fill above
    the diagonal, and the zero-based pivot of each step. Golub & Van Loan, §4.3.
    """


@kernel(
    result=lambda factors, pivots, b, **_: (b.shape, inexact(factors, b)),
    depth=lambda factors, pivots, b, **_: factors.shape[1],
    kernel_class="trsm",
    flops=lambda factors, pivots, b, *, lower, upper, unit_upper=False, **_: (
        factors.shape[1]
        * (lower if unit_upper else 2 * lower + upper + 1)
        * (b.shape[1] if len(b.shape) > 1 else 1)
    ),
)
def banded_lu_solve(
    factors: Array,
    pivots: Array,
    b: Array,
    *,
    lower: int,
    upper: int,
    orientation: str = "plain",
    unit_upper: bool = False,
) -> Array:
    """Solve with the result of `banded_lu`, or with its transpose or adjoint.

    `unit_upper` takes U as the identity, so that only the eliminations and swaps act.
    """


@kernel(
    result=lambda bands, *, width: (bands.shape, inexact(bands)),
    flops=lambda bands, *, width: bands.shape[1] * (width + 1) ** 2,
    depth=lambda a, **_: a.shape[-1],
    kind="factorization",
)
def banded_cholesky(bands: Array, *, width: int) -> Array:
    """The lower Cholesky factor of a Hermitian positive definite band matrix, in lower
    band storage ab[d, j] = A[j + d, j] for both input and output. A matrix that is not
    positive definite gives NaN.

    A rounded factor L of A − σ I still proves a bound on the smallest eigenvalue of A. With
    ‖A − σ I − L Lᴴ‖₂ ≤ δ it is at least σ − δ, whatever L is
    (`Structax.ErrorBounds.Dyadic.shifted_coercive`). The largest absolute row sum of the
    defect bounds δ, with O(n width²) products on the stored bits
    (`Structax.ErrorBounds.Dyadic.defect_sound` and `defect_coercive`). One defect then
    encloses the error of every column of a solution
    (`Structax.ErrorBounds.Dyadic.band_sound`). The kernel itself checks none of this.

    For a complex matrix too, row sums bound the norm of a Hermitian defect
    (`Structax.ErrorBounds.ShiftedCholesky.hermitian_norm_le`), and A − (σ − δ) I is
    positive semidefinite (`Structax.ErrorBounds.ShiftedCholesky.shifted_posSemidef`). A
    lower bound on the eigenvalues of L Lᴴ raises σ − δ by as much
    (`Structax.ErrorBounds.ShiftedCholesky.tightened_coercive`). A singular or indefinite A
    never leaves a positive σ − δ (`Structax.ErrorBounds.ShiftedCholesky.margin_nonpos`). A
    positive one gives each column a single solution
    (`Structax.ErrorBounds.ShiftedCholesky.solvable`) and both sides of its error
    (`Structax.ErrorBounds.ShiftedCholesky.columns`). That error follows from the residual
    of A and not from the residual of A − σ I
    (`Structax.ErrorBounds.ShiftedCholesky.shifted_residual_alone`). A matrix stored with
    both sides equals the one read from its lower bands once the sides are compared
    (`Structax.ErrorBounds.ShiftedCholesky.stored_eq`), and the checks then enclose the
    backward error as well (`Structax.ErrorBounds.ShiftedCholesky.backward_sound` and
    `Structax.ErrorBounds.ShiftedCholesky.certifies`)."""


@kernel(
    result=lambda factor, b, **_: (b.shape, inexact(factor, b)),
    depth=lambda factor, b, **_: factor.shape[1],
    kernel_class="trsm",
    flops=lambda factor, b, *, width, **_: (
        factor.shape[1] * (width + 1) * (b.shape[1] if len(b.shape) > 1 else 1)
    ),
)
def banded_substitution(
    factor: Array, b: Array, *, width: int, orientation: str = "plain"
) -> Array:
    """Substitution with a lower triangular band matrix in lower band storage, or with
    its transpose or adjoint."""


@kernel(
    result=lambda factor, *, width: ((factor.shape[1],), real_inexact(factor)),
    flops=lambda factor, *, width: factor.shape[1] * (width + 1) ** 2,
)
def banded_inverse_diagonal(factor: Array, *, width: int) -> Array:
    """The diagonal of (L Lᴴ)⁻¹ from a lower band Cholesky factor L, by selected
    inversion: only the entries of the inverse within the band are computed.

    K. Takahashi, J. Fagan and M.-S. Chen (1973); A. M. Erisman and W. F. Tinney,
    Communications of the ACM 18 (1975).
    """


@kernel(
    result=lambda column: (
        ((column.shape[0],), inexact(column)),
        ((column.shape[0],), real_inexact(column)),
    ),
    flops=lambda column: 2 * column.shape[0] ** 2,
    memory=lambda column: 3 * column.shape[0],
    depth=lambda a, **_: a.shape[-1],
    kind="factorization",
)
def levinson(column: Array) -> tuple[Array, Array]:
    """The Levinson–Durbin recursion for the Hermitian Toeplitz matrix with first column
    `column`: the last column of the inverse, scaled to end in one, and the prediction
    error variances. A variance that is not positive shows that the matrix is not
    positive definite.

    N. Levinson, J. Math. Phys. 25 (1946); J. Durbin, Rev. Inst. Int. Stat. 28 (1960).
    """


__all__ = [
    "banded_cholesky",
    "banded_inverse_diagonal",
    "banded_lu",
    "banded_lu_solve",
    "banded_substitution",
    "dst",
    "fft",
    "levinson",
]


KERNELS = Kernels(
    fft,
    dst,
    banded_lu,
    banded_lu_solve,
    banded_cholesky,
    banded_substitution,
    banded_inverse_diagonal,
    levinson,
)
