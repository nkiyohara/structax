"""Banded orthogonal elimination and matrix affine prefix kernels."""

from math import prod

from .cost import Poly
from .declare import kernel, real_inexact


@kernel(
    result=lambda band: (
        ((band.shape[0], band.shape[1]), band.dtype),
        ((band.shape[0], (band.shape[1] - 1) / 2), real_inexact(band)),
        ((band.shape[0], (band.shape[1] - 1) / 2), band.dtype),
        ((), "bool"),
    ),
    flops=lambda band: 24 * band.shape[0] * band.shape[1] ** 2,
    memory=lambda band: 8 * prod(band.shape),
    depth=lambda band: band.shape[0] * band.shape[1],
    kind="factorization",
)
def semisep_banded_qr(band):
    """Givens QR of a compact band, returning upper bands and rotations.

    The input has equal lower and upper half bandwidths. The upper factor
    has twice the original upper bandwidth. No leading principal minor is
    assumed invertible.
    """


@kernel(
    result=lambda upper, cosine, sine, rhs, **_: (rhs.shape, rhs.dtype),
    flops=lambda upper, cosine, sine, rhs, **_: 16 * prod(rhs.shape) * upper.shape[1],
    memory=lambda upper, cosine, sine, rhs, **_: 4 * prod(rhs.shape),
    depth=lambda upper, cosine, sine, rhs, **_: upper.shape[0] * upper.shape[1],
)
def semisep_qr_substitute(upper, cosine, sine, rhs, *, transposed=False):
    """Apply the saved rotations and substitute through the upper band."""


@kernel(
    result=lambda transfer, source: (source.shape, source.dtype),
    flops=lambda transfer, source: (
        4
        * transfer.shape[0]
        * transfer.shape[1] ** 2
        * (transfer.shape[1] + source.shape[-1])
        * (1 + Poly.log2(max(1, transfer.shape[0]), ceiling=True))
    ),
    memory=lambda transfer, source: 4 * (prod(transfer.shape) + prod(source.shape)),
    depth=lambda transfer, source: 1 + Poly.log2(max(1, transfer.shape[0]), ceiling=True),
)
def matrix_affine_prefix(transfer, source):
    """States before each step of s[i+1] = transfer[i] s[i] + source[i]."""


@kernel(
    result=lambda transfer, source: (source.shape, source.dtype),
    flops=lambda transfer, source: 34 * prod(source.shape),
    memory=lambda transfer, source: 32 * (prod(transfer.shape) + prod(source.shape)),
    depth=lambda transfer, source: 34 * transfer.shape[0],
)
def diagonal_affine_prefix(transfer, source):
    """Affine prefixes with vector transitions and linear work and storage.

    The depth bounds the sequential CPU sweep as well as the parallel JAX
    accelerator scan, including its recurrence check and fallback.
    """


@kernel(
    result=lambda matrix, rhs: ((rhs.shape, rhs.dtype), ((), "bool")),
    flops=lambda matrix, rhs: (
        4 * prod(matrix.shape) * matrix.shape[-1] + 4 * prod(rhs.shape) * matrix.shape[-1]
    ),
    memory=lambda matrix, rhs: 4 * (prod(matrix.shape) + prod(rhs.shape)),
)
def mimo_block_solve(matrix, rhs):
    """Solve independent square blocks with equation-based native derivatives."""


@kernel(
    result=lambda matrix: (
        (matrix.shape[:-2], matrix.dtype),
        (matrix.shape[:-2], real_inexact(matrix)),
        ((), "bool"),
    ),
    flops=lambda matrix: 4 * prod(matrix.shape) * matrix.shape[-1],
    memory=lambda matrix: 3 * prod(matrix.shape),
)
def mimo_block_slogdet(matrix):
    """Signs and logarithms of determinants of independent square blocks."""


@kernel(
    result=lambda matrix: (matrix.shape, matrix.dtype),
    flops=lambda matrix: 128 * matrix.shape[0] ** 3,
    memory=lambda matrix: 16 * prod(matrix.shape),
)
def semisep_matrix_exponential(matrix):
    """The matrix exponential, including singular and complex matrices."""


@kernel(
    result=lambda d, u, v, w, left, right, rhs, **_: ((rhs.shape, rhs.dtype), ((), "bool")),
    flops=lambda d, u, v, w, left, right, rhs, chunk_size=1, inverse=False: (
        24 * u.shape[0] * chunk_size * u.shape[1] * (left.shape[2] + 1) ** 2
        + 16 * prod(rhs.shape) * u.shape[1] * (left.shape[2] + 1)
        + 8 * u.shape[0] * chunk_size**2 * (left.shape[2] + 1) ** 3
    ),
    memory=lambda d, u, v, w, left, right, rhs, chunk_size=1, **_: (
        16 * prod(u.shape) * chunk_size * (left.shape[2] + 1) ** 2 + 8 * prod(rhs.shape)
    ),
)
def semisep_structured_action(d, u, v, w, left, right, rhs, *, chunk_size=1, inverse=False):
    """Compact UT elimination for diagonal-minus-low-rank state transitions.

    The unit lower triangle has chunk_size * update_rank coordinates.
    No state-by-state matrix is allocated or multiplied.
    """
