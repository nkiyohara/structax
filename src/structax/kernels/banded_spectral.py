"""Compact band elimination and Hermitian spectral kernel declarations."""

from math import prod

from .cost import Poly
from .declare import kernel, real_inexact


def _work(lower, d, u, *args, **options):
    columns = args[0].shape[-1] if args else d.shape[-1]
    return d.shape[0] * (32 * d.shape[1] ** 3 + 12 * d.shape[1] ** 2 * columns)


def _memory(lower, d, u, *args, **options):
    return 40 * prod(d.shape) + 8 * sum(prod(a.shape) for a in args)


def _depth(lower, d, u, *args, **options):
    return 16 * d.shape[1] * (1 + Poly.log2(d.shape[0], ceiling=True))


@kernel(
    result=lambda lower, d, u, b, **_: ((b.shape, b.dtype), ((), bool)),
    kind="factorization",
    flops=_work,
    memory=_memory,
    depth=_depth,
)
def block_cyclic_solve(lower, d, u, b, *, positive=False):
    """Odd-even elimination and recovery, with checked block pivots."""


@kernel(
    result=lambda lower, d, u, **_: (((), d.dtype), ((), real_inexact(d)), ((), bool)),
    kind="factorization",
    flops=_work,
    memory=_memory,
    depth=_depth,
)
def block_cyclic_slogdet(lower, d, u, *, positive=False):
    """Multiply eliminated pivot determinants over logarithmically many levels."""


@kernel(
    result=lambda lower, d, u, **_: (
        (d.shape, d.dtype),
        (lower.shape, d.dtype),
        (u.shape, d.dtype),
        ((), bool),
    ),
    kind="factorization",
    flops=lambda lower, d, u, **kw: 2 * _work(lower, d, u, **kw),
    memory=_memory,
    depth=lambda lower, d, u, **kw: 2 * _depth(lower, d, u, **kw),
)
def block_cyclic_selected(lower, d, u, *, positive=False):
    """Recover diagonal and adjacent inverse blocks without a dense inverse."""


def _reblocked(*bands, offsets, n, width, block_width=1):
    count = (n + width - 1) // width
    return tuple(((count - abs(i), width, width), bands[0].dtype) for i in (-1, 0, 1))


@kernel(
    result=_reblocked,
    flops=lambda *bands, offsets, n, width, block_width=1: 3 * (n + width) * width,
    memory=lambda *bands, offsets, n, width, block_width=1: 3 * (n + width) * width,
    depth=lambda *bands, **_: 1,
)
def reblock_bands(*bands, offsets, n, width, block_width=1):
    """Group scalar bands into a block triangle, padding with isolated identities."""


def _spectral_result(ab, *, vectors):
    values = ((ab.shape[1],), real_inexact(ab))
    return (values, ((ab.shape[1], ab.shape[1]), ab.dtype)) if vectors else values


@kernel(
    result=_spectral_result,
    flops=lambda ab, vectors: (
        (640 * ab.shape[0] ** 2 + (16 * ab.shape[1] if vectors else 0)) * ab.shape[1] ** 2
    ),
    memory=lambda ab, vectors: 16 * prod(ab.shape) + (8 * ab.shape[1] ** 2 if vectors else 0),
    kind="factorization",
)
def hermitian_banded_eigh(ab, *, vectors=False):
    """Hermitian lower-band eigensystem, with real eigenvalues in ascending order."""


def _secular_result(d, u, rho, *, vectors):
    values = (d.shape, real_inexact(d))
    return (values, ((d.shape[0], d.shape[0]), u.dtype)) if vectors else values


@kernel(
    result=_secular_result,
    flops=lambda d, u, rho, vectors: (
        256 * d.shape[0] ** 2 * u.shape[1] ** 2
        + (4 * d.shape[0] ** 3 * u.shape[1] if vectors else 0)
    ),
    memory=lambda d, u, rho, vectors: (
        20 * prod(u.shape) + 20 * d.shape[0] + (8 * d.shape[0] ** 2 if vectors else 0)
    ),
    kind="factorization",
)
def secular_eigh(d, u, rho, *, vectors=False):
    """Deflated bracketed rank-one updates of diag(d) + rho U Uᴴ."""
