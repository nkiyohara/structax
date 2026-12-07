"""Rank-k modification kernels and their shape-only resource models."""

from .declare import inexact, kernel


def _cholesky_work(lower, u, weights, *, bandwidth=None, **_):
    return 16 * u.shape[0] * (u.shape[0] if bandwidth is None else bandwidth + 1) * u.shape[1]


@kernel(
    result=lambda lower, u, weights, **_: (
        (lower.shape, inexact(lower, u, weights)),
        ((), "index"),
    ),
    flops=_cholesky_work,
    memory=lambda lower, u, weights, **_: 2 * lower.shape[0] * lower.shape[1] + 2 * u.shape[0],
    depth=lambda lower, u, weights, **_: u.shape[0] * u.shape[1],
    kind="factorization",
)
def cholesky_update(lower, u, weights, *, bandwidth=None, rtol=None):
    """Return L' and status for L'L'ᴴ = LLᴴ + U diag(weights) Uᴴ.

    With ``bandwidth=b``, lower has shape (b+1,n), lower[d,j]=L[j+d,j].
    Every update column must have support span at most b; this is checked at
    runtime. A failed pivot or envelope returns a nonzero status and NaNs.
    """


@kernel(
    result=lambda q, r, u, v, **_: (
        (q.shape, inexact(q, r, u, v)),
        (r.shape, inexact(q, r, u, v)),
        ((), "index"),
    ),
    flops=lambda q, r, u, v, **_: 40 * q.shape[0] * q.shape[1] * u.shape[1],
    memory=lambda q, r, u, v, **_: 4 * (q.shape[0] + q.shape[1]) * (q.shape[1] + 1),
    depth=lambda q, r, u, v, **_: 2 * (q.shape[1] + 1) * u.shape[1],
    kind="factorization",
)
def qr_update(q, r, u, v, *, rtol=None):
    """Thin QR of QR + UVᴴ by two Givens sweeps, using O(mnk) arithmetic.

    Tall factors use an orthogonal residual column. An unresolved rank returns
    UNRESOLVED and NaNs. No dense refactorization is performed.
    """
