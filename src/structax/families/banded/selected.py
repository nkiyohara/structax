"""Selected covariance sweeps shared by scalar and block bands."""

from ... import kernels as k
from ...kernels.scans import semiseparable_scan


def _adjoint(x):
    return k.conj(k.moveaxis(x, source=-1, destination=-2))


def _root_coupling(pivot, below, unit):
    """Return S⁻¹ = L⁻ᴴ L⁻¹ and the coupling F L⁻¹ = A₍ᵢ₊₁,ᵢ₎ S⁻¹ of one root step."""
    inverse = k.solve_triangular(pivot, unit, lower=True)
    return k.matmul(_adjoint(inverse), inverse), k.matmul(below, inverse)


def selected_covariances(pivots, below):
    """Diagonal and first upper inverse blocks from a block bidiagonal Cholesky root.

    With Schur complements Sᵢ = Lᵢ Lᴴᵢ and couplings Kᵢ = (Fᵢ Lᵢ⁻¹)ᴴ, the backward
    recurrence is Xᵢ = Sᵢ⁻¹ + Kᵢ Xᵢ₊₁ Kᴴᵢ and Xᵢ,ᵢ₊₁ = −Kᵢ Xᵢ₊₁.
    """
    unit = k.eye(n=pivots.shape[-1], dtype=pivots.dtype)

    def step(following, pivot, off):
        gram, coupling = _root_coupling(pivot, off, unit)
        cross = -k.matmul(_adjoint(coupling), following)
        covariance = gram - k.matmul(cross, coupling)
        return covariance, covariance, cross

    zero = k.zeros(pivots.shape[1:], dtype=pivots.dtype, like=pivots)
    _, covariance, cross = semiseparable_scan(
        step, zero, k.flip(pivots), k.flip(k.pad(below, after=1))
    )
    return k.flip(covariance), k.flip(cross)[:-1]


def _trailing_zero(blocks):
    """Append one zero block, building it directly for an empty stack.

    With a single time step, padding the empty off band of a jitted root made the
    XLA CPU compiler fail to find the Cholesky LAPACK target in forward mode.
    """
    if blocks.shape[0] == 0:
        return k.zeros((1, *blocks.shape[1:]), dtype=blocks.dtype, like=blocks)
    return k.pad(blocks, after=1)


def _split_tridiagonal(blocks, count):
    """Split stacked lower, diagonal and upper blocks, padding each off band by one."""
    lower, diagonal = blocks[: count - 1], blocks[count - 1 : 2 * count - 1]
    return _trailing_zero(lower), diagonal, _trailing_zero(blocks[2 * count - 1 :])


def selected_covariance_tangent(pivots, below, covariance, direction):
    """Differentiate the Schur and selected-inverse recurrences along E in O(T b³).

    `direction` stacks the lower, diagonal and upper blocks of E. With Gᵢ = Sᵢ⁻¹, the
    forward sweep carries dSᵢ₊₁ = Eᵢ₊₁,ᵢ₊₁ − Eᵢ₊₁,ᵢ Kᵢ − Kᴴᵢ Eᵢ,ᵢ₊₁ + Kᴴᵢ dSᵢ Kᵢ and
    dGᵢ = −Gᵢ dSᵢ Gᵢ. The backward sweep differentiates the covariance recurrence.
    No step reads another time block, so E need not be Hermitian. Returns the
    diagonal, upper and lower tangent blocks.
    """
    count = pivots.shape[0]
    unit = k.eye(n=pivots.shape[-1], dtype=pivots.dtype)
    lower_d, diagonal_d, upper_d = _split_tridiagonal(direction, count)
    zero = k.zeros(pivots.shape[1:], dtype=pivots.dtype, like=pivots)

    def forward(carry, pivot, off, e_diagonal, e_lower, e_upper):
        gram, left = _root_coupling(pivot, off, unit)
        right = _adjoint(left)
        change = e_diagonal + carry
        d_gram = -k.matmul(k.matmul(gram, change), gram)
        # Aᵢ,ᵢ₊₁ = Lᵢ Fᴴᵢ and Aᵢ₊₁,ᵢ = Fᵢ Lᴴᵢ on the Hermitian base point.
        d_right = k.matmul(d_gram, k.matmul(pivot, _adjoint(off))) + k.matmul(gram, e_upper)
        d_left = k.matmul(e_lower, gram) + k.matmul(k.matmul(off, _adjoint(pivot)), d_gram)
        carry = (
            k.matmul(k.matmul(left, change), right)
            - k.matmul(e_lower, right)
            - k.matmul(left, e_upper)
        )
        return carry, d_gram, d_right, d_left, left

    _, d_gram, d_right, d_left, left = semiseparable_scan(
        forward, zero, pivots, _trailing_zero(below), diagonal_d, lower_d, upper_d
    )
    following = _trailing_zero(covariance[1:])

    def backward(d_next, coupling, nxt, dg, dr, dl):
        right = _adjoint(coupling)
        d_upper = -k.matmul(dr, nxt) - k.matmul(right, d_next)
        d_lower = -k.matmul(d_next, coupling) - k.matmul(nxt, dl)
        d_cov = (
            dg
            + k.matmul(k.matmul(dr, nxt), coupling)
            + k.matmul(k.matmul(right, d_next), coupling)
            + k.matmul(k.matmul(right, nxt), dl)
        )
        return d_cov, d_cov, d_upper, d_lower

    _, d_cov, d_upper, d_lower = semiseparable_scan(
        backward, zero, *map(k.flip, (left, following, d_gram, d_right, d_left))
    )
    return k.flip(d_cov), k.flip(d_upper)[:-1], k.flip(d_lower)[:-1]


def selected_covariance_adjoint(pivots, below, covariance, seeds):
    """Transpose `selected_covariance_tangent` under the real Frobenius pairing.

    `seeds` holds the diagonal, upper and lower block cotangents. The transpose of
    the backward sweep runs forward and that of the Schur sweep runs backward.
    Returns the cotangents of the lower, diagonal and upper blocks of E.
    """
    unit = k.eye(n=pivots.shape[-1], dtype=pivots.dtype)
    seed_diagonal, seed_upper, seed_lower = seeds
    zero = k.zeros(pivots.shape[1:], dtype=pivots.dtype, like=pivots)
    following = _trailing_zero(covariance[1:])

    def forward(carry, pivot, off, nxt, x_diagonal, x_upper, x_lower):
        gram, left = _root_coupling(pivot, off, unit)
        right = _adjoint(left)
        total = x_diagonal + carry
        bar_right = -k.matmul(x_upper, _adjoint(nxt)) + k.matmul(
            total, _adjoint(k.matmul(nxt, left))
        )
        bar_left = -k.matmul(_adjoint(nxt), x_lower) + k.matmul(
            _adjoint(k.matmul(right, nxt)), total
        )
        bar_gram = (
            total
            + k.matmul(bar_right, k.matmul(off, _adjoint(pivot)))
            + k.matmul(k.matmul(pivot, _adjoint(off)), bar_left)
        )
        local = -k.matmul(k.matmul(gram, bar_gram), gram)
        carry = (
            k.matmul(k.matmul(left, total), right)
            - k.matmul(left, x_upper)
            - k.matmul(x_lower, right)
        )
        return carry, local, k.matmul(gram, bar_right), k.matmul(bar_left, gram), left

    _, local, e_upper, e_lower, left = semiseparable_scan(
        forward,
        zero,
        pivots,
        _trailing_zero(below),
        following,
        seed_diagonal,
        _trailing_zero(seed_upper),
        _trailing_zero(seed_lower),
    )

    def backward(v_next, s, coupling):
        v = s + k.matmul(k.matmul(_adjoint(coupling), v_next), coupling)
        return v, v, -k.matmul(v_next, coupling), -k.matmul(_adjoint(coupling), v_next)

    _, v, lower_extra, upper_extra = semiseparable_scan(backward, zero, k.flip(local), k.flip(left))
    return (
        e_lower[:-1] + k.flip(lower_extra)[:-1],
        k.flip(v),
        e_upper[:-1] + k.flip(upper_extra)[:-1],
    )
