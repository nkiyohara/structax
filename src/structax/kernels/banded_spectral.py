"""Compact odd-even block elimination and Hermitian band eigensolvers."""

from math import prod

import numpy as np

from ..backends.operations import Operations
from .cost import Poly
from .declare import composite_kernel, kernel, real_inexact
from .library import Kernels


def _adjoint(k, x):
    return k.conj(k.moveaxis(x, source=-1, destination=-2))


def _block_inverse(k, d, positive):
    """Use batched partial pivoting, with the Sylvester criterion for PD pivots."""
    n, b, _ = d.shape
    dtype = k.dtype_of(d.dtype)
    identity = k.one_hot(k.arange(d, n=b), n=b, dtype=dtype)
    slab = k.concatenate((d, d * 0 + identity), axis=2)
    rows = k.arange(d, n=b)[None, :]
    scale = k.max(k.max(k.abs(d), axis=2), axis=1)
    eps = np.finfo(dtype).eps
    valid = k.all(k.isfinite(d))
    if positive:
        valid = valid & k.all(k.abs(d - _adjoint(k, d)) <= (8 * b * eps) * scale[:, None, None])
    phase = k.ones((n,), dtype=dtype, like=d)
    logs = k.real(phase) * 0
    for j in range(b):
        if positive:
            choice = rows[:, j] + k.arange(d, n=n) * 0
        else:
            candidates = k.where(rows >= j, k.abs(slab[:, :, j]), 0)
            largest = k.max(candidates, axis=1)
            priority = k.where((rows >= j) & k.eq(candidates, largest[:, None]), b - rows, 0)
            choice = b - k.max(priority, axis=1)
        flat = k.reshape(slab, shape=(n * b, 2 * b))
        pivot = k.gather(flat, k.arange(d, n=n) * b + choice)
        slab = k.where(k.eq(rows, choice[:, None])[:, :, None], slab[:, j : j + 1], slab)
        divisor = pivot[:, j]
        good = k.isfinite(divisor) & (k.abs(divisor) > 8 * b * eps * scale)
        if positive:
            good = good & (k.real(divisor) > 0)
        valid = valid & k.all(good)
        safe = k.where(good, divisor, 1)
        phase = phase * (safe / k.abs(safe)) * k.where(k.eq(choice, j), 1, -1)
        logs = logs + k.log(k.abs(safe))
        pivot = pivot / safe[:, None]
        slab = k.where(
            k.eq(rows, j)[:, :, None],
            pivot[:, None],
            slab - slab[:, :, j : j + 1] * pivot[:, None],
        )
    # Product reduction is expressed via the scalar determinant phases.
    # A tree keeps the determinant reduction logarithmic on all backends.
    while phase.shape[0] > 1:
        pairs = phase.shape[0] // 2
        phase = k.concatenate(
            (phase[: 2 * pairs : 2] * phase[1 : 2 * pairs : 2], phase[2 * pairs :])
        )
    total_phase = phase[0]
    return slab[:, :, b:], total_phase, k.sum(logs), valid


def _interleave(k, even, odd):
    pairs = odd.shape[0]
    joined = k.concatenate((even[:pairs, None], odd[:, None]), axis=1)
    return k.concatenate((k.reshape(joined, shape=(2 * pairs, *even.shape[1:])), even[pairs:]))


def _eliminate(backend, lower, d, u, b=None, *, positive, selected=False):
    k = Operations(backend.kernels)
    dtype = k.dtype_of(d.dtype)
    lower, u = k.pad(lower, before=1), k.pad(u, after=1)
    stages = []
    valid = k.all(k.isfinite(d)) & k.all(k.isfinite(lower)) & k.all(k.isfinite(u))
    if positive:
        eps = np.finfo(dtype).eps
        upper_adjoint = _adjoint(k, u[:-1])
        valid = valid & k.all(
            k.abs(lower[1:] - upper_adjoint)
            <= 8 * d.shape[1] * eps * k.maximum(k.abs(lower[1:]), k.abs(upper_adjoint))
        )
    phase = k.ones((), dtype=dtype, like=d)
    log = k.real(phase) * 0
    while d.shape[0] > 1:
        inv, p, v, good = _block_inverse(k, d[1::2], positive)
        phase, log, valid = phase * p, log + v, valid & good
        left, right = inv @ lower[1::2], inv @ u[1::2]
        ne, no = d[::2].shape[0], inv.shape[0]

        def prior(x):
            return k.pad(x, before=1)[:ne]

        def after(x):
            return k.pad(x, after=ne - no)

        if b is not None:
            load = inv @ b[1::2]
            stages.append((left, right, load))
            b = b[::2] - lower[::2] @ prior(load) - u[::2] @ after(load)
        elif selected:
            r = u[::2][:no] @ inv
            s = k.pad(lower[2::2], after=no - lower[2::2].shape[0]) @ inv
            stages.append((inv, left, right, r, s))
        d = d[::2] - lower[::2] @ prior(right) - u[::2] @ after(left)
        lower, u = -lower[::2] @ prior(left), -u[::2] @ after(right)
    inv, p, v, good = _block_inverse(k, d, positive)
    phase, log, valid = phase * p, log + v, valid & good
    if b is not None:
        value = inv @ b
        for left, right, load in reversed(stages):
            no = load.shape[0]
            odd = load - left @ value[:no] - right @ k.pad(value, after=1)[1 : no + 1]
            value = _interleave(k, value, odd)
        return value, valid & k.all(k.isfinite(value))
    if not selected:
        return phase, log, valid
    diagonal = inv
    below, above = inv[:0], inv[:0]
    for pivot, p, q, r, s in reversed(stages):
        no = pivot.shape[0]
        ll = diagonal[:no]
        rr = k.pad(diagonal, after=1)[1 : no + 1]
        lr = k.pad(above, after=1)[:no]
        rl = k.pad(below, after=1)[:no]
        odd_left = -p @ ll - q @ rl
        odd_right = -p @ lr - q @ rr
        left_odd = -ll @ r - lr @ s
        right_odd = -rl @ r - rr @ s
        odd = pivot - odd_left @ r - odd_right @ s
        n = diagonal.shape[0] + no
        diagonal = _interleave(k, diagonal, odd)
        below = _interleave(k, odd_left, right_odd[: (n - 1) // 2])[: n - 1]
        above = _interleave(k, left_odd, odd_right[: (n - 1) // 2])[: n - 1]
    return diagonal, below, above, valid & k.all(k.isfinite(diagonal))


def _work(lower, d, u, *args, **options):
    columns = args[0].shape[-1] if args else d.shape[-1]
    return d.shape[0] * (32 * d.shape[1] ** 3 + 12 * d.shape[1] ** 2 * columns)


def _memory(lower, d, u, *args, **options):
    return 40 * prod(d.shape) + 8 * sum(prod(a.shape) for a in args)


def _depth(lower, d, u, *args, **options):
    return 16 * d.shape[1] * (1 + Poly.log2(d.shape[0], ceiling=True))


@composite_kernel(
    result=lambda lower, d, u, b, **_: ((b.shape, b.dtype), ((), bool)),
    kind="factorization",
    flops=_work,
    memory=_memory,
    depth=_depth,
)
def block_cyclic_solve(lower, d, u, b, *, positive=False, backend):
    """Odd-even elimination and recovery, with checked block pivots."""
    return _eliminate(backend, lower, d, u, b, positive=positive)


@composite_kernel(
    result=lambda lower, d, u, **_: (((), d.dtype), ((), real_inexact(d)), ((), bool)),
    kind="factorization",
    flops=_work,
    memory=_memory,
    depth=_depth,
)
def block_cyclic_slogdet(lower, d, u, *, positive=False, backend):
    """Multiply eliminated pivot determinants over logarithmically many levels."""
    return _eliminate(backend, lower, d, u, positive=positive)


@composite_kernel(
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
def block_cyclic_selected(lower, d, u, *, positive=False, backend):
    """Recover diagonal and adjacent inverse blocks without a dense inverse."""
    return _eliminate(backend, lower, d, u, positive=positive, selected=True)


def _reblocked(*bands, offsets, n, width, block_width=1):
    count = (n + width - 1) // width
    return tuple(((count - abs(i), width, width), bands[0].dtype) for i in (-1, 0, 1))


@composite_kernel(
    result=_reblocked,
    flops=lambda *bands, offsets, n, width, block_width=1: 3 * (n + width) * width,
    memory=lambda *bands, offsets, n, width, block_width=1: 3 * (n + width) * width,
    depth=lambda *bands, **_: 1,
)
def reblock_bands(*bands, offsets, n, width, block_width=1, backend):
    """Group scalar bands into a block triangle, padding with isolated identities."""
    k = Operations(backend.kernels)
    dtype = k.dtype_of(bands[0].dtype)
    count = (n + width - 1) // width
    group = width // block_width
    # Slice a complete line of blocks at a time. Transposing n scalar
    # slices would pad n individual cotangents back to length n.
    padded = {}
    for offset, band in zip(offsets, bands, strict=True):
        values = band[:, None, None] if band.ndim == 1 else band
        padded[offset] = k.pad(values, after=count * group - band.shape[0])

    def blocks(offset):
        length = count - abs(offset)
        if not length:
            return k.zeros((0, width, width), dtype=dtype, like=bands[0])
        zeros = k.zeros((length, block_width, block_width), dtype=dtype, like=bands[0])

        def line(i, j):
            distance = offset * group + j - i
            band = padded.get(distance)
            start = min(i + max(-offset, 0) * group, j + max(offset, 0) * group)
            values = zeros if band is None else band[start::group][:length]
            if distance == 0 and count * width > n:
                inside = k.arange(bands[0], n=count) * width + i * block_width < n
                identity = k.eye(bands[0], n=block_width, dtype=dtype)
                values = k.where(inside[:, None, None], values, identity)
            return values

        rows = tuple(
            k.concatenate(tuple(line(i, j) for j in range(group)), axis=2) for i in range(group)
        )
        return k.concatenate(rows, axis=1)

    return tuple(blocks(offset) for offset in (-1, 0, 1))


def _spectral_result(ab, *, vectors=False):
    values = ((ab.shape[1],), real_inexact(ab))
    return (values, ((ab.shape[1], ab.shape[1]), ab.dtype)) if vectors else values


@kernel(
    result=_spectral_result,
    flops=lambda ab, vectors=False: (
        (640 * ab.shape[0] ** 2 + (16 * ab.shape[1] if vectors else 0)) * ab.shape[1] ** 2
    ),
    memory=lambda ab, vectors=False: 16 * prod(ab.shape) + (8 * ab.shape[1] ** 2 if vectors else 0),
    kind="factorization",
)
def hermitian_banded_eigh(ab, *, vectors=False):
    """Hermitian lower-band eigensystem, with real eigenvalues in ascending order.

    `ab[i, j]` holds A[j + i, j]. Each backend supplies its own compact routine:
    SciPy LAPACK on NumPy, and inertia bisection with inverse iteration on JAX
    and PyTorch. None assembles the dense coefficient.
    """


# One block of roots meets every pole at once. The bound keeps eigenvalue-only
# execution at vectors of length n beside this fixed workspace.
_SECULAR_BLOCK = 1 << 14
_SECULAR_STEPS = 100


def _secular_result(d, u, rho, *, vectors=False):
    values = (d.shape, real_inexact(d))
    return (values, ((d.shape[0], d.shape[0]), u.dtype)) if vectors else values


def _columns(k, matrix, order):
    return k.transpose(k.gather(k.transpose(matrix), order))


def _group_sum(k, x, lead):
    """Sum each run of equal poles, and read the total back at every member."""
    return k.gather(k.scatter_add(x, lead, n=lead.shape[0]), lead)


def _deflate(k, poles, update, basis, chosen, indices):
    """Rotate each run of exactly repeated poles onto its first member.

    The reflectors of different runs touch disjoint coordinates, so all of them
    apply at once. They only mix equal diagonal values, leaving D invariant.
    """
    previous = k.concatenate((poles[:1], poles[:-1]))
    first = k.eq(indices, 0) | (poles != previous)

    def leader(lead, row):
        index, starts = row
        lead = k.where(starts, index, lead)
        return lead, lead

    _, lead = k.scan(leader, indices[0] * 0, (indices, first))
    leads = k.eq(lead, indices)
    z = k.sum(update * chosen[None, :], axis=1)
    norm = k.sqrt(_group_sum(k, k.abs(z) ** 2, lead))
    head = k.gather(z, lead)
    magnitude = k.abs(head)
    phase = k.where(magnitude > 0, head / k.where(magnitude > 0, magnitude, 1), 1)
    v = z + k.where(leads, phase * norm, 0)
    length = k.sqrt(_group_sum(k, k.abs(v) ** 2, lead))
    active = (_group_sum(k, indices * 0 + 1, lead) > 1) & (length > 0)
    v = k.where(active, v / k.where(length > 0, length, 1), 0)
    update = update - 2 * v[:, None] * _group_sum(k, k.conj(v)[:, None] * update, lead)
    # Deflation is exact in the rotated repeated-pole subspace.
    cleared = active & ~leads
    update = k.where(cleared[:, None] & (chosen[None, :] != 0), 0, update)
    if basis is not None:
        mixed = k.transpose(_group_sum(k, k.transpose(basis * v[None, :]), lead))
        basis = basis - 2 * mixed * k.conj(v)[None, :]
    return update, basis


def _rank_one(k, poles, update, basis, chosen, weight, indices, eps, dtype):
    """Roots and vectors of diag(poles) + weight z zᴴ for the chosen column z."""
    n = poles.shape[0]
    real = k.dtype_of(poles.dtype)
    z = k.sum(update * chosen[None, :], axis=1)
    squares = k.abs(z) ** 2
    mass = k.sum(squares)
    active = (squares > eps**2 * mass) & (weight > 0)

    # Weyl's bound brackets the last root; interlacing brackets all others.
    def following(upper, row):
        pole, live = row
        return k.where(live, pole, upper), upper

    _, end = k.scan(following, poles[n - 1] + weight * mass + 1, (poles, active), reverse=True)

    def secular(delta, offset):
        denominators = delta - offset[:, None]
        safe = k.where(active[None, :] & (denominators != 0), denominators, 1)
        return safe, 1 + weight * k.sum(
            k.where(active[None, :], squares[None, :] / safe, 0), axis=1
        )

    def block(carry, rows):
        pole, upper, live = (k.gather(x, rows) for x in (poles, end, active))
        half = (upper - pole) / 2
        _, middle = secular(poles[None, :] - pole[:, None], half)
        # Measure from the nearer endpoint, retaining tiny pole distances
        # even when the reported eigenvalue rounds to that pole.
        direction = k.astype(k.where(middle < 0, -1, 1), dtype=real)
        anchor = k.where(middle < 0, upper, pole)
        delta = poles[None, :] - anchor[:, None]

        def bisect(interval, step):
            low, high = interval
            mid = low + (high - low) / 2
            _, value = secular(delta, direction * mid)
            rising = direction * value
            return (k.where(rising < 0, mid, low), k.where(rising >= 0, mid, high)), step

        (low, high), _ = k.scan(bisect, (half * 0, half), k.arange(poles, n=_SECULAR_STEPS))
        shift = low + (high - low) / 2
        root = k.where(live, anchor + direction * shift, pole)
        safe, _ = secular(delta, direction * shift)
        q = k.where(active[None, :], z[None, :] / safe, 0)
        norm = k.sqrt(k.sum(k.abs(q) ** 2, axis=1))
        q = q / k.where(norm > 0, norm, 1)[:, None]
        unit = k.astype(k.eq(rows[:, None], indices[None, :]), dtype=dtype)
        q = k.astype(k.where(live[:, None], q, unit), dtype=dtype)
        transformed = k.matmul(k.conj(q), update)
        if basis is None:
            return carry, (root, transformed)
        return carry, (root, transformed, k.matmul(q, k.transpose(basis)))

    size = min(n, max(1, _SECULAR_BLOCK // n))
    count = -(-n // size)
    rows = k.reshape(k.pad(indices, after=count * size - n), shape=(count, size))
    _, (roots, transformed, *columns) = k.scan(block, indices[0] * 0, rows)
    roots = k.reshape(roots, shape=(count * size,))[:n]
    transformed = k.reshape(transformed, shape=(count * size, update.shape[1]))[:n]
    if basis is not None:
        basis = k.transpose(k.reshape(columns[0], shape=(count * size, n))[:n])
    return roots, transformed, basis


@composite_kernel(
    result=_secular_result,
    flops=lambda d, u, rho, vectors=False: (
        256 * d.shape[0] ** 2 * u.shape[1] ** 2
        + (4 * d.shape[0] ** 3 * u.shape[1] if vectors else 0)
    ),
    memory=lambda d, u, rho, vectors=False: (
        20 * prod(u.shape)
        + 20 * d.shape[0]
        + 8 * min(d.shape[0] ** 2, _SECULAR_BLOCK)
        + (8 * d.shape[0] ** 2 if vectors else 0)
    ),
    kind="factorization",
)
def secular_eigh(d, u, rho, *, vectors=False, backend):
    """Deflated bracketed rank-one updates of diag(d) + rho U Uᴴ.

    One recurrence runs over the columns of U. Each column bisects all of its
    roots together, in blocks of at most `_SECULAR_BLOCK` root-pole pairs.
    Eigenvalue-only execution retains vectors of length n, the remaining thin
    update and that workspace. Eigenvectors retain their requested basis.
    """
    k = Operations(backend.kernels)
    n, rank = u.shape
    real = k.dtype_of(d.dtype)
    dtype = k.dtype_of(u.dtype)
    eps = np.finfo(real).eps
    indices = k.arange(d, n=n)
    columns = k.arange(d, n=rank)
    sign = k.astype(k.where(rho < 0, -1, 1), dtype=real)
    weight = k.astype(k.abs(rho), dtype=real)

    def update_column(state, column):
        values, remaining, *basis = state
        basis = basis[0] if vectors else None
        order = k.argsort(sign * values)
        poles = k.gather(sign * values, order)
        remaining = k.gather(remaining, order)
        if vectors:
            basis = _columns(k, basis, order)
        chosen = k.astype(k.eq(columns, column), dtype=real)
        remaining, basis = _deflate(k, poles, remaining, basis, chosen, indices)
        roots, remaining, basis = _rank_one(
            k, poles, remaining, basis, chosen, weight, indices, eps, dtype
        )
        values = sign * roots
        return ((values, remaining, basis) if vectors else (values, remaining)), column

    state = (k.astype(d, dtype=real), u)
    if vectors:
        state = (*state, k.eye(u, n=n, dtype=dtype))
    (values, _, *basis), _ = k.scan(update_column, state, columns)
    order = k.argsort(values)
    values = k.gather(values, order)
    return (values, _columns(k, basis[0], order)) if vectors else values


KERNELS = Kernels(
    block_cyclic_solve,
    block_cyclic_slogdet,
    block_cyclic_selected,
    reblock_bands,
    hermitian_banded_eigh,
    secular_eigh,
)

block_cyclic_solve = KERNELS.entry(block_cyclic_solve)
block_cyclic_slogdet = KERNELS.entry(block_cyclic_slogdet)
block_cyclic_selected = KERNELS.entry(block_cyclic_selected)
reblock_bands = KERNELS.entry(reblock_bands)
secular_eigh = KERNELS.entry(secular_eigh)
