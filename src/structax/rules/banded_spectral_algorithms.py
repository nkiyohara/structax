"""Compact odd-even block elimination and Hermitian band eigensolvers."""

from math import prod

import numpy as np
from array_api_compat import array_namespace

from ..backends.operations import Operations
from ..kernels.cost import Poly
from ..kernels.declare import composite_kernel, real_inexact


def _stack(k, xs):
    return k.concatenate(tuple(x[None] for x in xs))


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
    stored = dict(zip(offsets, bands, strict=True))
    zero = k.zeros((), dtype=dtype, like=bands[0])

    def entry(i, j):
        if i >= n or j >= n:
            return zero + int(i == j)
        if block_width > 1:
            bi, ri = divmod(i, block_width)
            bj, rj = divmod(j, block_width)
            band = stored.get(bj - bi)
            return zero if band is None else band[min(bi, bj), ri, rj]
        band = stored.get(j - i)
        return zero if band is None else band[min(i, j)]

    result = []
    for offset in (-1, 0, 1):
        blocks = [
            _stack(
                k,
                [
                    _stack(
                        k,
                        [
                            entry(
                                (t + max(-offset, 0)) * width + i,
                                (t + max(offset, 0)) * width + j,
                            )
                            for j in range(width)
                        ],
                    )
                    for i in range(width)
                ],
            )
            for t in range(count - abs(offset))
        ]
        result.append(
            _stack(k, blocks) if blocks else k.zeros((0, width, width), dtype=dtype, like=bands[0])
        )
    return tuple(result)


def _spectral_result(ab, *, vectors):
    values = ((ab.shape[1],), real_inexact(ab))
    return (values, ((ab.shape[1], ab.shape[1]), ab.dtype)) if vectors else values


@composite_kernel(
    result=_spectral_result,
    flops=lambda ab, vectors: (
        (640 * ab.shape[0] ** 2 + (16 * ab.shape[1] if vectors else 0)) * ab.shape[1] ** 2
    ),
    memory=lambda ab, vectors: 16 * prod(ab.shape) + (8 * ab.shape[1] ** 2 if vectors else 0),
    kind="factorization",
)
def hermitian_banded_eigh(ab, *, vectors=False):
    """Hermitian lower-band eigensystem, with real eigenvalues in ascending order."""
    xp = array_namespace(ab)
    name = xp.__name__
    if "jax" in name:
        return _jax_band_eigh(ab, vectors=vectors)
    from scipy.linalg import eig_banded, eigh_tridiagonal

    data = (
        ab.detach().resolve_conj().resolve_neg().cpu().numpy()
        if "torch" in name
        else np.asarray(ab)
    )
    if not np.isfinite(data).all():
        values = np.full(data.shape[1], np.nan, dtype=data.real.dtype)
        result = (
            (values, np.full((data.shape[1], data.shape[1]), np.nan, dtype=data.dtype))
            if vectors
            else values
        )
    elif data.shape[0] <= 2:
        off = (
            data[1, :-1]
            if data.shape[0] == 2
            else np.zeros(data.shape[1] - 1, dtype=data.real.dtype)
        )
        result = eigh_tridiagonal(data[0].real, abs(off), eigvals_only=not vectors)
        if vectors:
            values, basis = result
            phases = np.concatenate(
                (
                    np.ones(1, dtype=data.dtype),
                    np.cumprod(
                        np.where(abs(off) > 0, off / np.where(abs(off) > 0, abs(off), 1), 1)
                    ),
                )
            )
            result = values, (phases[:, None] * basis).astype(data.dtype, copy=False)
    else:
        result = eig_banded(data, lower=True, eigvals_only=not vectors)
    if "torch" in name:
        import torch

        def convert(x):
            return torch.as_tensor(x, device=ab.device)

        return tuple(map(convert, result)) if vectors else convert(result)
    return result


def _secular_result(d, u, rho, *, vectors):
    values = (d.shape, real_inexact(d))
    return (values, ((d.shape[0], d.shape[0]), u.dtype)) if vectors else values


@composite_kernel(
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
    """Deflated bracketed rank-one updates of diag(d) + rho U Uᴴ.

    Eigenvalue-only execution retains vectors of length n and the remaining thin
    update. Eigenvectors retain their requested basis.
    """
    xp = array_namespace(d, u)
    is_jax = "jax" in xp.__name__
    is_torch = "torch" in xp.__name__
    device = u.device if is_torch else None
    kwargs = {"device": device} if is_torch else {}
    n, rank = u.shape
    indices = xp.arange(n, **kwargs)
    eps = xp.finfo(d.dtype).eps
    sign = xp.astype(xp.where(rho < 0, -1, 1), d.dtype)
    weight = xp.abs(rho)
    values = d
    basis = xp.eye(n, dtype=u.dtype, **kwargs) if vectors else None

    def loop(count, body, state):
        if is_jax:
            from jax import lax

            return lax.fori_loop(0, count, body, state)
        for i in range(count):
            state = body(i, state)
        return state

    for column in range(rank):
        order = xp.argsort(sign * values, stable=True)
        poles = (sign * values)[order]
        update = u[order]
        if vectors:
            basis = basis[:, order]

        # Rotations only mix exactly repeated diagonal values, leaving D invariant.
        def deflate(i, state):
            current, transform = state
            same = poles == poles[i]
            first = xp.sum(xp.where(same & (indices < i), 1, 0)) == 0
            z = xp.where(same, current[:, column], 0)
            norm = xp.sqrt(xp.sum(xp.abs(z) ** 2))
            phase = xp.where(
                xp.abs(z[i]) > 0, z[i] / xp.where(xp.abs(z[i]) > 0, xp.abs(z[i]), 1), 1
            )
            v = z + xp.where(indices == i, phase * norm, 0)
            length = xp.sqrt(xp.sum(xp.abs(v) ** 2))
            active = first & (xp.sum(xp.where(same, 1, 0)) > 1) & (length > 0)
            v = xp.where(active, v / xp.where(length > 0, length, 1), 0)
            current = current - 2 * v[:, None] * (xp.conj(v) @ current)[None, :]
            # Deflation is exact in the rotated repeated-pole subspace.
            current_column = xp.where(active & same & (indices != i), 0, current[:, column])
            mask = xp.arange(rank, **kwargs) == column
            current = xp.where(mask[None, :], current_column[:, None], current)
            if vectors:
                transform = transform - 2 * (transform @ v)[:, None] * xp.conj(v)[None, :]
            return current, transform

        update, basis = loop(n, deflate, (update, basis))
        z = update[:, column]
        squares = xp.abs(z) ** 2
        mass = xp.sum(squares)
        active = (squares > eps**2 * mass) & (weight > 0)
        roots = []
        transformed = []
        columns = []
        for i in range(n):
            higher = active & (indices > i)
            # Weyl's bound brackets the last root; interlacing brackets all others.
            end = xp.min(xp.where(higher, poles, poles[-1] + weight * mass + 1))
            gap = end - poles[i]
            lo = xp.zeros((), dtype=d.dtype, **kwargs)
            hi = gap / 2
            middle_denominator = poles - poles[i] - hi
            safe_middle = xp.where(active & (middle_denominator != 0), middle_denominator, 1)
            middle_value = 1 + weight * xp.sum(xp.where(active, squares / safe_middle, 0))
            # Measure from the nearer endpoint, retaining tiny pole distances
            # even when the reported eigenvalue rounds to that pole.
            direction = xp.astype(xp.where(middle_value < 0, -1, 1), d.dtype)
            anchor = xp.where(middle_value < 0, end, poles[i])
            delta = poles - anchor

            def bisect(_, interval):
                low, high = interval
                mid = low + (high - low) / 2
                denominators = delta - direction * mid
                safe = xp.where(active & (denominators != 0), denominators, 1)
                value = 1 + weight * xp.sum(xp.where(active, squares / safe, 0))
                return xp.where(direction * value < 0, mid, low), xp.where(
                    direction * value >= 0, mid, high
                )

            low, high = loop(100, bisect, (lo, hi))
            shift = low + (high - low) / 2
            root = xp.where(active[i], anchor + direction * shift, poles[i])
            roots.append(root)
            denominator = delta - direction * shift
            safe = xp.where(active & (denominator != 0), denominator, 1)
            q = xp.where(active, z / safe, 0)
            norm = xp.sqrt(xp.sum(xp.abs(q) ** 2))
            q = q / xp.where(norm > 0, norm, 1)
            q = xp.where(active[i], q, xp.astype(indices == i, u.dtype))
            transformed.append(xp.conj(q) @ update)
            if vectors:
                columns.append(basis @ q)
        values = sign * xp.stack(roots)
        u = xp.stack(transformed)
        if vectors:
            basis = xp.stack(columns, axis=1)
    order = xp.argsort(values, stable=True)
    return (values[order], basis[:, order]) if vectors else values[order]


def _jax_band_eigh(ab, *, vectors):
    """Compact LDL inertia bisection and reorthogonalized inverse iteration.

    Tridiagonal values use JAX's native Sturm solver. Wider bands use the same
    inertia characterization with a compact band LDL factorization. No dense
    coefficient is assembled; only a requested eigenbasis has quadratic storage.
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import eigh_tridiagonal

    n = ab.shape[1]
    width = ab.shape[0] - 1
    rows = jnp.arange(n)
    distances = jnp.arange(1, width + 1)
    eps = jnp.finfo(ab.real.dtype).eps
    radius = jnp.zeros(n, dtype=ab.real.dtype)
    for offset in range(1, width + 1):
        edge = jnp.abs(ab[offset, : n - offset])
        radius = radius.at[: n - offset].add(edge).at[offset:].add(edge)
    scale = jnp.maximum(jnp.max(jnp.abs(ab[0].real) + radius), jnp.finfo(ab.real.dtype).tiny)

    def factor(shift):
        def step(j, packed):
            previous = j - distances
            valid = previous >= 0
            previous = jnp.maximum(previous, 0)
            links = jnp.where(valid, packed[distances, previous], 0)
            pivots = packed[0, previous].real
            pivot = ab[0, j].real - shift - jnp.sum(jnp.abs(links) ** 2 * pivots)
            # A negative replacement implements the left limit at a Sturm pole.
            pivot = jnp.where(jnp.abs(pivot) < eps**2 * scale, -(eps**2) * scale, pivot)
            packed = packed.at[0, j].set(pivot)
            for offset in range(1, width + 1):
                mask = valid & (distances + offset <= width)
                cross = packed[jnp.minimum(distances + offset, width), previous]
                correction = jnp.sum(jnp.where(mask, cross * pivots * jnp.conj(links), 0))
                value = (ab[offset, j] - correction) / pivot
                packed = packed.at[offset, j].set(jnp.where(j + offset < n, value, 0))
            return packed

        return jax.lax.fori_loop(0, n, step, jnp.zeros_like(ab))

    if width == 0:
        order = jnp.argsort(ab[0].real, stable=True)
        values = ab[0].real[order]
    elif width == 1:
        values = eigh_tridiagonal(ab[0].real, jnp.abs(ab[1, :-1]), eigvals_only=True)
    else:
        lo = jnp.full(n, jnp.min(ab[0].real - radius) - eps * scale * n)
        hi = jnp.full(n, jnp.max(ab[0].real + radius) + eps * scale * n)

        def bisect(_, bracket):
            low, high = bracket
            mid = low + (high - low) / 2
            negative = jax.lax.map(lambda x: jnp.sum(factor(x)[0].real < 0), mid)
            return jnp.where(negative <= rows, mid, low), jnp.where(negative > rows, mid, high)

        low, high = jax.lax.fori_loop(0, 80, bisect, (lo, hi))
        values = low + (high - low) / 2
    if not vectors:
        return values
    if width == 0:
        return values, jnp.eye(n, dtype=ab.dtype)[:, order]

    def substitute(packed, rhs):
        def forward(j, value):
            previous = j - distances
            links = packed[distances, jnp.maximum(previous, 0)]
            correction = jnp.sum(
                jnp.where(previous >= 0, links * value[jnp.maximum(previous, 0)], 0)
            )
            return value.at[j].set(rhs[j] - correction)

        value = jax.lax.fori_loop(0, n, forward, jnp.zeros_like(rhs)) / packed[0].real

        def backward(t, result):
            j = n - 1 - t
            following = j + distances
            correction = jnp.sum(
                jnp.where(
                    following < n,
                    jnp.conj(packed[distances, j]) * result[jnp.minimum(following, n - 1)],
                    0,
                )
            )
            return result.at[j].set(value[j] - correction)

        return jax.lax.fori_loop(0, n, backward, jnp.zeros_like(rhs))

    def eigenvector(j, basis):
        packed = factor(values[j] + 4 * eps * scale)
        start = jnp.cos((rows + 1) * (j + 1)) + (rows == j)
        start = start.astype(ab.dtype)

        def iterate(_, vector):
            vector = substitute(packed, vector)
            # Two passes keep clustered and exactly repeated eigenspaces orthogonal.
            for _ in range(2):
                vector = vector - basis @ (jnp.conj(basis).T @ vector)
            return vector / jnp.linalg.norm(vector)

        vector = jax.lax.fori_loop(0, 6, iterate, start)
        return basis.at[:, j].set(vector)

    basis = jax.lax.fori_loop(0, n, eigenvector, jnp.zeros((n, n), dtype=ab.dtype))
    return values, basis
