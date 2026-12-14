"""Banded orthogonal elimination and affine recurrences for semiseparable operators."""

from math import prod

import numpy as np

from ...backends.operations import Operations
from ...kernels.cost import Poly
from ...kernels.declare import composite_kernel, kernel, real_inexact
from ...kernels.library import Kernels


def _zeros(shape, like, k, *, real=False):
    dtype = k.dtype_of(like.real.dtype if real else like.dtype)
    return k.zeros(shape, dtype=dtype, like=like)


def _copy(array, backend):
    if backend.name == "jax":
        return array
    if backend.name == "torch":
        return array.clone()
    return array.copy()


def _loop(count, body, initial, *, jax):
    if not count:
        return initial
    if jax:
        from ...backends import jax_loops

        return jax_loops.fori_loop(0, count, body, initial)
    for i in range(count):
        initial = body(i, initial)
    return initial


def _set_at(array, index, value, *, jax):
    if jax:
        return array.at[index].set(value)
    array[index] = value
    return array


def _set_if(active, array, index, value, *, jax):
    if jax:
        from ...backends import jax_loops

        return jax_loops.cond(active, lambda x: x.at[index].set(value), lambda x: x, array)
    if active:
        array[index] = value
    return array


@composite_kernel(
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
def semisep_banded_qr(band, *, backend):
    """Givens QR of a compact band, returning upper bands and rotations.

    The input has equal lower and upper half bandwidths. The upper factor
    has twice the original upper bandwidth. No leading principal minor is
    assumed invertible.
    """
    k = Operations(backend.kernels)
    is_jax = backend.name == "jax"
    n, width = band.shape
    half = (width - 1) // 2
    # Each row stores offsets [-half, 2*half].
    rows = k.concatenate((band, _zeros((n, half), band, k)), axis=1)
    cosine = _zeros((n, half), band, k, real=True)
    sine = _zeros((n, half), band, k)
    offsets = k.arange(band, n=2 * half + 1)

    def column(i, data):
        def eliminate(jj, data):
            rows, cosine, sine = data
            delta = jj + 1
            active = i + delta < n
            j = k.where(active, i + delta, n - 1) if is_jax else min(i + delta, n - 1)
            first = rows[i, half + offsets]
            second = rows[j, half + offsets - delta]
            a, b = first[0], second[0]
            aa, bb = k.abs(a), k.abs(b)
            scale = k.maximum(aa, bb)
            safe = k.where(scale == 0, 1, scale)
            norm = safe * k.sqrt((aa / safe) ** 2 + (bb / safe) ** 2)
            norm = k.where(norm == 0, 1, norm)
            phase = a / k.where(aa == 0, 1, aa)
            phase = k.where(aa == 0, 1, phase)
            if is_jax:
                c = k.where(active, aa / norm, 1)
                s = k.where(active, phase * k.conj(b) / norm, 0)
            else:
                c = aa / norm if active else aa * 0 + 1
                s = phase * k.conj(b) / norm if active else b * 0
            c = k.where((aa == 0) & (bb == 0), 1, c)
            updated = c * first + s * second
            other = -k.conj(s) * first + c * second
            rows = _set_at(rows, (i, half + offsets), updated, jax=is_jax)
            # The inactive last-row rotation is the identity; do not write it twice.
            rows = _set_if(active, rows, (j, half + offsets - delta), other, jax=is_jax)
            cosine = _set_at(cosine, (i, jj), c, jax=is_jax)
            sine = _set_at(sine, (i, jj), s, jax=is_jax)
            return rows, cosine, sine

        return _loop(half, eliminate, data, jax=is_jax)

    rows, cosine, sine = _loop(n, column, (rows, cosine, sine), jax=is_jax)
    upper = rows[:, half:]
    scale = k.max(k.abs(band)) if n else k.sum(k.abs(band))
    # Relative to the original band, not to individual (possibly zero) pivots.
    threshold = np.finfo(k.dtype_of(band.dtype)).eps * max(1, width) * scale
    valid = k.all(k.isfinite(upper)) & k.all(k.abs(upper[:, 0]) > threshold)
    return upper, cosine, sine, valid


@composite_kernel(
    result=lambda upper, cosine, sine, rhs, **_: (rhs.shape, rhs.dtype),
    flops=lambda upper, cosine, sine, rhs, **_: 16 * prod(rhs.shape) * upper.shape[1],
    memory=lambda upper, cosine, sine, rhs, **_: 4 * prod(rhs.shape),
    depth=lambda upper, cosine, sine, rhs, **_: upper.shape[0] * upper.shape[1],
)
def semisep_qr_substitute(upper, cosine, sine, rhs, *, transposed=False, backend):
    """Apply the saved rotations and substitute through the upper band."""
    n, width = upper.shape
    half = (width - 1) // 2
    if not n:
        return rhs
    k = Operations(backend.kernels)
    is_jax = backend.name == "jax"
    offsets = k.arange(upper, n=width - 1) + 1
    values = _copy(rhs, backend)

    def column(ii, values):
        i = n - 1 - ii if transposed else ii

        def rotate(jj, values):
            delta = half - jj if transposed else jj + 1
            active = i + delta < n
            j = k.where(active, i + delta, n - 1) if is_jax else min(i + delta, n - 1)
            a, b = _copy(values[i], backend), _copy(values[j], backend)
            c, s = cosine[i, delta - 1], sine[i, delta - 1]
            if transposed:
                first, second = c * a - k.conj(s) * b, s * a + c * b
            else:
                first, second = c * a + s * b, -k.conj(s) * a + c * b
            values = _set_at(values, i, first, jax=is_jax)
            return _set_if(active, values, j, second, jax=is_jax)

        return _loop(half, rotate, values, jax=is_jax)

    if transposed:
        # M = Q* R, so M^T x = b first solves R^T z = b and then
        # applies the transposes of the rotations in reverse order.
        def forward(i, values):
            index = i - offsets
            clipped = k.maximum(index, 0)
            coeff = k.where(index >= 0, upper[clipped, offsets], 0)
            tail = k.sum(coeff[:, None] * values[clipped], axis=0)
            return _set_at(values, i, (values[i] - tail) / upper[i, 0], jax=is_jax)

        values = _loop(n, forward, values, jax=is_jax)
        return _loop(n, column, values, jax=is_jax)

    def back(j, values):
        i = n - 1 - j
        index = i + offsets
        clipped = k.where(index < n, index, n - 1)
        coeff = k.where(index < n, upper[i, 1:], 0)
        tail = k.sum(coeff[:, None] * values[clipped], axis=0)
        return _set_at(values, i, (values[i] - tail) / upper[i, 0], jax=is_jax)

    values = _loop(n, column, values, jax=is_jax)
    return _loop(n, back, values, jax=is_jax)


@composite_kernel(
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
def matrix_affine_prefix(transfer, source, *, backend):
    """States before each step of s[i+1] = transfer[i] s[i] + source[i]."""
    n = source.shape[0]
    if not n:
        return source
    k = Operations(backend.kernels)
    if backend.name == "jax":
        from ...backends import jax_loops

        def compose(left, right):
            a, b = left
            c, d = right
            return c @ a, c @ b + d

        _, ends = jax_loops.associative_scan(compose, (transfer, source))
    else:
        # Hillis-Steele: each level is one batched matrix multiplication.
        # There is no loop over time steps on either eager backend.
        maps, ends = transfer, source
        stride = 1
        while stride < n:
            tail = maps[stride:] @ ends[:-stride] + ends[stride:]
            products = maps[stride:] @ maps[:-stride]
            ends = k.concatenate((ends[:stride], tail))
            maps = k.concatenate((maps[:stride], products))
            stride *= 2
    return k.concatenate((_zeros((1, *source.shape[1:]), source, k), ends[:-1]))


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


@composite_kernel(
    result=lambda matrix, rhs: ((rhs.shape, rhs.dtype), ((), "bool")),
    flops=lambda matrix, rhs: (
        4 * prod(matrix.shape) * matrix.shape[-1] + 4 * prod(rhs.shape) * matrix.shape[-1]
    ),
    memory=lambda matrix, rhs: 4 * (prod(matrix.shape) + prod(rhs.shape)),
)
def mimo_block_solve(matrix, rhs, *, backend):
    """Solve independent square blocks with equation-based native derivatives."""
    k = Operations(backend.kernels)
    if not matrix.shape[-1]:
        return rhs, k.all(k.isfinite(rhs))
    value, valid = k.solve_checked(matrix, rhs)
    return value, valid & k.all(k.isfinite(matrix))


@composite_kernel(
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
def semisep_structured_action(
    d, u, v, w, left, right, rhs, *, chunk_size=1, inverse=False, backend
):
    """Compact UT elimination for diagonal-minus-low-rank state transitions.

    The unit lower triangle has chunk_size * update_rank coordinates.
    No state-by-state matrix is allocated or multiplied.
    """
    k = Operations(backend.kernels)
    n, state = u.shape
    rank = left.shape[-1]
    width = chunk_size
    count = (n + width - 1) // width
    pad = count * width - n
    finite = k.all(k.isfinite(rhs))
    for a in (d, u, v, w, left, right):
        finite = finite & k.all(k.isfinite(a))
    if inverse:
        finite = finite & k.all(d != 0)

    def blocks(a, fill=0):
        tail = _zeros((pad, *a.shape[1:]), a, k) + fill
        return k.reshape(k.concatenate((a, tail)), shape=(count, width, *a.shape[1:]))

    d, u, v, w, left, right, x = (
        blocks(a, fill)
        for a, fill in ((d, 1), (u, 0), (v, 0), (w, 1), (left, 0), (right, 0), (rhs, 0))
    )
    vh = k.conj(right)
    zero = _zeros((count, state), u, k)
    one = zero + 1
    # P[i,j] = product(w[j:i]); explicit products avoid division by
    # zero decays and cancellation in prefix quotients.
    products = []
    for i in range(width + 1):
        row = [zero] * (width + 1)
        product = one
        row[i] = product
        for j in range(i - 1, -1, -1):
            product = w[:, j] * product
            row[j] = product
        products.append(k.concatenate(tuple(a[:, None] for a in row), axis=1))
    products = k.concatenate(tuple(a[:, None] for a in products), axis=1)
    prefix = products[:, :width, 0]
    propagation = products[:, :width, 1:]
    # propagation[i,j] vanishes unless j < i.
    cross = k.einsum(vh, propagation, left, subscripts="bidr,bijd,bjds->birjs")
    cross = k.reshape(cross, shape=(count, width * rank, width * rank))
    dtype = k.dtype_of(u.dtype)
    unit = k.one_hot(k.arange(u, n=width * rank), n=width * rank, dtype=dtype)
    triangle = cross + unit
    incoming_update = k.reshape(vh * prefix[:, :, :, None], shape=(count, width, state, rank))
    incoming_update = k.reshape(
        k.moveaxis(incoming_update, source=3, destination=2),
        shape=(count, width * rank, state),
    )
    injection = w * v
    forcing = k.einsum(vh, propagation, injection, subscripts="bidr,bijd,bjd->birj")
    eye = k.one_hot(k.arange(u, n=width), n=width, dtype=dtype)
    forcing = forcing + k.einsum(vh, v, eye, subscripts="bidr,bid,ij->birj")
    forcing = k.reshape(forcing, shape=(count, width * rank, width))
    solved = k._semiseparable_block_solve(
        triangle, k.concatenate((forcing, incoming_update), axis=2)
    )
    zx, zh = solved[:, :, :width], solved[:, :, width:]
    output_update = k.einsum(u, propagation, left, subscripts="bid,bijd,bjdr->bijr")
    output_update = k.reshape(output_update, shape=(count, width, width * rank))
    local = k.einsum(u, propagation, injection, subscripts="bid,bijd,bjd->bij") - output_update @ zx
    response = u * prefix - output_update @ zh
    outgoing = products[:, width, 1:]
    panel = k.reshape(
        k.moveaxis(outgoing[:, :, :, None] * left, source=2, destination=1),
        shape=(count, state, width * rank),
    )
    inject = k.moveaxis(outgoing * injection, source=2, destination=1) - panel @ zx
    decay = products[:, width, 0]
    if inverse:
        local = local + d[:, :, None] * eye
        solved = k._semiseparable_block_solve(local, k.concatenate((x, response), axis=2))
        values, response = solved[:, :, : rhs.shape[1]], solved[:, :, rhs.shape[1] :]
    else:
        values = local @ x

    initial = _zeros((state, rhs.shape[1]), rhs, k)

    def step(state_value, arrays):
        dec, pan, coord, inj, resp, source, value = arrays
        emitted = value - resp @ state_value if inverse else value + resp @ state_value
        inputs = emitted if inverse else source
        updated = dec[:, None] * state_value - pan @ (coord @ state_value) + inj @ inputs
        return updated, emitted

    arrays = (decay, panel, zh, inject, response, x, values)
    _, outputs = k.scan(step, initial, arrays)
    result = k.reshape(outputs, shape=(count * width, rhs.shape[1]))[:n]
    valid = finite & k.all(k.isfinite(solved)) & k.all(k.isfinite(result))
    return result, valid


KERNELS = Kernels(
    semisep_banded_qr,
    semisep_qr_substitute,
    matrix_affine_prefix,
    diagonal_affine_prefix,
    mimo_block_solve,
    semisep_structured_action,
)

semisep_banded_qr = KERNELS.entry(semisep_banded_qr)
semisep_qr_substitute = KERNELS.entry(semisep_qr_substitute)
matrix_affine_prefix = KERNELS.entry(matrix_affine_prefix)
mimo_block_solve = KERNELS.entry(mimo_block_solve)
semisep_structured_action = KERNELS.entry(semisep_structured_action)
