"""Scan, chunked apply, substitution, and factor recurrences.

These routines use array generators and the operator's recurrence accessors;
they do not import operator classes or planning rules.
"""

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype, working_dtype
from ...ir import check, guard
from ...kernels.scans import (
    length,
    semiseparable_associative_scan,
    semiseparable_block_solve,
    semiseparable_chunk_trial,
    semiseparable_factor_scan,
    semiseparable_scan,
)
from ...operators.helpers import promote_dtypes


def _cast(x, dtype):
    return x if x is None or canonical_dtype(x) == dtype else k.astype(x, dtype=dtype)


def _transposed(a):
    return a.orientation in ("transpose", "adjoint")


def _transpose(x):
    return k.moveaxis(x, source=-1, destination=-2)


def _ordered(generators, reverse, dtype):
    return tuple(_cast(k.flip(x) if reverse and x is not None else x, dtype) for x in generators)


def _diagonal(a):
    return _oriented_entries(a, a.diagonal)


def _oriented_entries(a, values):
    return k.conj(values) if a.orientation in ("conjugate", "adjoint") else values


def _directions(a):
    return a._directions()


def _apply(a, x):
    dtype = promote_dtypes(a.dtype, canonical_dtype(x))
    x = _cast(x, dtype)
    n = int(a.shape[0])
    vector = len(x.shape) == 1
    if vector:
        x = k.reshape(x, shape=(n, 1))
    out = _cast(_diagonal(a), dtype)[:, None] * x
    if n > 1 and int(x.shape[1]):
        for generators, reverse in zip(a._sides(), _directions(a), strict=True):
            u, _, _ = generators
            if not int(u.shape[1]):
                continue
            generators = _ordered(generators, reverse, dtype)
            rhs = k.flip(x) if reverse else x
            block = a.chunk_size or 1
            part = (
                _checked_chunked(generators, rhs, block)
                if 1 < block < n
                else _substitute(generators, rhs)
            )
            out = out + (k.flip(part) if reverse else part)
    return k.reshape(out, shape=(n,)) if vector else out


def _advance(a, state, *, diagonal):
    if a is None:
        return state
    return a[..., :, None] * state if diagonal else k.matmul(a, state)


def _steps(transitions):
    return transitions is not None and len(transitions.shape) == 2


def _diagonal_steps(transitions):
    return transitions is None or _steps(transitions)


def _substitute(generators, rhs, pivots=None, *, parallel=True):
    """Sweep in traversal order, carrying the state of previously visited columns."""
    u, v, transitions = generators
    n, rank = u.shape
    if not int(n):
        return rhs
    state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)
    diagonal = _steps(transitions)

    def step(state, u, v, x, *extra):
        emitted = k.matmul(u, state)
        if pivots is None:
            value, source = emitted, x
        else:
            pivot, *extra = extra
            value = source = (x - emitted) / pivot
        transition = extra[0] if extra else None
        return _advance(transition, state + v[:, None] * source, diagonal=diagonal), value

    values = (u, v, rhs) if pivots is None else (u, v, rhs, pivots)
    scan = (
        semiseparable_associative_scan
        if parallel and pivots is None and _diagonal_steps(transitions)
        else semiseparable_scan
    )
    _, result = scan(step, state, *values, *_outgoing_steps(transitions))
    return result


def _identity_steps(a, count):
    rank = a.shape[-1]
    unit = (
        k.ones((1, rank), dtype=a.dtype, like=a)
        if _steps(a)
        else k.one_hot(k.arange(a, n=rank), n=rank, dtype=a.dtype)[None, :, :]
    )
    return k.broadcast_to(unit, shape=(count, *unit.shape[1:]))


def _outgoing_steps(transitions):
    if transitions is None:
        return ()
    return (k.concatenate((transitions, _identity_steps(transitions, 1))),)


def _product_range(x, width):
    """Leave normal-range headroom for products and sums of width terms."""
    if np.dtype(x.dtype).kind not in "fc":
        return k.all(k.isfinite(x))
    precision = np.finfo(x.dtype)
    magnitude = k.component_abs(x)
    low, high = np.sqrt(4 * precision.tiny), np.sqrt(precision.max) / (4 * max(width, 1))
    return k.all(
        k.logical_and(
            k.isfinite(x),
            k.where(k.eq(x, 0), True, k.logical_and(k.ge(magnitude, low), k.le(magnitude, high))),
        )
    )


def _checked_chunked(generators, rhs, block, pivots=None):
    u, v, transitions = generators
    diagonal = () if pivots is None else (pivots,)
    steps = () if transitions is None else (transitions,)

    def trial(u, v, rhs, *extra):
        diagonal = extra[:1] if pivots is not None else ()
        steps = extra[1:] if diagonal else extra
        return _chunked((u, v, steps[0] if steps else None), rhs, block, *diagonal)

    def fallback(u, v, rhs, *extra):
        diagonal = extra[:1] if pivots is not None else ()
        steps = extra[1:] if diagonal else extra
        return _substitute((u, v, steps[0] if steps else None), rhs, *diagonal, parallel=False)

    return semiseparable_chunk_trial(trial, fallback, u, v, rhs, *diagonal, *steps)


def _chunked(generators, rhs, block, pivots=None):
    """Batch the local triangle, incoming response and outgoing state products.

    The local triangles have at most block² entries each. The inter-block sweep
    carries a state between blocks (Dao and Gu, ICML 2024, §6). With pivots,
    eliminate each block before propagating its closed-loop state transition.
    Return the result and whether the block arithmetic stayed in range.
    """
    u, v, transitions = generators
    n, rank = u.shape
    n = int(n)
    count = (n + block - 1) // block
    pad = count * block - n

    def blocks(x):
        return k.reshape(k.pad(x, after=pad), shape=(count, block, *x.shape[1:]))

    u, v, x = map(blocks, (u, v, rhs))
    width = max(block, int(rank), int(rhs.shape[1]))
    safe = k.logical_and(_product_range(u, width), _product_range(v, width))
    safe = k.logical_and(safe, _product_range(x, width))
    diagonal = _steps(transitions)
    if transitions is None:
        injection = _transpose(v)
        local = k.tril(k.matmul(u, injection), k=-1)
        incoming = u
        transfer = None
    else:
        t = k.concatenate((_identity_steps(transitions, 1), transitions))
        if pad:
            t = k.concatenate((t, _identity_steps(transitions, pad)))
        t = k.reshape(t, shape=(count, block, *t.shape[1:]))
        local, incoming, injection, transfer, valid = _chunk_coefficients(u, v, t, transitions)
        safe = k.logical_and(safe, valid)

    if pivots is not None:
        unit = k.one_hot(k.arange(u, n=block), n=block, dtype=rhs.dtype)
        padded = k.concatenate((pivots, k.ones((pad,), dtype=rhs.dtype, like=rhs)))
        d = k.reshape(padded, shape=(count, block))
        local = local + d[:, :, None] * unit
        solved = semiseparable_block_solve(local, k.concatenate((x, incoming), axis=2))
        y, response = solved[:, :, : rhs.shape[1]], solved[:, :, rhs.shape[1] :]
        unit = k.one_hot(k.arange(u, n=rank), n=rank, dtype=rhs.dtype)
        if transfer is None:
            transfer = k.broadcast_to(unit, shape=(count, rank, rank))
        elif diagonal:
            transfer = transfer[:, :, None] * unit
        transfer = transfer - k.matmul(injection, response)
        source = k.matmul(injection, y)
        state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)

        def inter_block(state, source, transfer):
            return k.matmul(transfer, state) + source, state

        _, starts = semiseparable_associative_scan(
            inter_block, state, source, transfer, block_sources=True, dense_transfers=True
        )
        out = y - k.matmul(response, starts)
        # Check elimination before accepting it, including with check=False. A
        # local coefficient or response can overflow even when substitution works.
        left, coupling = k.matmul(local, out), k.matmul(incoming, starts)
        scale = k.maximum(k.abs(x), k.maximum(k.abs(left), k.abs(coupling)))
        tolerance = 32 * (block + int(rank)) * np.finfo(rhs.dtype).eps
        valid = k.all(
            k.logical_and(
                k.logical_and(k.isfinite(out), k.isfinite(scale)),
                k.le(k.abs((x - coupling) - left), tolerance * scale),
            )
        )
        return k.reshape(out, shape=(count * block, rhs.shape[1]))[:n], k.logical_and(safe, valid)

    local = k.matmul(local, x)
    source = k.matmul(injection, x)
    state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)

    def inter_block(state, source, *step):
        transition = step[0] if step else None
        return _advance(transition, state, diagonal=diagonal) + source, state

    transfers = () if transfer is None else (transfer,)
    if _diagonal_steps(transitions):
        _, starts = semiseparable_associative_scan(
            inter_block, state, source, *transfers, block_sources=True
        )
    else:
        _, starts = semiseparable_scan(inter_block, state, source, *transfers)
    out = local + k.matmul(incoming, starts)
    return k.reshape(out, shape=(count * block, rhs.shape[1]))[:n], k.logical_and(
        safe, k.all(k.isfinite(out))
    )


def _chunk_coefficients(u, v, steps, transitions):
    """Propagate local input columns and the incoming state basis in parallel.

    A boundary state follows the last generator injection of its chunk; the
    first transition in the next chunk transports it to that chunk's first row.
    """
    count, block, rank = u.shape
    diagonal = _steps(transitions)
    transfer = _identity_steps(transitions, count)
    unit = k.one_hot(k.arange(u, n=block), n=block, dtype=u.dtype)
    state = k.zeros((count, rank, block), dtype=u.dtype, like=u)
    width = max(int(block), int(rank))
    valid = _product_range(steps, width)
    local, incoming = [], []
    for i in range(int(block)):
        step, row = steps[:, i], u[:, i : i + 1]
        state = _advance(step, state, diagonal=diagonal)
        local.append(k.matmul(row, state))
        if diagonal:
            transfer = step * transfer
            incoming.append(row * transfer[:, None, :])
        else:
            transfer = k.matmul(step, transfer)
            incoming.append(k.matmul(row, transfer))
        state = state + v[:, i, :, None] * unit[i]
        valid = k.logical_and(valid, _product_range(transfer, width))
        valid = k.logical_and(valid, _product_range(state, width))
    return (
        k.concatenate(tuple(local), axis=1),
        k.concatenate(tuple(incoming), axis=1),
        state,
        transfer,
        valid,
    )


def _side_bound(generators, reverse, dtype):
    u, v, transitions = (
        k.abs(x) if x is not None else None for x in _ordered(generators, reverse, dtype)
    )
    n, rank = map(int, u.shape)
    if n < 2 or not rank:
        return k.sum(u[:0])
    state = k.zeros((rank, 1), dtype=u.dtype, like=u)

    def step(state, u, v, *a):
        transition = a[0] if a else None
        updated = _advance(transition, state + v[:, None], diagonal=_steps(transitions))
        return updated, k.matmul(u, updated)

    steps = () if transitions is None else (transitions,)
    _, rows = semiseparable_scan(step, state, u[1:], v[:-1], *steps)
    # An absolute row sum bounds the row's Euclidean length.
    return length(rows)


def _valid_pivots(pivots):
    return k.all(k.logical_and(k.isfinite(pivots), k.ne(pivots, 0)))


def _solve_triangle(triangle, vector):
    (reverse,) = _directions(triangle)
    dtype = working_dtype(triangle.dtype, canonical_dtype(vector))
    values = _cast(_diagonal(triangle), dtype)
    rhs = _cast(vector, dtype)
    rhs = k.flip(rhs) if reverse else rhs
    pivots = k.flip(values) if reverse else values
    generators = _ordered(triangle._sides()[0], reverse, dtype)
    if len(vector.shape) == 1:
        rhs = rhs[:, None]
    block = triangle.chunk_size or 1
    if 1 < block < triangle.shape[0] and int(generators[0].shape[1]) and int(rhs.shape[1]):
        result = _checked_chunked(generators, rhs, block, pivots)
    else:
        result = _substitute(generators, rhs, pivots)
    if len(vector.shape) == 1:
        result = result[:, 0]
    return guard(k.flip(result) if reverse else result, check(_valid_pivots(pivots)))


def _congruence(a, state, *, diagonal):
    if a is None:
        return state
    if diagonal:
        return (a[:, None] * state) * k.conj(a)
    return k.matmul(k.matmul(a, state), k.conj(_transpose(a)))


def cholesky_generators(a):
    """Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns."""
    dtype = working_dtype(a.dtype)
    u, v, transitions = _ordered(a._lower(), False, dtype)
    diagonal = _cast(a.diagonal, dtype)
    n, rank = map(int, u.shape)
    state = k.zeros((rank, rank), dtype=dtype, like=u)

    def step(state, u, v, diagonal, *a):
        correction = k.matmul(state, k.conj(u))
        pivot = k.sqrt(k.real(diagonal) - k.real(k.matmul(u, correction)))
        column = (v - correction) / pivot
        transition = a[0] if a else None
        updated = _congruence(
            transition, state + k.outer(column, k.conj(column)), diagonal=_steps(transitions)
        )
        return updated, pivot, column

    if n:
        _, root, columns = semiseparable_factor_scan(
            step, state, u, v, diagonal, *_outgoing_steps(transitions)
        )
    else:
        root, columns = k.real(diagonal), v
    real_diagonal = k.all(k.eq(k.imag(diagonal), 0))
    valid = k.logical_and(real_diagonal, k.all(k.logical_and(k.isfinite(root), k.gt(root, 0))))
    return root, u, columns, transitions, valid


def inverse_diagonal(factor, result_dtype):
    """Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian."""
    (reverse,) = _directions(factor)
    dtype = working_dtype(factor.dtype)
    u, v, transitions = _ordered(factor._sides()[0], reverse, dtype)
    n, rank = map(int, u.shape)
    pivots = _cast(_diagonal(factor), dtype)
    pivots = k.flip(pivots) if reverse else pivots
    gram = k.zeros((rank, rank), dtype=dtype, like=u)

    def step(gram, u, v, pivot, *a):
        image = k.matmul(gram, v)
        energy = k.real(k.matmul(k.conj(v), image))
        inverse_pivot = 1 / k.abs(pivot)
        value = ((1 + energy) * inverse_pivot) * inverse_pivot
        row = u / pivot
        cross = k.outer(image, row)
        rank_one = k.outer(k.conj(row), row)
        updated = gram - cross - k.conj(_transpose(cross)) + (1 + energy) * rank_one
        transition = a[0] if a else None
        return _congruence(transition, updated, diagonal=_steps(transitions)), value

    if n:
        # Propagate the tail Gramian backward by Aᴴ G A.
        steps = ()
        if transitions is not None:
            adjoint = k.conj(transitions if _steps(transitions) else _transpose(transitions))
            steps = _outgoing_steps(k.flip(adjoint))
        _, diagonal = semiseparable_scan(step, gram, k.flip(u), k.flip(v), k.flip(pivots), *steps)
        if not reverse:
            diagonal = k.flip(diagonal)
    else:
        diagonal = k.real(pivots)
    valid = _valid_pivots(pivots) & k.all(k.isfinite(diagonal) & (diagonal >= 0))
    return guard(_cast(diagonal, result_dtype), check(valid))


def _full_steps(transitions, n, rank, like, dtype):
    unit = k.one_hot(k.arange(like, n=rank), n=rank, dtype=dtype)
    if transitions is None:
        return k.broadcast_to(unit, shape=(max(0, n - 1), rank, rank))
    transitions = _cast(transitions, dtype)
    return transitions[:, :, None] * unit if _steps(transitions) else transitions


def general_band(a, dtype):
    """Embed both generator recurrences in a banded system with unit state pivots.

    The Schur complement on the scalar coordinates is exactly the original
    operator. Its determinant is unchanged. Band QR costs O(n (rL+rU+1)^3)
    and stores O(n (rL+rU+1)^2) entries, including dense transitions.
    """
    sides = a._sides()[::-1] if _transposed(a) else a._sides()
    (u, v, t), (p, q, z) = tuple(tuple(_cast(x, dtype) for x in side) for side in sides)
    n, rl, ru = map(int, (a.shape[0], u.shape[1], p.shape[1]))
    stride = 1 + rl + ru
    t = _full_steps(t, n, rl, u, dtype)
    z = _full_steps(z, n, ru, p, dtype)

    def zero(rows, cols):
        return k.zeros((n, rows, cols), dtype=dtype, like=u)

    def unit(rank):
        eye = k.one_hot(k.arange(u, n=rank), n=rank, dtype=dtype)
        return k.broadcast_to(eye, shape=(n, rank, rank))

    diagonal = _cast(_diagonal(a), dtype)
    center = k.concatenate(
        (
            k.concatenate((diagonal[:, None, None], u[:, None, :], p[:, None, :]), axis=2),
            k.concatenate((zero(rl, 1), unit(rl), zero(rl, ru)), axis=2),
            k.concatenate((zero(ru, 1), zero(ru, rl), unit(ru)), axis=2),
        ),
        axis=1,
    )
    tv = k.matmul(t, v[:-1, :, None])
    zq = k.matmul(z, q[1:, :, None])
    left = k.concatenate(
        (
            zero(1, stride),
            k.concatenate((-k.pad(tv, before=1), -k.pad(t, before=1), zero(rl, ru)), axis=2),
            zero(ru, stride),
        ),
        axis=1,
    )
    right = k.concatenate(
        (
            zero(1 + rl, stride),
            k.concatenate((-k.pad(zq, after=1), zero(ru, rl), -k.pad(z, after=1)), axis=2),
        ),
        axis=1,
    )
    blocks = k.reshape(k.concatenate((left, center, right), axis=2), shape=(n * stride, 3 * stride))
    # Translate three neighboring blocks to diagonals relative to each row.
    half = 2 * stride - 1
    row = k.arange(u, n=n * stride)
    local = k.reshape(k.broadcast_to(k.arange(u, n=stride), shape=(n, stride)), shape=(n * stride,))
    offset = k.arange(u, n=2 * half + 1) - half
    column = local[:, None] + offset + stride
    valid = (column >= 0) & (column < 3 * stride)
    clipped = k.maximum(0, k.where(column < 3 * stride, column, 3 * stride - 1))
    indices = row[:, None] * (3 * stride) + clipped
    band = k.gather(k.reshape(blocks, shape=(n * stride * 3 * stride,)), indices)
    return k.where(valid, band, 0), stride


def general_qr(a, dtype):
    from ...kernels.semisep_mimo import semisep_banded_qr

    band, stride = general_band(a, dtype)
    return (*semisep_banded_qr(band), stride)


def general_substitute(factors, vector, *, transposed=False):
    from ...kernels.semisep_mimo import semisep_qr_substitute

    upper, cosine, sine, valid, stride = factors
    rhs = vector[:, None] if len(vector.shape) == 1 else vector
    padding = k.zeros((rhs.shape[0], stride - 1, rhs.shape[1]), dtype=rhs.dtype, like=rhs)
    extended = k.reshape(
        k.concatenate((rhs[:, None, :], padding), axis=1), shape=(upper.shape[0], rhs.shape[1])
    )
    result = semisep_qr_substitute(upper, cosine, sine, extended, transposed=transposed)[::stride]
    result = result[:, 0] if len(vector.shape) == 1 else result
    return guard(result, check(valid & k.all(k.isfinite(result))))


def block_data(a, dtype):
    """Read an oriented block recurrence in its traversal order."""
    transition, b, c, d = tuple(_cast(x, dtype) for x in (a.transitions, a.b, a.c, a.d))
    if a.orientation in ("conjugate", "adjoint"):
        transition, b, c, d = tuple(k.conj(x) for x in (transition, b, c, d))
    if _transposed(a):
        transition, b, c, d = tuple(k.flip(_transpose(x)) for x in (transition, c, b, d))
    return transition, b, c, d


def block_action(a, vector, *, inverse=False):
    from ...kernels.semisep_mimo import matrix_affine_prefix, mimo_block_solve

    dtype = (
        working_dtype(a.dtype, canonical_dtype(vector))
        if inverse
        else promote_dtypes(a.dtype, canonical_dtype(vector))
    )
    transition, b, c, d = block_data(a, dtype)
    n = int(b.shape[0])
    vector_rhs = len(vector.shape) == 1
    columns = 1 if vector_rhs else vector.shape[1]
    inputs = k.reshape(_cast(vector, dtype), shape=(n, d.shape[2], columns))
    if _transposed(a):
        inputs = k.flip(inputs)
    if inverse:
        solved, valid = mimo_block_solve(d, k.concatenate((inputs, c), axis=2))
        inputs, response = solved[:, :, :columns], solved[:, :, columns:]
        transition = transition - k.matmul(b, response)
    source = k.matmul(b, inputs)
    starts = matrix_affine_prefix(transition, source)
    values = (
        inputs - k.matmul(response, starts)
        if inverse
        else k.matmul(c, starts) + k.matmul(d, inputs)
    )
    if _transposed(a):
        values = k.flip(values)
    shape = (a.shape[0],) if vector_rhs else (a.shape[0], columns)
    values = k.reshape(values, shape=shape)
    return guard(values, check(valid)) if inverse else values


def parallel_triangle(triangle, vector):
    """Close the scalar pivot feedback, then scan dense affine transitions."""
    from ...kernels.semisep_mimo import matrix_affine_prefix

    dtype = working_dtype(triangle.dtype, canonical_dtype(vector))
    (reverse,) = _directions(triangle)
    u, v, t = _ordered(triangle._sides()[0], reverse, dtype)
    n, rank = map(int, u.shape)
    pivots = _cast(_diagonal(triangle), dtype)
    pivots = k.flip(pivots) if reverse else pivots
    rhs = _cast(vector, dtype)
    rhs = rhs[:, None] if len(rhs.shape) == 1 else rhs
    rhs = k.flip(rhs) if reverse else rhs
    t = _full_steps(t, n, rank, u, dtype)
    unit = k.one_hot(k.arange(u, n=rank), n=rank, dtype=dtype)
    t = k.concatenate((t, unit[None])) if n else t
    valid = _valid_pivots(pivots)
    divisor = k.where(k.ne(pivots, 0), pivots, 1)
    response = u / divisor[:, None]
    source = rhs / divisor[:, None]
    transfer = t - k.matmul(t, v[:, :, None] * response[:, None, :])
    injection = k.matmul(t, v[:, :, None] * source[:, None, :])
    starts = matrix_affine_prefix(transfer, injection)
    values = source - k.sum(response[:, :, None] * starts, axis=1)
    values = k.flip(values) if reverse else values
    return guard(values[:, 0] if len(vector.shape) == 1 else values, check(valid))
