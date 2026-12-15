"""Numerical block-banded factorizations, scans, solves, and exact assemblies."""

from functools import reduce
from math import prod
from operator import add

from ... import kernels as k
from ...backends import canonical_dtype, working_dtype
from ...checks import resolved, structure_tolerance
from ...families.banded import Banded, banded
from ...families.dense import Dense
from ...fields import array_leaves
from ...ir import ask, guard, require, verify_promise
from ...kernels.banded_spectral import (
    block_cyclic_selected,
    block_cyclic_slogdet,
    block_cyclic_solve,
    reblock_bands,
)
from ...kernels.scans import (
    semiseparable_factor_scan,
    semiseparable_scan,
    structured_bidiagonal_scan,
)
from ...methods import CyclicReduction
from ...operators import (
    Array,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    MappedDirectSum,
    Operator,
    Product,
    Sum,
    diag,
    identity,
)
from ...operators.builders import permutation_from_bijection
from ...properties import assume, hermitian, isometric, positive_definite, unitary
from ...queries import apply, solve, working_precision
from ...rules import forms
from ...rules.core import properties_of
from .operators import (
    BandedQ,
    BlockBanded,
    BlockBidiagonal,
    _adjoint,
    _band_length,
    _cast,
    _plane_action,
    _rotate_rows,
    _stack,
    _transpose,
)


def _is_tridiagonal(a):
    return (
        0 < a.blocks[0] == a.blocks[1]
        and a.bands[0].shape[1] == a.bands[0].shape[2]
        and all(abs(offset) <= 1 for offset in a.offsets)
    )


def _tridiagonal(a, dtype):
    bands = dict(a._bands())
    count, width = a.blocks[0], a.bands[0].shape[1]
    return tuple(
        _cast(bands[offset], dtype)
        if offset in bands
        else k.zeros((count - abs(offset), width, width), dtype=dtype, like=a.bands[0])
        for offset in (-1, 0, 1)
    )


def _block_diagonal(blocks):
    count, width, _ = blocks.shape
    indices = k.mul(k.arange(blocks, n=width), int(width) + 1)
    entries = k.reshape(blocks, shape=(count, width * width))
    return _transpose(k.gather(_transpose(entries), indices))


def _adjoints_agree(blocks, opposite):
    adjoint = _adjoint(opposite)
    magnitude = k.maximum(k.abs(blocks), k.abs(adjoint))
    if blocks.shape[0] == 0 or blocks.shape[-1] == 0:
        return k.all(k.isfinite(magnitude))
    scale = k.reshape(k.max(magnitude, axis=(-2, -1)), shape=(blocks.shape[0], 1, 1))
    close = (
        k.abs(blocks - adjoint) <= structure_tolerance(blocks.shape[-1], magnitude.dtype) * scale
    )
    return k.all(k.isfinite(magnitude) & close)


def block_tridiagonal_cholesky(a: BlockBanded) -> Operator:
    """Eliminate one block at a time to factor A = L Lᴴ, with bidiagonal L."""
    lower, diagonal, upper = _tridiagonal(a, working_precision(a))
    state = k.zeros(diagonal.shape[1:], dtype=diagonal.dtype, like=diagonal)

    def step(correction, block, below):
        factor = k.cholesky(block - correction)
        off = _adjoint(k.solve_triangular(factor, _adjoint(below), lower=True))
        return k.matmul(off, _adjoint(off)), factor, off

    _, factors, off = semiseparable_factor_scan(step, state, diagonal, k.pad(lower, after=1))
    is_hermitian = _adjoints_agree(diagonal, diagonal) & _adjoints_agree(upper, lower)
    status = verify_promise(positive_definite, a, is_hermitian & k.all(k.isfinite(factors)))
    root = BlockBidiagonal(guard(factors, status), guard(off[:-1], status))
    return root @ root.H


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


def block_tridiagonal_lu(a: BlockBanded) -> Operator:
    """Eliminate block rows with partial pivoting inside each diagonal block."""
    lower, diagonal, upper = _tridiagonal(a, working_precision(a))
    count, width, _ = diagonal.shape
    state = k.zeros((2 * width, width), dtype=diagonal.dtype, like=diagonal)
    identity = k.eye(n=width, dtype=diagonal.dtype)

    def step(state, block, below, above):
        multiplier, correction = state[:width], state[width:]
        schur = block - correction
        factors, pivots = k.lu(schur)
        order = k.pivots_to_permutation(pivots)
        left_off = k.gather(multiplier, order)
        right_off = k.solve_triangular(factors, k.gather(above, order), lower=True, unit=True)
        multiplier = _transpose(
            k.solve_triangular(factors, _transpose(below), lower=False, orientation="transpose")
        )
        state = k.concatenate((multiplier, k.matmul(multiplier, right_off)))
        valid = resolved(k.diagonal(factors), k.max(k.abs(schur)))
        return (
            state,
            k.tril(factors, k=-1) + identity,
            k.triu(factors),
            left_off,
            right_off,
            order,
            valid,
        )

    _, left_diagonal, right_diagonal, left_off, right_off, orders, valid = (
        semiseparable_factor_scan(
            step, state, diagonal, k.pad(lower, after=1), k.pad(upper, after=1)
        )
    )
    status = require(k.all(valid))
    left = BlockBidiagonal(guard(left_diagonal, status), guard(left_off[1:], status))
    right = BlockBidiagonal(
        guard(right_diagonal, status), guard(right_off[:-1], status), lower=False
    )
    orders = orders + k.arange(orders, n=count)[:, None] * int(width)
    return permutation_from_bijection(k.reshape(orders, shape=(count * width,))).H @ left @ right


def solve_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve a block bidiagonal system by forward or backward substitution."""
    diagonal, off, lower = a.operand._entries()
    count, width, _ = diagonal.shape
    dtype = working_precision(a.operand, vector)
    vector = _cast(vector, dtype)
    if count == 0:
        return vector
    columns = prod(vector.shape[1:])
    rhs = k.reshape(vector, shape=(count, width, columns))
    diagonal, off = _cast(diagonal, dtype), _cast(off, dtype)
    state = k.zeros((width, columns), dtype=rhs.dtype, like=rhs)

    def step(previous, block, incoming, load):
        value = k.solve_triangular(block, load - k.matmul(incoming, previous), lower=lower)
        return value, value

    if not lower:
        diagonal, off, rhs = k.flip(diagonal), k.flip(off), k.flip(rhs)
    _, result = semiseparable_scan(step, state, diagonal, k.pad(off, before=1), rhs)
    if not lower:
        result = k.flip(result)
    pivots = _block_diagonal(diagonal)
    valid = k.all(k.isfinite(pivots) & (k.abs(pivots) > 0))
    return guard(k.reshape(result, shape=vector.shape), require(valid))


def _dplr_parts(part):
    """Recognize diagonal plus stored thin products, without inspecting values."""
    terms = zip(part.weights, part.terms, strict=True) if isinstance(part, Sum) else ((1, part),)
    diagonal, updates = [], []
    for weight, term in terms:
        if isinstance(term, (Identity, Diagonal)):
            diagonal.append((weight, term))
        elif (
            isinstance(term, Product)
            and len(term.factors) == 2
            and all(isinstance(factor, Dense) for factor in term.factors)
            and term.factors[0].shape[1] < part.shape[0]
        ):
            updates.append((weight, *term.factors))
        else:
            return None
    return diagonal, updates


def _diagonal_entries(part, dtype, like):
    if isinstance(part, Identity):
        return k.ones((part.n,), dtype=dtype, like=like)
    values = _cast(part.values, dtype)
    return k.conj(values) if part.orientation in ("adjoint", "conjugate") else values


def _solve_dplr(diagonal, off, rhs, lower):
    """Pack only diagonal vectors and thin update factors for a scan."""
    dtype = canonical_dtype(rhs)
    width = int(rhs.shape[1])
    parts = [_dplr_parts(part) for part in off]
    rank = max((sum(left.shape[1] for _, left, _ in updates) for _, updates in parts), default=0)
    coefficients, lefts, rights = [], [], []
    for diagonal_terms, updates in parts:
        coefficient = k.zeros((width,), dtype=dtype, like=rhs)
        for weight, part in diagonal_terms:
            coefficient = coefficient + weight * _diagonal_entries(part, dtype, rhs)
        left = (
            k.concatenate(
                tuple(
                    weight * _cast(u.in_orientation(u.matrix), dtype) for weight, u, _ in updates
                ),
                axis=1,
            )
            if updates
            else k.zeros((width, 0), dtype=dtype, like=rhs)
        )
        right = (
            k.concatenate(tuple(_cast(v.in_orientation(v.matrix), dtype) for _, _, v in updates))
            if updates
            else k.zeros((0, width), dtype=dtype, like=rhs)
        )
        missing = rank - int(left.shape[1])
        coefficients.append(coefficient)
        lefts.append(
            k.concatenate((left, k.zeros((width, missing), dtype=dtype, like=rhs)), axis=1)
        )
        rights.append(k.pad(right, after=missing))
    d = _stack([_diagonal_entries(part, dtype, rhs) for part in diagonal])
    a = _stack(coefficients) if off else k.zeros((0, width), dtype=dtype, like=rhs)
    u = _stack(lefts) if off else k.zeros((0, width, rank), dtype=dtype, like=rhs)
    v = _stack(rights) if off else k.zeros((0, rank, width), dtype=dtype, like=rhs)
    if not lower:
        d, a, u, v, rhs = (k.flip(x) for x in (d, a, u, v, rhs))
    state = k.zeros(rhs.shape[1:], dtype=dtype, like=rhs)

    def step(previous, pivot, coefficient, left, right, load):
        incoming = coefficient[:, None] * previous + k.matmul(left, k.matmul(right, previous))
        value = (load - incoming) / pivot[:, None]
        return value, value

    _, result = structured_bidiagonal_scan(
        step, state, d, k.pad(a, before=1), k.pad(u, before=1), k.pad(v, before=1), rhs
    )
    status = require(k.all(k.isfinite(d) & (k.abs(d) > 0)))
    return guard(k.flip(result) if not lower else result, status)


def solve_dplr_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve diagonal pivots with diagonal plus low-rank off-diagonal blocks."""
    diagonal, off, lower = a.operand._operators()
    count, width = a.operand._grid()
    vector = _cast(vector, working_precision(a.operand, vector))
    rhs = k.reshape(vector, shape=(count, width, prod(vector.shape[1:])))
    return k.reshape(_solve_dplr(diagonal, off, rhs, lower), shape=vector.shape)


def solve_structured_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Substitute using each block's own solve and action."""
    diagonal, off, lower = a.operand._operators()
    count, width = a.operand._grid()
    vector = _cast(vector, working_precision(a.operand, vector))
    rhs = k.reshape(vector, shape=(count, width, prod(vector.shape[1:])))
    order = range(count) if lower else reversed(range(count))
    values = [None] * count
    previous = None
    for i in order:
        load = rhs[i]
        if previous is not None:
            load = load - ask(apply(off[i - 1 if lower else i], previous))
        previous = ask(solve(diagonal[i], load))
        values[i] = previous
    return k.reshape(k.concatenate(tuple(values)), shape=vector.shape)


def _selected_diagonal(form):
    if (root_parts := forms.sqrt_factor.parts(form)) is not None:
        (left,) = root_parts
        right, order = left.H, None
    else:
        pivot, left, right = form.factors
        order = pivot.H.indices
    left_diagonal, left_off, _ = left._entries()
    right_diagonal, right_off, _ = right._entries()
    count, width, _ = left_diagonal.shape
    identity = k.eye(n=width, dtype=left_diagonal.dtype)
    state = k.zeros((width, width), dtype=left_diagonal.dtype, like=left_diagonal)
    orders = ()
    if order is not None:
        order = k.reshape(k.inverse_permutation(order), shape=(count, width))
        orders = (order - k.arange(order, n=count)[:, None] * int(width),)

    def step(next_block, left_pivot, right_pivot, below, above, *orders):
        middle = identity + k.matmul(above, k.matmul(next_block, below))
        left_solved = k.solve_triangular(
            left_pivot, _transpose(middle), lower=True, orientation="transpose"
        )
        inverse = k.solve_triangular(right_pivot, _transpose(left_solved), lower=False)
        selected = _transpose(k.gather(_transpose(inverse), orders[0])) if orders else inverse
        return inverse, k.diagonal(selected)

    arrays = (left_diagonal, right_diagonal, k.pad(left_off, after=1), k.pad(right_off, after=1))
    _, blocks = semiseparable_scan(step, state, *(k.flip(x) for x in (*arrays, *orders)))
    return k.reshape(k.flip(blocks), shape=(count * width,))


def _batch_rows(array, indices):
    count, rows, columns = array.shape
    positions = k.arange(array, n=count) * int(rows) + indices
    return k.gather(k.reshape(array, shape=(count * rows, columns)), positions)


def _batch_solve(diagonal, rhs):
    """Solve independent pivoted block systems with batched row operations."""
    slab = k.concatenate((diagonal, rhs), axis=2)
    width = int(diagonal.shape[1])
    rows = k.arange(diagonal, n=width)[None, :]
    good = []
    for column in range(width):
        entries = k.abs(slab[:, :, column])
        candidates = rows >= column
        maximum = k.max(k.where(candidates, entries, 0), axis=1)
        # Ties select the first eligible row.
        priority = k.where(candidates & k.eq(entries, maximum[:, None]), width - rows, 0)
        choice = width - k.max(priority, axis=1)
        choice = k.where(choice < width, choice, column)
        pivot = _batch_rows(slab, choice)
        slab = k.where(k.eq(rows, choice[:, None])[:, :, None], slab[:, column : column + 1], slab)
        divisor = pivot[:, column]
        valid = k.isfinite(divisor) & (k.abs(divisor) > 0)
        good.append(k.all(valid))
        pivot = pivot / k.where(valid, divisor, 1)[:, None]
        selected = k.eq(rows, column)[:, :, None]
        slab = k.where(
            selected, pivot[:, None], slab - slab[:, :, column : column + 1] * pivot[:, None]
        )
    return slab[:, :, width:], k.all(_stack(good))


def _cyclic_reduction(lower, diagonal, upper, rhs):
    lower, upper = k.pad(lower, before=1), k.pad(upper, after=1)
    width = int(diagonal.shape[1])
    stages, valid = [], []
    while diagonal.shape[0] > 1:
        solved, good = _batch_solve(
            diagonal[1::2], k.concatenate((lower[1::2], upper[1::2], rhs[1::2]), axis=2)
        )
        to_left, to_right, load = k.split(solved, sizes=(width, width, rhs.shape[2]), axis=2)
        stages.append((to_left, to_right, load))
        valid.append(good)

        n_even, n_odd = diagonal[::2].shape[0], solved.shape[0]
        prior = k.pad(solved, before=1)[:n_even]
        following = k.pad(solved, after=n_even - n_odd)
        from_left = k.matmul(lower[::2], prior)
        from_right = k.matmul(upper[::2], following)
        lower = -from_left[:, :, :width]
        upper = -from_right[:, :, width : 2 * width]
        diagonal = diagonal[::2] - from_left[:, :, width : 2 * width] - from_right[:, :, :width]
        rhs = rhs[::2] - from_left[:, :, 2 * width :] - from_right[:, :, 2 * width :]

    value, good = _batch_solve(diagonal, rhs)
    valid.append(good)
    for to_left, to_right, load in reversed(stages):
        n_odd = load.shape[0]
        left = value[:n_odd]
        right = k.pad(value, after=1)[1 : n_odd + 1]
        odd = load - k.matmul(to_left, left) - k.matmul(to_right, right)
        pairs = k.concatenate((left[:, None], odd[:, None]), axis=1)
        interleaved = k.reshape(pairs, shape=(2 * n_odd, width, rhs.shape[2]))
        value = k.concatenate((interleaved, value[n_odd:]))
    return value, k.all(_stack(valid))


def solve_cyclic_reduction(
    a: Inverse, vector: Array, method: CyclicReduction, key: Array | None
) -> Array:
    """Eliminate all odd block rows together and recover them after solving the even rows."""
    coefficient = a.operand
    dtype = working_dtype(coefficient.dtype, canonical_dtype(vector))
    lower, diagonal, upper = _tridiagonal(coefficient, dtype)
    rhs = k.reshape(_cast(vector, dtype), shape=(*diagonal.shape[:2], prod(vector.shape[1:])))
    value, valid = _cyclic_reduction(lower, diagonal, upper, rhs)
    value = k.reshape(value, shape=vector.shape)
    return guard(value, require(valid))


def _plane_rotation(pair):
    q, r = k.qr(pair)
    return q[:, 0], r[0, 0]


def _q_factor(rotations, source, shape, lower, dtype):
    rotations = _stack(rotations) if rotations else k.zeros((0, 2), dtype=dtype, like=source)
    q = BandedQ(rotations, shape, lower)
    return assume(q, unitary if shape[0] == shape[1] else isometric)


def _qr_entries(a, dtype):
    """Read a scalar entry from its band and give the scalar bandwidth."""
    if isinstance(a, BlockBanded):
        stored, width = dict(a._bands()), int(a.bands[0].shape[1])
    else:
        transposed = a.orientation in ("transpose", "adjoint")
        conjugated = a.orientation in ("conjugate", "adjoint")
        stored = {
            -offset if transposed else offset: k.conj(band) if conjugated else band
            for offset, band in zip(a.offsets, a.bands, strict=True)
        }
        width = 1
    bands = {offset: _cast(band, dtype) for offset, band in stored.items()}
    sub = max(0, -min(bands) * width + width - 1)
    sup = max(0, max(bands) * width + width - 1)
    zero = k.zeros((), dtype=dtype, like=a.bands[0])

    def entry(i, j):
        block_i, row = divmod(i, width)
        block_j, column = divmod(j, width)
        offset = block_j - block_i
        if offset not in bands:
            return zero
        band = bands[offset]
        position = block_i - max(-offset, 0)
        return band[position, row, column] if isinstance(a, BlockBanded) else band[position]

    return sub, sup, entry


def banded_qr(a: Banded | BlockBanded) -> Operator:
    """Eliminate subdiagonals with local rotations, keeping upper-band fill only."""
    wide = a.shape[0] < a.shape[1]
    if wide:
        a = a.H
    rows, columns = map(int, a.shape)
    dtype = working_precision(a)
    lower, upper, entry = _qr_entries(a, dtype)
    span = min(columns, lower + upper + 1)
    work = {}
    rotations, upper_rows = [], []
    for column in range(columns):
        end = min(rows, column + lower + 1)
        stop = min(columns, column + span)
        for row in range(column, end):
            if row not in work:
                work[row] = _stack([entry(row, j) for j in range(column, stop)])
        for row in range(end - 1, column, -1):
            pair = _stack([work[row - 1], work[row]])
            q, pivot = _plane_rotation(pair[:, :1])
            rotations.append(q)
            rest = _plane_action(q, pair[:, 1:], adjoint=True)
            work[row - 1] = k.concatenate((pivot[None], rest[0]))
            work[row] = rest[1]
        panel_row = work.pop(column)
        upper_rows.append(k.pad(panel_row, after=span - panel_row.shape[0]))
        for row in range(column + 1, end):
            work[row] = k.pad(work[row], after=int(stop < columns))
    packed = _stack(upper_rows)
    r = banded(tuple(packed[: columns - d, d] for d in range(span)), tuple(range(span)))
    q = _q_factor(rotations, a.bands[0], (rows, columns), lower, dtype)
    return r.H @ q.H if wide else q @ r


def projected_inverse_qr(a: Sum) -> Operator:
    """Factor a narrow projected inverse update by applying it one column at a time."""
    width = int(a.shape[0])
    dtype = working_precision(a)
    rotations, rows, triangular = [], [], []
    for j in range(width):
        index = k.arange(n=width)
        vector = k.astype(k.eq(index, j), dtype=dtype)
        column = ask(apply(a, vector))
        values = [column[i] for i in range(width)]
        for i, q in zip(rows, rotations, strict=True):
            _rotate_rows(values, i, q, adjoint=True)
        for i in range(width - 1, j, -1):
            pair = _stack(values[i - 1 : i + 1])[:, None]
            q, pivot = _plane_rotation(pair)
            rows.append(i)
            rotations.append(q)
            values[i - 1] = pivot
        triangular.append(_stack(values[: j + 1]))
    bands = tuple(_stack([triangular[i + d][i] for i in range(width - d)]) for d in range(width))
    q = _q_factor(rotations, triangular[0], (width, width), width - 1, dtype)
    return q @ banded(bands, tuple(range(width)))


def _bidiagonal_pivots(a, dtype):
    values = _cast(_block_diagonal(a.diagonal), dtype)
    return k.conj(values) if a.orientation in ("conjugate", "adjoint") else values


def _packed_layout(a, hint=None):
    """(block rows, block columns, row width, column width), without reading values."""
    if isinstance(a, BlockBanded):
        return (*a._size(a.blocks), *a._size(a.bands[0].shape[1:]))
    if isinstance(a, BlockBidiagonal) and not a.structured:
        count, width = a._grid()
        return count, count, width, width
    if isinstance(a, BlockDiagonal) and a.blocks:
        m, n = a.blocks[0].shape
        if all(part.shape == (m, n) for part in a.blocks):
            return len(a.blocks), len(a.blocks), m, n
    if isinstance(a, (Diagonal, Identity)) and hint is not None:
        rows, cols, p, q = hint
        if rows == cols and p == q and a.shape == (rows * p, cols * q):
            return hint
    if isinstance(a, Sum):
        layout = next((s for t in a.terms if (s := _packed_layout(t)) is not None), hint)
        if layout is not None and all(_packed_layout(t, layout) == layout for t in a.terms):
            return layout
    if isinstance(a, Product):
        layouts = _product_layouts(a)
        if layouts is not None:
            return layouts[0][0], layouts[-1][1], layouts[0][2], layouts[-1][3]
    return None


def _product_layouts(a):
    layouts = [_packed_layout(t) for t in a.factors]
    if not any(s is not None for s in layouts):
        return None
    for i, term in enumerate(a.factors):
        if layouts[i] is None:
            previous = next((s for s in reversed(layouts[:i]) if s is not None), None)
            following = next((s for s in layouts[i + 1 :] if s is not None), None)
            n, width = (previous[1], previous[3]) if previous else (following[0], following[2])
            layouts[i] = _packed_layout(term, (n, n, width, width))
            if layouts[i] is None:
                return None
    if any(x[1] != y[0] or x[3] != y[2] for x, y in zip(layouts, layouts[1:])):
        return None
    return layouts


def _packed_bands(a, layout, dtype, like):
    rows, cols, p, q = layout
    if isinstance(a, BlockBanded):
        return {d: _cast(x, dtype) for d, x in a._bands()}
    if isinstance(a, BlockBidiagonal):
        main, off, lower = a._entries()
        return {
            0: _cast(main, dtype),
            **({-1 if lower else 1: _cast(off, dtype)} if rows > 1 else {}),
        }
    if isinstance(a, (Diagonal, Identity)):
        values = k.reshape(_diagonal_entries(a, dtype, like), shape=(rows, p))
        unit = k.one_hot(k.arange(like, n=p), n=p, dtype=dtype)
        return {0: values[:, :, None] * unit}
    if isinstance(a, BlockDiagonal):
        unit = k.one_hot(k.arange(like, n=q), n=q, dtype=dtype)
        return {0: _stack(tuple(ask(apply(part, unit)) for part in a.blocks))}
    if isinstance(a, Sum):
        result = {}
        for weight, term in zip(a.weights, a.terms, strict=True):
            for d, values in _packed_bands(term, layout, dtype, like).items():
                values = values * weight
                result[d] = result[d] + values if d in result else values
        return result
    layouts = _product_layouts(a)
    result = _packed_bands(a.factors[0], layouts[0], dtype, like)
    current = layouts[0]
    for term, right_layout in zip(a.factors[1:], layouts[1:], strict=True):
        right = _packed_bands(term, right_layout, dtype, like)
        out = (current[0], right_layout[1], current[2], right_layout[3])
        merged = {}
        for i, left_values in result.items():
            for j, right_values in right.items():
                offset = i + j
                start = max(0, -i, -offset)
                stop = min(current[0], current[1] - i, out[1] - offset)
                if stop <= start:
                    continue
                left_start = start - max(-i, 0)
                r = start + i - max(-j, 0)
                values = k.matmul(
                    left_values[left_start : left_start + stop - start],
                    right_values[r : r + stop - start],
                )
                before = start - max(-offset, 0)
                length = _band_length(out[:2], offset)
                values = k.pad(values, before=before, after=length - before - (stop - start))
                merged[offset] = merged[offset] + values if offset in merged else values
        result, current = merged, out
    if not result:
        result[0] = k.zeros((_band_length(layout[:2], 0), p, q), dtype=dtype, like=like)
    return result


def _pack_expression(a):
    layout = _packed_layout(a)
    leaves = array_leaves(a)
    bands = _packed_bands(a, layout, a.dtype, leaves[0])
    offsets = tuple(sorted(bands))
    return BlockBanded(
        tuple(bands[d] for d in offsets), offsets, layout[:2], properties=properties_of(a)
    )


def _direct_sum_parts(a):
    if isinstance(a, BlockDiagonal):
        return a.blocks
    if isinstance(a, MappedDirectSum):
        return tuple(a.bind_block(tuple(x[i] for x in a.arrays())) for i in range(a.num_blocks))
    return None


def _aligned_sum(a, kind):
    bases = [t for t in a.terms if isinstance(t, kind)]
    if not bases or not all(isinstance(t, (kind, Diagonal, Identity)) for t in a.terms):
        return False

    def partition(t):
        return (
            (t.bind_block().shape,) * t.num_blocks
            if isinstance(t, MappedDirectSum)
            else tuple(p.shape for p in t.blocks)
        )

    shapes_ = partition(bases[0])
    return (
        bool(shapes_)
        and all(m == n for m, n in shapes_)
        and all(tuple(p.shape for p in _direct_sum_parts(t)) == shapes_ for t in bases)
    )


def _combine_direct_sum(a, kind):
    base = next(t for t in a.terms if isinstance(t, kind))
    blocks = _direct_sum_parts(base)
    result, start = [], 0
    for i, part in enumerate(blocks):
        end = start + part.shape[0]
        terms = []
        for weight, term in zip(a.weights, a.terms, strict=True):
            if isinstance(term, kind):
                value = _direct_sum_parts(term)[i]
            elif isinstance(term, Identity):
                value = identity(part.shape[0], dtype=a.dtype)
            else:
                value = diag(_diagonal_entries(term, a.dtype, term.values)[start:end])
            terms.append(weight * value)
        combined = reduce(add, terms)
        if (
            isinstance(combined, Sum)
            and (leaves := array_leaves(combined))
            and all(isinstance(t, (Dense, Diagonal, Identity)) for t in combined.terms)
        ):
            like = leaves[0]
            n = part.shape[0]
            unit = k.one_hot(k.arange(like, n=n), n=n, dtype=a.dtype)
            entries = []
            for w, t in zip(combined.weights, combined.terms, strict=True):
                matrix = (
                    _cast(t.in_orientation(t.matrix), a.dtype)
                    if isinstance(t, Dense)
                    else _diagonal_entries(t, a.dtype, like)[:, None] * unit
                )
                entries.append(w * matrix)
            combined = Dense(reduce(add, entries), properties=properties_of(combined))
        inherited = properties_of(a) & {hermitian, positive_definite}
        result.append(assume(combined, *inherited))
        start = end
    return BlockDiagonal(tuple(result), properties=properties_of(a))


def _aligned_product(a):
    return all(isinstance(t, BlockDiagonal) for t in a.factors) and all(
        len(x.blocks) == len(y.blocks)
        and all(p.shape[1] == q.shape[0] for p, q in zip(x.blocks, y.blocks, strict=True))
        for x, y in zip(a.factors, a.factors[1:])
    )


def parallel_solve(a, vector):
    """Odd-even elimination with a logarithmic-depth work declaration."""
    dtype = working_precision(a, vector)
    lower, diagonal, upper = _tridiagonal(a, dtype)
    rhs = k.reshape(_cast(vector, dtype), shape=(*diagonal.shape[:2], prod(vector.shape[1:])))
    value, valid = block_cyclic_solve(
        lower, diagonal, upper, rhs, positive=positive_definite in properties_of(a)
    )
    return guard(k.reshape(value, shape=vector.shape), require(valid))


def parallel_slogdet(a):
    """A geometric series of independent pivots gives the determinant."""
    phase, value, valid = block_cyclic_slogdet(
        *_tridiagonal(a, working_precision(a)), positive=positive_definite in properties_of(a)
    )
    status = require(valid)
    return guard(phase, status), guard(value, status)


def parallel_selected_diagonal(a, offset):
    """Read scalar inverse diagonals from selected block diagonals."""
    from ...errors import Unsupported
    from .operators import InverseBlocks

    width = int(a.bands[0].shape[1])
    if abs(offset) > max(map(abs, a.offsets)) * width:
        raise Unsupported("selected inverse diagonal exceeds the block envelope")
    n = int(a.shape[0])
    bands, values = {}, []
    for t in range(n - abs(offset)):
        i, j = t + max(-offset, 0), t + max(offset, 0)
        bi, ri = divmod(i, width)
        bj, rj = divmod(j, width)
        block_offset = bj - bi
        if block_offset not in bands:
            bands[block_offset] = ask(InverseBlocks(operator=a, offset=block_offset))
        values.append(bands[block_offset][min(bi, bj), ri, rj])
    return _stack(values)


def selected_blocks(a, offset):
    """Reblock a wider envelope, then read its selected inverse entries."""
    width = int(a.bands[0].shape[1])
    group = max(1, max(map(abs, a.offsets)))
    bands = dict(a._bands())
    coarse_width = group * width
    if group == 1:
        triple = _tridiagonal(a, working_precision(a))
    else:
        triple = reblock_bands(
            *(_cast(x, working_precision(a)) for x in bands.values()),
            offsets=tuple(bands),
            n=int(a.shape[0]),
            width=coarse_width,
            block_width=width,
        )
    diagonal, below, above, valid = block_cyclic_selected(
        *triple, positive=positive_definite in properties_of(a)
    )
    # Each requested small block belongs to one diagonal or adjacent coarse block.
    blocks = []
    for t in range(int(a.blocks[0]) - abs(offset)):
        i, j = t + max(-offset, 0), t + max(offset, 0)
        bi, ri = divmod(i, group)
        bj, rj = divmod(j, group)
        data = diagonal if bi == bj else below if bi > bj else above
        blocks.append(
            data[min(bi, bj), ri * width : (ri + 1) * width, rj * width : (rj + 1) * width]
        )
    return guard(_stack(blocks), require(valid))
