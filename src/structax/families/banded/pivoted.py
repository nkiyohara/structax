"""Selected entries of the inverse of a pivoted band factorization.

Step j of band elimination swaps row j with its pivot row and leaves the trailing
matrix Aⱼ₊₁. With pivot d, pivot row u and multipliers m, and Z = Aⱼ₊₁⁻¹, the trailing
inverse is

    Aⱼ⁻¹ = [(1 + u Z m)/d, −u Z/d; −Z m, Z] Pⱼ,

as `Structax.BandedTensorTrain.pivoted_takahashi` states over any commutative ring. The
swap only moves columns of the inverse, among the first `lower + 1`. One backward sweep
over a window of `lower + upper` rows and `lower` columns therefore closes by
`Structax.BandedTensorTrain.window_closure`. It returns each entry of the inverse on the
transposed band, and `Structax.BandedTensorTrain.settled_column` says when a column of
the window has its final value.

The ring may carry nilpotent directions. A sweep over A + ε D + δ E with ε² = δ² = 0 then
returns the first and mixed second variations of those entries, as
`Structax.BandedTensorTrain.jet_inverse` states, with the pivots held fixed.

A direction may hold entries of very different sizes, which no single scale keeps in range.
It is therefore a sum of parts D₁ + … + D_b of similar size, each with its own nilpotent
εᵢ and εᵢ εⱼ = 0. One sweep returns the variation along every part, and they add up.
"""

from functools import reduce
from itertools import pairwise, product
from operator import add

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype
from ...kernels.scans import semiseparable_scan

# The parts of a direction. With the headroom of a single direction, each nonzero entry of a
# scaled part is above one, so its product with an entry of the inverse stays in range.
PARTS = 4


def band_rows(bands, lower, upper):
    """Store a band by rows: entry (i, q) holds A[i, i − lower + q], or zero outside A."""
    like = next(iter(bands.values()))
    n = like.shape[0] + abs(next(iter(bands)))
    rows = []
    for offset in range(-lower, upper + 1):
        band = bands.get(offset)
        if band is None:
            rows.append(k.zeros((1, n), dtype=like.dtype, like=like))
        else:
            rows.append(k.pad(band, before=max(-offset, 0), after=max(offset, 0))[None])
    return k.transpose(k.concatenate(tuple(rows)))


def _factor_rows(a, lower):
    """The rows of U from the diagonal, the multipliers and the swap of each step."""
    n, span = int(a.shape[0]), a.lower + a.upper
    zero = k.zeros((1, n), dtype=a.factors.dtype, like=a.factors)

    def row(index, start, stop):
        if start >= stop:
            return zero
        return k.pad(a.factors[index, start:stop], after=n - stop + start)[None]

    upper = [row(span - d, d, n) for d in range(span + 1)]
    upper += [zero] * (lower - a.lower)
    multipliers = [row(span + q, 0, n - q) for q in range(1, a.lower + 1)]
    multipliers += [zero] * (lower - a.lower)
    swaps = a.pivots - k.astype(k.arange(a.pivots, n=n), dtype=a.pivots.dtype)
    upper, multipliers = (k.transpose(k.concatenate(tuple(x))) for x in (upper, multipliers))
    return upper, multipliers, swaps


def _splits(parts, directions):
    """The ways to share each component between two factors, as pairs of component indices.

    A component holds at most one part of each direction. Its index has one digit for each
    direction: zero, or the number of the part. The last pair gives all of it to the first
    factor.
    """
    weights = [(parts + 1) ** r for r in range(directions)]
    components = []
    for digits in product(range(parts + 1), repeat=directions):
        held = [digit * weight for digit, weight in zip(reversed(digits), weights, strict=True)]
        shares = sorted({sum(share) for share in product(*((0, x) for x in held))})
        components.append(tuple((share, sum(held) - share) for share in shares))
    return tuple(components)


def _product(multiply, x, y, splits):
    """Multiply two polynomials in directions whose parts multiply to zero."""
    return tuple(reduce(add, (multiply(x[i], y[j]) for i, j in pairs)) for pairs in splits)


def _swap(rows, pivot):
    """Exchange the first row with the pivot row."""
    index = k.arange(pivot, n=rows.shape[0])[:, None]
    chosen = k.gather(rows, pivot)
    return k.where(k.eq(index, 0), chosen, k.where(k.eq(index, pivot), rows[0], rows))


def _stack(parts):
    return k.concatenate(tuple(part[None] for part in parts))


def _exponent(x):
    """The binary exponent of the largest component of x, or zero for a zero x."""
    return k.frexp(k.max(k.component_abs(x)))[1]


def _smallest_exponent(x):
    """The largest e with 2ᵉ ≤ |component| for all nonzero components, or a huge one for x = 0."""
    components = (k.real(x), k.imag(x)) if canonical_dtype(x).kind == "c" else (x,)
    none = -4 * np.finfo(canonical_dtype(x)).maxexp
    sizes = (k.where(k.eq(c, 0), none, 1 - k.frexp(k.abs(c))[1]) for c in components)
    return -reduce(k.maximum, map(k.max, sizes))


def _parts(direction, headroom):
    """Split a direction into parts Dᵢ of similar size, as Dᵢ/2^eᵢ and eᵢ.

    Each real or imaginary component goes to the part of its binary exponent, so the parts
    are exact and disjoint. The largest component of a scaled part is of order 2^headroom,
    and each part spans an equal share of the exponents.
    """
    largest = np.finfo(canonical_dtype(direction)).maxexp
    inner = [largest * (2 * i - PARTS) // PARTS for i in range(1, PARTS)]
    edges = (None, *inner, None)

    def select(x, low, high):
        exponent = k.frexp(k.abs(x))[1]
        if low is not None:
            x = k.where(k.ge(exponent, low), x, 0)
        return x if high is None else k.where(k.lt(exponent, high), x, 0)

    for low, high in pairwise(edges):
        if canonical_dtype(direction).kind == "c":
            part = select(k.real(direction), low, high) + 1j * select(k.imag(direction), low, high)
        else:
            part = select(direction, low, high)
        taken = _exponent(part) - headroom
        yield k.ldexp(part, -taken), taken


def _sum_scaled(terms):
    """The sum of the terms x 2ᵉ, given as pairs (x, e).

    Terms near the bottom of the range may each leave it although their sum does not, so
    entries below one are added above it.
    """
    if len(terms) == 1:
        return k.ldexp(*terms[0])
    rise = np.finfo(canonical_dtype(terms[0][0])).maxexp // 2
    values = [k.ldexp(x, e) for x, e in terms]
    size = reduce(k.maximum, map(k.component_abs, values))
    raised = reduce(add, (k.ldexp(x, e + rise) for x, e in terms))
    return k.where(k.lt(size, 1), k.ldexp(raised, -rise), reduce(add, values))


def _resolved(x, losses):
    """x, or NaN in each entry that a loss of size 2ᵉ could change, for the exponents e."""
    precision = np.finfo(canonical_dtype(x))
    loss = k.maximum(reduce(k.maximum, losses), precision.minexp)
    size = k.ldexp(k.ones((), dtype=precision.dtype, like=x), loss)
    changed = k.gt(size, precision.eps * k.component_abs(x))
    return k.where(k.logical_and(k.gt(loss, precision.minexp), changed), np.nan, x)


def _eliminate_directions(upper, multipliers, swaps, directions, splits):
    """Carry the directions through elimination with the pivots of the base point.

    `directions` maps the index of a component to its rows.
    The rows enter one at a time, so the active window has `lower + 1` rows.
    """
    n, lower = multipliers.shape
    width, count = upper.shape[1], len(splits)
    zeros = k.zeros((n + lower + 1, width), dtype=upper.dtype, like=upper)
    rows = [zeros] * count
    for i, direction in directions.items():
        rows[i] = k.pad(direction, after=lower + 1)
    rows = rows[1:]
    entering = zeros[:lower, :1]

    def window(entries):
        # Row i of the active window starts at column zero, not at column i − lower.
        shifted = (
            k.pad(entries[i, lower - i :], after=lower - i) if i < lower else entries[i]
            for i in range(lower + 1)
        )
        return _stack(shifted)

    def step(active, pivot_row, multiplier, pivot, *incoming):
        rows = tuple(_swap(active[i], pivot) for i in range(count - 1))
        u = (pivot_row, *(row[0] for row in rows))
        below = tuple(row[1:] for row in rows)
        m = [multiplier]
        for i in range(1, count):
            known = reduce(add, (m[p] * u[q][0] for p, q in splits[i][:-1]))
            m.append((below[i - 1][:, 0] - known) / pivot_row[0])
        fill = _product(lambda x, y: x[:, None] * y[None, 1:], m, u, splits)
        active = _stack(
            k.concatenate((k.concatenate((x[:, 1:] - f, entering), axis=1), new[None]))
            for x, f, new in zip(below, fill[1:], incoming, strict=True)
        )
        return active, _stack(u), _stack(m)

    _, u, m = semiseparable_scan(
        step,
        _stack(window(entries) for entries in rows),
        upper,
        multipliers,
        swaps,
        *(entries[lower + 1 :] for entries in rows),
    )
    return u, m


def inverse_band_rows(a, *directions):
    """The entries A⁻¹[i, j] with j − i from −upper to lower, in O(n lower (lower + upper)).

    Row j of each result holds A⁻¹[j − lower + q, j]: the storage of `band_rows` for the
    transposed inverse. `a` is a plain `BandedLU` and each direction is a band stored by
    `band_rows`. One direction D adds −A⁻¹ D A⁻¹, and two directions D and E also add
    A⁻¹ D A⁻¹ E A⁻¹ + A⁻¹ E A⁻¹ D A⁻¹ as the last result. Read as weights on a band,
    these contract a variation of A (`Structax.BandedTensorTrain.selected_pairing`).

    A result of r directions has the scale of A to the power −r − 1 times theirs, and the
    terms of the sweep are smaller still. The sweep therefore runs on A and on the parts of
    each direction after division by powers of two, which is exact. Each component takes all
    its powers at once at the end. The headroom of the parts leaves room for their product
    with the factors of the inverse. An entry of the last result is NaN
    when two directions, each with entries of very different sizes, meet couplings so weak
    that a product may have left the range and could change the entry.
    """
    n = int(a.shape[0])
    # A window without columns has no recurrence. One empty subdiagonal keeps it.
    lower = max(a.lower, 1)
    shift = lower - a.lower
    span = lower + a.upper
    splits = _splits(PARTS, len(directions))
    count = len(splits)
    upper, multipliers, swaps = _factor_rows(a, lower)
    scale = _exponent(upper)
    upper = k.ldexp(upper, -scale)
    exponents, floors = {}, {}
    if directions:
        # The guard keeps each factor of the inverse below 1/ε. Eight bits are for the sums.
        precision = np.finfo(canonical_dtype(upper))
        smallest = -k.maximum(-_smallest_exponent(upper), -_smallest_exponent(multipliers))
        room = precision.maxexp - 8 - (len(directions) + 1) * (precision.nmant + 1)
        headroom = room // len(directions)
        rows = {}
        for r, direction in enumerate(directions):
            padded = k.transpose(k.pad(k.transpose(direction), before=shift))
            for i, (part, taken) in enumerate(_parts(padded, headroom), 1):
                index = i * (PARTS + 1) ** r
                rows[index], exponents[index] = part, taken
                floors[index] = _smallest_exponent(part)
        upper, multipliers = _eliminate_directions(upper, multipliers, swaps, rows, splits)
    else:
        upper, multipliers = upper[:, None], multipliers[:, None]

    def step(trailing, pivot_row, multiplier, pivot):
        # Each component is held transposed, with one row per swapped column.
        z = tuple(trailing[i] for i in range(count))
        u = tuple(pivot_row[i] for i in range(count))
        m = tuple(multiplier[i] for i in range(count))
        reciprocal = [1 / u[0][0]]
        for i in range(1, count):
            known = reduce(add, (reciprocal[p] * u[q][0] for p, q in splits[i][:-1]))
            reciprocal.append(-reciprocal[0] * known)
        image = _product(lambda x, y: k.matmul(x, y[1:]), z, u, splits)
        row = tuple(-x for x in _product(lambda r, x: r * x, reciprocal, image, splits))
        column = tuple(-x for x in _product(lambda x, y: k.matmul(x, y), m, z, splits))
        corner = _product(lambda x, y: k.sum(x * y), row, m, splits)
        window = []
        for i in range(count):
            first = k.concatenate(((reciprocal[i] - corner[i])[None], column[i]))
            rest = k.concatenate((row[i][:, None], z[i]), axis=1)
            window.append(_swap(k.concatenate((first[None], rest)), pivot))
        return (
            _stack(x[:lower, :span] for x in window),
            _stack(x[lower] for x in window),
        )

    start = k.zeros((count, lower, span), dtype=upper.dtype, like=upper)
    leading, settled = semiseparable_scan(step, start, *map(k.flip, (upper, multipliers, swaps)))[
        :2
    ]
    settled = k.flip(settled)[: max(0, n - lower)]
    terms, losses = [[] for _ in range(2 ** len(directions))], []
    for i in range(count):
        head = tuple(
            k.pad(leading[i, j, : a.upper + 1 + j], before=lower - j)[None]
            for j in range(min(lower, n))
        )
        result = k.concatenate((*head, settled[:, i]))[:, shift:]
        digits = [i // (PARTS + 1) ** r % (PARTS + 1) for r in range(len(directions))]
        held = [d * (PARTS + 1) ** r for r, d in enumerate(digits) if d]
        exponent = reduce(add, (exponents[index] - scale for index in held), -scale)
        if len(held) == 2:
            # The smallest entries of two parts may leave the range next to two weak
            # couplings. The sweep can enlarge what it lost by one more scaled part.
            floor = floors[held[0]] + floors[held[1]] + 2 * smallest
            loss = exponent + precision.minexp + headroom
            losses.append(k.where(k.lt(floor, precision.minexp), loss, precision.minexp))
        along = sum(2**r for r, d in enumerate(digits) if d)
        terms[along].append((result, exponent))
    results = [_sum_scaled(term) for term in terms]
    if losses:
        results[-1] = _resolved(results[-1], losses)
    return tuple(results)


def inverse_norm(a, scale):
    """`scale` · ‖A⁻¹‖_F, an upper bound on `scale` · ‖A⁻¹‖₂, for the factors of A.

    Each backward step of the module recurrence adds one row and one column, so that

        ‖Aⱼ⁻¹‖_F² = |t|² + ‖u Z‖²/|d|² + ‖Z m‖² + ‖Z‖_F²,  t = (1 + u Z m)/d.

    Every term is nonnegative, so the growth of one part of the inverse cannot cancel that
    of another, as it can in the image of a vector. The norms only need the rows of Z that
    u reaches and the columns that m reaches, up to a unitary factor: R with R Rᴴ = Z Zᴴ on
    those rows, and C with Cᴴ C = Zᴴ Z on those columns. A step appends a column to R and a
    row to C. One QR factorization of each per `lower + upper` steps restores their size,
    for O(n (lower + upper)²) in all.

    Gram matrices would also close the recurrence, but they square the condition number.
    With unitary compression the rounding error of the sum stays relative to ε ‖A⁻¹‖ ‖A‖.
    """
    n, lower = int(a.shape[0]), max(a.lower, 1)
    span = lower + a.upper
    count = -(-n // span)
    upper, multipliers, swaps = _factor_rows(a, lower)
    # A step with zero reciprocal pivot, row and multipliers keeps an empty window.
    pivots, rows = scale / upper[:, :1], upper[:, 1:] / scale
    padding = count * span - n
    steps = k.pad(k.flip(k.concatenate((pivots, rows, multipliers), axis=1)), before=padding)
    steps = k.reshape(steps, shape=(count, span, 1 + span + lower))
    swaps = k.reshape(k.pad(k.flip(swaps), before=padding), shape=(count, span))

    def joined(*parts):
        return k.concatenate(parts, axis=1)

    blank = k.zeros((span + lower, 2 * span), dtype=upper.dtype, like=upper)

    def squares(x):
        return k.sum(k.real(x * k.conj(x)))

    def step(window, entries, pivot):
        # The window is [R, Z; 0, C]. R and C hold zeros where the next entries go.
        rows, z = window[:span, : 2 * span], window[:span, 2 * span :]
        columns = window[span:, 2 * span :]
        reciprocal, u, m = entries[0], entries[1 : span + 1], entries[span + 1 :]
        y = k.matmul(z, m)
        t = (1 + k.sum(u * y)) * reciprocal
        edge = k.concatenate((t[None], -k.matmul(u, z) * reciprocal))
        row = -k.matmul(u, rows) * reciprocal
        column = -k.matmul(columns, m)
        # The last row of Z leaves the window, and the pivot swaps its columns.
        rows = joined(
            k.concatenate((row[None, 1:], rows[:-1, 1:])),
            k.concatenate((t[None], -y[:-1]))[:, None],
        )
        z = joined(-y[:-1, None], z[:-1])
        columns = joined(column[1:, None], columns[1:])
        swapped = k.concatenate((edge[None], z, columns, edge[None]))
        swapped = k.transpose(_swap(k.transpose(swapped), pivot)[:lower])
        window = joined(k.concatenate((rows, blank)), swapped)
        return window, squares(t) + squares(row) + squares(column)

    def block(window, entries, pivots):
        window, added = semiseparable_scan(step, window, entries, pivots)
        _, rows = k.qr(k.conj(k.transpose(window[:span, : 2 * span])))
        _, columns = k.qr(window[span:, 2 * span :])
        rows = k.conj(k.transpose(k.pad(rows, before=span)))
        window = k.concatenate(
            (
                joined(rows, window[:span, 2 * span :]),
                joined(blank, k.pad(columns, before=span)),
            )
        )
        return window, k.sum(added)

    start = k.zeros((2 * span + lower, 2 * span + lower), dtype=upper.dtype, like=upper)
    _, added = semiseparable_scan(block, start, steps, swaps)
    return k.sqrt(k.sum(added))
