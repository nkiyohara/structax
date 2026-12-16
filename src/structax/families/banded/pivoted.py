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
"""

from functools import reduce
from operator import add

from ... import kernels as k
from ...checks import pivot_tolerance
from ...kernels.scans import semiseparable_scan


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


def _splits(m):
    """The ways to share the nilpotent directions of the component m between two factors."""
    return tuple((i, m ^ i) for i in range(m + 1) if i & m == i)


def _product(multiply, x, y):
    """Multiply two polynomials in directions that square to zero, one bit per direction."""
    return tuple(reduce(add, (multiply(x[i], y[j]) for i, j in _splits(m))) for m in range(len(x)))


def _swap(rows, pivot):
    """Exchange the first row with the pivot row."""
    index = k.arange(pivot, n=rows.shape[0])[:, None]
    chosen = k.gather(rows, pivot)
    return k.where(k.eq(index, 0), chosen, k.where(k.eq(index, pivot), rows[0], rows))


def _stack(parts):
    return k.concatenate(tuple(part[None] for part in parts))


def _eliminate_directions(upper, multipliers, swaps, directions, count):
    """Carry the directions through elimination with the pivots of the base point.

    The rows enter one at a time, so the active window has `lower + 1` rows.
    """
    n, lower = multipliers.shape
    width = upper.shape[1]
    zeros = k.zeros((n + lower + 1, width), dtype=upper.dtype, like=upper)
    rows = [k.pad(d, after=lower + 1) for d in directions]
    rows += [zeros] * (count - 1 - len(rows))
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
            known = reduce(add, (m[p] * u[q][0] for p, q in _splits(i)[:-1]))
            m.append((below[i - 1][:, 0] - known) / pivot_row[0])
        fill = _product(lambda x, y: x[:, None] * y[None, 1:], m, u)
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
    """
    n = int(a.shape[0])
    # A window without columns has no recurrence. One empty subdiagonal keeps it.
    lower = max(a.lower, 1)
    shift = lower - a.lower
    span = lower + a.upper
    count = 2 ** len(directions)
    upper, multipliers, swaps = _factor_rows(a, lower)
    if directions:
        directions = tuple(k.transpose(k.pad(k.transpose(d), before=shift)) for d in directions)
        upper, multipliers = _eliminate_directions(upper, multipliers, swaps, directions, count)
    else:
        upper, multipliers = upper[:, None], multipliers[:, None]

    def step(trailing, pivot_row, multiplier, pivot):
        # Each component is held transposed, with one row per swapped column.
        z = tuple(trailing[i] for i in range(count))
        u = tuple(pivot_row[i] for i in range(count))
        m = tuple(multiplier[i] for i in range(count))
        reciprocal = [1 / u[0][0]]
        for i in range(1, count):
            known = reduce(add, (reciprocal[p] * u[q][0] for p, q in _splits(i)[:-1]))
            reciprocal.append(-reciprocal[0] * known)
        image = _product(lambda x, y: k.matmul(x, y[1:]), z, u)
        row = tuple(-x for x in _product(lambda r, x: r * x, reciprocal, image))
        column = tuple(-x for x in _product(lambda x, y: k.matmul(x, y), m, z))
        corner = _product(lambda x, y: k.sum(x * y), row, m)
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
    results = []
    for i in range(count):
        head = tuple(
            k.pad(leading[i, j, : a.upper + 1 + j], before=lower - j)[None]
            for j in range(min(lower, n))
        )
        results.append(k.concatenate((*head, settled[:, i]))[:, shift:])
    return tuple(results)


def inverse_norm_bound(a, scale):
    """An upper bound on `scale` · ‖A⁻¹‖_F, and so on ‖A⁻¹‖₂, for the factors of A.

    Each backward step of the module recurrence adds one row and one column, so that

        ‖Aⱼ⁻¹‖_F² = |t|² + ‖u Z‖²/|d|² + ‖Z m‖² + ‖Z‖_F²,  t = (1 + u Z m)/d.

    Every term is nonnegative, so the growth of one part of the inverse cannot cancel that
    of another, as it can in the image of a vector. The norms are quadratic forms in the
    window of [Z Zᴴ, Z; Zᴴ, Zᴴ Z] that u and m reach, which costs O(n (lower + upper)²).
    Cancellation inside a quadratic form is covered by adding a bound on its rounding
    error. The addition is a nonnegative diagonal entry of the window, so later steps keep
    it, and it also outweighs the rounding of the new row and column beside it.
    """
    lower = max(a.lower, 1)
    span = lower + a.upper
    upper, multipliers, swaps = _factor_rows(a, lower)
    upper = upper / scale
    tolerance = pivot_tolerance(span + lower + 2, scale.dtype)

    def squared(x):
        return k.real(x * k.conj(x))

    def form(x, image, diagonal):
        """x W xᴴ for a positive semidefinite W, and the square of a bound on its terms."""
        terms = k.sum(k.abs(x) * k.sqrt(diagonal))
        return k.maximum(k.real(k.sum(image * k.conj(x))), 0), terms * terms

    def step(window, pivot_row, multiplier, pivot):
        rows, z, columns = window[:span, :span], window[:span, span:], window[span:, span:]
        d, u, m = pivot_row[0], pivot_row[1:], multiplier
        # Products with the trailing inverse and with its two Gram matrices.
        y, images = k.matmul(z, m), k.matmul(columns, m)
        b, weights = -k.matmul(u, z) / d, -k.matmul(u, rows) / d
        t = (1 + k.sum(u * y)) / d
        row, row_terms = form(u / d, -weights, k.real(k.diagonal(rows)))
        column, column_terms = form(m, images, k.real(k.diagonal(columns)))
        reach = (1 + k.sum(k.abs(m))) * k.sqrt(row_terms) + 1 / k.abs(d)
        error = tolerance * (reach * reach + column_terms)
        corner = k.astype(squared(t) + error, dtype=window.dtype)

        def bordered(first, edge, rest):
            top = k.concatenate((first[None], edge))
            side = k.concatenate((k.conj(edge)[:, None], rest), axis=1)
            return k.concatenate((top[None], side))

        # The last row leaves the window.
        kept = y[:-1]
        rows = bordered(
            corner + row,
            weights[:-1] - t * k.conj(kept),
            rows[:-1, :-1] + kept[:, None] * k.conj(kept),
        )
        columns = bordered(
            corner + column, k.conj(t) * b - k.conj(images), columns + k.conj(b)[:, None] * b
        )
        columns = _swap(k.transpose(_swap(columns, pivot)), pivot)
        columns = k.transpose(columns)[:lower, :lower]
        z = k.concatenate(
            (
                k.concatenate((t[None], b))[None],
                k.concatenate((-y[:, None], z), axis=1),
            )
        )
        z = k.transpose(_swap(k.transpose(z), pivot))[:span, :lower]
        window = k.concatenate(
            (
                k.concatenate((rows, z), axis=1),
                k.concatenate((k.conj(k.transpose(z)), columns), axis=1),
            )
        )
        return window, squared(t) + row + column + error

    start = k.zeros((span + lower, span + lower), dtype=upper.dtype, like=upper)
    _, added = semiseparable_scan(step, start, *map(k.flip, (upper, multipliers, swaps)))
    return k.sqrt(k.sum(added))
