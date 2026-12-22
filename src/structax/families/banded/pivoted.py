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

The products of such a sweep may be far smaller or larger than any of its results, so no
scale of A and of the directions keeps them all in range. Each real or imaginary part
therefore carries its own exponent through a sweep along a direction. A sum is taken relative
to its largest term, so it only has the rounding errors of the precision, and a result only
leaves the range if its own value does. The factors of A are plain numbers of the working
precision. The factorization rejects a nonzero pivot-column entry whose multiplier
falls below the normal range. A term already flushed to zero is lost to the sweep.
"""

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype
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


def _factor_rows(a, lower, ops=k):
    """The rows of U from the diagonal, the multipliers and the swap of each step."""
    n, span = int(a.shape[0]), a.lower + a.upper
    zero = ops.zeros((1, n), dtype=a.factors.dtype, like=a.factors)

    def row(index, start, stop):
        if start >= stop:
            return zero
        return ops.pad(a.factors[index, start:stop], after=n - stop + start)[None]

    upper = [row(span - d, d, n) for d in range(span + 1)]
    upper += [zero] * (lower - a.lower)
    multipliers = [row(span + q, 0, n - q) for q in range(1, a.lower + 1)]
    multipliers += [zero] * (lower - a.lower)
    swaps = a.pivots - ops.astype(ops.arange(a.pivots, n=n), dtype=a.pivots.dtype)
    upper, multipliers = (ops.transpose(ops.concatenate(tuple(x))) for x in (upper, multipliers))
    return upper, multipliers, swaps


def _swap(rows, pivot, ops=k):
    """Exchange the first row with the pivot row."""
    n = rows.shape[0]
    index = ops.reshape(ops.arange(pivot, n=n), shape=(n,) + (1,) * (len(rows.shape) - 1))
    chosen = ops.gather(rows, pivot)
    return ops.where(ops.eq(index, 0), chosen, ops.where(ops.eq(index, pivot), rows[0], rows))


def _stack(parts, ops=k):
    return ops.concatenate(tuple(part[None] for part in parts))


def _swap_second_axis(window, pivot, ops=k):
    """Exchange the first entry of the second axis with the pivot entry."""
    rows = _swap(ops.moveaxis(window, source=1, destination=0), pivot, ops)
    return ops.moveaxis(rows, source=0, destination=1)


class _Entries:
    """Arithmetic on plain matrices, with a leading axis of length one, for A/2^scale."""

    def __init__(self, scale):
        self.scale = scale

    product = staticmethod(k.matmul)

    def subtract(self, x, y):
        return x - y

    def negative(self, x):
        return -x

    def reciprocal(self, row):
        return 1 / row[:, :, :1]

    def quotient(self, base, numerator, row):
        return base

    def results(self, x):
        return (k.ldexp(x[0], -self.scale),)


class _Jets:
    """Arithmetic on matrices of polynomials in nilpotent directions, free of underflow.

    A matrix is an array of shape (2 · components, rows, columns). It holds a mantissa and
    then an exponent for each component. The components are the coefficients, where bit r of
    the index stands for direction r, and a complex coefficient takes two of them in a row.
    The matrix of the sweep and its directions are divided by 2^scale.
    """

    def __init__(self, directions, dtype, scale, ops=k):
        precision = np.finfo(dtype)
        self.dtype, self.directions, self.scale = precision.dtype, directions, scale
        self.ops = ops
        # The exponent of a zero in a sum, where it must not be the largest one.
        self.none = -(2**20)
        self.kinds = kinds = 2 if np.dtype(dtype).kind == "c" else 1
        self.count = kinds * 2**directions
        terms = [
            [
                (kinds * part + i, kinds * (index - part) + (i ^ kind), -1 if i & ~kind else 1)
                for part in range(index + 1)
                if part & index == part
                for i in range(kinds)
            ]
            for index in range(2**directions)
            for kind in range(kinds)
        ]
        self.width = max(map(len, terms))
        filled = [term for row in terms for term in (*row, *[(0, 0, 0)] * (self.width - len(row)))]
        self.left, self.right, self.signs = zip(*filled, strict=True)

    def scaled(self, x, scale=0):
        """The mantissas and exponents of x/2^scale, for each real and imaginary part."""
        ops = self.ops
        parts = (ops.real(x), ops.imag(x)) if self.kinds == 2 else (x,)
        pairs = zip(*map(ops.frexp, parts), strict=True)
        mantissas, exponents = (_stack(x, ops) for x in pairs)
        return mantissas, ops.astype(exponents - scale, dtype=self.dtype)

    def constant(self, x):
        """A matrix that does not move, from its entries."""
        return self.fixed(*self.scaled(x))

    def fixed(self, mantissa, exponent):
        ops = self.ops
        after = self.count - self.kinds
        return ops.concatenate((ops.pad(mantissa, after=after), ops.pad(exponent, after=after)))

    def moving(self, x):
        """The components of x along the directions."""
        ops = self.ops
        fixed = ops.zeros((self.kinds, *x.shape[1:]), dtype=self.dtype, like=x)
        moving = (x[start + self.kinds : start + self.count] for start in (0, self.count))
        return ops.concatenate(tuple(part for block in moving for part in (fixed, block)))

    def sum(self, mantissa, exponent):
        """The sum over the second axis, relative to its largest term. A zero has exponent 0."""
        ops = self.ops
        exponent = ops.where(ops.eq(mantissa, 0), self.none, exponent)
        largest = ops.max(exponent, axis=1)
        below = ops.astype(exponent - largest[:, None], dtype=np.int32)
        mantissa, exponent = ops.frexp(ops.sum(ops.ldexp(mantissa, below), axis=1))
        exponent = ops.astype(exponent, dtype=self.dtype) + largest
        return mantissa, ops.where(ops.eq(mantissa, 0), 0, exponent)

    def product(self, x, y):
        """The matrix product, as one sum over the shared index and the pairs of coefficients."""
        ops, c = self.ops, self.count

        def terms(x, index):
            return ops.gather(x, ops.constant(x, value=index, dtype=np.int32))

        def pairs(x, y):
            x = ops.moveaxis(terms(x, self.left), source=2, destination=1)
            return x[:, :, :, None], terms(y, self.right)[:, :, None]

        def grouped(x):
            return ops.reshape(x, shape=(c, self.width * x.shape[1], *x.shape[2:]))

        (p, q), (size_p, size_q) = pairs(x[:c], y[:c]), pairs(x[c:], y[c:])
        signs = ops.constant(x, value=self.signs, dtype=self.dtype)[:, None, None, None]
        return ops.concatenate(self.sum(grouped(signs * p * q), grouped(size_p + size_q)))

    def subtract(self, x, y):
        ops, c = self.ops, self.count
        pairs = ((x[:c], -y[:c]), (x[c:], y[c:]))
        pairs = (ops.concatenate(tuple(v[:, None] for v in pair), axis=1) for pair in pairs)
        return ops.concatenate(self.sum(*pairs))

    def negative(self, x):
        return self.ops.concatenate((-x[: self.count], x[self.count :]))

    def reciprocal(self, row):
        """1/p for the pivot p, which is the component without directions of the first entry."""
        ops, c = self.ops, self.count
        mantissa, exponent = (x[: self.kinds, :, :1] for x in (row[:c], row[c:]))
        if self.kinds == 1:
            mantissa, exponent = 1 / mantissa, -exponent
        else:
            # p̄/|p|², where the squares of both parts make one sum.
            square, size = self.sum((mantissa * mantissa)[None, :, 0], 2 * exponent[None, :, 0])
            mantissa = ops.concatenate((mantissa[:1], -mantissa[1:])) / square[:, None]
            exponent = exponent - size[:, None]
        mantissa, shift = ops.frexp(mantissa)
        exponent = exponent + ops.astype(shift, dtype=self.dtype)
        return self.fixed(mantissa, exponent)

    def ratio(self, x, pivot):
        """x/p for a pivot p of shape (1, 1), without directions."""
        ops, c = self.ops, self.count
        if self.kinds == 1:
            mantissa, exponent = x[:c] / pivot[:c], x[c:] - pivot[c:]
        else:
            # p̄ x/|p|², where the squares of both parts make one sum.
            p, size = pivot[:c], pivot[c:]
            x = self.product(ops.concatenate((p[:1], -p[1:], size)), x)
            square, size = self.sum((p * p)[None, :, 0], 2 * size[None, :, 0])
            mantissa, exponent = x[:c] / square[:, None], x[c:] - size[:, None]
        mantissa, shift = ops.frexp(mantissa)
        return ops.concatenate((mantissa, exponent + ops.astype(shift, dtype=self.dtype)))

    def quotient(self, base, numerator, row):
        """Solve q · pivot = numerator by degree, where `base` is q without the directions.

        The pivot is the first entry of `row`. The numerator has no component without
        directions.
        """
        reciprocal, moving = self.reciprocal(row), self.moving(row[:, :, :1])
        quotient = base
        for _ in range(self.directions):
            rest = self.subtract(numerator, self.product(quotient, moving))
            # The product only has components along the directions, and the base has none.
            quotient = base + self.product(rest, reciprocal)
        return quotient

    def results(self, x):
        """The plain arrays of all coefficients."""
        ops = self.ops
        mantissa, exponent = x[: self.count], ops.astype(x[self.count :], dtype=np.int32)
        exponent = exponent - self.scale
        if self.kinds == 1:
            return tuple(ops.ldexp(mantissa[i], exponent[i]) for i in range(self.count))
        # An infinite part must not reach the other one through a complex product.
        return tuple(
            ops.ldexp(mantissa[i], exponent[i]) + ops.ldexp(1j * mantissa[i + 1], exponent[i + 1])
            for i in range(0, self.count, 2)
        )


def band_residual(bands, x, vector):
    """`vector` − A x for a band A, as plain parts with one exponent for each entry.

    Both results have shape (parts, rows, columns), with one part for real values and two
    for complex ones. No product of an entry of A with one of x leaves the range.
    """
    jets = _Jets(0, canonical_dtype(x), 0)
    entries, values = [], []
    for offset, band in bands.items():
        sides, start = {"before": max(-offset, 0), "after": max(offset, 0)}, max(offset, 0)
        entries.append(k.pad(-band, **sides)[:, None])
        values.append(k.pad(x[start : start + band.shape[0]], **sides))
    (p, size_p), (q, size_q) = jets.scaled(_stack(entries)), jets.scaled(_stack(values))
    terms = [jets.scaled(vector[None])]
    for i in range(jets.kinds):
        # The partners of part i in the real part, and then in the imaginary one.
        order = range(jets.kinds) if i == 0 else (1, 0)
        signed = [-q[j] if i == j == 1 else q[j] for j in order]
        terms.append((p[i] * _stack(signed), size_p[i] + _stack([size_q[j] for j in order])))
    return jets.sum(*(k.concatenate(part, axis=1) for part in zip(*terms, strict=True)))


def solve_with_exponents(a, mantissa, exponent, ops=k):
    """The solutions of A x = `mantissa` · 2^`exponent`, for a `BandedLU` in any orientation.

    The right-hand sides have shape (parts, rows, columns), with one part for real values and
    two for complex ones, in the dtype of the factors. Every entry of the substitutions
    carries its own exponent, so an entry of x only leaves the range if its value does. The
    exponent of `a` is not used.
    A composite kernel passes the routines of its backend as `ops`. PyTorch 2.15 cannot
    compile the lookup of a declared kernel inside a branch.
    """
    n, lower = int(a.shape[0]), max(a.lower, 1)
    jets = _Jets(0, a.dtype, 0, ops)
    upper, multipliers, swaps = _factor_rows(a, lower, ops)
    if a.orientation in ("conjugate", "adjoint"):
        upper, multipliers = ops.conj(upper), ops.conj(multipliers)
    mantissa, size = ops.frexp(mantissa)
    exponent = ops.astype(size + exponent, dtype=jets.dtype)
    rhs = ops.moveaxis(ops.concatenate((mantissa, exponent)), source=1, destination=0)

    def window(rows):
        shape = (rhs.shape[1], rows, rhs.shape[2])
        return ops.zeros(shape, dtype=jets.dtype, like=rhs)

    def reduced(value, row, others):
        return jets.subtract(value[:, None], jets.product(jets.constant(row[None]), others))

    def substitute(rows, rhs, *, reverse):
        def step(solved, inputs):
            row, value = inputs
            x = jets.ratio(reduced(value, row[1:], solved), jets.constant(row[None, :1]))
            return ops.concatenate((x, solved[:, :-1]), axis=1), x[:, 0]

        return ops.scan(step, window(rows.shape[1] - 1), (rows, rhs), reverse=reverse)[1]

    def eliminate(active, inputs):
        pivot, row, incoming = inputs
        active = _swap_second_axis(active, pivot, ops)
        first, rest = active[:, :1], active[:, 1:]
        rest = jets.subtract(rest, jets.product(jets.constant(row[:, None]), first))
        return ops.concatenate((rest, incoming[:, None]), axis=1), first[:, 0]

    def undo(ahead, inputs):
        pivot, row, value = inputs
        block = ops.concatenate((reduced(value, row, ahead), ahead), axis=1)
        block = _swap_second_axis(block, pivot, ops)
        return block[:, :-1], block[:, -1]

    if a.orientation in ("plain", "conjugate"):
        stream = ops.pad(rhs, after=lower + 1)
        active = ops.moveaxis(stream[: lower + 1], source=0, destination=1)
        _, rhs = ops.scan(eliminate, active, (swaps, multipliers, stream[lower + 1 :]))
        x = substitute(upper, rhs, reverse=True)
    else:
        # Row i of Uᵀ holds U[i − d, i].
        columns = (
            ops.pad(upper[: max(n - d, 0), d], before=min(d, n)) for d in range(upper.shape[1])
        )
        rhs = substitute(ops.transpose(_stack(list(columns), ops)), rhs, reverse=False)
        front, x = ops.scan(undo, window(lower), (swaps, multipliers, rhs), reverse=True)
        x = ops.concatenate((ops.moveaxis(front, source=1, destination=0), x))[:n]
    return jets.results(ops.moveaxis(x, source=0, destination=1))[0]


def _eliminate_directions(jets, upper, multipliers, swaps, directions):
    """Carry the directions through elimination with the pivots of the base point.

    The rows enter one at a time, so the active window has `lower + 1` rows.
    """
    n, lower = multipliers.shape
    width = upper.shape[1]
    still = k.zeros((jets.kinds, n, width), dtype=jets.dtype, like=upper)
    rows = [(still, still)] * 2 ** len(directions)
    for r, direction in enumerate(directions):
        rows[2**r] = jets.scaled(direction, jets.scale)
    rows = k.concatenate(tuple(part for parts in zip(*rows, strict=True) for part in parts))
    rows = k.pad(k.moveaxis(rows, source=1, destination=0), after=lower + 1)

    def shifted(i):
        # Row i of the active window starts at column zero, not at column i − lower.
        row = k.moveaxis(rows[i, :, max(lower - i, 0) :], source=1, destination=0)
        return k.moveaxis(k.pad(row, after=max(lower - i, 0)), source=1, destination=0)[:, None]

    def step(active, pivot_row, multiplier, pivot, incoming):
        # The window only holds the components along the directions.
        active = _swap_second_axis(active, pivot)
        row, below = active[:, :1] + jets.constant(pivot_row[None]), active[:, 1:]
        m = jets.quotient(jets.constant(multiplier[:, None]), below[:, :, :1], row)
        below = jets.subtract(below[:, :, 1:], jets.product(m, row[:, :, 1:]))
        entering = k.zeros((2 * jets.count, lower, 1), dtype=jets.dtype, like=row)
        active = k.concatenate((jets.moving(below), entering), axis=2)
        return k.concatenate((active, incoming[:, None]), axis=1), row[:, 0], m[:, :, 0]

    window = k.concatenate(tuple(map(shifted, range(lower + 1))), axis=1)
    _, u, m = semiseparable_scan(step, window, upper, multipliers, swaps, rows[lower + 1 :])
    return u, m


def inverse_band_rows(a, *directions):
    """The entries A⁻¹[i, j] with j − i from −upper to lower, in O(n lower (lower + upper)).

    Row j of each result holds A⁻¹[j − lower + q, j]: the storage of `band_rows` for the
    transposed inverse. `a` is a plain `BandedLU` and each direction is a band stored by
    `band_rows`. One direction D adds −A⁻¹ D A⁻¹, and two directions D and E also add
    A⁻¹ D A⁻¹ E A⁻¹ + A⁻¹ E A⁻¹ D A⁻¹ as the last result. Read as weights on a band,
    these contract a variation of A (`Structax.BandedTensorTrain.selected_pairing`).

    Only a result that itself leaves the range is zero or infinite, since the entries of a
    sweep along directions carry their exponents.
    """
    n = int(a.shape[0])
    # A window without columns has no recurrence. One empty subdiagonal keeps it.
    lower = max(a.lower, 1)
    shift = lower - a.lower
    span = lower + a.upper
    upper, multipliers, swaps = _factor_rows(a, lower)
    if directions:
        jets = _Jets(len(directions), canonical_dtype(upper), a.exponent)
        padded = [k.transpose(k.pad(k.transpose(d), before=shift)) for d in directions]
        upper, multipliers = _eliminate_directions(jets, upper, multipliers, swaps, padded)
    else:
        _, scale = k.frexp(k.max(k.component_abs(upper)))
        jets = _Entries(scale + a.exponent)
        upper, multipliers = k.ldexp(upper, -scale)[:, None], multipliers[:, None]

    def transposed(x):
        return k.moveaxis(x, source=2, destination=1)

    def step(trailing, pivot_row, multiplier, pivot):
        # The inverse is held transposed, with one row per swapped column.
        u, m = pivot_row[:, None], multiplier[:, None]
        none = k.zeros((u.shape[0], 1, 1), dtype=upper.dtype, like=trailing)
        reciprocal = jets.quotient(jets.reciprocal(u), none, u)
        image = transposed(jets.product(trailing, transposed(u[:, :, 1:])))
        row = jets.negative(jets.product(reciprocal, image))
        column = jets.negative(jets.product(m, trailing))
        corner = jets.subtract(reciprocal, jets.product(row, transposed(m)))
        first = k.concatenate((corner, column), axis=2)
        rest = k.concatenate((transposed(row), trailing), axis=2)
        window = _swap_second_axis(k.concatenate((first, rest), axis=1), pivot)
        return window[:, :lower, :span], window[:, lower]

    start = k.zeros((upper.shape[1], lower, span), dtype=upper.dtype, like=upper)
    leading, settled = semiseparable_scan(step, start, *map(k.flip, (upper, multipliers, swaps)))[
        :2
    ]
    settled = k.flip(settled)[: max(0, n - lower)]

    def placed(j):
        row = k.moveaxis(leading[:, j, : a.upper + 1 + j], source=1, destination=0)
        return k.pad(row, before=lower - j)[None]

    settled = k.moveaxis(settled, source=2, destination=1)
    entries = k.concatenate((*map(placed, range(min(lower, n))), settled))[:, shift:]
    entries = k.moveaxis(entries, source=2, destination=0)
    return jets.results(entries)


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
