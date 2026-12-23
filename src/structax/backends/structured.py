"""Band and Toeplitz recurrences written once, for any backend that supplies an array
namespace and a scan."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Recurrences:
    xp: Any
    scan: Any
    asarray: Any = field(kw_only=True)

    def _array(self, value):
        return self.asarray(value)

    def levinson(self, column):
        xp = self.xp
        column = self._array(column)
        n = column.shape[0]
        if n == 0:
            raise ValueError("Levinson needs a nonempty first column")
        indices = self._indices(n, column)
        prediction = xp.astype(indices == 0, column.dtype)
        variance = xp.real(column[0])
        if xp.isdtype(column.dtype, "complex floating"):
            variance = xp.where(xp.imag(column[0]) == 0, variance, float("nan"))
        if n == 1:
            return prediction, variance[None]
        scale = xp.where(xp.abs(variance) > 0, xp.abs(variance), 1)
        column = column / scale
        initial = variance / scale

        def extend(state, order):
            p, v, history = state
            reverse = self._clip_indices(order - indices, n)
            gamma = -xp.sum(xp.where(indices < order, column[reverse] * p, 0)) / v
            correction = xp.where(
                (indices > 0) & (indices <= order), gamma * xp.conj(p[reverse]), 0
            )
            v = v * (1 - xp.abs(gamma) ** 2)
            return (p + correction, v, xp.where(indices == order, v, history)), v

        # The variances stay in the carry. JAX 0.10 transposes the stacked outputs of a
        # scan wrongly when they get a symbolic zero cotangent, as stored factors do.
        history = self._zeros((n,), initial)
        (prediction, _, history), _ = self.scan(extend, (prediction, initial, history), indices[1:])
        variances = xp.where(indices == 0, variance, history * scale)
        return xp.conj(xp.flip(prediction, axis=0)), variances

    def _indices(self, n, like):
        return self.xp.arange(n, dtype=self.xp.int32, device=getattr(like, "device", None))

    def _clip_indices(self, indices, n):
        xp = self.xp
        return xp.where(indices < 0, 0, xp.where(indices >= n, n - 1, indices))

    def _zeros(self, shape, like):
        return self.xp.zeros(shape, dtype=like.dtype, device=getattr(like, "device", None))

    def _columns(self, bands, width):
        xp = self.xp
        if bands.ndim != 2 or width < 0 or bands.shape[0] != width + 1:
            raise ValueError("Lower band storage must have width + 1 rows")
        n = bands.shape[1]
        d = self._indices(width + 1, bands)[:, None]
        j = self._indices(n, bands)[None, :]
        return xp.where(j + d < n, bands, 0).T

    def banded_cholesky(self, bands, *, width):
        xp = self.xp
        bands = self._array(bands)
        columns = self._columns(bands, width)

        def root(pivot, original):
            value = xp.real(pivot)
            valid = value > 0
            if xp.isdtype(original.dtype, "complex floating"):
                valid = valid & (xp.imag(original) == 0)
            return xp.astype(xp.sqrt(xp.where(valid, value, float("nan"))), bands.dtype)

        if width == 0 or bands.shape[1] == 0:
            return root(bands, bands)
        zero = self._zeros((1,), bands)
        block = self._zeros((width, width), bands)

        def factor(correction, column):
            current = column - xp.concat((correction[:, 0], zero))
            diagonal = root(current[0], column[0])
            below = current[1:] / diagonal
            # Evict the completed column. The new column only updates this small front.
            top = xp.concat((correction[1:, 1:], block[1:, :1]), axis=1)
            shifted = xp.concat((top, block[:1]))
            return shifted + below[:, None] * xp.conj(below[None, :]), xp.concat(
                (diagonal[None], below)
            )

        _, factors = self.scan(factor, block, columns)
        return factors.T

    def banded_substitution(self, factor, b, *, width, orientation="plain"):
        xp = self.xp
        factor, b = self._array(factor), self._array(b)
        dtype = xp.result_type(factor, b)
        factor = xp.astype(factor, dtype, copy=False)
        rhs = xp.astype(b if b.ndim == 2 else b[:, None], dtype, copy=False)
        n = rhs.shape[0]
        if factor.shape != (width + 1, n) or width < 0 or b.ndim not in (1, 2):
            raise ValueError("Band factor and right-hand sides have incompatible shapes")
        if orientation not in ("plain", "conjugate", "transpose", "adjoint"):
            raise ValueError(f"Unknown band orientation {orientation!r}")
        if orientation in ("conjugate", "adjoint"):
            factor = xp.conj(factor)
        if width == 0 or n == 0:
            result = rhs / factor[0, :, None]
        else:
            j = self._indices(n, factor)[:, None]
            d = self._indices(width + 1, factor)[None, :]
            reverse = orientation in ("transpose", "adjoint")
            if reverse:
                rows = xp.where(j + d < n, factor.T, 0)
            else:
                rows = xp.where(j >= d, factor[d, self._clip_indices(j - d, n)], 0)

            def solve(previous, inputs):
                row, v = inputs
                x = (v - xp.sum(row[1:, None] * previous, axis=0)) / row[0]
                return xp.concat((x[None], previous[:-1])), x

            start = self._zeros((width, rhs.shape[1]), rhs)
            _, result = self.scan(solve, start, (rows, rhs), reverse=reverse)
        return result[:, 0] if b.ndim == 1 else result

    def banded_inverse_diagonal(self, factor, *, width):
        xp = self.xp
        factor = self._array(factor)
        columns = self._columns(factor, width)
        if width == 0 or factor.shape[1] == 0:
            return (1 / xp.abs(factor[0])) ** 2
        front = self._zeros((width, width), factor)

        def selected(trailing, column):
            weights = column[1:] / column[0]
            cross = -(trailing @ weights)
            diagonal = (1 / xp.abs(column[0])) ** 2 - xp.real(xp.sum(xp.conj(weights) * cross))
            first = xp.concat((xp.astype(diagonal[None], factor.dtype), xp.conj(cross[:-1])))
            rest = xp.concat((cross[:-1, None], trailing[:-1, :-1]), axis=1)
            return xp.concat((first[None], rest)), diagonal

        _, diagonal = self.scan(selected, front, columns, reverse=True)
        return diagonal

    def banded_lu(self, bands, *, lower, upper):
        xp = self.xp
        bands = self._array(bands)
        span = lower + upper + 1
        if min(lower, upper) < 0 or bands.ndim != 2 or bands.shape[0] != span:
            raise ValueError("General band storage must have lower + upper + 1 rows")
        n = bands.shape[1]
        indices = self._indices(n, bands)
        if n == 0:
            return self._zeros((lower + span, 0), bands), indices

        # Align all active rows on the pivot column and stream one new row per step.
        offsets = self._indices(span, bands)[None, :] - lower
        col = indices[:, None] + offsets
        rows = xp.where(
            (col >= 0) & (col < n), bands[upper - offsets, self._clip_indices(col, n)], 0
        )
        padded = xp.concat((rows, self._zeros((lower + 1, span), bands)))
        active_row = self._indices(lower + 1, bands)[:, None]
        slot = offsets + 2 * lower - active_row
        window = xp.where(slot < span, padded[active_row, self._clip_indices(slot, span)], 0)
        zeros = self._zeros((lower, 1), bands)
        tiny = xp.finfo(bands.dtype).smallest_normal

        def eliminate(active, new_row):
            column = active[:, 0]
            score = xp.abs(column)
            if xp.isdtype(bands.dtype, "complex floating"):
                score = xp.abs(xp.real(column)) + xp.abs(xp.imag(column))
            pivot = xp.argmax(score)
            top = xp.take(active, pivot[None], axis=0)[0]
            swapped = xp.where(active_row == pivot, active[0], active)
            den = xp.where(top[0] != 0, top[0], 1)
            # Only the live column after the swap determines the multipliers.
            # Compare before rounding at tiny, and catch a flushed quotient even
            # when scaling the threshold down would itself underflow.
            entries = swapped[1:, 0]
            small = xp.abs(entries) < tiny * xp.abs(den)
            multipliers = entries / den
            lost = xp.any((entries != 0) & (small | (xp.abs(multipliers) < tiny)))
            rest = swapped[1:, 1:] - multipliers[:, None] * top[None, 1:]
            shifted = xp.concat((rest, zeros), axis=1)
            return xp.concat((shifted, new_row[None])), (pivot, top, multipliers, lost)

        _, (pivots, u_rows, multipliers, lost) = self.scan(eliminate, window, padded[lower + 1 :])
        d = (span - 1 - self._indices(span, bands))[:, None]
        j = indices[None, :]
        u = xp.where(j >= d, u_rows[self._clip_indices(j - d, n), d], 0)
        # The factorization rule rejects nonfinite pivots. Keep NaNs out of the
        # elimination itself so the remaining pivot indices stay usable.
        factors = xp.where(xp.any(lost), float("nan"), xp.concat((u, multipliers.T)))
        return factors, xp.astype(pivots, xp.int32) + indices

    def banded_lu_solve(
        self, factors, pivots, b, *, lower, upper, orientation="plain", unit_upper=False
    ):
        xp = self.xp
        factors, pivots, b = self._array(factors), self._array(pivots), self._array(b)
        n = pivots.shape[0]
        span = lower + upper + 1
        if min(lower, upper) < 0 or factors.shape != (lower + span, n):
            raise ValueError("Invalid pivoted band LU storage")
        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError("Pivoted band LU needs one row of right-hand sides per pivot")
        if orientation not in ("plain", "conjugate", "transpose", "adjoint"):
            raise ValueError(f"Unknown band orientation {orientation!r}")
        dtype = xp.result_type(factors, b)
        rhs = xp.astype(b if b.ndim == 2 else b[:, None], dtype, copy=False)
        factors = xp.astype(factors, dtype, copy=False)
        if n == 0:
            return rhs[:, 0] if b.ndim == 1 else rhs
        if orientation in ("conjugate", "adjoint"):
            factors = xp.conj(factors)
        transpose = orientation in ("transpose", "adjoint")

        # Hold Uᵀ in lower band storage, for substitution in either direction.
        j = self._indices(n, factors)
        d = self._indices(span, factors)[:, None]
        col = j[None, :] + d
        ut = xp.where(col < n, factors[span - 1 - d, self._clip_indices(col, n)], 0)
        if transpose and not unit_upper:
            rhs = self.banded_substitution(ut, rhs, width=span - 1)

        if lower:
            offsets = pivots - j
            multipliers = factors[span:].T
            row = self._indices(lower + 1, rhs)[:, None]
            pad = self._zeros((lower + 1, rhs.shape[1]), rhs)
            if transpose:
                # Reverse each elimination and swap in transposed order. The last row
                # of the window is final, since earlier pivots cannot reach it.
                def undo(ahead, inputs):
                    value, pivot, mult = inputs
                    head = value - xp.sum(mult[:, None] * ahead, axis=0)
                    block = xp.concat((head[None], ahead))
                    rest = xp.where(row[1:] == pivot, head, ahead)
                    swapped = xp.concat((xp.take(block, pivot[None], axis=0), rest))
                    return swapped[:-1], swapped[-1]

                front, tail = self.scan(
                    undo, pad[:lower], (rhs, offsets, multipliers), reverse=True
                )
                rhs = xp.concat((front, tail))[:n]
            else:
                stream = xp.concat((rhs, pad))

                def eliminate(active, inputs):
                    pivot, mult, incoming = inputs
                    first = xp.take(active, pivot[None], axis=0)[0]
                    rest = xp.where(row[1:] == pivot, active[0], active[1:])
                    rest = rest - mult[:, None] * first
                    return xp.concat((rest, incoming[None])), first

                _, rhs = self.scan(
                    eliminate, stream[: lower + 1], (offsets, multipliers, stream[lower + 1 :])
                )
        if not transpose and not unit_upper:
            rhs = self.banded_substitution(ut, rhs, width=span - 1, orientation="transpose")
        return rhs[:, 0] if b.ndim == 1 else rhs
