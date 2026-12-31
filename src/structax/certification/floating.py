"""Structured actions on interval vectors. Only scalar stability budgets are dyadic."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from operator import mul

import numpy as np

from ..families.sparse import StaticSparse
from ..operators import (
    Banded,
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Permutation,
    Product,
    Selection,
    Sparse,
    Sum,
    Triangular,
    Zero,
)
from ..properties import positive_definite
from .actions import Work, concrete, weight
from .dyadic import Dyadic, binary_format
from .rounding import Ball, Matmul, accumulate, dense, down, positive_sum, scatter, up

_ZERO = Dyadic.of(0)
_ONE = Dyadic.of(1)


class VectorWork(Work):
    """Charge each nonempty array operation in blocks of 64 entries."""

    def spend(self, count: int) -> None:
        super().spend((count + 63) // 64)


@dataclass(frozen=True)
class FloatingAction:
    rows: int
    cols: int
    apply: Callable[[Ball], Ball]
    norm: Dyadic
    singular: Dyadic
    coercivity: Dyadic
    symmetric: bool
    diagonal: Ball | None = None


def scalar(w: Dyadic) -> float:
    value = float(w.fraction)
    if Dyadic.of(value) != w:
        raise ValueError("Weight is not representable in binary64")
    return value


def _stack(parts: list[Ball]) -> Ball:
    return Ball(np.vstack([x.mid for x in parts]), np.vstack([x.rad for x in parts]))


def _product(a: Ball, b: Ball, eft: bool) -> Ball:
    result = b.scale(a.mid, eft)
    return Ball(result.mid, up(result.rad + up(a.rad * up(abs(b.mid) + b.rad))))


def _kron(a: FloatingAction, b: FloatingAction, eft: bool, work: Work) -> FloatingAction:
    m, n = a.rows * b.rows, a.cols * b.cols

    def apply(x: Ball) -> Ball:
        # The second factor acts independently on each contiguous row.
        p = x.mid.shape[1]
        work.spend((a.cols * b.rows + m) * p)
        y = b.apply(
            x.map(lambda v: v.reshape(a.cols, b.cols, p).swapaxes(0, 1).reshape(b.cols, -1))
        )
        z = a.apply(
            y.map(lambda v: v.reshape(b.rows, a.cols, p).swapaxes(0, 1).reshape(a.cols, -1))
        )
        return z.map(lambda v: v.reshape(m, p))

    diagonal = None
    if a.diagonal is not None and b.diagonal is not None:
        d = _product(a.diagonal, b.diagonal.map(lambda v: v.T), eft)
        diagonal = d.map(lambda v: v.reshape(-1, 1))
    norm = a.norm * b.norm
    symmetric = a.symmetric and b.symmetric
    coercive = symmetric and min(a.coercivity, b.coercivity) >= _ZERO
    return FloatingAction(
        m,
        n,
        apply,
        norm,
        a.singular * b.singular,
        a.coercivity * b.coercivity if coercive else -norm,
        symmetric,
        diagonal,
    )


def _indices(value, n):
    if value.ndim != 1 or value.dtype.kind not in "iu" or np.any((value < 0) | (value >= n)):
        raise ValueError("Invalid matrix coordinate")
    return value.astype(np.intp, copy=False)


@dataclass
class Reader:
    work: Work
    matmul: Matmul
    eft: bool

    def entries(self, storage) -> np.ndarray:
        x = self.work.entries(storage)
        binary_format(x.dtype)
        self.work.spend(x.size)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite coefficient")
        return x.astype(np.float64, copy=False)

    def read(self, op: Operator, inverse=False, declared_pd=False) -> FloatingAction:
        m, n = map(int, op.shape)
        declared_pd = declared_pd or positive_definite in op.properties
        if min(m, n) <= 0 or ((inverse or declared_pd) and m != n):
            raise ValueError("Invalid operator dimensions")
        if inverse and type(op) is Inverse:
            return self.read(op.operand, declared_pd=declared_pd)
        self.work.spend(m + n)
        if type(op) in (Product, Kronecker, BlockDiagonal):
            result = self.compose(op, inverse, declared_pd)
        elif inverse and type(op) is not Identity:
            raise ValueError("Unsupported inverse composition")
        elif type(op) is Sum:
            result = self.weighted(op)
        elif type(op) is Block:
            result = self.block(op.rows)
        else:
            result = self.leaf(op, declared_pd)
        d = result.diagonal
        if declared_pd and d is not None and not np.all(d.mid > d.rad):
            raise ValueError("Cannot verify positive diagonal")
        return result

    def compose(self, op, inverse, pd):
        blocks = type(op) is BlockDiagonal
        children = op.blocks if blocks else op.factors
        parts = tuple(self.read(t, inverse, pd and blocks) for t in children)
        if type(op) is Kronecker:
            return reduce(lambda a, b: _kron(a, b, self.eft, self.work), parts)
        m, n = map(int, op.shape)
        if blocks:

            def apply_blocks(x):
                start = 0
                out = []
                for a in parts:
                    out.append(a.apply(x.map(lambda v: v[start : start + a.cols])))
                    start += a.cols
                return _stack(out)

            norm = max(a.norm for a in parts)
            ds = [a.diagonal for a in parts if a.diagonal is not None]
            return FloatingAction(
                m,
                n,
                apply_blocks,
                norm,
                min(a.singular for a in parts),
                min(a.coercivity for a in parts) if all(a.rows == a.cols for a in parts) else -norm,
                all(a.symmetric for a in parts),
                _stack(ds) if len(ds) == len(parts) else None,
            )

        def product(x):
            for a in parts if inverse else reversed(parts):
                x = a.apply(x)
            return x

        norm = reduce(mul, (a.norm for a in parts))
        singular = reduce(mul, (a.singular for a in parts))
        gram = False
        if not inverse and len(children) == 2:
            left, right = children
            gram = (
                type(left) is Dense
                and type(right) is Dense
                and left.matrix is right.matrix
                and (left.orientation in ("transpose", "adjoint"))
                != (right.orientation in ("transpose", "adjoint"))
            )
        return FloatingAction(m, n, product, norm, singular, singular if gram else -norm, gram)

    def weighted(self, op: Sum) -> FloatingAction:
        m, n = map(int, op.shape)
        parts = [
            (self.read(t), weight(w, self.work)) for t, w in zip(op.terms, op.weights, strict=True)
        ]
        if any((a.rows, a.cols) != (m, n) for a, _ in parts):
            raise ValueError("Inconsistent sum")
        norm = sum((abs(w) * a.norm for a, w in parts), _ZERO)
        coercivity = sum((w * (a.coercivity if w.man >= 0 else a.norm) for a, w in parts), _ZERO)
        singular = max(abs(w) * (a.norm + a.singular) - norm for a, w in parts)
        singular = max(_ZERO, singular, coercivity) if m == n else _ZERO

        def apply(x):
            return reduce(Ball.add, (a.apply(x).scale(scalar(w), self.eft) for a, w in parts))

        ds = [a.diagonal.scale(scalar(w), self.eft) for a, w in parts if a.diagonal is not None]
        return FloatingAction(
            m,
            n,
            apply,
            norm,
            singular,
            coercivity,
            all(a.symmetric for a, _ in parts),
            reduce(Ball.add, ds) if len(ds) == len(parts) else None,
        )

    def block(self, rows):
        parts = [[self.read(a) for a in row] for row in rows]
        widths = [a.cols for a in parts[0]]
        heights = [row[0].rows for row in parts]
        if any(
            [a.cols for a in row] != widths or any(a.rows != h for a in row)
            for h, row in zip(heights, parts, strict=True)
        ):
            raise ValueError("Inconsistent block sizes")

        def apply(x):
            start = 0
            inputs = []
            for w in widths:
                inputs.append(x.map(lambda v: v[start : start + w]))
                start += w
            return _stack(
                [
                    reduce(Ball.add, (a.apply(y) for a, y in zip(row, inputs, strict=True)))
                    for row in parts
                ]
            )

        norm = sum((a.norm for row in parts for a in row), _ZERO)
        return FloatingAction(sum(heights), sum(widths), apply, norm, _ZERO, -norm, False)

    def coordinates(self, op):
        if type(op) is Banded:
            bands = [self.entries(band) for band in op.bands]
            band_rows, band_cols = [], []
            for d, band in zip(op.offsets, bands, strict=True):
                indices = np.arange(len(band))
                band_rows.append(indices + max(0, -d))
                band_cols.append(indices + max(0, d))
            return np.concatenate(band_rows), np.concatenate(band_cols), np.concatenate(bands)
        if type(op) in (Permutation, Selection):
            self.work.dtypes.add(op.scalar_type)
            indices = concrete(op.indices)
            if type(op) is Permutation or op.distinct:
                if np.unique(indices).size != indices.size:
                    raise ValueError("Repeated index")
            if type(op) is Selection and op.progression is not None:
                if not np.array_equal(indices, op.progression):
                    raise ValueError("Invalid selection interval")
            return np.arange(indices.size), indices, np.ones(indices.size)
        if type(op) is Sparse:
            return concrete(op.rows), concrete(op.cols), self.entries(op.values)
        if type(op) is StaticSparse:
            rows, cols = np.asarray(op.rows, dtype=np.intp), np.asarray(op.cols, dtype=np.intp)
            if op.coalesce is not None:
                index = _indices(np.asarray(op.coalesce), len(rows))
                rows, cols = rows[index], cols[index]
            return rows, cols, self.entries(op.values)
        raise ValueError(f"Unsupported operator {type(op).__name__}")

    def leaf(self, op, pd):
        m, n = map(int, op.shape)
        if type(op) in (Identity, Zero):
            self.work.dtypes.add(op.scalar_type)
        if type(op) is Identity:
            return FloatingAction(
                m, n, lambda x: x, _ONE, _ONE, _ONE, True, Ball.exact(np.ones((n, 1)))
            )
        if type(op) is Zero:
            return FloatingAction(
                m,
                n,
                lambda x: Ball.exact(np.zeros((m, x.mid.shape[1]))),
                _ZERO,
                _ZERO,
                _ZERO,
                m == n,
                Ball.exact(np.zeros((n, 1))) if m == n else None,
            )
        if type(op) is Diagonal:
            d = self.entries(op.values).reshape(n, 1)

            def scale(x):
                self.work.spend(x.mid.size)
                return x.scale(d, self.eft)

            return FloatingAction(
                m,
                n,
                scale,
                Dyadic.of(abs(d).max()),
                Dyadic.of(abs(d).min()),
                Dyadic.of(d.min()),
                True,
                Ball.exact(d),
            )
        transpose = getattr(op, "orientation", "plain") in ("transpose", "adjoint")
        if type(op) in (Dense, Triangular):
            a = self.entries(op.matrix)
            if type(op) is Triangular:
                a = np.tril(a) if op.lower else np.triu(a)
                if op.unit:
                    np.fill_diagonal(a, 1)
            if transpose:
                a = a.T
            if a.shape != (m, n):
                raise ValueError("Invalid matrix shape")

            def apply(x):
                self.work.spend(a.size * x.mid.shape[1])
                return dense(a, x, self.matmul, self.eft)

            mag = abs(a)
            left = positive_sum(mag.sum(axis=1), n)
            right = positive_sum(mag.sum(axis=0), m)
            diagonal = Ball.exact(a.diagonal()) if m == n else None
            symmetric = m == n and np.array_equal(a, a.T)
            if pd and diagonal is not None:
                d = diagonal.mid
                if (
                    not symmetric
                    or np.any(d <= 0)
                    or np.any(np.triu(up(a * a) >= down(d[:, None] * d), 1))
                ):
                    raise ValueError("Cannot verify positive principal minors")
        else:
            i, j, values = self.coordinates(op)
            if transpose:
                i, j = j, i
            i, j = _indices(i, m), _indices(j, n)
            if i.shape != j.shape or i.shape != values.shape:
                raise ValueError("Inconsistent coordinate storage")
            k = max(1, values.size)

            def apply(x):
                self.work.spend((k + m) * x.mid.shape[1])
                terms = x.map(lambda v: v[j]).scale(values[:, None], self.eft)
                return accumulate(i, m, terms, k)

            left = positive_sum(scatter(i, m, abs(values)), k)
            right = positive_sum(scatter(j, n, abs(values)), k)
            diagonal = None
            symmetric = False
            if m == n:
                mask = i == j
                diagonal = accumulate(i[mask], m, Ball.exact(values[mask]), k)
                f, g = np.lexsort((values, i, j)), np.lexsort((values, j, i))
                symmetric = (
                    np.array_equal(i[f], j[g])
                    and np.array_equal(j[f], i[g])
                    and np.array_equal(values[f], values[g])
                )
                if pd:
                    if not symmetric:
                        raise ValueError("Cannot verify symmetric storage")
                    # Test each pair once, enclosing duplicate COO sums first.
                    ij = np.column_stack((i[i < j], j[i < j]))
                    pairs, group = np.unique(ij, axis=0, return_inverse=True)
                    off = accumulate(group.ravel(), len(pairs), Ball.exact(values[i < j]), k)
                    bound = up(abs(off.mid) + off.rad)
                    d = down(diagonal.mid - diagonal.rad)
                    row, col = pairs.T
                    if np.any(d <= 0) or np.any(up(bound * bound) >= down(d[row] * d[col])):
                        raise ValueError("Cannot verify positive principal minors")
        norm = Dyadic.of(max(left.max(), right.max()))
        if diagonal is None:
            return FloatingAction(m, n, apply, norm, _ZERO, -norm, False)
        # Subtract only a lower bound on the diagonal magnitude. Duplicate
        # coordinates can only increase the two absolute sums.
        size = np.maximum(0, down(abs(diagonal.mid) - diagonal.rad))
        radius = up(up(up(left * 0.5) + up(right * 0.5)) - size)
        singular = max(_ZERO, Dyadic.of(down(size - radius).min()))
        coercivity = Dyadic.of(down(down(diagonal.mid - diagonal.rad) - radius).min())
        return FloatingAction(
            m, n, apply, norm, singular, coercivity, symmetric, diagonal.map(lambda v: v[:, None])
        )
