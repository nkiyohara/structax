"""Read a real operator once and propagate exact actions and Stability inequalities.

No factorization, computed norm, declared property or solver observation is evidence.
The action and its inequalities always close over the same decoded numbers.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import reduce
from operator import mul

import numpy as np

from ..backends import host_array
from ..operators import (
    Banded,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    PositiveScalar,
    Product,
    Sparse,
    Sum,
    Triangular,
    Zero,
)
from ..properties import positive_definite
from .dyadic import Dyadic, binary_format, times, total, words

Vector = tuple[Dyadic, ...]
_ZERO = Dyadic(0, 0)
_ONE = Dyadic(1, 0)


@dataclass
class Work:
    """Charge storage and vector operations before allocating or iterating."""

    remaining: int
    matrices: dict[int, tuple[Vector, ...]] = field(default_factory=dict)

    def matrix(self, storage: object) -> tuple["Vector", ...]:
        # An adjoint pair in a Gram must read exactly the same numbers.
        key = id(storage)
        if key not in self.matrices:
            array = host_array(storage)
            self.spend(array.size)
            self.matrices[key] = tuple(map(decode, array))
        return self.matrices[key]

    def spend(self, count: int) -> None:
        self.remaining -= count
        if self.remaining < 0:
            raise ValueError("Certification work budget exhausted")


@dataclass(frozen=True)
class Action:
    """Bounds on the norm, least singular value and symmetric part of one map."""

    rows: int
    cols: int
    apply: Callable[[Vector], Vector]
    norm: Dyadic
    singular: Dyadic
    coercivity: Dyadic
    symmetric: bool


def decode(array: np.ndarray) -> Vector:
    """Preserve subnormals even in a process that flushes floating point operations."""
    binary_format(array.dtype)
    return tuple(Dyadic.from_bits(x, array.dtype) for x in words(array).reshape(-1).tolist())


def _entries(op: Operator, work: Work) -> Iterable[tuple[int, int, Dyadic]]:
    if type(op) is Dense or type(op) is Triangular:
        for i, row in enumerate(work.matrix(op.matrix)):
            for j, value in enumerate(row):
                if type(op) is Triangular:
                    if (op.lower and i < j) or (not op.lower and i > j):
                        continue
                    if op.unit and i == j:
                        value = _ONE
                yield i, j, value
    elif type(op) is Banded:
        for offset, band in zip(op.offsets, op.bands, strict=True):
            array = host_array(band)
            work.spend(array.size)
            for j, value in enumerate(decode(array)):
                yield j + max(-offset, 0), j + max(offset, 0), value
    elif type(op) is Sparse:
        values = host_array(op.values)
        work.spend(values.size)
        rows, cols = host_array(op.rows), host_array(op.cols)
        if rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError("Expected integer coordinates")
        yield from zip(rows.tolist(), cols.tolist(), decode(values), strict=True)
    elif type(op) is not Zero:
        raise ValueError(f"Unsupported operator {type(op).__name__}")


def _leaf(op: Operator, work: Work) -> Action:
    m, n = map(int, op.shape)
    if type(op) is Identity:
        return Action(m, n, lambda x: x, _ONE, _ONE, _ONE, True)
    if type(op) is Diagonal:
        diagonal = decode(host_array(op.values))

        def scale(x: Vector) -> Vector:
            work.spend(n)
            return tuple(d * v for d, v in zip(diagonal, x, strict=True))

        sizes = tuple(map(abs, diagonal))
        return Action(m, n, scale, max(sizes), min(sizes), min(diagonal), True)
    rows: list[dict[int, Dyadic]] = [{} for _ in range(m)]
    transpose = getattr(op, "orientation", "plain") in ("transpose", "adjoint")
    for i, j, value in _entries(op, work):
        if transpose:
            i, j = j, i
        if not 0 <= i < m or not 0 <= j < n:
            raise ValueError("Invalid matrix coordinate")
        rows[i][j] = rows[i].get(j, _ZERO) + value

    # Schur test and gershgorin_coercive. Splitting each off-diagonal magnitude
    # equally between both endpoints also handles nonsymmetric coefficients.
    left, right = [_ZERO] * m, [_ZERO] * n
    for i, row in enumerate(rows):
        for j, value in row.items():
            left[i] += abs(value)
            right[j] += abs(value)
    norm = max(max(left), max(right))
    symmetric = m == n and all(
        rows[j].get(i, _ZERO) == value for i, row in enumerate(rows) for j, value in row.items()
    )
    singular, coercivity = _ZERO, -norm
    if m == n:
        margins = []
        for i, row in enumerate(rows):
            d = row.get(i, _ZERO)
            radius = (left[i] + right[i]) * Dyadic(1, -1) - abs(d)
            margins.append((abs(d) - radius, d - radius))
        singular = max(_ZERO, min(s for s, _ in margins))
        coercivity = min(c for _, c in margins)

    count = sum(map(len, rows))

    def apply(x: Vector) -> Vector:
        work.spend(count + m)
        return tuple(total(times(v, x[j]) for j, v in row.items()) for row in rows)

    return Action(m, n, apply, norm, singular, coercivity, symmetric)


def weight(value: object) -> Dyadic:
    if type(value) is PositiveScalar:
        scalar = weight(value.value)
        if scalar.man <= 0:
            raise ValueError("Expected a positive weight")
        return scalar
    return Dyadic.of(value if type(value) is int else host_array(value)[()])


def _sum(op: Sum, work: Work) -> Action:
    terms = tuple(read(t, work) for t in op.terms)
    weights = tuple(weight(w) for w in op.weights)
    parts = tuple(zip(terms, weights, strict=True))
    m, n = map(int, op.shape)
    if any((a.rows, a.cols) != (m, n) for a in terms):
        raise ValueError("Inconsistent sum")
    norm = sum((abs(w) * a.norm for a, w in parts), _ZERO)
    # add_coercive for positive multiples, triangle inequality otherwise.
    coercivity = sum((w * (a.coercivity if w.man >= 0 else a.norm) for a, w in parts), _ZERO)
    singular = max(abs(w) * (a.singular + a.norm) - norm for a, w in parts)
    singular = max(_ZERO, singular, coercivity) if m == n else _ZERO

    def apply(x: Vector) -> Vector:
        work.spend(m * len(parts))
        result = [_ZERO] * m
        for a, w in parts:
            for i, value in enumerate(a.apply(x)):
                result[i] += w * value
        return tuple(result)

    return Action(m, n, apply, norm, singular, coercivity, all(a.symmetric for a in terms))


def _kron(a: Action, b: Action, work: Work) -> Action:
    """A ⊗ B acts on the rows and then the columns of the reshaped vector."""

    def apply(x: Vector) -> Vector:
        work.spend(a.cols * b.rows + a.rows * b.rows)
        rows = (b.apply(x[i : i + b.cols]) for i in range(0, len(x), b.cols))
        columns = (a.apply(col) for col in zip(*rows, strict=True))
        return tuple(v for row in zip(*columns, strict=True) for v in row)

    norm = a.norm * b.norm
    symmetric = a.symmetric and b.symmetric
    coercivity = -norm
    if symmetric and min(a.coercivity, b.coercivity) >= _ZERO:
        coercivity = a.coercivity * b.coercivity
    return Action(
        a.rows * b.rows,
        a.cols * b.cols,
        apply,
        norm,
        a.singular * b.singular,
        coercivity,
        symmetric,
    )


def _compose(op: Product | Kronecker | BlockDiagonal, work: Work, inverse: bool) -> Action:
    children = op.blocks if isinstance(op, BlockDiagonal) else op.factors
    parts = tuple(read(t, work, inverse=inverse) for t in children)
    if type(op) is Kronecker:
        return reduce(lambda a, b: _kron(a, b, work), parts)
    m, n = map(int, op.shape)
    if type(op) is BlockDiagonal:

        def block(x: Vector) -> Vector:
            out: list[Dyadic] = []
            start = 0
            for a in parts:
                out.extend(a.apply(x[start : start + a.cols]))
                start += a.cols
            return tuple(out)

        return Action(
            m,
            n,
            block,
            max(a.norm for a in parts),
            min(a.singular for a in parts),
            min(a.coercivity for a in parts)
            if all(a.rows == a.cols for a in parts)
            else -max(a.norm for a in parts),
            all(a.symmetric for a in parts),
        )

    order = parts if inverse else parts[::-1]

    def product(x: Vector) -> Vector:
        for a in order:
            x = a.apply(x)
        return x

    norm = reduce(mul, (a.norm for a in parts))
    singular = reduce(mul, (a.singular for a in parts))
    # gram_form needs the actual transpose pair, even for a promised Hermitian matrix.
    gram = False
    if not inverse and len(children) == 2:
        u, v = children
        gram = (
            type(u) is Dense
            and type(v) is Dense
            and u.matrix is v.matrix
            and (u.orientation in ("transpose", "adjoint"))
            != (v.orientation in ("transpose", "adjoint"))
        )
    return Action(m, n, product, norm, singular, singular if gram else -norm, gram)


def read(op: Operator, work: Work, *, inverse: bool = False) -> Action:
    """Undo only structural inverse distribution, without rounding a reciprocal."""
    m, n = map(int, op.shape)
    if min(m, n) <= 0 or (inverse and m != n):
        raise ValueError("Invalid operator dimensions")
    if inverse and type(op) is Inverse:
        return read(op.operand, work)
    work.spend(m + n)
    if type(op) is Product or type(op) is Kronecker or type(op) is BlockDiagonal:
        result = _compose(op, work, inverse)
    elif inverse and type(op) is not Identity:
        raise ValueError("Unsupported inverse composition")
    elif type(op) is Sum:
        result = _sum(op, work)
    else:
        result = _leaf(op, work)
    if positive_definite in op.properties and not (result.symmetric and result.coercivity.man > 0):
        raise ValueError("Positive definiteness could not be established")
    return result
