"""Read a real operator once and propagate exact actions and Stability inequalities.

No factorization, computed norm, declared property or solver observation is evidence.
The action and its inequalities always close over the same decoded numbers.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import reduce
from operator import mul

import numpy as np

from ..backends import host_array, native_backend_of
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


def concrete(value: object) -> np.ndarray:
    """Read concrete storage. Transformed tensors may have no accessible data."""
    if not native_backend_of(value).is_concrete(value):
        raise ValueError("Certification requires concrete array storage")
    try:
        return host_array(value)
    except RuntimeError as error:
        raise ValueError("Certification requires concrete array storage") from error


@dataclass
class Work:
    """Charge storage and vector operations before allocating or iterating."""

    remaining: int
    matrices: dict[int, tuple[Vector, ...]] = field(default_factory=dict)
    dtypes: set[np.dtype | str | None] = field(default_factory=set)

    def entries(self, storage: object) -> np.ndarray:
        """Record the physical precision of coefficients as they are read."""
        array = concrete(storage)
        self.dtypes.add(array.dtype)
        return array

    def matrix(self, storage: object) -> tuple["Vector", ...]:
        # An adjoint pair in a Gram must read exactly the same numbers.
        key = id(storage)
        if key not in self.matrices:
            array = self.entries(storage)
            self.spend(array.size)
            self.matrices[key] = tuple(map(decode, array))
        return self.matrices[key]

    def spend(self, count: int) -> None:
        self.remaining -= count
        if self.remaining < 0:
            raise ValueError("Certification work budget exhausted")


@dataclass(frozen=True)
class Action:
    """Stability bounds and, when available, the exact diagonal of a square map."""

    rows: int
    cols: int
    apply: Callable[[Vector], Vector]
    norm: Dyadic
    singular: Dyadic
    coercivity: Dyadic
    symmetric: bool
    diagonal: Vector | None = None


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
            array = work.entries(band)
            work.spend(array.size)
            for j, value in enumerate(decode(array)):
                yield j + max(-offset, 0), j + max(offset, 0), value
    elif type(op) is Sparse:
        values = work.entries(op.values)
        work.spend(values.size)
        rows, cols = concrete(op.rows), concrete(op.cols)
        if rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError("Expected integer coordinates")
        yield from zip(rows.tolist(), cols.tolist(), decode(values), strict=True)
    elif type(op) is not Zero:
        raise ValueError(f"Unsupported operator {type(op).__name__}")


def _leaf(op: Operator, work: Work, declared_pd: bool) -> Action:
    m, n = map(int, op.shape)
    if type(op) is Identity or type(op) is Zero:
        work.dtypes.add(op.scalar_type)
    if type(op) is Identity:
        return Action(m, n, lambda x: x, _ONE, _ONE, _ONE, True, (_ONE,) * n)
    if type(op) is Diagonal:
        diagonal = decode(work.entries(op.values))

        def scale(x: Vector) -> Vector:
            work.spend(n)
            return tuple(d * v for d, v in zip(diagonal, x, strict=True))

        sizes = tuple(map(abs, diagonal))
        return Action(m, n, scale, max(sizes), min(sizes), min(diagonal), True, diagonal)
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
    if declared_pd and not symmetric:
        raise ValueError("Positive definiteness contradicts the matrix entries")
    singular, coercivity = _ZERO, -norm
    entries = None
    if m == n:
        entries = tuple(row.get(i, _ZERO) for i, row in enumerate(rows))
        margins = []
        for i, d in enumerate(entries):
            if declared_pd:
                for j, value in rows[i].items():
                    if i < j and d * entries[j] <= value * value:
                        raise ValueError("Positive definiteness contradicts a principal minor")
            radius = (left[i] + right[i]) * Dyadic(1, -1) - abs(d)
            margins.append((abs(d) - radius, d - radius))
        singular = max(_ZERO, min(s for s, _ in margins))
        coercivity = min(c for _, c in margins)

    count = sum(map(len, rows))

    def apply(x: Vector) -> Vector:
        work.spend(count + m)
        return tuple(total(times(v, x[j]) for j, v in row.items()) for row in rows)

    return Action(m, n, apply, norm, singular, coercivity, symmetric, entries)


def weight(value: object, work: Work) -> Dyadic:
    if type(value) is PositiveScalar:
        scalar = weight(value.value, work)
        if scalar.man <= 0:
            raise ValueError("Expected a positive weight")
        return scalar
    # Python literals are weak and contribute no width to the action dtype.
    return Dyadic.of(value if type(value) in (int, float) else work.entries(value)[()])


def _diagonals(parts: tuple[Action, ...]) -> tuple[Vector, ...] | None:
    diagonals = tuple(a.diagonal for a in parts if a.diagonal is not None)
    return diagonals if len(diagonals) == len(parts) else None


def _sum(op: Sum, work: Work) -> Action:
    terms = tuple(read(t, work) for t in op.terms)
    weights = tuple(weight(w, work) for w in op.weights)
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

    diagonal = None
    if (diagonals := _diagonals(terms)) is not None:
        work.spend(n * len(parts))
        diagonal = tuple(
            total(times(w, d) for w, d in zip(weights, values, strict=True))
            for values in zip(*diagonals, strict=True)
        )
    symmetric = all(a.symmetric for a in terms)
    return Action(m, n, apply, norm, singular, coercivity, symmetric, diagonal)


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
    diagonal = None
    if (diagonals := _diagonals((a, b))) is not None:
        work.spend(a.rows * b.rows)
        left, right = diagonals
        diagonal = tuple(x * y for x in left for y in right)
    return Action(
        a.rows * b.rows,
        a.cols * b.cols,
        apply,
        norm,
        a.singular * b.singular,
        coercivity,
        symmetric,
        diagonal,
    )


def _compose(
    op: Product | Kronecker | BlockDiagonal, work: Work, inverse: bool, declared_pd: bool
) -> Action:
    children = op.blocks if isinstance(op, BlockDiagonal) else op.factors
    # The declaration applies to every diagonal block, but not to individual factors.
    block_pd = declared_pd and type(op) is BlockDiagonal
    parts = tuple(read(t, work, inverse=inverse, declared_pd=block_pd) for t in children)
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

        diagonal = None
        if (diagonals := _diagonals(parts)) is not None:
            work.spend(n)
            diagonal = tuple(d for values in diagonals for d in values)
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
            diagonal,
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


def read(op: Operator, work: Work, *, inverse: bool = False, declared_pd: bool = False) -> Action:
    """Undo only structural inverse distribution, without rounding a reciprocal."""
    m, n = map(int, op.shape)
    declared_pd = declared_pd or positive_definite in op.properties
    if min(m, n) <= 0 or ((inverse or declared_pd) and m != n):
        raise ValueError("Invalid operator dimensions")
    if inverse and type(op) is Inverse:
        # A and its inverse are positive definite together.
        return read(op.operand, work, declared_pd=declared_pd)
    work.spend(m + n)
    if type(op) is Product or type(op) is Kronecker or type(op) is BlockDiagonal:
        result = _compose(op, work, inverse, declared_pd)
    elif inverse and type(op) is not Identity:
        raise ValueError("Unsupported inverse composition")
    elif type(op) is Sum:
        result = _sum(op, work)
    else:
        result = _leaf(op, work, declared_pd)
    # A known diagonal can contradict a declaration. It supplies no stability evidence.
    if declared_pd and result.diagonal is not None and any(d.man <= 0 for d in result.diagonal):
        raise ValueError("Positive definiteness contradicts the diagonal")
    return result
