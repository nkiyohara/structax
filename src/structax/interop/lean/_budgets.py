"""Propagate norm, stability and error evidence through structure in exact arithmetic.

Each rule evaluates one law of `Structax.ErrorBounds.Stability` or
`Structax.ErrorBounds.Composition` on the evidence of its operands. No rule forms an
entry of the composite matrix. This module runs no Lean process and binds no program.
Its numbers hold for the arrays that were read.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields
from fractions import Fraction
from hashlib import sha256
from math import isqrt
from typing import Literal

import numpy as np

from ._bounds import _fractions, _squared_norm, _sum
from ._enclosures import Enclosure, _exact
from ._guarantees import TcbTier

_ZERO = Fraction()
# Python evaluates the premises of a theorem on the original operands.
_TIER = TcbTier.INDEPENDENTLY_CHECKED

Vector = tuple[Fraction, ...]
Kind = Literal["diagonal", "dense", "product", "low_rank", "block", "kronecker", "kronecker_sum"]


@dataclass(frozen=True, slots=True, kw_only=True)
class NormBounds:
    """Both sides of the induced 2-norm of a matrix.

    `lower` belongs in the denominator of a backward error. It says nothing about the
    inverse: a singular matrix can have a large norm. `StabilityBounds` is the evidence
    for the inverse.

    Experimental: the fields may change.
    """

    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        for name in ("lower", "upper"):
            object.__setattr__(self, name, _exact(name, getattr(self, name)))
        if not 0 <= self.lower <= self.upper:
            raise ValueError("Expected 0 <= lower <= upper")


@dataclass(frozen=True, slots=True, kw_only=True)
class StabilityBounds:
    """Lower bounds that keep a matrix away from the singular ones.

    `min_singular` bounds the smallest singular value. `coercivity` is a number α with
    A ≽ α I for the symmetric part of A. It may be negative, since a later sum can make up
    for it. At least one is required. A lower norm bound is not accepted for either.

    Experimental: the fields may change.
    """

    min_singular: Fraction | None = None
    coercivity: Fraction | None = None

    def __post_init__(self) -> None:
        if self.min_singular is None and self.coercivity is None:
            raise ValueError("Stability evidence needs min_singular or coercivity")
        for name in ("min_singular", "coercivity"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _exact(name, value))
        if self.min_singular is not None and self.min_singular < 0:
            raise ValueError("Expected 0 <= min_singular")

    @property
    def singular_lower(self) -> Fraction:
        """The best lower bound on the smallest singular value. Zero decides nothing."""
        return max(self.min_singular or _ZERO, self.coercivity or _ZERO)

    @property
    def inverse_upper(self) -> Fraction | None:
        """An upper bound on the 2-norm of the inverse, or None without a positive bound."""
        return 1 / self.singular_lower if self.singular_lower else None


def _root(square: Fraction) -> tuple[Fraction, Fraction]:
    """Rational numbers on both sides of a square root, within a relative 2⁻⁶³."""
    if not square:
        return _ZERO, _ZERO
    # The scaled integer keeps at least 128 bits, so its root keeps 64.
    bits = max(0, 130 - square.numerator.bit_length() + square.denominator.bit_length())
    shift = (bits + 1) // 2
    scaled = square.numerator << 2 * shift
    floor = isqrt(scaled // square.denominator)
    exact = floor * floor * square.denominator == scaled
    return Fraction(floor, 1 << shift), Fraction(floor if exact else floor + 1, 1 << shift)


def _error(lower: Fraction, upper: Fraction) -> Enclosure:
    return Enclosure(
        quantity="2-norm of the absolute error", lower=lower, upper=upper, tcb_tier=_TIER
    )


_EXACT = _error(_ZERO, _ZERO)


def _sides(error: Enclosure) -> tuple[Fraction, Fraction]:
    """Read checked evidence about an error. A missing upper side cannot be propagated.

    A budget reports `INDEPENDENTLY_CHECKED`, so a diagnostic number may not enter it. A
    negative side contradicts the meaning of a norm. Adding it would shrink other errors.
    """
    if not error.tcb_tier.verified:
        raise ValueError(f"An error with the tier {error.tcb_tier} cannot enter a budget")
    if any(x is not None and x < 0 for x in (error.lower, error.exact, error.upper)):
        raise ValueError("An error norm cannot be negative")
    upper = error.upper if error.exact is None else error.exact
    lower = error.lower if error.exact is None else error.exact
    if upper is None:
        raise ValueError("An error without an upper bound cannot enter a budget")
    return lower or _ZERO, upper


def _array(value: object, ndim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or not array.size:
        raise ValueError(f"Expected a nonempty array with {ndim} axes, not shape {array.shape}")
    if array.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError(f"Expected float32 or float64 entries, not {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("A budget needs finite entries")
    return array


def _digest(array: np.ndarray) -> str:
    head = f"{array.dtype.str} {array.shape} ".encode()
    return sha256(head + np.ascontiguousarray(array).tobytes()).hexdigest()


def _norm(rows: Sequence[Vector]) -> NormBounds:
    """The largest column norm, and the better of the Frobenius norm and the Schur test."""
    columns = tuple(zip(*rows, strict=True))
    squares = [_sum([x * x for x in c]) for c in columns]
    schur = max(_sum([abs(x) for x in r]) for r in rows) * max(
        _sum([abs(x) for x in c]) for c in columns
    )
    return NormBounds(lower=_root(max(squares))[0], upper=_root(min(schur, _sum(squares)))[1])


def _gershgorin(rows: Sequence[Vector], weights: Vector) -> StabilityBounds:
    """Weighted diagonal dominance, with half of the radius from each row and column."""
    slack = []
    for i, w in enumerate(weights):
        radius = _sum(
            [(abs(rows[i][j]) + abs(rows[j][i])) * v for j, v in enumerate(weights) if j != i]
        )
        slack.append((rows[i][i], radius / (2 * w)))
    return StabilityBounds(
        min_singular=max(_ZERO, min(abs(d) - r for d, r in slack)),
        coercivity=min(d - r for d, r in slack),
    )


def _least(values: Iterable[Fraction | None]) -> Fraction | None:
    """The smallest value, or None if any part has no evidence."""
    values = tuple(values)
    known = [v for v in values if v is not None]
    return min(known) if len(known) == len(values) else None


def _stability(singular: Fraction | None, coercivity: Fraction | None) -> StabilityBounds | None:
    if singular is None and coercivity is None:
        return None
    return StabilityBounds(min_singular=singular, coercivity=coercivity)


def _dot(row: Vector, x: Vector) -> Fraction:
    return _sum([a * v for a, v in zip(row, x, strict=True) if a and v])


@dataclass(frozen=True, slots=True)
class SolveErrors:
    """Two-sided errors of one returned column of A x = b.

    `residual` encloses ‖b - A y‖₂ for the original operands. `forward` encloses
    ‖y - x‖₂ for a solution x of the original system. It has no upper side without stability
    evidence. `backward` encloses the least η for which some perturbations with
    ‖ΔA‖₂ ≤ η ‖A‖₂ and ‖Δb‖₂ ≤ η ‖b‖₂ make y an exact solution. The matrix perturbation
    need not keep the structure of A. Use `Enclosure.decide` to compare either with a tolerance.

    Experimental: the fields may change.
    """

    column: int
    residual: Enclosure
    forward: Enclosure
    backward: Enclosure


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Budget:
    """Evidence about a matrix and an approximation of it, by the rule that derived it.

    `norm` and `stability` describe the exact matrix. `error` encloses the 2-norm distance
    of the observed approximation, and is zero while no rounding was reported through `observe`.
    `stability` is None where no premise survives the rule. `operands` keeps the tree,
    so a shared operand is shared evidence. `entries` counts the numbers read from arrays.

    Start from `diagonal` or `dense`. The other methods combine budgets. Evidence covers real
    arrays only. There is no constructor, so `dataclasses.replace` cannot exchange the
    evidence of one matrix for that of another.

    Experimental: the fields and the rules may change.
    """

    rule: Kind
    shape: tuple[int, int]
    norm: NormBounds
    stability: StabilityBounds | None
    symmetric: bool
    error: Enclosure
    operands: tuple["Budget", ...]
    _rows: tuple[Vector, ...] = field(repr=False)
    _source: str = field(repr=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "A Budget derives its evidence from arrays. "
            "Start from Budget.diagonal or Budget.dense and combine the results"
        )

    # Leaves read each entry of one array.

    @classmethod
    def diagonal(cls, entries: object) -> "Budget":
        """A diagonal matrix. All three numbers are exact."""
        array = _array(entries, 1)
        d = _fractions(array)
        sizes = tuple(map(abs, d))
        return _derived(
            "diagonal",
            (len(d), len(d)),
            NormBounds(lower=max(sizes), upper=max(sizes)),
            StabilityBounds(min_singular=min(sizes), coercivity=min(d)),
            True,
            rows=(d,),
            source=_digest(array),
        )

    @classmethod
    def dense(cls, matrix: object, *, weights: Sequence[Fraction] | None = None) -> "Budget":
        """A stored matrix. A square one gets stability from weighted diagonal dominance.

        Any positive `weights` are sound, one per row. The default is one for each. Without
        dominance the evidence has no positive bound.
        """
        array = _array(matrix, 2)
        rows = tuple(_fractions(r) for r in array)
        m, n = len(rows), len(rows[0])
        scale = (Fraction(1),) * n
        if weights is not None:
            scale = tuple(_exact("weight", w) for w in weights)
            if m != n or len(scale) != n or min(scale) <= 0:
                raise ValueError("Expected one positive weight for each row of a square matrix")
        return _derived(
            "dense",
            (m, n),
            _norm(rows),
            _gershgorin(rows, scale) if m == n else None,
            m == n and bool((array == array.T).all()),
            rows=rows,
            source=_digest(array),
        )

    # Rules read the evidence of their operands and no entries.

    def __matmul__(self, other: "Budget") -> "Budget":
        """A product. Coercivity does not survive it, the smallest singular values do."""
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"Cannot multiply shapes {self.shape} and {other.shape}")
        left, right = self.stability, other.stability
        singular = (
            left.singular_lower * right.singular_lower
            if left is not None and right is not None
            else None
        )
        lower = left.singular_lower * other.norm.lower if left is not None else _ZERO
        return _derived(
            "product",
            (self.shape[0], other.shape[1]),
            NormBounds(lower=lower, upper=self.norm.upper * other.norm.upper),
            _stability(singular, None),
            False,
            self._product_error(other),
            (self, other),
        )

    def low_rank(self, factor: "Budget") -> "Budget":
        """D + U Uᵀ for this D and a factor U. Only the coercivity of D carries over."""
        if self.shape != (factor.shape[0],) * 2:
            raise ValueError(f"Cannot update shape {self.shape} with a factor {factor.shape}")
        coercivity = self.stability.coercivity if self.stability is not None else None
        _, error = _sides(self.error)
        _, gram = _sides(factor._product_error(factor))
        return _derived(
            "low_rank",
            self.shape,
            NormBounds(
                lower=max(_ZERO, coercivity or _ZERO),
                upper=self.norm.upper + factor.norm.upper**2,
            ),
            _stability(None, coercivity),
            self.symmetric,
            _error(_ZERO, error + gram),
            (self, factor),
        )

    @classmethod
    def block_diagonal(cls, *blocks: "Budget") -> "Budget":
        """The largest norm and error of the blocks, and their smallest stability."""
        if not blocks:
            raise ValueError("Expected at least one block")
        parts = [b.stability for b in blocks]
        square = all(b.shape[0] == b.shape[1] for b in blocks)
        errors = [_sides(b.error) for b in blocks]
        return _derived(
            "block",
            (sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)),
            NormBounds(
                lower=max(b.norm.lower for b in blocks), upper=max(b.norm.upper for b in blocks)
            ),
            _stability(
                _least(p.singular_lower if p is not None else None for p in parts),
                _least(p.coercivity if p is not None else None for p in parts) if square else None,
            ),
            all(b.symmetric for b in blocks),
            _error(max(e[0] for e in errors), max(e[1] for e in errors)),
            blocks,
        )

    def kronecker(self, other: "Budget") -> "Budget":
        """A Kronecker product. Norms and smallest singular values multiply.

        Coercivity constants multiply for symmetric factors with nonnegative constants.
        """
        left, right = self.stability, other.stability
        singular = coercivity = None
        if left is not None and right is not None:
            singular = left.singular_lower * right.singular_lower
            a, b = left.coercivity, right.coercivity
            if self.symmetric and other.symmetric and a is not None and b is not None:
                coercivity = a * b if a >= 0 and b >= 0 else None
        return _derived(
            "kronecker",
            (self.shape[0] * other.shape[0], self.shape[1] * other.shape[1]),
            NormBounds(
                lower=self.norm.lower * other.norm.lower, upper=self.norm.upper * other.norm.upper
            ),
            _stability(singular, coercivity),
            self.symmetric and other.symmetric,
            self._product_error(other),
            (self, other),
        )

    def kronecker_sum(self, other: "Budget") -> "Budget":
        """A ⊗ I + I ⊗ B. The coercivity constants add, including a negative one."""
        if self.shape[0] != self.shape[1] or other.shape[0] != other.shape[1]:
            raise ValueError("A Kronecker sum needs square terms")
        left, right = self.stability, other.stability
        coercivity = None
        if left is not None and right is not None:
            a, b = left.coercivity, right.coercivity
            coercivity = a + b if a is not None and b is not None else None
        n = self.shape[0] * other.shape[0]
        return _derived(
            "kronecker_sum",
            (n, n),
            NormBounds(
                lower=max(_ZERO, coercivity or _ZERO), upper=self.norm.upper + other.norm.upper
            ),
            _stability(None, coercivity),
            self.symmetric and other.symmetric,
            _error(_ZERO, _sides(self.error)[1] + _sides(other.error)[1]),
            (self, other),
        )

    def observe(self, local: Enclosure) -> "Budget":
        """Add the measured error of this operation against its observed operands.

        `local` is the caller's claim. It must be checked evidence with an upper side and
        no negative side.
        """
        lower, upper = _sides(self.error)
        local_lower, local_upper = _sides(local)
        return _derived(
            self.rule,
            self.shape,
            self.norm,
            self.stability,
            self.symmetric,
            _error(max(_ZERO, local_lower - upper, lower - local_upper), local_upper + upper),
            self.operands,
            rows=self._rows,
            source=self._source,
        )

    def _product_error(self, other: "Budget") -> Enclosure:
        _, e = _sides(self.error)
        _, f = _sides(other.error)
        return _error(_ZERO, e * other.norm.upper + self.norm.upper * f + e * f)

    # The original operands act on rational vectors through the same tree.

    @property
    def leaves(self) -> tuple["Budget", ...]:
        """The leaves from left to right, with repeated uses."""
        return tuple(x for b in self.operands for x in b.leaves) if self.operands else (self,)

    @property
    def entries(self) -> int:
        """Numbers read from arrays, counting a shared operand once."""
        return sum(len(r) for leaf in {id(x): x for x in self.leaves}.values() for r in leaf._rows)

    def _apply(self, x: Vector, adjoint: bool = False) -> Vector:
        """The exact action of the matrix or its transpose."""
        if self.rule == "diagonal":
            return tuple(d * v for d, v in zip(self._rows[0], x, strict=True))
        if self.rule == "dense":
            rows = zip(*self._rows, strict=True) if adjoint else self._rows
            return tuple(_dot(r, x) for r in rows)
        if self.rule == "block":
            parts: list[Fraction] = []
            start = 0
            for b in self.operands:
                stop = start + b.shape[0 if adjoint else 1]
                parts.extend(b._apply(x[start:stop], adjoint))
                start = stop
            return tuple(parts)
        a, b = self.operands
        if self.rule == "product":
            first, second = (a, b) if adjoint else (b, a)
            return second._apply(first._apply(x, adjoint), adjoint)
        if self.rule == "low_rank":
            update = b._apply(b._apply(x, True))
            return tuple(u + v for u, v in zip(a._apply(x, adjoint), update, strict=True))

        def right(v: Vector, n: int, f: Callable[[Vector], Vector]) -> Vector:
            width = len(v) // n
            return tuple(y for i in range(n) for y in f(v[i * width : (i + 1) * width]))

        def left(v: Vector, q: int, f: Callable[[Vector], Vector]) -> Vector:
            columns = [f(v[j::q]) for j in range(q)]
            return tuple(y for row in zip(*columns, strict=True) for y in row)

        n, p = a.shape[0 if adjoint else 1], b.shape[1 if adjoint else 0]
        inner = right(x, n, lambda v: b._apply(v, adjoint))
        if self.rule == "kronecker":
            return left(inner, p, lambda v: a._apply(v, adjoint))
        outer = left(x, p, lambda v: a._apply(v, adjoint))
        return tuple(u + v for u, v in zip(outer, inner, strict=True))

    def solve_errors(
        self, operands: Sequence[object], rhs: object, answer: object
    ) -> tuple[SolveErrors | None, ...]:
        """Enclose the errors of the columns of `answer` as solutions for `rhs`.

        `operands` are the arrays of the leaves from left to right, with repeated uses.
        Each must hold the values that this budget was measured on. The residual is
        evaluated in exact arithmetic on those values, so a returned column needs no
        assumption about how it was computed. A column with an entry that is not finite
        has None.
        """
        n = self.shape[0]
        if self.shape[1] != n:
            raise ValueError("Solution errors need a square matrix")
        leaves = self.leaves
        if len(operands) != len(leaves):
            raise ValueError(f"Expected {len(leaves)} operands, not {len(operands)}")
        for i, (leaf, value) in enumerate(zip(leaves, operands, strict=True)):
            if _digest(np.asarray(value)) != leaf._source:
                raise ValueError(f"Operand {i} differs from the array that this budget measured")
        b, y = np.asarray(rhs), np.asarray(answer)
        if b.shape != y.shape or b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"Expected equal shapes with {n} rows, not {b.shape} and {y.shape}")
        if any(v.dtype not in (np.dtype("float32"), np.dtype("float64")) for v in (b, y)):
            raise TypeError("Expected float32 or float64 right-hand sides and solutions")
        b, y = b.reshape(n, -1), y.reshape(n, -1)
        return tuple(self._column(j, b[:, j], y[:, j]) for j in range(b.shape[1]))

    def _column(self, j: int, b: np.ndarray, y: np.ndarray) -> SolveErrors | None:
        if not np.isfinite(b).all() or not np.isfinite(y).all():
            return None
        rhs, x = _fractions(b), _fractions(y)
        square = _sum([(u - v) ** 2 for u, v in zip(self._apply(x), rhs, strict=True)])
        (low, high), (x_low, x_high), (b_low, b_high) = map(
            _root, (square, _squared_norm(x), _squared_norm(rhs))
        )
        inverse = self.stability.inverse_upper if self.stability is not None else None
        scale_low = self.norm.lower * x_low + b_low
        scale_high = self.norm.upper * x_high + b_high
        # The backward error never exceeds one, also where the lower scale vanishes.
        one = Fraction(1)
        return SolveErrors(
            j,
            Enclosure(quantity="residual 2-norm", lower=low, upper=high, tcb_tier=_TIER),
            Enclosure(
                quantity="2-norm of the absolute solution error",
                lower=low / self.norm.upper if self.norm.upper else _ZERO,
                upper=high * inverse if inverse is not None else None,
                tcb_tier=_TIER,
            ),
            Enclosure(
                quantity="joint relative backward error",
                lower=low / scale_high if scale_high else _ZERO,
                upper=min(one, high / scale_low) if scale_low else (one if high else _ZERO),
                tcb_tier=_TIER,
            ),
        )


def _derived(
    rule: Kind,
    shape: tuple[int, int],
    norm: NormBounds,
    stability: StabilityBounds | None,
    symmetric: bool,
    error: Enclosure = _EXACT,
    operands: tuple[Budget, ...] = (),
    *,
    rows: tuple[Vector, ...] = (),
    source: str = "",
) -> Budget:
    """Build the result of a rule. Only the rules of `Budget` call this."""
    budget = object.__new__(Budget)
    values = (rule, shape, norm, stability, symmetric, error, operands, rows, source)
    for target, value in zip(fields(Budget), values, strict=True):
        object.__setattr__(budget, target.name, value)
    return budget
