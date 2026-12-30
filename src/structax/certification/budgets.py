"""Propagate norm, stability and error evidence through structure in exact arithmetic.

Each rule evaluates one law of `Structax.ErrorBounds.Stability` or
`Structax.ErrorBounds.Composition` on the evidence of its operands. No rule forms an
entry of the composite matrix. This module runs no Lean process and binds no program.
Its numbers hold for the arrays that were read.

Python cannot make an object immutable, so a rule never trusts the evidence stored in an
operand. `_replay` derives it again from the entries, weights and reported errors of the
tree. The rule uses the new values and refuses an operand that stores different ones.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from hashlib import sha256
from math import isqrt
from typing import Literal, NamedTuple

import numpy as np

from .enclosures import Enclosure, _exact
from .guarantees import TcbTier
from .rationals import finite, fractions, pairwise_sum, squared_norm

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

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("NormBounds cannot be subclassed")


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

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("StabilityBounds cannot be subclassed")

    @property
    def singular_lower(self) -> Fraction:
        """The best lower bound on the smallest singular value. Zero decides nothing."""
        # Python lets a caller write into a Fraction. Return a new one, and share no zero.
        return Fraction(max(self.min_singular or Fraction(), self.coercivity or Fraction()))

    @property
    def inverse_upper(self) -> Fraction | None:
        """An upper bound on the 2-norm of the inverse, or None without a positive bound."""
        return 1 / self.singular_lower if self.singular_lower else None


def root_bounds(square: Fraction) -> tuple[Fraction, Fraction]:
    """Rational numbers on both sides of a square root, within a relative 2⁻⁶³."""
    if not square:
        return Fraction(), Fraction()
    # The scaled integer keeps at least 128 bits, so its root keeps 64.
    bits = max(0, 130 - square.numerator.bit_length() + square.denominator.bit_length())
    shift = (bits + 1) // 2
    scaled = square.numerator << 2 * shift
    floor = isqrt(scaled // square.denominator)
    exact = floor * floor * square.denominator == scaled
    return Fraction(floor, 1 << shift), Fraction(floor if exact else floor + 1, 1 << shift)


def error_enclosure(lower: Fraction, upper: Fraction) -> Enclosure:
    return Enclosure(
        quantity="2-norm of the absolute error", lower=lower, upper=upper, tcb_tier=_TIER
    )


def _sides(error: Enclosure) -> tuple[Fraction, Fraction]:
    """Read checked evidence about an error. A missing upper side cannot be propagated.

    A budget reports `INDEPENDENTLY_CHECKED`, so a diagnostic number may not enter it. A
    negative side contradicts the meaning of a norm. Adding it would shrink other errors.
    """
    if type(error) is not Enclosure:
        raise TypeError(f"An error must be an Enclosure, not {type(error).__name__}")
    # Repeat the checks of the constructor on the fields as they are now.
    error = replace(error)
    if not error.tcb_tier.verified:
        raise ValueError(f"An error with the tier {error.tcb_tier} cannot enter a budget")
    if any(x is not None and x < 0 for x in (error.lower, error.exact, error.upper)):
        raise ValueError("An error norm cannot be negative")
    upper = error.upper if error.exact is None else error.exact
    lower = error.lower if error.exact is None else error.exact
    if upper is None:
        raise ValueError("An error without an upper bound cannot enter a budget")
    return lower or Fraction(), upper


def _array(value: object, ndim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or not array.size:
        raise ValueError(f"Expected a nonempty array with {ndim} axes, not shape {array.shape}")
    if array.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError(f"Expected float32 or float64 entries, not {array.dtype}")
    if not finite(array):
        raise ValueError("A budget needs finite entries")
    return array


def digest(array: np.ndarray) -> str:
    head = f"{array.dtype.str} {array.shape} ".encode()
    return sha256(head + np.ascontiguousarray(array).tobytes()).hexdigest()


def _norm(rows: Sequence[Vector]) -> NormBounds:
    """The largest column norm, and the better of the Frobenius norm and the Schur test."""
    columns = tuple(zip(*rows, strict=True))
    squares = [pairwise_sum([x * x for x in c]) for c in columns]
    schur = max(pairwise_sum([abs(x) for x in r]) for r in rows) * max(
        pairwise_sum([abs(x) for x in c]) for c in columns
    )
    return NormBounds(
        lower=root_bounds(max(squares))[0], upper=root_bounds(min(schur, pairwise_sum(squares)))[1]
    )


def _gershgorin(rows: Sequence[Vector], weights: Vector) -> StabilityBounds:
    """Weighted diagonal dominance, with half of the radius from each row and column."""
    slack = []
    for i, w in enumerate(weights):
        radius = pairwise_sum(
            [(abs(rows[i][j]) + abs(rows[j][i])) * v for j, v in enumerate(weights) if j != i]
        )
        slack.append((rows[i][i], radius / (2 * w)))
    return StabilityBounds(
        min_singular=max(Fraction(), min(abs(d) - r for d, r in slack)),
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
    return pairwise_sum([a * v for a, v in zip(row, x, strict=True) if a and v])


class _Evidence(NamedTuple):
    """What a rule derives."""

    shape: tuple[int, int]
    norm: NormBounds
    stability: StabilityBounds | None
    symmetric: bool
    error: Enclosure


# Leaves read each entry of one array.


def _diagonal(d: Vector) -> _Evidence:
    sizes = tuple(map(abs, d))
    return _Evidence(
        (len(d), len(d)),
        NormBounds(lower=max(sizes), upper=max(sizes)),
        StabilityBounds(min_singular=min(sizes), coercivity=min(d)),
        True,
        error_enclosure(Fraction(), Fraction()),
    )


def _dense(rows: tuple[Vector, ...], weights: Vector | None) -> _Evidence:
    m, n = len(rows), len(rows[0])
    scale = weights if weights is not None else (Fraction(1),) * n
    if weights is not None and (m != n or len(scale) != n or min(scale) <= 0):
        raise ValueError("Expected one positive weight for each row of a square matrix")
    return _Evidence(
        (m, n),
        _norm(rows),
        _gershgorin(rows, scale) if m == n else None,
        rows == tuple(zip(*rows, strict=True)),
        error_enclosure(Fraction(), Fraction()),
    )


# Rules read the evidence of their operands and no entries. They trust it, so the
# operands must come from `_replay`.


def _product_error(a: "Budget", b: "Budget") -> Enclosure:
    _, e = _sides(a.error)
    _, f = _sides(b.error)
    return error_enclosure(Fraction(), e * b.norm.upper + a.norm.upper * f + e * f)


def _product(a: "Budget", b: "Budget") -> _Evidence:
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Cannot multiply shapes {a.shape} and {b.shape}")
    left, right = a.stability, b.stability
    singular = (
        left.singular_lower * right.singular_lower
        if left is not None and right is not None
        else None
    )
    lower = left.singular_lower * b.norm.lower if left is not None else Fraction()
    return _Evidence(
        (a.shape[0], b.shape[1]),
        NormBounds(lower=lower, upper=a.norm.upper * b.norm.upper),
        _stability(singular, None),
        False,
        _product_error(a, b),
    )


def _low_rank(a: "Budget", u: "Budget") -> _Evidence:
    if a.shape != (u.shape[0],) * 2:
        raise ValueError(f"Cannot update shape {a.shape} with a factor {u.shape}")
    coercivity = a.stability.coercivity if a.stability is not None else None
    _, error = _sides(a.error)
    _, gram = _sides(_product_error(u, u))
    return _Evidence(
        a.shape,
        NormBounds(
            lower=max(Fraction(), coercivity or Fraction()),
            upper=a.norm.upper + u.norm.upper**2,
        ),
        _stability(None, coercivity),
        a.symmetric,
        error_enclosure(Fraction(), error + gram),
    )


def _block(*blocks: "Budget") -> _Evidence:
    if not blocks:
        raise ValueError("Expected at least one block")
    parts = [b.stability for b in blocks]
    square = all(b.shape[0] == b.shape[1] for b in blocks)
    errors = [_sides(b.error) for b in blocks]
    return _Evidence(
        (sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)),
        NormBounds(
            lower=max(b.norm.lower for b in blocks), upper=max(b.norm.upper for b in blocks)
        ),
        _stability(
            _least(p.singular_lower if p is not None else None for p in parts),
            _least(p.coercivity if p is not None else None for p in parts) if square else None,
        ),
        all(b.symmetric for b in blocks),
        error_enclosure(max(e[0] for e in errors), max(e[1] for e in errors)),
    )


def _kronecker(a: "Budget", b: "Budget") -> _Evidence:
    left, right = a.stability, b.stability
    singular = coercivity = None
    if left is not None and right is not None:
        singular = left.singular_lower * right.singular_lower
        c, d = left.coercivity, right.coercivity
        if a.symmetric and b.symmetric and c is not None and d is not None:
            coercivity = c * d if c >= 0 and d >= 0 else None
    return _Evidence(
        (a.shape[0] * b.shape[0], a.shape[1] * b.shape[1]),
        NormBounds(lower=a.norm.lower * b.norm.lower, upper=a.norm.upper * b.norm.upper),
        _stability(singular, coercivity),
        a.symmetric and b.symmetric,
        _product_error(a, b),
    )


def _kronecker_sum(a: "Budget", b: "Budget") -> _Evidence:
    if a.shape[0] != a.shape[1] or b.shape[0] != b.shape[1]:
        raise ValueError("A Kronecker sum needs square terms")
    left, right = a.stability, b.stability
    coercivity = None
    if left is not None and right is not None:
        c, d = left.coercivity, right.coercivity
        coercivity = c + d if c is not None and d is not None else None
    n = a.shape[0] * b.shape[0]
    return _Evidence(
        (n, n),
        NormBounds(
            lower=max(Fraction(), coercivity or Fraction()), upper=a.norm.upper + b.norm.upper
        ),
        _stability(None, coercivity),
        a.symmetric and b.symmetric,
        error_enclosure(Fraction(), _sides(a.error)[1] + _sides(b.error)[1]),
    )


_LAWS: dict[str, Callable[..., _Evidence]] = {
    "product": _product,
    "low_rank": _low_rank,
    "block": _block,
    "kronecker": _kronecker,
    "kronecker_sum": _kronecker_sum,
}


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

    Each method derives the evidence of its operands again from what was read and reported.
    It raises a `ValueError` if a budget stores anything else, for example after
    `object.__setattr__`. Reading a field does not repeat this check.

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
    _weights: Vector | None = field(repr=False)
    _observed: tuple[Enclosure, ...] = field(repr=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "A Budget derives its evidence from arrays. "
            "Start from Budget.diagonal or Budget.dense and combine the results"
        )

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("Budget cannot be subclassed")

    def __reduce__(self):
        raise TypeError("Derive the budget again from the original arrays")

    def __copy__(self) -> "Budget":
        return _replay(self, {})

    @classmethod
    def diagonal(cls, entries: object) -> "Budget":
        """A diagonal matrix. All three numbers are exact."""
        array = _array(entries, 1)
        return _derive("diagonal", rows=_read(array), source=digest(array))

    @classmethod
    def dense(cls, matrix: object, *, weights: Sequence[Fraction] | None = None) -> "Budget":
        """A stored matrix. A square one gets stability from weighted diagonal dominance.

        Any positive `weights` are sound, one per row. The default is one for each. Without
        dominance the evidence has no positive bound.
        """
        array = _array(matrix, 2)
        scale = tuple(_exact("weight", w) for w in weights) if weights is not None else None
        return _derive("dense", rows=_read(array), source=digest(array), weights=scale)

    def __matmul__(self, other: "Budget") -> "Budget":
        """A product. Coercivity does not survive it, the smallest singular values do."""
        return _combine("product", self, other)

    def low_rank(self, factor: "Budget") -> "Budget":
        """D + U Uᵀ for this D and a factor U. Only the coercivity of D carries over."""
        return _combine("low_rank", self, factor)

    @classmethod
    def block_diagonal(cls, *blocks: "Budget") -> "Budget":
        """The largest norm and error of the blocks, and their smallest stability."""
        return _combine("block", *blocks)

    def kronecker(self, other: "Budget") -> "Budget":
        """A Kronecker product. Norms and smallest singular values multiply.

        Coercivity constants multiply for symmetric factors with nonnegative constants.
        """
        return _combine("kronecker", self, other)

    def kronecker_sum(self, other: "Budget") -> "Budget":
        """A ⊗ I + I ⊗ B. The coercivity constants add, including a negative one."""
        return _combine("kronecker_sum", self, other)

    def observe(self, local: Enclosure) -> "Budget":
        """Add the measured error of this operation against its observed operands.

        `local` is the caller's claim. It must be checked evidence with an upper side and
        no negative side.
        """
        trusted = _replay(self, {})
        return _derive(
            trusted.rule,
            trusted.operands,
            self.operands,
            rows=trusted._rows,
            source=trusted._source,
            weights=trusted._weights,
            observed=(*trusted._observed, error_enclosure(*_sides(local))),
        )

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
        trusted = _replay(self, {})
        n = trusted.shape[0]
        if trusted.shape[1] != n:
            raise ValueError("Solution errors need a square matrix")
        leaves = trusted.leaves
        if len(operands) != len(leaves):
            raise ValueError(f"Expected {len(leaves)} operands, not {len(operands)}")
        read: dict[int, tuple[Vector, ...]] = {}
        for i, (leaf, value) in enumerate(zip(leaves, operands, strict=True)):
            array = np.array(value)
            if digest(array) != leaf._source:
                raise ValueError(f"Operand {i} differs from the array that this budget measured")
            # The replay used the stored entries. Compare them with the array itself.
            if id(leaf) not in read:
                read[id(leaf)] = _read(_array(array, 1 if leaf.rule == "diagonal" else 2))
            if read[id(leaf)] != leaf._rows:
                raise ValueError(f"The stored entries of operand {i} differ from its array")
        b, y = np.asarray(rhs), np.asarray(answer)
        if b.shape != y.shape or b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"Expected equal shapes with {n} rows, not {b.shape} and {y.shape}")
        if any(v.dtype not in (np.dtype("float32"), np.dtype("float64")) for v in (b, y)):
            raise TypeError("Expected float32 or float64 right-hand sides and solutions")
        b, y = b.reshape(n, -1), y.reshape(n, -1)
        return tuple(
            trusted._column(j, fractions(b[:, j]), fractions(y[:, j]))
            if finite(b[:, j]) and finite(y[:, j])
            else None
            for j in range(b.shape[1])
        )

    def _column(self, j: int, rhs: Vector, x: Vector) -> SolveErrors:
        """The right-hand side may itself be an exact action, which no array stores."""
        square = pairwise_sum([(u - v) ** 2 for u, v in zip(self._apply(x), rhs, strict=True)])
        (low, high), (x_low, x_high), (b_low, b_high) = map(
            root_bounds, (square, squared_norm(x), squared_norm(rhs))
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
                lower=low / self.norm.upper if self.norm.upper else Fraction(),
                upper=high * inverse if inverse is not None else None,
                tcb_tier=_TIER,
            ),
            Enclosure(
                quantity="joint relative backward error",
                lower=low / scale_high if scale_high else Fraction(),
                upper=min(one, high / scale_low) if scale_low else (one if high else Fraction()),
                tcb_tier=_TIER,
            ),
        )


def _read(array: np.ndarray) -> tuple[Vector, ...]:
    """The rows of a stored matrix, or the one row of diagonal entries."""
    return tuple(fractions(r) for r in np.atleast_2d(array))


def _derive(
    rule: Kind,
    operands: tuple[Budget, ...] = (),
    held: tuple[Budget, ...] | None = None,
    *,
    rows: tuple[Vector, ...] = (),
    source: str = "",
    weights: Vector | None = None,
    observed: tuple[Enclosure, ...] = (),
) -> Budget:
    """Apply a rule to trusted operands. The result keeps `held` in their place, if given."""
    if rule == "diagonal":
        (d,) = rows
        evidence = _diagonal(d)
    elif rule == "dense":
        evidence = _dense(rows, weights)
    else:
        evidence = _LAWS[rule](*operands)
    lower, upper = _sides(evidence.error)
    for local in observed:
        low, high = _sides(local)
        lower, upper = max(Fraction(), low - upper, lower - high), high + upper
    budget = object.__new__(Budget)
    values = {
        **evidence._asdict(),
        "rule": rule,
        "error": error_enclosure(lower, upper),
        "operands": operands if held is None else held,
        "_rows": rows,
        "_source": source,
        "_weights": weights,
        "_observed": observed,
    }
    for target in fields(Budget):
        object.__setattr__(budget, target.name, values[target.name])
    return budget


def _combine(rule: Kind, *operands: Budget) -> Budget:
    """Apply a rule to what the operands prove, not to what they store."""
    seen: dict[int, Budget] = {}
    return _derive(rule, tuple(_replay(b, seen) for b in operands), operands)


def _replay(budget: Budget, seen: dict[int, Budget]) -> Budget:
    """Derive a budget again from its entries, weights, reported errors and operands.

    The result shares no evidence with `budget`. A shared operand is derived once.
    """
    if type(budget) is not Budget:
        raise TypeError(f"Expected a Budget, not {type(budget).__name__}")
    if id(budget) in seen:
        return seen[id(budget)]
    rule = budget.rule
    leaf = rule in ("diagonal", "dense")
    if type(rule) is not str or not (leaf or rule in _LAWS):
        raise ValueError("A budget with an unknown rule proves nothing")
    weights = budget._weights
    trusted = _derive(
        rule,
        () if leaf else tuple(_replay(b, seen) for b in budget.operands),
        rows=tuple(tuple(_exact("entry", x) for x in r) for r in budget._rows) if leaf else (),
        source=budget._source,
        weights=tuple(_exact("weight", w) for w in weights) if weights is not None else None,
        observed=tuple(error_enclosure(*_sides(e)) for e in budget._observed),
    )
    for target in fields(Budget):
        stored, derived = getattr(budget, target.name), getattr(trusted, target.name)
        if target.name == "operands":
            # The loop above already derived each of them again.
            stored, derived = (type(stored), len(stored)), (tuple, len(derived))
        if not identical(stored, derived):
            raise ValueError(
                f"The {target.name} of this {rule} budget does not follow from its parts"
            )
    seen[id(budget)] = trusted
    return trusted


def identical(stored: object, derived: object) -> bool:
    """Equality that no type supplied by a caller can influence."""
    if type(stored) is not type(derived):
        return False
    if isinstance(stored, tuple) and isinstance(derived, tuple):
        return len(stored) == len(derived) and all(map(identical, stored, derived))
    if isinstance(stored, Fraction) and isinstance(derived, Fraction):
        return identical(stored.as_integer_ratio(), derived.as_integer_ratio())
    if isinstance(derived, (NormBounds, StabilityBounds, Enclosure)):
        return all(
            identical(getattr(stored, f.name), getattr(derived, f.name)) for f in fields(derived)
        )
    return stored == derived
