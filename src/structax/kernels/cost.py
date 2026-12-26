"""Sizes and cost.

A size is a polynomial in the named sizes of the inputs. A kernel states its cost as a
function of its arguments' shapes, so the cost of a plan is the sum over its
instructions and no rule writes a formula.

Flops count scalar multiply-adds to leading order. Memory counts stored entries.
"""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache, total_ordering
from html import escape
from math import ceil, log2
from numbers import Integral, Number
from operator import index
from typing import Any


@dataclass(frozen=True)
class _Log2:
    terms: tuple
    measured: int | Fraction = field(compare=False)
    ceiling: bool = False

    @cached_property
    def _hash(self):
        return hash((self.terms, self.ceiling))

    def __hash__(self):
        return self._hash

    @property
    def size(self):
        return Poly(self.terms, self.measured)

    @cached_property
    def _text(self):
        text = f"log₂({self.size})"
        return f"⌈{text}⌉" if self.ceiling else text

    def __str__(self):
        return self._text


@lru_cache(maxsize=8192)
def _atom_order(power):
    atom, exponent = power
    return isinstance(atom, _Log2), str(atom), exponent


@lru_cache(maxsize=8192)
def _powers_order(powers):
    return tuple(map(_atom_order, powers))


def _term_order(term):
    return _powers_order(term[0])


def _coefficient(value):
    """Keep integral coefficients cheap without rounding rational arithmetic."""
    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    return value


def _rational(value):
    if isinstance(value, Integral):
        return int(value)
    if not isinstance(value, Fraction):
        value = Fraction(*value.as_integer_ratio())
    return _coefficient(value)


def _constant_value(terms):
    total = 0
    for powers, coefficient in terms:
        for atom, exponent in powers:
            if not isinstance(atom, _Log2):
                return None
            size = _constant_value(atom.terms)
            if size is None:
                return None
            logarithm = log2(size)
            coefficient *= (ceil(logarithm) if atom.ceiling else logarithm) ** exponent
        total += coefficient
    return total


@total_ordering
@dataclass(frozen=True, eq=False)
class Poly:
    """A polynomial in named sizes with rational coefficients, kept in canonical form
    so that like terms combine: `10 m^3 + 10 n^3 + m n`.

    `value` is the number it has for the sizes at hand. It is stored exactly so
    grouping work by stage preserves the total. Sums, products and integer powers
    of polynomials are polynomials. A factor such as `log₂ n` is kept as an atom,
    with its numerical approximation evaluated once. Comparisons use `value`.
    """

    terms: tuple[tuple[tuple[tuple[str | _Log2, int], ...], Any], ...]
    value: int | Fraction

    def __post_init__(self):
        if type(self.value) is not int:
            object.__setattr__(self, "value", _rational(self.value))

    @cached_property
    def _canonical(self):
        # Direct construction also accepts uncollected terms; only use sorted
        # insertion when they already have the same form as ordinary collection.
        return self.terms == self._collect(self.terms, self.value).terms

    @classmethod
    def _from_sorted(cls, terms, value):
        result = cls(terms, value)
        object.__setattr__(result, "_canonical", True)
        return result

    @classmethod
    def constant(cls, value) -> "Poly":
        if isinstance(value, cls):
            return value
        if type(value) is not int:
            value = _rational(value)
        terms = (((), value),) if value else ()
        return cls(terms, value)

    @classmethod
    def symbol(cls, name, value):
        return cls(((((name, 1),), 1),), value)

    @classmethod
    def log2(cls, size: "Poly | int", *, ceiling: bool = False) -> "Poly":
        """The factor log₂ of a size, kept as one atom that remembers the size inside
        it, so that naming the size's atoms renames them inside the logarithm too:
        `n log₂(n)`, not `n log₂($0)`. With ``ceiling=True``, count whole
        parallel levels using ⌈log₂(n)⌉, including non-power-of-two sizes."""
        size = cls.constant(size)
        logarithm = log2(size.value)
        measured = ceil(logarithm) if ceiling else _rational(logarithm)
        if len(size.terms) == 1 and not size.terms[0][0]:
            number = log2(size.terms[0][1])
            if ceiling:
                number = float(ceil(number))
            if number.is_integer():
                return cls(cls.constant(int(number)).terms, measured)
        return cls.symbol(_Log2(size.terms, size.value, ceiling), measured)

    @classmethod
    def _collect(cls, terms, value):
        collected = {}
        for powers, coefficient in terms:
            collected[powers] = collected.get(powers, 0) + coefficient
        return cls._from_collected(collected, value)

    @classmethod
    def _from_collected(cls, collected, value):
        terms = ((m, _coefficient(c)) for m, c in collected.items() if c)
        return cls._from_sorted(tuple(sorted(terms, key=_term_order)), value)

    @classmethod
    def sum(cls, polys):
        """Collect a sequence once, preserving left-to-right measured addition."""
        total = _PolySum()
        for poly in polys:
            total.add(cls.constant(poly))
        return total.finish(cls)

    def __add__(self, other):
        other = Poly.constant(other)
        value = self.value + other.value
        if not self.terms or not other.terms:
            source = self if self.terms else other
            if source.__dict__.get("_canonical", False):
                return Poly._from_sorted(source.terms, value)
            return Poly(source.terms, value)
        if len(self.terms) > 8 and len(other.terms) <= 4 and self._canonical:
            # Instruction costs usually add only one or two monomials to a large
            # sorted total. Copy its immutable sequence and touch only those terms.
            terms = list(self.terms)
            for powers, coefficient in other.terms:
                if not coefficient:
                    continue
                order = _powers_order(powers)
                position = bisect_left(terms, order, key=_term_order)
                if position < len(terms) and _term_order(terms[position]) == order:
                    previous, amount = terms[position]
                    if previous != powers:
                        # Distinct logarithms can have the same displayed spelling.
                        return self._collect((*self.terms, *other.terms), value)
                    coefficient = _coefficient(amount + coefficient)
                    if coefficient:
                        terms[position] = powers, coefficient
                    else:
                        terms.pop(position)
                else:
                    terms.insert(position, (powers, coefficient))
            return Poly._from_sorted(tuple(terms), value)
        return self._collect((*self.terms, *other.terms), value)

    __radd__ = __add__

    def __neg__(self):
        return Poly(tuple((m, -c) for m, c in self.terms), -self.value)

    def __sub__(self, other):
        return self + -Poly.constant(other)

    def __rsub__(self, other):
        return Poly.constant(other) + -self

    def _scale(self, coefficient, value):
        terms = self.terms
        if coefficient != 1:
            terms = tuple((powers, _coefficient(c * coefficient)) for powers, c in terms)
        return Poly(terms, value)

    def __mul__(self, other):
        other = Poly.constant(other)
        value = self.value * other.value
        if not self.terms or not other.terms:
            return Poly((), value)
        if len(self.terms) == 1 and not self.terms[0][0]:
            return other._scale(self.terms[0][1], value)
        if len(other.terms) == 1 and not other.terms[0][0]:
            return self._scale(other.terms[0][1], value)
        terms = []
        for left, a in self.terms:
            for right, b in other.terms:
                powers = dict(left)
                for atom, exponent in right:
                    powers[atom] = powers.get(atom, 0) + exponent
                positive = ((atom, exponent) for atom, exponent in powers.items() if exponent > 0)
                terms.append((tuple(sorted(positive, key=_atom_order)), a * b))
        return self._collect(terms, value)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Poly.constant(other)
        value = Fraction(self.value, other.value)
        if len(other.terms) == 1:
            ((divisor, coefficient),) = other.terms
            terms = []
            for monomial, c in self.terms:
                powers = dict(monomial)
                for atom, exponent in divisor:
                    powers[atom] = powers.get(atom, 0) - exponent
                if any(k < 0 for k in powers.values()):
                    break
                terms.append(
                    (tuple((v, k) for v, k in powers.items() if k), Fraction(c) / coefficient)
                )
            else:
                return self._collect(terms, value)
        return Poly.symbol(f"({self})/({other})", value)

    def __rtruediv__(self, other):
        return Poly.constant(other) / self

    def substitute(self, mapping):
        """Rename atoms or replace them by numbers or polynomials at the measured sizes."""
        terms = []
        for monomial, coefficient in self.terms:
            term = Poly.constant(coefficient)
            for atom, exponent in monomial:
                if isinstance(atom, _Log2):
                    factor = Poly.log2(atom.size.substitute(mapping), ceiling=atom.ceiling)
                else:
                    value = mapping.get(atom, atom)
                    factor = (
                        Poly.symbol(value, 1) if isinstance(value, str) else Poly.constant(value)
                    )
                term *= factor**exponent
            terms.extend(term.terms)
        return self._collect(terms, self.value)

    def __pow__(self, exponent):
        exponent = index(exponent)
        if exponent < 0:
            return 1 / (self**-exponent)
        result, base = Poly.constant(1), self
        while exponent:
            if exponent % 2:
                result = result * base
            exponent //= 2
            if exponent:
                base = base * base
        return result

    def __int__(self):
        return int(self.value)

    def __index__(self):
        n = int(self.value)
        if n != self.value:
            raise TypeError("An array dimension must be an integer")
        return n

    def __float__(self):
        return float(self.value)

    def __eq__(self, other):
        if isinstance(other, Poly):
            return self.value == other.value
        if isinstance(other, Number):
            return self.value == other
        return NotImplemented

    def __lt__(self, other):
        return self.value < (other.value if isinstance(other, Poly) else other)

    def __hash__(self):
        return hash(self.value)

    def __str__(self) -> str:
        def order(term):
            powers, _ = term
            return -sum(k for _, k in powers), _powers_order(powers)

        parts: list[str] = []
        for powers, c in sorted(self.terms, key=order):
            factors = [str(name) if k == 1 else f"{name}^{k}" for name, k in powers]
            if abs(c) != 1 or not factors:
                factors.insert(0, str(abs(c)))
            sign = (" - " if c < 0 else " + ") if parts else ("-" if c < 0 else "")
            parts.append(sign + " ".join(factors))
        return "".join(parts) or "0"


def _partitions(total, parts):
    """Whether the terms of `parts` sum to those of `total`, that is, whether
    `total - Poly.sum(parts)` has no terms, without building either polynomial.

    A `total` whose own terms cancel is not a partition: subtracting a zero sum
    from it keeps those terms, so the caller must take the general path."""
    remainder: dict[tuple, int | Fraction] = {}
    for powers, coefficient in total.terms:
        remainder[powers] = remainder.get(powers, 0) + coefficient
    if total.terms and not any(remainder.values()):
        return False
    for part in parts:
        for powers, coefficient in part.terms:
            remainder[powers] = remainder.get(powers, 0) - coefficient
    return not any(remainder.values())


class _PolySum:
    """A local mutable accumulator; only the final canonical polynomial escapes."""

    def __init__(self):
        self.terms = {}
        self.value = 0

    def add(self, poly):
        self.value += poly.value
        for powers, coefficient in poly.terms:
            self.terms[powers] = self.terms.get(powers, 0) + coefficient

    def finish(self, cls=Poly):
        return cls._from_collected(self.terms, self.value)


@dataclass(frozen=True, init=False)
class Work:
    """Arithmetic, stored entries and sequential depth of one piece of work.

    Empty work has zero depth. Numerical kernels normally cost one step; sequential
    composition adds steps, while independent batches share their body's depth.
    ``kernel_flops`` partitions arithmetic by throughput class, as immutable pairs.
    """

    flops: Poly
    stored_entries: Poly
    depth: Poly
    kernel_flops: tuple[tuple[str, Poly], ...]
    _partitioned: bool = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        flops: Poly | int = 0,
        stored_entries: Poly | int = 0,
        depth: Poly | int | None = None,
        kernel_flops: tuple[tuple[str, Poly], ...] = (),
    ):
        if depth is None:
            depth = int(flops != 0 or stored_entries != 0)
        object.__setattr__(self, "flops", Poly.constant(flops))
        object.__setattr__(self, "stored_entries", Poly.constant(stored_entries))
        object.__setattr__(self, "depth", Poly.constant(depth))
        classes: dict[str, Poly]
        if not kernel_flops:
            classes = {"other": self.flops} if self.flops.terms else {}
            self._set_classes(classes)
            return
        classes = {}
        zero = Poly.constant(0)
        for name, amount in kernel_flops:
            classes[name] = classes.get(name, zero) + amount
        if not _partitions(self.flops, classes.values()):
            remainder = self.flops - Poly.sum(classes.values())
            classes["other"] = classes.get("other", Poly.constant(0)) + remainder
        self._set_classes(classes)

    def __repr__(self):
        return f"Work(flops={self.flops}, stored_entries={self.stored_entries}, depth={self.depth})"

    def _set_classes(self, classes):
        # A zero measured polynomial can still have symbolic terms. Remember when
        # filtering one out leaves an incomplete partition, so addition repairs it.
        object.__setattr__(
            self,
            "_partitioned",
            all(amount != 0 or not amount.terms for amount in classes.values()),
        )
        object.__setattr__(
            self,
            "kernel_flops",
            tuple(sorted((name, amount) for name, amount in classes.items() if amount != 0)),
        )

    @classmethod
    def _from_partition(cls, flops, stored_entries, depth, classes):
        result = object.__new__(cls)
        for name, amount in (
            ("flops", flops),
            ("stored_entries", stored_entries),
            ("depth", depth),
        ):
            object.__setattr__(result, name, amount)
        result._set_classes(classes)
        return result

    @classmethod
    def sum(cls, works):
        """Accumulate instructions and kernel classes in one pass."""
        totals = (_PolySum(), _PolySum(), _PolySum())
        classes = {}

        def finish():
            return cls._from_partition(
                *(total.finish() for total in totals),
                {name: amount.finish() for name, amount in classes.items()},
            )

        works = iter(works)
        for work in works:
            # Sequential addition discards zero-valued classes at each prefix.
            # Preserve that unusual cancellation behavior through the ordinary path.
            if not work._partitioned or any(
                name in classes and classes[name].value + amount.value == 0
                for name, amount in work.kernel_flops
            ):
                return sum(works, finish() + work)
            for total, amount in zip(
                totals, (work.flops, work.stored_entries, work.depth), strict=True
            ):
                total.add(amount)
            for name, amount in work.kernel_flops:
                if name not in classes:
                    classes[name] = _PolySum()
                classes[name].add(amount)
        return finish()

    def substitute(self, mapping):
        """Rename all symbolic dimensions, including depth and class arithmetic."""
        return Work(
            self.flops.substitute(mapping),
            self.stored_entries.substitute(mapping),
            self.depth.substitute(mapping),
            tuple((name, amount.substitute(mapping)) for name, amount in self.kernel_flops),
        )

    def __add__(self, other: "Work") -> "Work":
        if self._partitioned and other._partitioned:
            classes: dict[str, Poly] = {}
            zero = Poly.constant(0)
            for name, amount in (*self.kernel_flops, *other.kernel_flops):
                classes[name] = classes.get(name, zero) + amount
            return Work._from_partition(
                self.flops + other.flops,
                self.stored_entries + other.stored_entries,
                self.depth + other.depth,
                classes,
            )
        return Work(
            self.flops + other.flops,
            self.stored_entries + other.stored_entries,
            self.depth + other.depth,
            self.kernel_flops + other.kernel_flops,
        )


@dataclass(frozen=True)
class JointCost:
    """Selection estimate, independent of any requested derivative report."""

    selected: tuple[int, ...]
    forward: Work
    reverse: Work | None
    seconds: Fraction | None = None

    @property
    def total(self) -> Work:
        return self.forward if self.reverse is None else self.forward + self.reverse

    def __str__(self) -> str:
        rev = 0 if self.reverse is None else self.reverse.flops.value
        model = "" if self.seconds is None else f", estimated {float(self.seconds):.6g} s"
        return (
            f"Joint objective for slots {list(self.selected)}  "
            f"{self.forward.flops.value} forward + {rev} reverse = "
            f"{self.total.flops.value} FLOPs{model}"
        )


@dataclass(frozen=True)
class Cost:
    """The cost of a plan.

    `factor` is the work shared by the queries, paid once per set of values. `queries`
    maps each query to its own work after that, and `checks` includes backward-error
    measurements and output validation. The `iters` symbol is bounded by the
    method's iteration limit. `fn` estimates the work of one callback on a vector.
    `str` gives the table that `stx.cost` prints.
    """

    factor: Work
    queries: Mapping[str, Work]
    checks: Work
    sizes: Mapping[str, int]
    joint: JointCost | None = None
    # Stages that already cover every batch lane. Labels alone cannot identify
    # them, since a caller may use any string as an output key.
    _unscaled_stages: frozenset[str] = field(
        default=frozenset(), repr=False, compare=False, kw_only=True
    )

    @property
    def compute(self) -> Work:
        """Shared factorization and query work, excluding checks."""
        return self.factor + Work.sum(self.queries.values())

    @property
    def total(self) -> Work:
        """Compute work plus all checks."""
        return self.compute + self.checks

    @property
    def optimize(self) -> str:
        return "joint" if self.joint is not None else "forward"

    @property
    def dominant(self) -> tuple[str, Work] | None:
        """The stage with the most flops, breaking ties by stored entries."""
        stages = (("factor", self.factor), *self.queries.items(), ("checks", self.checks))
        name, work = max(stages, key=lambda stage: (stage[1].flops, stage[1].stored_entries))
        return (name, work) if work.flops != 0 or work.stored_entries != 0 else None

    def __repr__(self):
        queries = ", ".join(
            f"{label!r}: {work.flops} flops" for label, work in self.queries.items()
        )
        return (
            f"Cost(factor={self.factor.flops} flops, queries={{{queries}}}, "
            f"checks={self.checks.flops} flops)"
        )

    def _rows(self):
        def total(value):
            poly = Poly.constant(value)
            if not self.sizes:
                constant = _constant_value(poly.terms)
                if constant is not None:
                    return str(round(constant))
            return str(poly)

        stages = list(self.queries.items())
        if any(
            value.terms
            for value in (self.factor.flops, self.factor.stored_entries, self.factor.depth)
        ):
            stages.insert(0, ("factor", self.factor))
        for name, work in (*stages, ("checks", self.checks)):
            yield name, total(work.flops), total(work.stored_entries), total(work.depth)

    def _size_bindings(self) -> str:
        return ", ".join(
            f"{name} {'<=' if name == 'iters' else '='} {n}"
            for name, n in sorted(self.sizes.items())
        )

    def __str__(self) -> str:
        rows = [("stage", "flops", "stored entries", "depth"), *self._rows()]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        table = [
            " | ".join(
                (
                    name.ljust(widths[0]),
                    *(v.rjust(w) for v, w in zip(values, widths[1:], strict=True)),
                )
            )
            for name, *values in rows
        ]
        if self.sizes:
            table.append(self._size_bindings())
        if self.joint is not None:
            table.append(str(self.joint))
        return "\n".join(table)

    def _repr_html_(self) -> str:
        """Show the cost by stage in a notebook."""
        rows = "".join(
            f'<tr><th scope="row" style="text-align:left;font-weight:normal">{escape(name)}</th>'
            f"<td><code>{escape(flops)}</code></td><td><code>{escape(stored_entries)}</code></td>"
            f"<td><code>{escape(depth)}</code></td></tr>"
            for name, flops, stored_entries, depth in self._rows()
        )
        sizes = f"<p>Sizes <code>{escape(self._size_bindings())}</code></p>" if self.sizes else ""
        if self.joint is not None:
            sizes += f"<p>{escape(str(self.joint))}</p>"
        return (
            '<div><table style="border-collapse:collapse;text-align:right">'
            '<thead style="border-bottom:1px solid currentColor"><tr>'
            '<th scope="col" style="text-align:left">Stage</th>'
            '<th scope="col">Flops</th><th scope="col">Stored entries</th>'
            '<th scope="col">Depth</th>'
            f"</tr></thead><tbody>{rows}</tbody></table>{sizes}</div>"
        )


PLAN_TYPES = (_Log2, JointCost)
