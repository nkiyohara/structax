"""Sizes and cost.

A size is a polynomial in the named sizes of the inputs. A kernel states its cost as a
function of its arguments' shapes, so the cost of a plan is the sum over its
instructions and no rule writes a formula.

Flops count scalar multiply-adds to leading order. Memory counts stored entries.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import total_ordering
from html import escape
from math import ceil, log2
from numbers import Number
from operator import index
from typing import Any


@dataclass(frozen=True)
class _Log2:
    terms: tuple
    measured: float = field(compare=False)
    ceiling: bool = False

    @property
    def size(self):
        return Poly(self.terms, self.measured)

    def __str__(self):
        text = f"log₂({self.size})"
        return f"⌈{text}⌉" if self.ceiling else text


def _atom_order(power):
    atom, exponent = power
    return isinstance(atom, _Log2), str(atom), exponent


def _powers_order(powers):
    return tuple(map(_atom_order, powers))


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

    `value` is the number it has for the sizes at hand. Sums, products and integer
    powers of polynomials are polynomials; a factor such as `log₂ n` is kept as an atom.
    Comparisons use `value`.
    """

    terms: tuple[tuple[tuple[tuple[str | _Log2, int], ...], Any], ...]
    value: float

    @classmethod
    def constant(cls, value):
        if isinstance(value, cls):
            return value
        terms = (((), Fraction(value)),) if value else ()
        return cls(terms, value)

    @classmethod
    def symbol(cls, name, value):
        return cls(((((name, 1),), Fraction(1)),), value)

    @classmethod
    def log2(cls, size: "Poly | int", *, ceiling: bool = False) -> "Poly":
        """The factor log₂ of a size, kept as one atom that remembers the size inside
        it, so that naming the size's atoms renames them inside the logarithm too:
        `n log₂(n)`, not `n log₂($0)`. With ``ceiling=True``, count whole
        parallel levels using ⌈log₂(n)⌉, including non-power-of-two sizes."""
        size = cls.constant(size)
        measured = log2(size.value)
        if ceiling:
            measured = ceil(measured)
        if len(size.terms) == 1 and not size.terms[0][0]:
            number = log2(size.terms[0][1])
            if ceiling:
                number = float(ceil(number))
            if number.is_integer():
                return cls(cls.constant(int(number)).terms, measured)
        return cls.symbol(_Log2(size.terms, size.value, ceiling), measured)

    @classmethod
    def _collect(cls, terms, value):
        collected = Counter()
        for powers, coefficient in terms:
            collected[powers] += coefficient
        terms = ((m, c) for m, c in collected.items() if c)
        return cls(tuple(sorted(terms, key=lambda term: _powers_order(term[0]))), value)

    def __add__(self, other):
        other = Poly.constant(other)
        value = self.value + other.value
        if not self.terms or not other.terms:
            return Poly(self.terms or other.terms, value)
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
            terms = tuple((powers, c * coefficient) for powers, c in terms)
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
                powers = Counter(dict(left)) + Counter(dict(right))
                terms.append((tuple(sorted(powers.items(), key=_atom_order)), a * b))
        return self._collect(terms, value)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Poly.constant(other)
        value = self.value / other.value
        if len(other.terms) == 1:
            ((divisor, coefficient),) = other.terms
            terms = []
            for monomial, c in self.terms:
                powers = Counter(dict(monomial))
                powers.subtract(dict(divisor))
                if any(k < 0 for k in powers.values()):
                    break
                terms.append((tuple((v, k) for v, k in powers.items() if k), c / coefficient))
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

        parts = []
        for powers, c in sorted(self.terms, key=order):
            factors = [str(name) if k == 1 else f"{name}^{k}" for name, k in powers]
            if abs(c) != 1 or not factors:
                factors.insert(0, str(abs(c)))
            sign = (" - " if c < 0 else " + ") if parts else ("-" if c < 0 else "")
            parts.append(sign + " ".join(factors))
        return "".join(parts) or "0"


@dataclass(frozen=True)
class Work:
    """Arithmetic, stored entries and sequential depth of one piece of work.

    Empty work has zero depth. Numerical kernels normally cost one step; sequential
    composition adds steps, while independent batches share their body's depth.
    ``kernel_flops`` partitions arithmetic by throughput class, as immutable pairs.
    """

    flops: Poly | int = 0
    memory: Poly | int = 0
    depth: Poly | int | None = None
    kernel_flops: tuple[tuple[str, Poly], ...] = ()

    def __post_init__(self):
        if self.depth is None:
            object.__setattr__(self, "depth", int(self.flops != 0 or self.memory != 0))
        for name in ("flops", "memory", "depth"):
            object.__setattr__(self, name, Poly.constant(getattr(self, name)))
        classes = {}
        for name, amount in self.kernel_flops:
            classes[name] = classes.get(name, Poly.constant(0)) + amount
        remainder = self.flops - sum(classes.values(), Poly.constant(0))
        if remainder.terms:
            classes["other"] = classes.get("other", Poly.constant(0)) + remainder
        object.__setattr__(
            self,
            "kernel_flops",
            tuple(sorted((name, amount) for name, amount in classes.items() if amount != 0)),
        )

    def substitute(self, mapping):
        """Rename all symbolic dimensions, including depth and class arithmetic."""
        return Work(
            self.flops.substitute(mapping),
            self.memory.substitute(mapping),
            self.depth.substitute(mapping),
            tuple((name, amount.substitute(mapping)) for name, amount in self.kernel_flops),
        )

    def __add__(self, other: "Work") -> "Work":
        return Work(
            self.flops + other.flops,
            self.memory + other.memory,
            self.depth + other.depth,
            self.kernel_flops + other.kernel_flops,
        )


@dataclass(frozen=True)
class Cost:
    """The cost of a plan.

    `factor` is the work shared by the queries, paid once per set of values. `queries`
    maps each query to its own work after that, and `checks` includes backward-error
    measurements and output validation. Work inside a loop is multiplied by k, the
    number of iterations,
    whose value is the method's limit. `str` gives the table that `sx.cost` prints.
    """

    factor: Work
    queries: Mapping[str, Work]
    checks: Work
    sizes: Mapping[str, int]

    @property
    def dominant(self) -> tuple[str, Work] | None:
        """The stage with the most flops, breaking ties by stored entries."""
        stages = (("factor", self.factor), *self.queries.items(), ("checks", self.checks))
        name, work = max(stages, key=lambda stage: (stage[1].flops, stage[1].memory))
        return (name, work) if work.flops != 0 or work.memory != 0 else None

    def _rows(self):
        def total(value):
            poly = Poly.constant(value)
            if not self.sizes:
                constant = _constant_value(poly.terms)
                if constant is not None:
                    return str(round(constant))
            return str(poly)

        for name, work in (("factor", self.factor), *self.queries.items(), ("checks", self.checks)):
            yield name, total(work.flops), total(work.memory), total(work.depth)

    def _size_bindings(self) -> str:
        return ", ".join(f"{name} = {n}" for name, n in sorted(self.sizes.items()))

    def __str__(self) -> str:
        table = ["stage | flops | stored entries | depth"]
        table.extend(
            f"{name} | {flops} | {memory} | {depth}" for name, flops, memory, depth in self._rows()
        )
        if self.sizes:
            table.append(self._size_bindings())
        return "\n".join(table)

    def _repr_html_(self) -> str:
        """Show the cost by stage in a notebook."""
        rows = "".join(
            f'<tr><th scope="row" style="text-align:left;font-weight:normal">{escape(name)}</th>'
            f"<td><code>{escape(flops)}</code></td><td><code>{escape(memory)}</code></td>"
            f"<td><code>{escape(depth)}</code></td></tr>"
            for name, flops, memory, depth in self._rows()
        )
        sizes = f"<p>Sizes <code>{escape(self._size_bindings())}</code></p>" if self.sizes else ""
        return (
            '<div><table style="border-collapse:collapse;text-align:right">'
            '<thead style="border-bottom:1px solid currentColor"><tr>'
            '<th scope="col" style="text-align:left">Stage</th>'
            '<th scope="col">Flops</th><th scope="col">Stored entries</th>'
            '<th scope="col">Depth</th>'
            f"</tr></thead><tbody>{rows}</tbody></table>{sizes}</div>"
        )
