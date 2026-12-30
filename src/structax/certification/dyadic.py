"""Exact binary arithmetic and outward proposals for norm bounds."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from typing import NamedTuple

import numpy as np
from numpy.typing import DTypeLike

Pair = tuple[int, int]
_BITS = 64


@dataclass(frozen=True, slots=True, eq=False)
class Dyadic:
    """The number `man` · 2^`exp`, with Python integers of any size.

    Addition, subtraction, multiplication and comparison are exact. There is no division.
    Different fields can denote equal numbers.

    Experimental: the interface may change.
    """

    man: int
    exp: int

    def __post_init__(self) -> None:
        # A NumPy integer would wrap around, and a Boolean is no significand.
        if type(self.man) is not int or type(self.exp) is not int:
            raise TypeError("A Dyadic needs two Python integers")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("Dyadic cannot be subclassed")

    @classmethod
    def of(cls, value: object) -> "Dyadic":
        """The exact value of a finite float, an integer or a fraction with such a value."""
        if type(value) is Dyadic:
            return cls(value.man, value.exp)
        if type(value) in (float, np.float32, np.float64):
            word = np.asarray(value)
            return cls.from_bits(int(words(word)), word.dtype)
        if type(value) is int:
            return cls(value, 0)
        if type(value) is not Fraction:
            raise TypeError(f"Expected a float, int, Fraction or Dyadic, not {type(value)}")
        man, scale = int(value.numerator), int(value.denominator)
        if scale & (scale - 1):
            raise ValueError(f"{value} is not an integer times a power of two")
        return cls(man, 1 - scale.bit_length())

    @classmethod
    def from_bits(cls, bits: int, dtype: DTypeLike) -> "Dyadic":
        """Decode a float32 or float64 bit pattern. Infinities and NaN raise a `ValueError`."""
        f = binary_format(np.dtype(dtype))
        if type(bits) is not int:
            raise TypeError("A bit pattern must be a Python integer")
        if not f.finite(bits):
            raise ValueError(f"{bits:#x} is not a finite {f.name} number")
        return f.value(bits)

    @property
    def fraction(self) -> Fraction:
        return (
            Fraction(self.man << self.exp) if self.exp >= 0 else Fraction(self.man, 1 << -self.exp)
        )

    def _align(self, other: "Dyadic") -> tuple[int, int, int]:
        if type(other) is not Dyadic:
            raise TypeError(f"Expected a Dyadic, not {type(other).__name__}")
        e = min(self.exp, other.exp)
        return self.man << (self.exp - e), other.man << (other.exp - e), e

    def __add__(self, other: "Dyadic") -> "Dyadic":
        x, y, e = self._align(other)
        return Dyadic(x + y, e)

    def __sub__(self, other: "Dyadic") -> "Dyadic":
        x, y, e = self._align(other)
        return Dyadic(x - y, e)

    def __mul__(self, other: "Dyadic") -> "Dyadic":
        if type(other) is not Dyadic:
            raise TypeError(f"Expected a Dyadic, not {type(other).__name__}")
        return Dyadic(self.man * other.man, self.exp + other.exp)

    def __neg__(self) -> "Dyadic":
        return Dyadic(-self.man, self.exp)

    def __abs__(self) -> "Dyadic":
        return Dyadic(abs(self.man), self.exp)

    def __le__(self, other: "Dyadic") -> bool:
        x, y, _ = self._align(other)
        return x <= y

    def __lt__(self, other: "Dyadic") -> bool:
        x, y, _ = self._align(other)
        return x < y

    def __eq__(self, other: object) -> bool:
        if type(other) is not Dyadic:
            return NotImplemented
        x, y, _ = self._align(other)
        return x == y

    def __hash__(self) -> int:
        return hash(self.fraction)


class BinaryFormat(NamedTuple):
    """`Structax.ErrorBounds.Dyadic.Format`, with the name of its Lean constant."""

    name: str
    fraction: int
    exponent: int

    def finite(self, bits: int) -> bool:
        biased = (bits >> self.fraction) % (1 << self.exponent)
        return (
            0 <= bits < 1 << (self.fraction + self.exponent + 1)
            and biased + 1 != 1 << self.exponent
        )

    def value(self, bits: int) -> Dyadic:
        biased = (bits >> self.fraction) % (1 << self.exponent)
        man = bits % (1 << self.fraction) + ((1 << self.fraction) if biased else 0)
        negative = bits >= 1 << (self.fraction + self.exponent)
        bias = (1 << (self.exponent - 1)) - 1
        return Dyadic(-man if negative else man, max(1, biased) - bias - self.fraction)


FORMATS = {
    "binary32": BinaryFormat("binary32", 23, 8),
    "binary64": BinaryFormat("binary64", 52, 11),
}


def binary_format(dtype: np.dtype) -> BinaryFormat:
    if dtype == np.dtype("float32"):
        return FORMATS["binary32"]
    if dtype == np.dtype("float64"):
        return FORMATS["binary64"]
    raise TypeError(f"Expected float32 or float64 entries, not {dtype}")


# Sums align all terms once. Their value is that of the repeated sum in Lean.


def total(terms: Iterable[Pair]) -> Dyadic:
    live = [(m, e) for m, e in terms if m]
    if not live:
        return Dyadic(0, 0)
    low = min(e for _, e in live)
    return Dyadic(sum(m << (e - low) for m, e in live), low)


def times(x: Dyadic, y: Dyadic) -> Pair:
    return x.man * y.man, x.exp + y.exp


def squares(values: Iterable[Dyadic]) -> Dyadic:
    return total(times(x, x) for x in values)


# Proposals. Nothing here is trusted.


def round_bound(x: Dyadic, up: bool) -> Dyadic:
    """Keep the leading bits of a nonnegative number, rounded to the stated side."""
    drop = max(0, x.man.bit_length() - _BITS)
    man = x.man >> drop
    return Dyadic(man + (up and man << drop != x.man), x.exp + drop)


def quotient(x: Dyadic, y: Dyadic, up: bool) -> Dyadic:
    """x / y for x ≥ 0 and y > 0, rounded to the stated side."""
    shift = max(0, _BITS + 1 + y.man.bit_length() - x.man.bit_length())
    man, rest = divmod(x.man << shift, y.man)
    return round_bound(Dyadic(man + (up and rest != 0), x.exp - shift - y.exp), up)


def root(square: Dyadic) -> tuple[Dyadic, Dyadic]:
    """Both sides of the square root of a nonnegative number."""
    shift = max(0, 2 * _BITS + 2 - square.man.bit_length())
    shift += (square.exp - shift) % 2
    scaled = square.man << shift
    floor = isqrt(scaled)
    exp = (square.exp - shift) // 2
    ceiling = floor + (floor * floor != scaled)
    return round_bound(Dyadic(floor, exp), False), round_bound(Dyadic(ceiling, exp), True)


def words(array: np.ndarray) -> np.ndarray:
    """The bits as unsigned integers. Float operations can flush a subnormal number to zero."""
    return array.view(f"u{array.dtype.itemsize}")


def encloses(lower: Dyadic, upper: Dyadic, square: Dyadic) -> bool:
    return lower.man >= 0 and upper.man >= 0 and lower * lower <= square and square <= upper * upper
