"""Check error bounds in integer arithmetic on the bits of stored arrays.

Every finite binary floating-point number is m · 2ᵉ for integers m and e. Sums, products
and comparisons shift one integer and need no greatest common divisor. Each check has the
conditions of a Boolean function in `Structax.ErrorBounds.Dyadic`. Lean proves that the
value `true` of such a function implies the bounds.

A quotient has no such form in general, and no check divides. The code that proposes a
witness rounds each quotient outward. The check multiplies the proposal by the denominator
and rejects a wrong one, so the proposal needs no trust.

Two tiers stay apart. A certificate is evaluated by Python and has the tier
`IndependentlyChecked`. Only `DyadicCertificate.replay` issues `KernelReplayed`, after the
Lean kernel has evaluated the same check on the same bits. Python's `Fraction` takes no part
in a decision here. `_bounds` and `_budgets` use it and serve as an independent reference.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields
from fractions import Fraction
from itertools import chain
from math import isqrt
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import numpy as np

from ...errors import Unsupported
from ._budgets import StabilityBounds, _digest, _identical
from ._checked import _CONFIRM, _audit, _deadline, _verified_replay
from ._enclosures import Enclosure
from ._guarantees import TcbTier
from ._templates import checked_imports

Pair = tuple[int, int]
Layout = Literal["vector", "matrix", "band", "symmetric", "lower"]
Kind = Literal["residual", "diagonal_solve", "shifted_cholesky", "cholesky_solve"]

# A proposed bound keeps this many bits. Any number of them is sound.
_BITS = 64
# The kernel evaluates a definition for each stored number and each step.
_REPLAY_ENTRIES = 256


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
            return cls.from_bits(int(_words(word)), word.dtype)
        if type(value) is int:
            return cls(value, 0)
        if type(value) is not Fraction:
            raise TypeError(f"Expected a float, int, Fraction or Dyadic, not {type(value)}")
        man, scale = int(value.numerator), int(value.denominator)
        if scale & (scale - 1):
            raise ValueError(f"{value} is not an integer times a power of two")
        return cls(man, 1 - scale.bit_length())

    @classmethod
    def from_bits(cls, bits: int, dtype: object) -> "Dyadic":
        """Decode a float32 or float64 bit pattern. Infinities and NaN raise a `ValueError`."""
        f = _format(np.dtype(cast(Any, dtype)))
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


class _Format(NamedTuple):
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


_FORMATS = {
    "binary32": _Format("binary32", 23, 8),
    "binary64": _Format("binary64", 52, 11),
}


def _format(dtype: np.dtype) -> _Format:
    if dtype == np.dtype("float32"):
        return _FORMATS["binary32"]
    if dtype == np.dtype("float64"):
        return _FORMATS["binary64"]
    raise TypeError(f"Expected float32 or float64 entries, not {dtype}")


# Sums align all terms once. Their value is that of the repeated sum in Lean.


def _total(terms: Iterable[Pair]) -> Dyadic:
    live = [(m, e) for m, e in terms if m]
    if not live:
        return Dyadic(0, 0)
    low = min(e for _, e in live)
    return Dyadic(sum(m << (e - low) for m, e in live), low)


def _times(x: Dyadic, y: Dyadic) -> Pair:
    return x.man * y.man, x.exp + y.exp


def _squares(values: Iterable[Dyadic]) -> Dyadic:
    return _total(_times(x, x) for x in values)


# Proposals. Nothing here is trusted.


def _round(x: Dyadic, up: bool) -> Dyadic:
    """Keep the leading bits of a nonnegative number, rounded to the stated side."""
    drop = max(0, x.man.bit_length() - _BITS)
    man = x.man >> drop
    return Dyadic(man + (up and man << drop != x.man), x.exp + drop)


def _quotient(x: Dyadic, y: Dyadic, up: bool) -> Dyadic:
    """x / y for x ≥ 0 and y > 0, rounded to the stated side."""
    shift = max(0, _BITS + 1 + y.man.bit_length() - x.man.bit_length())
    man, rest = divmod(x.man << shift, y.man)
    return _round(Dyadic(man + (up and rest != 0), x.exp - shift - y.exp), up)


def _root(square: Dyadic) -> tuple[Dyadic, Dyadic]:
    """Both sides of the square root of a nonnegative number."""
    shift = max(0, 2 * _BITS + 2 - square.man.bit_length())
    shift += (square.exp - shift) % 2
    scaled = square.man << shift
    floor = isqrt(scaled)
    exp = (square.exp - shift) // 2
    ceiling = floor + (floor * floor != scaled)
    return _round(Dyadic(floor, exp), False), _round(Dyadic(ceiling, exp), True)


class _Stored(NamedTuple):
    """The bit patterns that a check reads from one array.

    `rows` holds one row of a vector, the rows of a matrix, or lower band storage. For band
    storage a pattern outside the matrix is replaced by zero. `source` covers all of them.
    """

    format: str
    layout: Layout
    shape: tuple[int, ...]
    source: str
    rows: tuple[tuple[int, ...], ...]

    def values(self) -> list[list[Dyadic]]:
        value = _FORMATS[self.format].value
        return [[value(x) for x in row] for row in self.rows]

    def finite(self) -> bool:
        return all(map(_FORMATS[self.format].finite, chain.from_iterable(self.rows)))


def _words(array: np.ndarray) -> np.ndarray:
    """The bits as unsigned integers. Float operations can flush a subnormal number to zero."""
    return array.view(f"u{array.dtype.itemsize}")


def _store(value: object, layout: Layout) -> _Stored:
    array = np.asarray(value)
    if array.ndim != (1 if layout == "vector" else 2) or not array.size:
        raise ValueError(f"Expected a nonempty {layout} array, not shape {array.shape}")
    f = _format(array.dtype)
    words = _words(np.ascontiguousarray(array))
    if layout == "symmetric":
        # The shift drops the sign. Both zeros are the same number.
        numbers = np.where(words << 1 == 0, 0, words)
        if not np.array_equal(numbers, numbers.T):
            raise ValueError("Expected a symmetric matrix")
    if layout == "band" and array.shape[0] > array.shape[1]:
        raise ValueError("Band storage has more rows than the matrix has columns")
    if layout == "lower" and array.shape[0] != array.shape[1]:
        raise ValueError(f"Expected a square factor, not shape {array.shape}")
    rows = np.atleast_2d(words).tolist()
    if layout in ("symmetric", "lower"):
        n = len(rows)
        rows = [[rows[j + p][j] if j + p < n else 0 for j in range(n)] for p in range(n)]
    elif layout == "band":
        n = len(rows[0])
        rows = [[x if j + p < n else 0 for j, x in enumerate(r)] for p, r in enumerate(rows)]
    return _Stored(f.name, layout, tuple(array.shape), _digest(array), tuple(map(tuple, rows)))


# Witnesses. Each one evaluates its check and names the claims of its theorem.


class _Bounds(NamedTuple):
    residual_lower: Dyadic
    residual_upper: Dyadic
    forward_lower: Dyadic
    forward_upper: Dyadic

    def claims(self, tier: TcbTier) -> tuple[Enclosure, ...]:
        return (
            _claim("residual 2-norm", self.residual_lower, self.residual_upper, tier),
            _claim(
                "2-norm of the absolute solution error",
                self.forward_lower,
                self.forward_upper,
                tier,
            ),
        )


def _claim(quantity: str, lower: Dyadic | None, upper: Dyadic | None, tier: TcbTier) -> Enclosure:
    return Enclosure(
        quantity=quantity,
        lower=None if lower is None else lower.fraction,
        upper=None if upper is None else upper.fraction,
        tcb_tier=tier,
    )


def _encloses(lower: Dyadic, upper: Dyadic, square: Dyadic) -> bool:
    return lower.man >= 0 and upper.man >= 0 and lower * lower <= square and square <= upper * upper


def _residuals(a: list[list[Dyadic]], b: list[Dyadic], y: list[Dyadic]) -> list[Dyadic]:
    return [
        v - _total(_times(x, z) for x, z in zip(row, y, strict=True))
        for row, v in zip(a, b, strict=True)
    ]


class _Residual(NamedTuple):
    """`residualCheck`"""

    lower: Dyadic
    upper: Dyadic

    @classmethod
    def propose(cls, arrays: tuple[_Stored, ...]) -> "_Residual":
        a, (b,), (y,) = (s.values() for s in arrays)
        return cls(*_root(_squares(_residuals(a, b, y))))

    def accepts(self, arrays: tuple[_Stored, ...]) -> bool:
        a, (b,), (y,) = (s.values() for s in arrays)
        return all(s.finite() for s in arrays) and _encloses(
            self.lower, self.upper, _squares(_residuals(a, b, y))
        )

    def claims(self, tier: TcbTier) -> tuple[Enclosure, ...]:
        return (_claim("residual 2-norm", self.lower, self.upper, tier),)


class _Diagonal(NamedTuple):
    """`diagonalCheck`. `lower` and `upper` enclose the error of each row."""

    lower: tuple[Dyadic, ...]
    upper: tuple[Dyadic, ...]
    bounds: _Bounds

    @classmethod
    def propose(cls, arrays: tuple[_Stored, ...]) -> "_Diagonal":
        rows = cls._rows(arrays)
        if any(not d.man for d, _ in rows):
            raise ValueError("A diagonal solve needs nonzero entries")
        lower = tuple(_quotient(abs(r), abs(d), False) for d, r in rows)
        upper = tuple(_quotient(abs(r), abs(d), True) for d, r in rows)
        residual = _root(_squares(r for _, r in rows))
        forward = _root(_squares(lower))[0], _root(_squares(upper))[1]
        return cls(lower, upper, _Bounds(*residual, *forward))

    @staticmethod
    def _rows(arrays: tuple[_Stored, ...]) -> list[tuple[Dyadic, Dyadic]]:
        (d,), (b,), (y,) = (s.values() for s in arrays)
        return [(u, v - u * x) for u, v, x in zip(d, b, y, strict=True)]

    def accepts(self, arrays: tuple[_Stored, ...]) -> bool:
        rows = self._rows(arrays)
        w = self.bounds
        return (
            all(s.finite() for s in arrays)
            and len(self.lower) == len(self.upper) == len(rows)
            and all(
                d.man != 0 and low.man >= 0 and low * abs(d) <= abs(r) and abs(r) <= high * abs(d)
                for (d, r), low, high in zip(rows, self.lower, self.upper, strict=True)
            )
            and _encloses(w.residual_lower, w.residual_upper, _squares(r for _, r in rows))
            and w.forward_upper.man >= 0
            and w.forward_lower * w.forward_lower <= _squares(self.lower)
            and _squares(self.upper) <= w.forward_upper * w.forward_upper
        )

    def claims(self, tier: TcbTier) -> tuple[Enclosure, ...]:
        return self.bounds.claims(tier)


def _row(width: int, n: int, i: int, term: Callable[[int, int, int], Pair]) -> Dyadic:
    """The sum over row `i` of a symmetric band, with O(width) terms."""
    left = (term(p, i - p, i - p) for p in range(min(width, i) + 1))
    right = (term(p, i, i + p) for p in range(1, min(width, n - 1 - i) + 1))
    return _total(chain(left, right))


def _row_sums(band: list[list[Dyadic]]) -> list[Dyadic]:
    """The absolute row sums of the symmetric matrix of a band."""
    width, n = len(band) - 1, len(band[0])

    def size(p: int, j: int, _: int) -> Pair:
        x = band[p][j]
        return abs(x.man), x.exp

    return [_row(width, n, i, size) for i in range(n)]


def _largest(values: Sequence[Dyadic]) -> Dyadic:
    best = values[0]
    for x in values[1:]:
        best = x if best <= x else best
    return best


class _Shifted(NamedTuple):
    """`defectCheck`. The factor, in band storage, is a candidate with no premise."""

    factor: tuple[tuple[Dyadic, ...], ...]
    shift: Dyadic
    defect: Dyadic

    @property
    def coercivity(self) -> Dyadic:
        return self.shift - self.defect

    def _row_sums(self, a: list[list[Dyadic]]) -> list[Dyadic]:
        """The absolute row sums of A - σ I - L Lᵀ, with O(n · width²) products."""
        width, n = len(a) - 1, len(a[0])
        factor, shift = self.factor, self.shift
        band = [[Dyadic(0, 0)] * n for _ in a]
        for p in range(width + 1):
            for j in range(n - p):
                entry = a[p][j] if p else a[p][j] - shift
                gram = (
                    _times(factor[p + q][j - q], factor[q][j - q])
                    for q in range(min(j, width - p) + 1)
                )
                band[p][j] = entry - _total(gram)
        return _row_sums(band)

    def accepts(self, arrays: tuple[_Stored, ...]) -> bool:
        stored = arrays[0]
        a = stored.values()
        return (
            self.defect.man >= 0
            and stored.finite()
            and tuple(map(len, self.factor)) == tuple(map(len, a))
            and all(x <= self.defect for x in self._row_sums(a))
        )

    def claims(self, tier: TcbTier) -> tuple[Enclosure, ...]:
        return (
            _claim("2-norm of the shifted Cholesky defect", None, self.defect, tier),
            _claim("smallest eigenvalue", self.coercivity, None, tier),
        )


class _Solve(NamedTuple):
    """`columnCheck` for one column, together with the defect that all columns share."""

    shifted: _Shifted
    norm: Dyadic
    bounds: _Bounds

    @staticmethod
    def _residuals(arrays: tuple[_Stored, ...]) -> list[Dyadic]:
        a, (b,), (y,) = (s.values() for s in arrays)
        width, n = len(a) - 1, len(a[0])
        return [
            v - _row(width, n, i, lambda p, j, c: _times(a[p][j], y[c])) for i, v in enumerate(b)
        ]

    @classmethod
    def propose(cls, arrays: tuple[_Stored, ...], shifted: _Shifted) -> "_Solve":
        norm = _round(_largest(_row_sums(arrays[0].values())), True)
        low, high = _root(_squares(cls._residuals(arrays)))
        forward = _quotient(low, norm, False), _quotient(high, shifted.coercivity, True)
        return cls(shifted, norm, _Bounds(low, high, *forward))

    def accepts_column(self, arrays: tuple[_Stored, ...]) -> bool:
        w, stable = self.bounds, self.shifted.coercivity
        _, b, y = arrays
        return (
            b.finite()
            and y.finite()
            and len(b.rows[0]) == len(y.rows[0]) == len(arrays[0].rows[0])
            and all(x <= self.norm for x in _row_sums(arrays[0].values()))
            and _encloses(w.residual_lower, w.residual_upper, _squares(self._residuals(arrays)))
            and self.norm.man > 0
            and stable.man > 0
            and w.forward_lower * self.norm <= w.residual_lower
            and w.residual_upper <= w.forward_upper * stable
        )

    def accepts(self, arrays: tuple[_Stored, ...]) -> bool:
        return self.shifted.accepts(arrays) and self.accepts_column(arrays)

    def claims(self, tier: TcbTier) -> tuple[Enclosure, ...]:
        return self.bounds.claims(tier)


Witness = _Residual | _Diagonal | _Shifted | _Solve
_KINDS: dict[type, Kind] = {
    _Residual: "residual",
    _Diagonal: "diagonal_solve",
    _Shifted: "shifted_cholesky",
    _Solve: "cholesky_solve",
}


@dataclass(frozen=True, slots=True, eq=False, init=False)
class DyadicCertificate:
    """Bounds that passed an exact check on the bits of some arrays.

    `enclosures` lists what the theorem of this kind proves, with exact fractions. The
    constructors round each proposed bound outward to 64 bits and then check it. `stability`
    is the coercivity constant of a shifted Cholesky check, and None for the other kinds.

    * `residual` encloses ‖b - A y‖₂ for a matrix of any shape.
    * `diagonal_solve` encloses that residual and the error ‖y - x‖₂ of a diagonal solve.
    * `shifted_cholesky` bounds A - σ I - L Lᵀ and thereby the smallest eigenvalue of A.
      `solve_errors` uses that bound for the columns of a solution.

    Arrays must be real, with one dtype of float32 or float64. There is no constructor.
    `verify` binds a certificate to arrays. `verify`, `solve_errors` and `replay` evaluate the
    check again and raise a `ValueError` for a certificate that stores anything else, for
    example after `object.__setattr__`. Reading a field does not repeat the check.

    Experimental: the fields and the kinds may change.
    """

    kind: Kind
    enclosures: tuple[Enclosure, ...]
    stability: StabilityBounds | None
    _arrays: tuple[_Stored, ...] = field(repr=False)
    _witness: Witness = field(repr=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "A DyadicCertificate needs a passed check. Start from residual, diagonal_solve "
            "or shifted_cholesky"
        )

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("DyadicCertificate cannot be subclassed")

    def __reduce__(self):
        raise TypeError("Recheck the original arrays to obtain a dyadic certificate")

    def __copy__(self) -> "DyadicCertificate":
        return _recheck(self)

    @property
    def tcb_tier(self) -> TcbTier:
        """Always `IndependentlyChecked`. Python evaluated the check, the kernel did not."""
        return TcbTier.INDEPENDENTLY_CHECKED

    @property
    def trusted(self) -> tuple[str, ...]:
        """What a reader has to trust besides the Lean proof of the check."""
        return (
            "Python integer arithmetic",
            "The Python copy of the check and of the bit decoding that Lean proved sound",
            "NumPy's view of array memory as bit patterns",
        )

    @classmethod
    def residual(
        cls, matrix: object, rhs: object, answer: object
    ) -> tuple["DyadicCertificate | None", ...]:
        """Enclose ‖b - A y‖₂ for each column. One with an entry that is not finite has None."""
        a = _store(matrix, "matrix")
        if not a.finite():
            raise ValueError("The matrix has an entry that is not finite")
        return tuple(
            None if c is None else _accept(c, _Residual.propose(c))
            for c in _columns(a, rhs, answer, a.shape[0], a.shape[1])
        )

    @classmethod
    def diagonal_solve(
        cls, diagonal: object, rhs: object, answer: object
    ) -> tuple["DyadicCertificate | None", ...]:
        """Enclose the errors of each column as a solution of D x = b.

        Every row has its own error bound, which the check multiplies by |dᵢ|. No condition
        number enters. A column with an entry that is not finite has None.
        """
        d = _store(diagonal, "vector")
        if not d.finite() or any(not x.man for x in d.values()[0]):
            raise ValueError("A diagonal solve needs finite nonzero entries")
        n = d.shape[0]
        return tuple(
            None if c is None else _accept(c, _Diagonal.propose(c))
            for c in _columns(d, rhs, answer, n, n)
        )

    @classmethod
    def shifted_cholesky(
        cls,
        matrix: object,
        factor: object,
        shift: object,
        *,
        defect: object = None,
        banded: bool = False,
    ) -> "DyadicCertificate":
        """Bound A - σ I - L Lᵀ for a symmetric matrix and a candidate factor of A - σ I.

        With `banded`, both arrays are in lower band storage of one shape,
        `band[p, j] = A[j + p, j]`, and the check takes O(n · width²) products. Otherwise both
        are square and only the lower triangle of `factor` is read. The factor can come from
        rounded arithmetic. Its success flag plays no role.

        A `defect` is a claimed upper bound on the largest absolute row sum, and the check
        rejects one that is too small. By default the sum itself is rounded up. `shift` and
        `defect` must be exact multiples of a power of two, such as floats.

        The coercivity constant σ - δ in `stability` can be negative.
        """
        a = _store(matrix, "band" if banded else "symmetric")
        if not a.finite():
            raise ValueError("The matrix has an entry that is not finite")
        lower = _store(factor, "band" if banded else "lower")
        if lower.shape != a.shape:
            raise ValueError(f"Expected a factor of shape {a.shape}, not {lower.shape}")
        if not lower.finite():
            raise ValueError("The factor has an entry that is not finite")
        witness = _Shifted(tuple(map(tuple, lower.values())), Dyadic.of(shift), Dyadic(0, 0))
        bound = (
            _round(_largest(witness._row_sums(a.values())), True)
            if defect is None
            else Dyadic.of(defect)
        )
        return _accept((a,), witness._replace(defect=bound))

    def solve_errors(self, rhs: object, answer: object) -> tuple["DyadicCertificate | None", ...]:
        """Enclose the errors of each column as a solution of the matrix of this certificate.

        All columns share the defect, which is evaluated once. It must be smaller than the
        shift. A column with an entry that is not finite has None.
        """
        trusted = _recheck(self)
        shifted = trusted._witness
        if type(shifted) is not _Shifted:
            raise ValueError("Solution errors need a shifted_cholesky certificate")
        if shifted.coercivity.man <= 0:
            raise ValueError("The defect is not smaller than the shift, so it bounds no error")
        a = trusted._arrays[0]
        n = len(a.rows[0])
        certificates: list[DyadicCertificate | None] = []
        for column in _columns(a, rhs, answer, n, n):
            if column is None:
                certificates.append(None)
                continue
            witness = _Solve.propose(column, shifted)
            # `_recheck` has evaluated the shared part on these bits.
            if not witness.accepts_column(column):
                raise ValueError("The check rejected its own proposal")
            certificates.append(_build(column, witness))
        return tuple(certificates)

    def verify(self, *arrays: object) -> None:
        """Evaluate the check again and compare each array with the bits that it read.

        Pass the arrays in the order of the constructor: the matrix or diagonal, then the
        column of the right-hand side and the column of the answer. A factor is a witness
        and not an input. A changed bit raises a `ValueError`, and so does a zero of the
        other sign.
        """
        trusted = _recheck(self)
        if len(arrays) != len(trusted._arrays):
            raise ValueError(f"Expected {len(trusted._arrays)} arrays, not {len(arrays)}")
        for i, (value, stored) in enumerate(zip(arrays, trusted._arrays, strict=True)):
            if not _identical(_store(value, stored.layout), stored):
                raise ValueError(f"Array {i} differs from the one that this certificate read")

    def replay(self, lean_root: str | Path, *, timeout: float = 120) -> "KernelReplay":
        """Have the Lean kernel evaluate this check on the same bits.

        The proof uses `decide +kernel`, so the kernel itself reduces the check to `true`.
        No compiled code takes part, and an audit rejects every axiom beyond those of
        `lean.check`, including the ones of `native_decide`. `lean_root` is a trusted, built
        Lean project. The method is meant for small instances and raises `Unsupported` above
        256 stored numbers.
        """
        deadline = _deadline(timeout)
        trusted = _recheck(self)
        size = sum(len(row) for s in trusted._arrays for row in s.rows)
        if size > _REPLAY_ENTRIES:
            raise Unsupported(
                f"A kernel replay is limited to {_REPLAY_ENTRIES} stored numbers, not {size}"
            )
        source = _source(trusted)
        environment = _verified_replay(source, lean_root, deadline, lambda pins: pins)
        replay = object.__new__(KernelReplay)
        for name, value in (
            ("kind", trusted.kind),
            ("enclosures", trusted._witness.claims(TcbTier.KERNEL_REPLAYED)),
            ("source", source),
            ("toolchain", environment.toolchain),
            ("mathlib_revision", environment.mathlib_revision),
        ):
            object.__setattr__(replay, name, value)
        return replay


@dataclass(frozen=True, slots=True, eq=False, init=False)
class KernelReplay:
    """One instance of a check that the Lean kernel evaluated.

    `source` is the accepted Lean file. Its theorem `replayed` states `enclosures` for the
    literal bit patterns in the file. Only `DyadicCertificate.replay` creates this record.

    Experimental: the fields may change.
    """

    kind: Kind
    enclosures: tuple[Enclosure, ...]
    source: str = field(repr=False)
    toolchain: str
    mathlib_revision: str

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("Only DyadicCertificate.replay creates a KernelReplay")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("KernelReplay cannot be subclassed")

    def __reduce__(self):
        raise TypeError("Replay the certificate again to obtain kernel evidence")

    @property
    def tcb_tier(self) -> TcbTier:
        return TcbTier.KERNEL_REPLAYED

    @property
    def trusted(self) -> tuple[str, ...]:
        return (
            "The Lean kernel with the axioms propext, Classical.choice and Quot.sound",
            "The built Lean project, and the process that ran it",
            "Python's output of the bit patterns and of the statement",
            "NumPy's view of array memory as bit patterns",
        )


def _columns(
    a: _Stored, rhs: object, answer: object, m: int, n: int
) -> list[tuple[_Stored, ...] | None]:
    """Pair a stored matrix with each column of the right-hand side and the answer."""
    b, y = np.asarray(rhs), np.asarray(answer)
    if (
        b.ndim not in (1, 2)
        or b.ndim != y.ndim
        or (b.shape[0], y.shape[0]) != (m, n)
        or b.shape[1:] != y.shape[1:]
    ):
        raise ValueError(
            f"Expected {m} and {n} rows with equal columns, not {b.shape} and {y.shape}"
        )
    columns: list[tuple[_Stored, ...] | None] = []
    for u, v in zip(b.reshape(m, -1).T, y.reshape(n, -1).T, strict=True):
        pair = _store(u, "vector"), _store(v, "vector")
        if any(s.format != a.format for s in pair):
            raise TypeError("All arrays of a check must have the same dtype")
        columns.append((a, *pair) if all(s.finite() for s in pair) else None)
    return columns


def _accept(arrays: tuple[_Stored, ...], witness: Witness) -> DyadicCertificate:
    """The only way from a witness to a certificate, apart from a shared defect."""
    if not witness.accepts(arrays):
        raise ValueError(f"The {_KINDS[type(witness)]} check rejected this witness")
    return _build(arrays, witness)


def _build(arrays: tuple[_Stored, ...], witness: Witness) -> DyadicCertificate:
    certificate = object.__new__(DyadicCertificate)
    stability = None
    if isinstance(witness, _Shifted):
        stability = StabilityBounds(coercivity=witness.coercivity.fraction)
    for name, value in (
        ("kind", _KINDS[type(witness)]),
        ("enclosures", witness.claims(TcbTier.INDEPENDENTLY_CHECKED)),
        ("stability", stability),
        ("_arrays", arrays),
        ("_witness", witness),
    ):
        object.__setattr__(certificate, name, value)
    return certificate


_WITNESS_TUPLES = (tuple, _Bounds, *_KINDS)


def _fresh(value: object) -> Any:
    """Copy a witness through the constructors, which admit Python integers only."""
    if type(value) is Dyadic:
        return Dyadic(value.man, value.exp)
    if type(value) in _WITNESS_TUPLES:
        parts = tuple(map(_fresh, cast(tuple[object, ...], value)))
        return parts if type(value) is tuple else cast(Any, type(value))(*parts)
    raise TypeError(f"Unexpected {type(value).__name__} in a witness")


_LAYOUTS: dict[type, tuple[tuple[Layout, ...], ...]] = {
    _Residual: (("matrix", "vector", "vector"),),
    _Diagonal: (("vector", "vector", "vector"),),
    _Shifted: (("band",), ("symmetric",)),
    _Solve: (("band", "vector", "vector"), ("symmetric", "vector", "vector")),
}


def _well_formed(witness: Witness, arrays: object) -> bool:
    """Exact types throughout, one format, and as many patterns as each shape says."""
    if type(arrays) is not tuple or any(type(s) is not _Stored for s in arrays):
        return False
    for s in arrays:
        # A subclass could format itself as another name in the Lean source.
        if any(type(x) is not str for x in (s.format, s.layout, s.source)):
            return False
        if s.format not in _FORMATS or type(s.rows) is not tuple or type(s.shape) is not tuple:
            return False
        if any(type(x) is not int for x in s.shape) or (
            len(s.shape) != (1 if s.layout == "vector" else 2)
        ):
            return False
        shape = (1, *s.shape) if s.layout == "vector" else s.shape
        if any(type(r) is not tuple for r in s.rows) or (
            [len(s.rows), *{len(r) for r in s.rows}] != list(shape)
        ):
            return False
        if any(type(x) is not int for r in s.rows for x in r):
            return False
    return (
        len({s.format for s in arrays}) == 1
        and tuple(s.layout for s in arrays) in _LAYOUTS[type(witness)]
    )


def _recheck(certificate: DyadicCertificate) -> DyadicCertificate:
    """Derive a certificate again from its bits and witness, sharing nothing mutable."""
    if type(certificate) is not DyadicCertificate:
        raise TypeError(f"Expected a DyadicCertificate, not {type(certificate).__name__}")
    if type(certificate._witness) not in _KINDS:
        raise TypeError("A certificate without a known witness proves nothing")
    witness = _fresh(certificate._witness)
    if not _well_formed(witness, certificate._arrays):
        raise ValueError("The stored bits of this certificate are malformed")
    trusted = _accept(certificate._arrays, witness)
    for target in fields(DyadicCertificate):
        if target.name.startswith("_"):
            continue
        if not _identical(getattr(certificate, target.name), getattr(trusted, target.name)):
            raise ValueError(f"The {target.name} of this certificate do not follow from its check")
    return trusted


# Lean source of one instance.


def _number(x: Dyadic) -> str:
    return f"⟨{x.man}, {x.exp}⟩"


def _list(items: Iterable[str]) -> str:
    return f"[{', '.join(items)}]"


def _patterns(stored: _Stored) -> str:
    """A function of indices. Band padding and indices outside the lists read as zero."""
    if stored.layout == "vector":
        return f"(fun i => ({_list(map(str, stored.rows[0]))} : List ℕ).getD i 0)"
    rows = _list(_list(map(str, r)) for r in stored.rows)
    return f"(fun i j => (({rows} : List (List ℕ)).getD i []).getD j 0)"


def _vector(values: Iterable[Dyadic]) -> str:
    return f"(fun i => ({_list(map(_number, values))} : List Number).getD i 0)"


def _source(certificate: DyadicCertificate) -> str:
    """State the claims for literal bit patterns and prove them by evaluation.

    After the evaluation the numbers become irreducible. A proof of another statement then
    fails as a mismatch of names and not at a limit of the elaborator.
    """
    arrays, witness = certificate._arrays, certificate._witness
    f = arrays[0].format
    n = len(arrays[0].rows[0])
    names = ("a", "b", "y")
    vector = "ℕ → ℕ"
    lines = [
        f"def {name} : {vector if s.layout == 'vector' else 'ℕ → ℕ → ℕ'} := {_patterns(s)}"
        for name, s in zip(names, arrays, strict=False)
    ]
    system = f"(vector {f} {n} b) (vector {f} {n} y)"
    checks: list[str] = []

    def bounds(w: _Bounds) -> None:
        lines.append(f"def w : Bounds := ⟨{', '.join(map(_number, w))}⟩")

    def shifted(w: _Shifted) -> str:
        rows = _list(_list(map(_number, r)) for r in w.factor)
        lines.append(
            "def l : ℕ → ℕ → Number := "
            f"fun p j => (({rows} : List (List Number)).getD p []).getD j 0"
        )
        lines.append(f"def σ : Number := {_number(w.shift)}")
        lines.append(f"def δ : Number := {_number(w.defect)}")
        checks.append(f"defectCheck {f} {n} {len(w.factor) - 1} a l σ δ")
        return f"band {f} {n} {len(w.factor) - 1} a"

    if isinstance(witness, _Residual):
        m = len(arrays[0].rows)
        low, high = _number(witness.lower), _number(witness.upper)
        lines.append(f"def lo : Number := {low}\ndef hi : Number := {high}")
        checks.append(f"residualCheck {f} {m} {n} a b y lo hi")
        goal = (
            f"‖vector {f} {m} b - op (dense {f} {m} {n} a) (vector {f} {n} y)‖ ∈ "
            "Set.Icc lo.toReal hi.toReal"
        )
        proof = "residual_sound accepted0"
    elif isinstance(witness, _Diagonal):
        bounds(witness.bounds)
        lines.append(f"def lower : ℕ → Number := {_vector(witness.lower)}")
        lines.append(f"def upper : ℕ → Number := {_vector(witness.upper)}")
        checks.append(f"diagonalCheck {f} {n} a b y lower upper w")
        goal = f"Guaranteed (diagonal fun i : Fin {n} => ({f}.value (a i)).toReal) {system} w"
        proof = "diagonal_sound accepted0"
    elif isinstance(witness, _Shifted):
        matrix = shifted(witness)
        factor = f"triangular {n} {len(witness.factor) - 1} fun p j => (l p j).toReal"
        identity = f"(1 : Matrix (Fin {n}) (Fin {n}) ℝ)"
        goal = (
            f"‖op ({matrix} - σ.toReal • {identity} - ({factor}) * ({factor})ᴴ)‖ ≤ δ.toReal ∧\n"
            f"    ∀ z, (σ - δ).toReal * ‖z‖ ^ 2 ≤ RCLike.re (inner ℝ z (op ({matrix}) z))"
        )
        proof = "⟨defect_sound accepted0, defect_coercive accepted0⟩"
    else:
        matrix = shifted(witness.shifted)
        bounds(witness.bounds)
        lines.append(f"def μ : Number := {_number(witness.norm)}")
        checks.append(f"columnCheck {f} {n} {len(witness.shifted.factor) - 1} a b y μ (σ - δ) w")
        goal = f"Guaranteed ({matrix}) {system} w"
        proof = "band_sound accepted0 accepted1"
    lines += [
        f"theorem accepted{i} : {check} = true := by decide +kernel"
        for i, check in enumerate(checks)
    ]
    constants = re.findall(r"^def (\S+) ", "\n".join(lines), re.MULTILINE)
    lines.append(f"attribute [irreducible] {' '.join(constants)}")
    body = "\n".join(lines)
    return (
        checked_imports("ErrorBounds.Dyadic")
        + f"""
namespace Replay
open Structax.ErrorBounds Structax.ErrorBounds.Dyadic Structax.ErrorBounds.Stability Matrix
{body}
theorem replayed :
    {goal} :=
  {proof}
end Replay
"""
        + _audit("Replay.replayed")
        + _CONFIRM
    )
