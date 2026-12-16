"""One contract for a numerical claim about a quantity, apart from the test it passed.

An `Enclosure` is deterministic. Evidence that holds with some probability needs its
own type, for which the name `ProbabilisticCertificate` is reserved. It must never be
converted to an `Enclosure`.
"""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

from ._guarantees import TcbTier


def _exact(name: str, value: object) -> Fraction:
    """Copy a caller's fraction to Python integers.

    `Fraction` keeps the integer type it was given. A NumPy numerator would wrap around
    in a later product or comparison.
    """
    if not isinstance(value, Fraction):
        raise TypeError(f"{name} must be a Fraction, not {type(value).__name__}")
    return Fraction(int(value.numerator), int(value.denominator))


class Verdict(StrEnum):
    """What an enclosure says about a tolerance. An open question is an answer too."""

    PASS = "pass"
    """The upper bound is within the tolerance."""
    FAIL = "fail"
    """The lower bound exceeds the tolerance, so the quantity does as well."""
    UNRESOLVED = "unresolved"
    """The enclosure admits values on both sides of the tolerance."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Enclosure:
    """What is known about one real quantity of one execution.

    `exact` is the value itself. `lower` and `upper` enclose a value that was not
    computed. All are exact fractions. `threshold` is the limit of a pass or fail
    test and bounds nothing on its own, so at least one of the other three is
    required. `tcb_tier` says how the claim was checked.

    Experimental: the fields may change.
    """

    quantity: str
    tcb_tier: TcbTier
    exact: Fraction | None = None
    lower: Fraction | None = None
    upper: Fraction | None = None
    threshold: Fraction | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tcb_tier, TcbTier):
            raise TypeError(f"tcb_tier must be a TcbTier, not {type(self.tcb_tier).__name__}")
        for name in ("exact", "lower", "upper", "threshold"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _exact(name, value))
        known = [x for x in (self.lower, self.exact, self.upper) if x is not None]
        if not known:
            raise ValueError("A threshold alone does not enclose a quantity")
        if known != sorted(known):
            raise ValueError("Expected lower <= exact <= upper")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("Enclosure cannot be subclassed")

    def decide(self, tolerance: Fraction) -> Verdict:
        """Compare the quantity with a tolerance, in exact arithmetic.

        A missing side never decides. The theorem
        `Structax.ErrorBounds.TwoSided.unresolved_iff` states that an unresolved
        enclosure really contains values that pass and values that fail.
        """
        tolerance = _exact("tolerance", tolerance)
        upper = self.upper if self.exact is None else self.exact
        lower = self.lower if self.exact is None else self.exact
        if upper is not None and upper <= tolerance:
            return Verdict.PASS
        if lower is not None and lower > tolerance:
            return Verdict.FAIL
        return Verdict.UNRESOLVED
