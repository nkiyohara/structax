"""One contract for a numerical claim about a quantity, apart from the test it passed.

An `Enclosure` is deterministic. Evidence that holds with some probability needs its
own type, for which the name `ProbabilisticCertificate` is reserved. It must never be
converted to an `Enclosure`.
"""

from dataclasses import dataclass
from fractions import Fraction

from ._guarantees import TcbTier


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
            if value is not None and not isinstance(value, Fraction):
                raise TypeError(f"{name} must be a Fraction, not {type(value).__name__}")
        known = [x for x in (self.lower, self.exact, self.upper) if x is not None]
        if not known:
            raise ValueError("A threshold alone does not enclose a quantity")
        if known != sorted(known):
            raise ValueError("Expected lower <= exact <= upper")
