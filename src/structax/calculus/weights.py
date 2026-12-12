"""Structural predicates on scalar coefficients."""

from ..backends import canonical_dtype
from ..operators import PositiveScalar, Sum
from ..rules.core import infer as infer


def positive_weights(a: Sum) -> bool:
    """Whether weights are positive literals or carry a checked scalar promise."""
    return all(
        isinstance(w, PositiveScalar)
        or (type(w) in (int, float, complex) and w.imag == 0 and 0 < w.real < float("inf"))
        for w in a.weights
    )


def real_weights(a: Sum) -> bool:
    """Whether every weight is real by its dtype."""
    return all(
        canonical_dtype(w if hasattr(w, "dtype") else type(w)).kind != "c" for w in a.weights
    )
