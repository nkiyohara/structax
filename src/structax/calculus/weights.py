"""Structural predicates on scalar coefficients of sums."""

from ..operators import Sum
from ..rules.weights import Weight as Weight


def positive_weights(a: Sum) -> bool:
    """Whether weights are positive literals or carry a checked scalar promise."""
    return all(Weight(w).is_positive for w in a.weights)


def real_weights(a: Sum) -> bool:
    """Whether every weight is real by its dtype."""
    return all(Weight(w).is_real for w in a.weights)
