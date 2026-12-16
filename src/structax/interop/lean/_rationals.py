"""Exact sums over the binary values that an execution read or returned."""

from fractions import Fraction

import numpy as np


def _fractions(values: np.ndarray) -> tuple[Fraction, ...]:
    return tuple(Fraction(float(x)) for x in values)


def _sum(values: list[Fraction]) -> Fraction:
    """Add in pairs. Unrelated denominators would otherwise accumulate in every step."""
    while len(values) > 1:
        values = [sum(values[i : i + 2], Fraction()) for i in range(0, len(values), 2)]
    return values[0] if values else Fraction()


def _squared_norm(values: tuple[Fraction, ...]) -> Fraction:
    return sum((x * x for x in values), Fraction())
