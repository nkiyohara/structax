"""Exact values and sums of the binary numbers that an execution read or returned.

The process can run with subnormal numbers flushed to zero, since a library may set that mode
for its own speed. Every floating-point conversion, comparison or product then loses them. So
read the stored words as integers.
"""

from fractions import Fraction

import numpy as np

# The unsigned word of each real dtype and the number of its fraction bits.
_WORDS: dict[np.dtype, tuple[np.dtype, int]] = {
    np.dtype("float32"): (np.dtype("uint32"), 23),
    np.dtype("float64"): (np.dtype("uint64"), 52),
}


def _words(values: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The stored words, the number of fraction bits and the largest exponent field."""
    if values.dtype not in _WORDS:
        raise TypeError(f"Expected float32 or float64 entries, not {values.dtype}")
    word, bits = _WORDS[values.dtype]
    return values.view(word), bits, (1 << (8 * word.itemsize - 1 - bits)) - 1


def finite(values: np.ndarray) -> bool:
    """No entry is NaN or infinite. Both have the largest exponent field."""
    words, bits, top = _words(values)
    mask = words.dtype.type(top << bits)
    return bool(np.all((words & mask) != mask))


def fractions(values: np.ndarray) -> tuple[Fraction, ...]:
    """The exact value of each entry of a vector, subnormal numbers included."""
    words, bits, top = _words(values)
    sign = (top + 1) << bits
    entries = []
    for word in words.tolist():
        exponent = word >> bits & top
        if exponent == top:
            raise ValueError("Expected finite entries. An infinity or NaN has no exact value")
        # A zero field means the smallest exponent without the implicit leading bit.
        magnitude = word & ((1 << bits) - 1) | (1 << bits if exponent else 0)
        shift = max(exponent, 1) - top // 2 - bits
        signed = -magnitude if word & sign else magnitude
        entries.append(Fraction(signed << max(shift, 0), 1 << max(-shift, 0)))
    return tuple(entries)


def pairwise_sum(values: list[Fraction]) -> Fraction:
    """Add in pairs. Unrelated denominators would otherwise accumulate in every step."""
    while len(values) > 1:
        values = [sum(values[i : i + 2], Fraction()) for i in range(0, len(values), 2)]
    return values[0] if values else Fraction()


def squared_norm(values: tuple[Fraction, ...]) -> Fraction:
    return sum((x * x for x in values), Fraction())


# Historical spellings on the adapter's re-export of this module.
_finite = finite
_fractions = fractions
