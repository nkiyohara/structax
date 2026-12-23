"""Orthogonal periodic discrete wavelet transforms."""

from dataclasses import dataclass
from typing import ClassVar, Literal

from ... import kernels
from ...backends import arithmetic_dtype, register_kinds
from ...fields import static
from ...operators import DType, Leaf, Operator
from ...operators.helpers import action_input, static_size
from ...properties import Property, unitary

_Family = Literal["haar", "db2", "db4"]

# Daubechies scaling filters in reconstruction order, rounded to binary64.
# https://github.com/PyWavelets/pywt/blob/main/pywt/_extensions/c/wavelets_coeffs.template.h
_LOW_PASS = {
    "haar": (0.7071067811865475244, 0.7071067811865475244),
    "db2": (
        0.4829629131445341434,
        0.8365163037378079056,
        0.2241438680420133810,
        -0.1294095225512603812,
    ),
    "db4": (
        0.2303778133088965009,
        0.7148465705529156471,
        0.6308807679298589079,
        -0.02798376941685985421,
        -0.1870348117190930841,
        0.03084138183556076363,
        0.03288301166688519974,
        -0.01059740178506903210,
    ),
}


def _rotate(x, offset):
    return kernels.concatenate((x[offset:], x[:offset])) if offset else x


@dataclass(frozen=True, repr=False, eq=False)
class Wavelet(Leaf):
    """A multilevel periodic analysis whose adjoint is the synthesis cascade.

    The filter-bank identity is proved in ``Structax.WaveletSketch.wavelet_unitary``.
    """

    _serializable: ClassVar[bool] = True

    n: int = static()
    family: _Family = static()
    levels: int = static()
    scalar_type: DType = static(default="real", kw_only=True)
    properties: frozenset[Property] = static(default=frozenset({unitary}), kw_only=True)

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        x = action_input(self, x)
        low = _LOW_PASS[self.family]
        high = tuple(-tap if k % 2 else tap for k, tap in enumerate(reversed(low)))
        if self.orientation in ("adjoint", "transpose"):
            return self._synthesize(x, low, high)
        if not self.levels:
            return x
        details = []
        for _ in range(self.levels):
            phases = x[::2], x[1::2]
            windows = tuple(_rotate(phases[k % 2], k // 2) for k in range(len(low)))
            x = sum(tap * part for tap, part in zip(low, windows, strict=True))
            details.append(sum(tap * part for tap, part in zip(high, windows, strict=True)))
        return kernels.concatenate((x, *reversed(details)))

    def _synthesize(self, coefficients, low, high):
        width = self.n >> self.levels
        x = coefficients[:width]
        for _ in range(self.levels):
            detail = coefficients[width : 2 * width]
            phases = tuple(
                sum(
                    _rotate(low[k] * x + high[k] * detail, -(k // 2))
                    for k in range(phase, len(low), 2)
                )
                for phase in range(2)
            )
            interleaved = kernels.concatenate(tuple(part[:, None] for part in phases), axis=1)
            width *= 2
            x = kernels.reshape(interleaved, shape=(width, *coefficients.shape[1:]))
        return x


def wavelet(
    n: int,
    *,
    family: _Family = "haar",
    levels: int | None = None,
    dtype: DType | None = None,
) -> Operator:
    """The orthogonal discrete wavelet transform of a periodic signal of length n.

    At each level, output j uses taps on samples 2j + k modulo the current length.
    Coefficients are packed as the coarsest approximation followed by details from
    coarse to fine. The operator is promised `stx.properties.unitary`, so its inverse is its
    adjoint, the synthesis transform.

    Args:
        n: The static signal length, divisible by ``2**levels`` and at least the
            filter length.
        family: ``"haar"``, ``"db2"`` or ``"db4"``, for Haar or Daubechies filters
            with two, four or eight taps.
        levels: The number of cascade levels. The default is the deepest cascade
            whose coarsest length is at least the filter length; Haar also permits
            an explicit final level on a pair. Zero levels give the identity.
        dtype: A floating or complex dtype. By default the transform takes its
            dtype from what it meets.

    Raises:
        ValueError: If the family is unknown or `levels` is too deep for `n`.
    """
    n = static_size(n, "wavelet length")
    if family not in _LOW_PASS:
        raise ValueError("wavelet family must be 'haar', 'db2', or 'db4'")
    length = len(_LOW_PASS[family])
    if n < length:
        raise ValueError(f"wavelet length must be at least the filter length ({length})")
    maximum = 0
    width = n
    while width % 2 == 0 and width // 2 >= length:
        maximum += 1
        width //= 2
    levels = maximum if levels is None else static_size(levels, "wavelet levels")
    if family == "haar" and width == 2:
        maximum += 1
    if levels > maximum:
        raise ValueError(
            f"wavelet levels must be at most {maximum} for length {n} and family {family!r}"
        )
    scalar_type = "real" if dtype is None else arithmetic_dtype(dtype)
    if scalar_type != "real" and scalar_type.kind not in "fc":
        raise TypeError("wavelet dtype must be floating or complex")
    return Wavelet(n, family, levels, scalar_type=scalar_type)


register_kinds()
