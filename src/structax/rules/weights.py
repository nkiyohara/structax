"""Structural evidence and checked arithmetic for scalar coefficients."""

from dataclasses import dataclass
from typing import Any

from .. import kernels
from ..ir.trace import checked_input
from ..operators import PositiveScalar
from ..operators.expressions import is_real
from ..operators.helpers import weight_dtype, weight_value


@dataclass(frozen=True, slots=True, eq=False)
class Weight:
    """A view of a coefficient. Only literals and promises supply sign evidence."""

    value: Any

    @property
    def is_real(self) -> bool:
        """Real dtype, even when the surrounding operator is complex."""
        return is_real(weight_dtype(self.value))

    @property
    def is_positive_literal(self) -> bool:
        w = self.value
        return type(w) in (int, float, complex) and w.imag == 0 and 0 < w.real < float("inf")

    @property
    def is_positive(self) -> bool:
        return isinstance(self.value, PositiveScalar) or self.is_positive_literal

    def as_dtype(self, dtype):
        return weight_value(self.value, dtype)

    def split_phase(self, *, finite=None):
        """Return magnitude, phase and nonzero evidence for a resolved coefficient.

        Zero has phase zero for signed determinants. A caller that separately
        rejects nonfinite and zero weights may supply its finiteness check to
        substitute a safe unit before division.
        """
        scale = kernels.abs(self.value)
        valid = scale > 0
        if finite is None:
            divisor = kernels.where(valid, scale, kernels.constant(value=1, dtype=scale.dtype))
            return scale, self.value / divisor, valid
        safe = finite & valid
        phase = checked_input(self.value, safe) / checked_input(scale, safe)
        # A substituted unit must not refute definiteness for an unknown phase.
        return scale, kernels.where(finite, phase, float("nan")), valid
