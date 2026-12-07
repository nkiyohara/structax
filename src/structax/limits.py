"""What a plan may spend."""

from dataclasses import KW_ONLY, dataclass
from fractions import Fraction
from math import isfinite, prod
from numbers import Integral, Real
from typing import Protocol


class CostModel(Protocol):
    """An immutable, hashable target that prices numerical work in seconds."""

    @property
    def name(self) -> str: ...

    def estimate(
        self, flops: int | float, operand_bytes: int, instructions: int
    ) -> float | Fraction:
        """A finite, nonnegative estimate for a fragment's work."""
        ...


@dataclass(frozen=True)
class TargetProfile:
    """An additive execution-time model at the supplied rates.

    Logical bytes count array operands read and written, before fusion or cache reuse.
    Instruction latency is per IR instruction, with region bodies charged per invocation.
    """

    name: str
    _: KW_ONLY
    flops_per_second: float
    bytes_per_second: float
    instruction_seconds: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give the target profile a name")
        for field in ("flops_per_second", "bytes_per_second", "instruction_seconds"):
            rate = getattr(self, field)
            if isinstance(rate, bool) or not isinstance(rate, Real):
                raise ValueError(f"Target {field} must be a finite real number")
            rate = float(rate)
            if not isfinite(rate):
                raise ValueError(f"Target {field} must be a finite real number")
            if field == "instruction_seconds" and rate < 0:
                raise ValueError("Target instruction latency must be nonnegative")
            if field != "instruction_seconds" and rate <= 0:
                raise ValueError("Target throughput and bandwidth must be finite and positive")
            object.__setattr__(self, field, rate)

    def estimate(self, flops: int | float, operand_bytes: int, instructions: int) -> Fraction:
        """Seconds for arithmetic, logical array traffic and instruction latency."""
        return (
            Fraction(flops) / Fraction(self.flops_per_second)
            + Fraction(operand_bytes) / Fraction(self.bytes_per_second)
            + instructions * Fraction(self.instruction_seconds)
        )


@dataclass(frozen=True)
class Limits:
    """The resources a plan may use. A plan that needs more is not a candidate.

    `form` is the largest matrix, in entries, that a plan may form from an operator
    that does not already store one. `None` allows no more than the largest array among
    the inputs, so by default a plan never holds a matrix bigger than one you gave it.

    `memory` and `flops` cap the plan's cost formula evaluated at the input sizes.
    `column_loops` caps matrix-column maps, including derivative maps; zero forbids them.
    `target` ranks plans by estimated time for an explicit, immutable cost model.
    `budget` bounds each planning stage: goals, fusion proposals, extraction assignments
    and candidate policies tried against work limits. Exhaustion raises `SearchBudgetExceeded`.
    """

    form: int | None = None
    memory: int | None = None
    flops: int | None = None
    column_loops: int | None = None
    budget: int = 10_000
    target: CostModel | None = None

    def __post_init__(self):
        for name in ("form", "memory", "flops", "column_loops", "budget"):
            value = getattr(self, name)
            if value is None and name != "budget":
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"Limits.{name} must be a nonnegative integer")
            object.__setattr__(self, name, int(value))

    def form_limit(self, inputs) -> int:
        """The most entries a formed matrix may have: `form` when it is set, otherwise
        the size of the largest of the arrays `inputs`."""
        if self.form is not None:
            return self.form
        return max((prod(map(int, value.shape)) for value in inputs), default=0)
