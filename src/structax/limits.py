"""What a plan may spend."""

from dataclasses import KW_ONLY, dataclass, fields, replace
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ExecutionCost:
    """Concrete work of an instruction fragment, before hardware pricing."""

    flops: int | float
    operand_bytes: int
    instructions: int
    depth: float = 0
    kernel_flops: tuple[tuple[str, float], ...] = ()


class CostModel(Protocol):
    """An immutable, hashable target that prices numerical work in seconds."""

    @property
    def name(self) -> str: ...

    def price(self, cost: ExecutionCost) -> float | Fraction:
        """A finite, nonnegative estimate for a fragment's work."""
        ...


def price_cost(target: CostModel, cost: ExecutionCost) -> Fraction:
    """Validate prices before they can affect search, contraction or preconditioning."""
    value = target.price(cost)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("A target must estimate finite, nonnegative seconds")
    try:
        seconds = Fraction(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("A target must estimate finite, nonnegative seconds") from error
    if seconds < 0:
        raise ValueError("A target must estimate finite, nonnegative seconds")
    return seconds


@dataclass(frozen=True)
class HardwareProfile:
    """An additive execution-time model at the supplied rates.

    Logical bytes count array operands read and written, before fusion or cache reuse.
    Instruction latency is per IR instruction, with region bodies charged per invocation.
    """

    name: str
    _: KW_ONLY
    flops_per_second: float
    bytes_per_second: float
    instruction_seconds: float = 0.0
    depth_seconds: float = 0.0
    kernel_rates: tuple[tuple[str, float], ...] = ()
    device: str | None = None
    dtype: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give the hardware profile a name")
        for field in (
            "flops_per_second",
            "bytes_per_second",
            "instruction_seconds",
            "depth_seconds",
        ):
            rate = getattr(self, field)
            if isinstance(rate, bool) or not isinstance(rate, Real):
                raise ValueError(f"Target {field} must be a finite real number")
            rate = float(rate)
            if not isfinite(rate):
                raise ValueError(f"Target {field} must be a finite real number")
            if field.endswith("seconds") and rate < 0:
                raise ValueError("Target instruction latency must be nonnegative")
            if not field.endswith("seconds") and rate <= 0:
                raise ValueError("Target throughput and bandwidth must be finite and positive")
            object.__setattr__(self, field, rate)

        rates = {}
        for category, rate in self.kernel_rates:
            if not isinstance(category, str) or not category or category in rates:
                raise ValueError("Kernel classes must have distinct nonempty names")
            if (
                isinstance(rate, bool)
                or not isinstance(rate, Real)
                or not isfinite(rate)
                or rate <= 0
            ):
                raise ValueError("Kernel throughput must be finite and positive")
            rates[category] = float(rate)
        object.__setattr__(self, "kernel_rates", tuple(sorted(rates.items())))
        for field in ("device", "dtype"):
            value = getattr(self, field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"Target {field} must be a string")

    def price(self, cost: ExecutionCost) -> Fraction:
        """Add class arithmetic, logical traffic, dispatch and sequential-step latency.

        Missing classes use ``flops_per_second``. Rates use the same scalar
        multiply-add convention as kernel declarations, not hardware peak FLOP/s.
        """
        rates = dict(self.kernel_rates)
        classified = sum(amount for _, amount in cost.kernel_flops)
        arithmetic = Fraction(cost.flops - classified) / Fraction(self.flops_per_second)
        arithmetic += sum(
            Fraction(amount) / Fraction(rates.get(category, self.flops_per_second))
            for category, amount in cost.kernel_flops
        )
        return (
            arithmetic
            + Fraction(cost.operand_bytes) / Fraction(self.bytes_per_second)
            + cost.instructions * Fraction(self.instruction_seconds)
            + Fraction(cost.depth) * Fraction(self.depth_seconds)
        )


STABILITY_TIERS = ("any", "unsquared")
"""Numerical stability tiers, from the most permissive. See `Limits.stability`."""


@dataclass(frozen=True, kw_only=True)
class Limits:
    """The resources a plan may use. A plan that needs more is not a candidate.

    The default `Limits()` already keeps every plan from forming a matrix larger than
    its inputs. For `diag(d) + low_rank(U)` of order 10⁶, a query that would need the
    10¹² dense entries fails to plan with a `PlanningError` that names the limit,
    instead of running out of memory. Tighten a limit to rule out more plans; loosen
    one to allow them.

    `max_dense_entries` bounds the number of entries a plan may materialize from an operator
    that does not already store one. `None` allows no more entries than the largest
    input array or the longest vector dimension of the queried operators. A requested
    tensor contraction or dense readout of a tensor expression also allows space for
    its output. An explicit limit takes precedence.

    `max_stored_entries` and `max_flops` cap the plan's cost formula evaluated at the input sizes.
    Stored entries include the index tables and workspace of a sparse level schedule.
    `max_column_loops` caps matrix-column maps, including derivative maps; zero forbids them.
    `working_dtype` elevates intermediate precision without truncating wider inputs.
    Query values and input derivatives retain their original dtypes. Supported targets
    are float16, float32, float64, complex64 and complex128. JAX requires
    `jax_enable_x64` for float64 or complex128 working precision.
    `cost_model` ranks plans by estimated time for an explicit, immutable cost model.
    `search_budget` bounds operator saturation, goal expansion, fusion proposals, extraction
    assignments and candidate policies tried against work limits. Exhaustion raises
    `SearchBudgetExceeded`.
    `stability` is an opt-in numerical tier from `STABILITY_TIERS`. The default `"any"`
    admits every route. `"unsquared"` refuses rules declared with `squares_condition`,
    such as normal equations, whose forward error grows with κ(A)² rather than κ(A).
    A tier selects among admissible routes. It never adjusts their estimated cost.

    Examples:
        The Woodbury solve of ``I + u uᵀ`` forms only a 1 × 1 matrix, so it plans
        under a limit of one formed entry, and the dense readout of the 3 × 3 sum
        does not:

        >>> K = stx.diag(np.ones(3), stx.positive_definite) + stx.low_rank(np.ones((3, 1)))
        >>> small = stx.Limits(max_dense_entries=1)
        >>> print(stx.compute(stx.solve(K, np.ones(3)), limits=small))
        [0.25 0.25 0.25]
        >>> stx.to_dense(K, limits=small)
        Traceback (most recent call last):
        ...
        structax.errors.PlanningError: cannot answer  dense_entries(K)
          at       K
          missing  dense_entries_from_dense: forming the matrix needs 9 entries; ...
          options  limits=stx.Limits(max_dense_entries=9)
    """

    max_dense_entries: int | None = None
    max_stored_entries: int | None = None
    max_flops: int | None = None
    max_column_loops: int | None = None
    search_budget: int = 10_000
    cost_model: CostModel | None = None
    working_dtype: str | np.dtype | type | None = None
    stability: str = "any"

    def __repr__(self):
        options = (
            f"{f.name}={getattr(self, f.name)!r}"
            for f in fields(self)
            if getattr(self, f.name) != f.default
        )
        return f"Limits({', '.join(options)})"

    def __post_init__(self):
        if self.cost_model is not None:
            if not isinstance(getattr(self.cost_model, "name", None), str) or not callable(
                getattr(self.cost_model, "price", None)
            ):
                raise TypeError("Limits.cost_model needs a hashable model with name and price()")
            try:
                hash(self.cost_model)
            except TypeError:
                raise TypeError("Limits.cost_model must be hashable") from None
        if self.working_dtype is not None:
            try:
                dtype = np.dtype(self.working_dtype)
            except (TypeError, ValueError):
                raise ValueError(
                    "Limits.working_dtype must be a supported floating or complex dtype"
                ) from None
            if dtype.name not in ("float16", "float32", "float64", "complex64", "complex128"):
                raise ValueError(
                    "Limits.working_dtype must be a supported floating or complex dtype"
                )
            object.__setattr__(self, "working_dtype", dtype.name)
        if not isinstance(self.stability, str) or self.stability not in STABILITY_TIERS:
            raise ValueError(f"Limits.stability must be one of {STABILITY_TIERS}")
        for name in (
            "max_dense_entries",
            "max_stored_entries",
            "max_flops",
            "max_column_loops",
            "search_budget",
        ):
            value = getattr(self, name)
            if value is None and name != "search_budget":
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"Limits.{name} must be a nonnegative integer")
            object.__setattr__(self, name, int(value))

    def admits(self, rule) -> bool:
        """Whether the stability tier admits this rule. Saturation and search both
        ask before applying it, so a refused rule never shadows a permitted path."""
        return self.stability != "unsquared" or not getattr(rule, "squares_condition", False)

    def dense_entry_limit(self, inputs, *, dimension=0) -> int:
        """The most entries a formed matrix may have: `max_dense_entries` when it is set, otherwise
        the largest input array or queried vector dimension."""
        if self.max_dense_entries is not None:
            return self.max_dense_entries
        limit = int(dimension)
        for value in inputs:
            entries = 1
            for size in value.shape:
                entries *= int(size)
            if entries > limit:
                limit = entries
        return limit

    def _with_formation_budget(self, inputs, *, dimension):
        """Keep the normal formation budget when a caller requests entries internally."""
        if self.max_dense_entries is not None:
            return self
        return replace(self, max_dense_entries=self.dense_entry_limit(inputs, dimension=dimension))


def strict_bool(value, name="verify_residuals") -> bool:
    """Normalize a static policy switch without accepting truthy data."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool")
    return bool(value)
