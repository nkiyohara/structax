"""Describe what a checked execution promises for each selected root."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Guarantee(StrEnum):
    """What was proved: exact agreement of the program, or a bound on successful results.

    A definite dense or banded solve has a bound alone. Every other bound comes with agreement.
    """

    EXACT = "exact"
    BOUND = "bound"


class TcbTier(StrEnum):
    """What must be trusted to accept a claim. A requested guarantee needs a verified tier."""

    DIAGNOSTIC = "Diagnostic"
    """Unverified evidence. It can guide a reader and never satisfies a requirement."""
    INDEPENDENTLY_CHECKED = "IndependentlyChecked"
    """Obligations checked apart from the computation, trusting the runtime checker."""
    KERNEL_REPLAYED = "KernelReplayed"
    """An individual instance evaluated by the Lean kernel. `DyadicCertificate.replay` issues it.
    Compiled code, including `native_decide`, never earns this tier."""

    @property
    def verified(self) -> bool:
        return self is not TcbTier.DIAGNOSTIC


@dataclass(frozen=True, slots=True)
class Claim:
    """One selected root, with the premises that neither Lean nor a runtime test discharges."""

    output: int
    guarantee: Guarantee
    tcb_tier: TcbTier
    fp_profile: str
    assumptions: str
    trust: str
    unmet: tuple[str, ...] = ()


def describe(claims: Iterable[Claim]) -> str:
    claims = tuple(claims)
    lines = ["Output | Guarantee | Assumptions | Trust"]
    for c in claims:
        lines.append(
            f"{c.output} | {c.guarantee} | {c.assumptions} | Python SSA binding, {c.trust}"
        )
    for c in claims:
        lines.append(
            f"Output {c.output}: tier {c.tcb_tier}; floating-point profile {c.fp_profile}; "
            f"unmet premises: {', '.join(c.unmet) or 'none'}"
        )
    lines.append("Not covered: floating-point rounding inside the computation; derivatives")
    return "\n".join(lines)
