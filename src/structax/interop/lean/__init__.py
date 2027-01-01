"""Lean 4 evidence for a frozen forward program.

Ordinary planning and execution do not use Lean. `check` verifies an existing
plan and `plan` selects one under the requested guarantee.

1. Exact agreement. With `require="exact"`, Lean proves before execution that the program
   computes each requested output in exact arithmetic under the stated premises.
   Later calls run that frozen program.
2. Conditional runtime error bounds. For diagonal solves and products, for a solve of a
   positive diagonal plus `low_rank(U)`, and for a tensor contraction with a structured
   solve of it, `Checked.run` evaluates, in exact rational arithmetic on the inputs and
   outputs of one call, the premises of an implication that Lean proved before execution.
   It returns a bound for each successful column or product of that call. A solve with a
   dense or banded positive definite matrix has such a bound too, in integer arithmetic
   and without exact agreement.

`check` and `plan` require a bound unless the caller passes `require="exact"`.
`Checked.guarantees` says what a checked program can establish, and `VerifiedRun.bounds`
what one call did. Neither contract proves floating-point rounding or derivatives.

`Budget` derives norm, stability and error evidence for composite matrices from the
evidence of their parts, and encloses the errors of a returned solution from both sides.
It evaluates theorems of the Lean library on arrays. A budget that you build binds no program
and satisfies no request of `check` or `plan`.

`DyadicCertificate` checks bounds on residuals, solution errors and the smallest eigenvalue
in integer arithmetic on the bits of stored arrays. Lean proves the check sound. For a small
instance `DyadicCertificate.replay` has the Lean kernel evaluate it again, which gives a
`KernelReplay`. One that you build binds no program either.

`check`, `plan`, `Checked`, `VerifiedPlan`, `Enclosure`, `Budget`, `Dyadic`, `DyadicCertificate`,
`KernelReplay`, the typed SSA they check and the `structax.lean.evidence` record format
are experimental. Their scope, signatures and formats may change.
"""

from ...certification import budgets, enclosures, rationals
from ...certification.budgets import Budget, NormBounds, SolveErrors, StabilityBounds
from ...certification.dyadic import Dyadic
from ...certification.enclosures import Enclosure, Verdict
from ...certification.guarantees import Guarantee, TcbTier
from ...planner.verification import VerificationAttempt, VerificationError, VerificationReport
from ._bounds import ColumnBounds, ProductBound, VerifiedRun
from ._citations import _DEFINITIONAL as _DEFINITIONAL
from ._citations import Obligation
from ._citations import _numerical as _numerical
from ._dispatch import Checked, check
from ._dyadic import DyadicCertificate, KernelReplay
from ._index import theorems
from ._planning import VerifiedPlan, plan

# Compatibility for readers of the original arithmetic modules.
_budgets, _enclosures, _rationals = budgets, enclosures, rationals


# Direct imports checked in Lean alongside the Structax theorems in the axiom audit.
_MATHLIB_THEOREMS = frozenset(
    {
        "Matrix.dotProduct_mulVec",
        "Matrix.diag_apply",
        "Matrix.hadamard_apply",
        "Matrix.kronecker_apply",
        "Matrix.blockDiagonal'_apply",
        "Matrix.mul_apply",
        "Matrix.mulVec_single_one",
        "Matrix.posDef_iff_dotProduct_mulVec",
        "Matrix.blockDiagonal_apply",
        "Matrix.IsHermitian.hadamard",
        "Matrix.inv_kronecker",
        "add_smul",
    }
)


__all__ = [
    "Budget",
    "Checked",
    "ColumnBounds",
    "ProductBound",
    "Dyadic",
    "DyadicCertificate",
    "Enclosure",
    "Guarantee",
    "KernelReplay",
    "NormBounds",
    "Obligation",
    "SolveErrors",
    "StabilityBounds",
    "TcbTier",
    "Verdict",
    "VerificationAttempt",
    "VerificationError",
    "VerificationReport",
    "VerifiedPlan",
    "VerifiedRun",
    "check",
    "plan",
    "theorems",
]
