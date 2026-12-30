"""Bound the errors of a solve with a positive diagonal plus a Gram, D + U Uᵀ.

The exact agreement of the program is proved as for any low-rank update. Its premises, exact
factorizations and substitutions, hold for no floating-point run. The bound needs none of
them. D ≽ α I gives D + U Uᵀ ≽ α I, and the residual of the original system is evaluated in
exact arithmetic on the returned bits. It is never the residual of the small core system.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np

from ...backends import by_name
from ...certification.budgets import Budget, SolveErrors
from ...certification.enclosures import Verdict
from ...certification.guarantees import Guarantee
from ...certification.rationals import finite as _finite
from ...certification.rationals import fractions as _fractions
from ...checks import solve_tolerance
from ...errors import Unsupported
from ...ir import Program, run
from ...ir.layout import InputLayout
from ...operators import Dense, Product
from ...queries import Apply
from ._bounds import VerifiedRun, publish
from ._checked import _CheckedExecution, _ir_contract
from ._woodbury import _ALLOWED, _SOLVE_AGREEMENT, _source, _system

_CERTIFICATE = "ErrorBounds.WoodburyCertificate"


def _transposed(factor: Dense) -> bool:
    # The admitted field is real, so an adjoint is a transpose.
    return factor.orientation in ("transpose", "adjoint")


def _factor(layout: InputLayout) -> Dense:
    """The factor U of a query with the coefficient D + U Uᵀ. No array value is compared."""
    _system(layout, joint=False)
    (update,) = (a for a in layout.tree.operator.operand.terms if type(a) is Product)
    left, right = update.factors
    if (
        isinstance(left, Dense)
        and isinstance(right, Dense)
        and left.matrix == right.matrix
        and _transposed(left) != _transposed(right)
    ):
        return left
    raise Unsupported(
        "Expected the update U @ U.T of one input U, as low_rank(U) gives. "
        "A general update has no coercivity to carry over"
    )


def _bounded(layout: InputLayout) -> tuple[str, str]:
    """State the bound for the query of this program, and what a consumer requires of it."""
    # One factor is the transpose of the other. The first is plain if U is.
    side = "inr" if _transposed(_factor(layout)) else "inl"
    n, m = layout.tree.vector.shape
    opened = "open Structax.ErrorBounds Structax.ErrorBounds.WoodburyCertificate in"
    given = f"""(ρ : Env (Val ℝ) inputs) (j : Fin {m}) (y : EuclideanSpace ℝ (Fin {n}))
    (e : Evidence (Woodbury.diagonal query ρ) (query.left.eval ρ) (rhsColumn query ρ j) y) :"""
    theorem = f"""
{opened}
theorem bounded {given}
    e.Certifies (Stability.op (Woodbury.coefficient query ρ)) :=
  of_query query (.{side} rfl) ρ j y e
"""
    required = f"""
{opened}
example {given}
    (∃! x, Stability.op (Woodbury.coefficient query ρ) x = rhsColumn query ρ j) ∧
    (∀ x, Stability.op (Woodbury.coefficient query ρ) x = rhsColumn query ρ j →
      e.residual.1 / (e.diagonal + e.factor * e.factor) ≤ ‖y - x‖ ∧
      ‖y - x‖ ≤ 1 / e.coercivity * e.residual.2) ∧
    (0 < e.coercivity * e.answer.1 + e.rhs.1 →
      TwoSided.backwardError (Stability.op (Woodbury.coefficient query ρ)) (rhsColumn query ρ j) y ∈
        Set.Icc (e.residual.1 / ((e.diagonal + e.factor * e.factor) * e.answer.2 + e.rhs.2))
          (e.residual.2 / (e.coercivity * e.answer.1 + e.rhs.1))) :=
  bounded ρ j y e
"""
    return theorem, required


def _certify_columns(
    d: np.ndarray, u: np.ndarray, b: np.ndarray, value: np.ndarray
) -> tuple[SolveErrors | None, ...]:
    """Evaluate the premises on the original arrays and returned bits, one column at a time.

    A column has no evidence if a number is not finite, if D is not positive or if the
    backward error certainly exceeds the tolerance of the status check.
    """
    missing = (None,) * b.shape[1]
    if not _finite(d) or not _finite(u) or min(_fractions(d)) <= 0:
        return missing
    budget = Budget.diagonal(d).low_rank(Budget.dense(u))
    tolerance = Fraction(solve_tolerance(len(d), b.dtype))
    return tuple(
        None
        if errors is None
        or errors.forward.upper is None
        or errors.backward.decide(tolerance) is Verdict.FAIL
        else errors
        for errors in budget.solve_errors((d, u), b, value)
    )


class CheckedGramSolve(_CheckedExecution):
    """Prove the program of `CheckedWoodburySolve` and bound the errors of each call.

    `Structax.ErrorBounds.WoodburyCertificate.of_query` states what the runtime evidence
    of one column implies for the original system.
    """

    __slots__ = ()
    _primitives = _ALLOWED
    _subject = "a positive diagonal plus Gram solve"
    _guarantee = Guarantee.BOUND

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        _factor(layout)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        return (
            "positive diagonal and passing column checks",
            "NumPy observations and exact rational checks",
            (
                "exact LU of the small system (exact agreement only)",
                "exact triangular solves (exact agreement only)",
            ),
        )

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(layout, program, outputs, timeout)
        theorem, required = _bounded(self._layout)
        source = _source(self._layout, self._program, also=(_CERTIFICATE,)) + theorem
        contract = _ir_contract(source, _SOLVE_AGREEMENT + required, "bounded")
        self._certify(contract, lean_root, deadline, evidence)

    @property
    def rational_entries(self) -> int:
        """Entries of the returned solution, each checked against the original system."""
        n, m = self._layout.tree.vector.shape
        return n * m

    def run(self, query: Apply, /) -> VerifiedRun:
        """Execute once and enclose both errors of each successful column."""
        inputs = self._inputs(query)
        # A kernel must not be able to change what its answer is compared with.
        original = tuple(x.copy() for x in inputs)
        system, factor = _system(self._layout, joint=False), _factor(self._layout)
        d, b = original[system.diagonal.index], original[system.rhs.index]
        u = original[factor.matrix.index]
        records = run(self._program, inputs, by_name("numpy"))
        self._require_outputs(records)
        answer, bounds = publish(
            records[0],
            b.shape,
            b.dtype,
            lambda value: _certify_columns(d, u.T if _transposed(factor) else u, b, value),
        )
        return VerifiedRun((answer,), (bounds,), self.fingerprint)
