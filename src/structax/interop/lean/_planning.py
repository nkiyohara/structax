"""Require a checked forward contract while selecting an executable plan."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ...api import Library, default_rules
from ...errors import Unsupported
from ...ir import Program
from ...ir.layout import InputLayout
from ...ir.program import instructions
from ...kernels.library import KernelRef
from ...limits import Limits
from ...planner.assemble import Assembled
from ...planner.differentiate import objective, operands
from ...planner.structure import separate_inputs
from ...planner.verification import CheckerUnavailable, VerificationReport, select_verified
from ...queries import Query
from ...rules import Rules
from ...rules.library import select
from ...serialization.plans import program_fingerprint
from ._checked import CheckerProtocolError, _CheckedExecution, _CheckedProgram, selected_outputs
from ._dispatch import Issued, admit, covering, require_full_checks, requirement
from ._gram import CheckedGramSolve
from ._guarantees import Guarantee
from ._kronecker import CheckedKroneckerAction, CheckedKroneckerSolve
from ._mixed import CheckedMixedPlan
from ._shifted_cholesky import CheckedDefiniteSolve, LargeDefiniteSolve
from ._woodbury import CheckedWoodburyPair, CheckedWoodburySolve

# The contracts a search may require. `lean.check` covers more kinds of query. The
# first entry explains a query that none of them covers.
_SELECTABLE: tuple[type[_CheckedExecution], ...] = (
    _CheckedProgram,
    CheckedWoodburySolve,
    CheckedGramSolve,
    CheckedWoodburyPair,
    CheckedKroneckerAction,
    CheckedKroneckerSolve,
    CheckedMixedPlan,
    CheckedDefiniteSolve,
    LargeDefiniteSolve,
)


def _contract(
    layout: InputLayout, outputs: tuple[int, ...], required: Guarantee
) -> type[_CheckedExecution]:
    """Choose before any program exists, so every candidate faces the same obligation."""
    checker, refusals = covering(_SELECTABLE, layout, outputs, required)
    if checker is not None:
        return checker
    refusal, *others = refusals
    for other, error in zip(_SELECTABLE[1:], others, strict=True):
        refusal.add_note(f"As {other._subject}: {error}")
    raise refusal


def _identity(layout: InputLayout, program: Program) -> Hashable:
    """What a verdict depends on. Programs that agree here would repeat one attempt.

    The fingerprint spells a kernel by name, so an extension's kernel is told apart from
    a core one by its declaration. Metadata that cannot be described is never shared.
    """
    try:
        fingerprint = program_fingerprint(program, layout=layout)
    except Unsupported:
        return object()
    kernels = tuple(
        id(ins.op.spec) if isinstance(ins.op, KernelRef) else None
        for ins in instructions(program.body)
    )
    return fingerprint, kernels


@dataclass(frozen=True, slots=True, repr=False)
class VerifiedPlan(Issued):
    """A checked executable and the observations that determined its selection.

    Experimental: the scope, signature and evidence format may change.

    `outputs` lists the certified roots in query order. `report` describes the
    policies tried, their prices and offline checker time. `rational_entries` counts
    the selected program's solve entries and distinct product witnesses, and is zero
    for a contract of exact agreement alone, which has no error bound to evaluate.
    Arbitrary-precision verification is separate from numerical kernel costs.
    The other members follow `Checked`.
    """

    report: VerificationReport

    def __repr__(self) -> str:
        return f"VerifiedPlan\n{self.explain()}"

    def explain(self) -> str:
        """Show the scope, costs, rejections and conditional optimality claim."""
        lines = [f"Checked forward outputs {list(self.outputs)} as {self._execution._subject}"]
        if self.rational_entries:
            lines.append(
                "Exact rational checks of solution columns and product witnesses "
                f"on up to {self.rational_entries} entries per call"
            )
        return "\n".join((*lines, self.report.explain(), self._execution.explain()))


def plan(
    query: Query | tuple[Query, ...],
    /,
    *,
    lean_root: str | Path,
    checks: Literal["full", "fast"] = "full",
    outputs: Iterable[int] | None = None,
    require: Guarantee | Literal["bound", "exact"] = "bound",
    optimize: Literal["forward", "joint"] = "forward",
    arguments: Iterable[object] | None = None,
    wrt: tuple[object, ...] | None = None,
    derived: Iterable[tuple[object, object]] = (),
    limits: Limits = Limits(),
    rules: Rules | None = None,
    library: Library | None = None,
    max_attempts: int = 16,
    timeout: float = 120,
    attempt_timeout: float | None = None,
) -> VerifiedPlan:
    """Choose a minimum-cost program satisfying a checked contract for the selected outputs.

    Supply a single query or a flat tuple. Six kinds of NumPy query are supported.

    - Real diagonal solves with a matrix RHS and main diagonals of products of diagonal
      factors and their inverses, in any combination. A solve coefficient may be a
      product of plain diagonal factors. These have an error bound.
    - One real solve of a diagonal plus `low_rank(U)` with a matrix RHS. A positive
      diagonal gives an error bound, evaluated against the original system without
      forming `U @ U.T`.
    - One real solve of a diagonal plus a low-rank update with a matrix RHS, or that solve
      with the logdet of the same coefficient, in either order. These have exact
      agreement only, so pass `require="exact"`. One proof covers the whole tuple. A
      candidate whose solve is right and whose logdet is not proved is refused.
    - One product with a two-term Kronecker pencil, or one real solve with a pencil
      whose factors are promised definite and symmetric on each axis. These also have
      exact agreement only.
    - A product `K X` with a Kronecker product of two dense factors, together with the
      solve `(D ⊕ T)⁻¹ K X` for a diagonal `D` and a dense block `T`, in either order. One
      proof covers the register that both share. Each output has an error bound of its own,
      and the bound of the solve needs a diagonally dominant `T`.
    - One real solve with a dense or banded positive definite matrix and a matrix RHS.
      This has an error bound only, and a size limit beyond which it is refused.

    Use `outputs` to explicitly require
    proofs for a nonempty subset of the zero-based output indices. Other outputs
    keep their ordinary statuses. All kernels must be supported. Each call
    expands alternatives afresh, ranks feasible final programs and passes
    them to Lean in cost order. A missing proof never enables ordinary execution.

    Only `checks="full"` is supported. Fast checks raise `Unsupported`.

    `require="bound"` needs a conditional error bound for every requested output.
    `require="exact"` accepts exact agreement alone. A weaker contract is never
    substituted for the requested one, and `guarantees` reports the strongest one proved.

    `optimize="joint"` also prices reverse work. Select bound operands with
    `wrt=(b,)`, or omit `wrt` for all differentiable inputs. When supplying
    experimental `arguments` and `derived` edges explicitly, select argument
    indices instead. The certificate covers the forward result only.

    `max_attempts` counts distinct final programs and includes unsupported
    translations. The overall `timeout` and
    optional per-candidate `attempt_timeout` are seconds. A timeout on an earlier
    candidate leaves `report.optimal` false. If no candidate passes, inspect the
    `VerificationError` reason and report. Expansion and resource limits keep
    their usual planning errors.

    Experimental: the scope, signature and evidence format may change.
    The returned `VerifiedPlan` can carry two kinds of evidence. Before execution, Lean
    proves that the frozen program computes the selected outputs in exact arithmetic,
    and `VerifiedPlan.run` evaluates conditional error bounds on each call for the
    outputs that have one. A dense or banded positive definite solve has only the second
    kind: Lean proves what its runtime checks imply, whatever the program computes.
    `explain` lists the premises that remain, such as exact triangular solves or a
    promise on a whole matrix. Derivatives are not certified.

    Examples:
        A dense positive definite solve supports a bound only. Asking for
        exact agreement fails before the search starts.

        >>> from structax.interop import lean
        >>> a = stx.dense(np.eye(2), stx.positive_definite)
        >>> query = stx.solve(a, np.ones((2, 1)))
        >>> with stx.use_backend("numpy"):
        ...     lean.plan(query, lean_root="lean", require="exact")
        Traceback (most recent call last):
            ...
        structax.errors.Unsupported: ...no proof of exact agreement. Pass require="bound"
    """
    require_full_checks(checks)
    required = requirement(require)
    chosen, _ = select(library, rules, None, default_rules)
    layout, arrays = separate_inputs(query)
    indices = selected_outputs(layout, outputs)
    contract = _contract(layout, indices, required)
    admit(contract, indices, required)
    if any(type(x) is not np.ndarray for x in arrays):
        raise Unsupported("Checked execution requires plain NumPy input arrays")
    if arguments is None:
        if tuple(derived):
            raise ValueError("Supply arguments explicitly when declaring derived inputs")
        target = operands(layout, arrays, optimize, wrt)
    else:
        target = objective(
            layout, arrays, arguments=arguments, derived=derived, optimize=optimize, wrt=wrt
        )

    def verify(assembled: Assembled, remaining: float) -> _CheckedExecution:
        try:
            execution = contract(
                layout, assembled.program, indices, lean_root=lean_root, timeout=remaining
            )
        except CheckerProtocolError as error:
            raise CheckerUnavailable(str(error)) from error
        # Reading the outputs validates the accepted binding, so a check that certified
        # nothing cannot count as evidence.
        if execution.outputs != indices:
            raise ValueError("The checker certified other outputs than the request")
        return execution

    checked, report = select_verified(
        layout,
        chosen,
        limits,
        target,
        verify,
        identify=lambda assembled: _identity(layout, assembled.program),
        max_attempts=max_attempts,
        timeout=timeout,
        attempt_timeout=attempt_timeout,
    )
    return VerifiedPlan(checked, report)
