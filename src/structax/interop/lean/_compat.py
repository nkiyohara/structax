"""The entry points that predate `lean.check`. Each one calls it for a single kind of query.

They keep their signatures, result shapes and default guarantees. New kinds of query
are added to `lean.check` and get no class here.
"""

from collections.abc import Iterable
from dataclasses import fields
from pathlib import Path
from typing import Any, overload

import numpy as np

from ...api import Plan
from ...queries import Apply, LogDet, Query
from ...result import Result
from . import _actions, _block, _woodbury
from ._checked import _CheckedExecution, _CheckedProgram, selected_outputs
from ._diagonal import solve_slots
from ._dispatch import Issued, check


def _delegate(
    target: _CheckedExecution,
    plan: Plan,
    *,
    lean_root: str | Path,
    timeout: float,
    evidence: str | Path | None,
    outputs: Iterable[int] | None = None,
) -> None:
    """Check through `lean.check`, requiring the target's own guarantee, and take the result."""
    selected = selected_outputs(plan._layout, outputs)
    # A query of another kind gets this class's reason, not another checker.
    target._admits(plan._layout, selected)
    issued = check(
        plan,
        lean_root=lean_root,
        outputs=selected,
        require=target._guarantee,
        evidence=evidence,
        timeout=timeout,
    )
    if not isinstance(issued, Issued) or not isinstance(target, type(issued._execution)):
        raise TypeError("lean.check chose a checker for another kind of query")
    for part in fields(issued._execution):
        object.__setattr__(target, part.name, getattr(issued._execution, part.name))


class CheckedPlan(_CheckedProgram):
    """Verify an existing NumPy plan, including after deserialization.

    Supply a trusted, built Lean project at `lean_root`. Verification must
    finish within `timeout` seconds. Every output requires a conditional
    guarantee unless `outputs` selects a nonempty subset of a flat tuple.
    Admitted operations are real diagonal solves with matrix RHS and main
    diagonals of products of real diagonals and their inverses. The entire
    program must use supported core kernels and retain its runtime checks.
    No alternative plan is considered. Use `run(query)` to recheck the values
    and retrieve a `VerifiedRun` on every execution.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    Construction proves exact agreement of the frozen program with the query. `run`
    adds conditional runtime error bounds for that call. The forward result alone is
    checked.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        outputs: Iterable[int] | None = None,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        _delegate(
            self, plan, lean_root=lean_root, outputs=outputs, timeout=timeout, evidence=evidence
        )

    @overload
    def results(self, query: Query, /) -> Result[np.ndarray]: ...

    @overload
    def results(self, query: tuple[Query, ...], /) -> tuple[Result[Any], ...]: ...

    def results(self, query: Query | tuple[Query, ...], /) -> Result[Any] | tuple[Result[Any], ...]:
        """Run the checked SSA once. Invalid columns return UNRESOLVED and NaN."""
        answers = self.run(query).results
        return answers if isinstance(query, tuple) else answers[0]


class CheckedDiagonalSolve(CheckedPlan):
    """Check and bind a NumPy diagonal solve with a matrix of right-hand sides.

    Pass a forward plan for a plain real diagonal or a product of such
    diagonals and a matching float32 or float64 RHS matrix. Set `lean_root`
    to a trusted Structax Lean project after `lake build`.
    Construction runs Lean with a timeout in seconds. A missing checker or
    unsupported program raises `Unsupported`, a rejected proof raises `ValueError`,
    and a timeout raises `TimeoutError`. No unchecked plan is returned.

    `source` contains the exact equation and conditional error theorem.
    `fingerprint` binds
    it to the program, core kernels and toolchain. Use `results(query)` to run
    new values of the same layout. This path checks each successful column again
    using exact rationals on the returned bits. Use `run(query)` to retain the
    resulting error bounds. It does not certify floating-point
    kernels, diagnostic estimates or derivatives. After loading a saved plan,
    construct a new checked solve.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        solve_slots(plan._layout)
        _delegate(self, plan, lean_root=lean_root, timeout=timeout, evidence=evidence)


class CheckedActions(_actions.CheckedActions):
    """Check and bind a NumPy plan for one dense action or a flat tuple of actions.

    Construct with a trusted built Lean project at `lean_root`. The deadline
    `timeout` is in seconds. The verifier checks all outputs at once. It
    supports products, weighted sums, transposes and conjugates of dense
    matrices with vector or matrix right-hand sides of one common dtype.

    `source` contains the typed query, SSA, output wiring and proof.
    `Structax.IR.sound` proves exact-arithmetic agreement and the response
    to each column's finite-result observation. The translation, observation
    and numerical kernels are trusted. No rounding bound is computed.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        _delegate(self, plan, lean_root=lean_root, timeout=timeout, evidence=evidence)

    def results(self, query: Apply | tuple[Apply, ...], /) -> tuple[Result[Any], ...]:
        """Run the frozen program once. Always return a tuple in query order."""
        return self.run(query).results


class CheckedWoodburySolve(_woodbury.CheckedWoodburySolve):
    """Check the two SSA regions around a pivoted low-rank solve before execution.

    Accept one NumPy solve of (diag(d) + U W) X = B with a matrix RHS and
    real float32 or float64 storage. `Structax.IR.Woodbury.sound` composes
    `Structax.IR.PivotedSolve.solve` with the actual base solves, correction
    and residual action. Exact LU and triangular equations on a passing
    column are premises. No floating-point accuracy bound is inferred.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        _delegate(self, plan, lean_root=lean_root, timeout=timeout, evidence=evidence)

    def results(self, query: Apply, /) -> Result[np.ndarray]:
        """Execute the frozen program once and retain its per-column diagnostics."""
        (answer,) = self.run(query).results
        return answer


class CheckedWoodburyPair(_woodbury.CheckedWoodburyPair):
    """Check a NumPy solve and logdet of the same real low-rank update together.

    The tuple may use either order. A positive diagonal base plus U Uᵀ uses
    Cholesky. A positive-definite promise on the whole sum uses pivoted LU.
    The checked scalar and matrix expressions share one factorization.
    The claims concern exact arithmetic under local kernel equations, with
    no rounding bound or certification of a caller's positivity promise.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        _delegate(self, plan, lean_root=lean_root, timeout=timeout, evidence=evidence)

    def results(
        self, queries: tuple[Apply, LogDet] | tuple[LogDet, Apply], /
    ) -> tuple[Result[Any], Result[Any]]:
        """Run the checked SSA once. Return results and diagnostics in query order."""
        first, second = self.run(queries).results
        return first, second


class CheckedBlockSolve(_block.CheckedBlockSolve):
    """Check a NumPy solve with a 2 × 2 block coefficient eliminated through a Schur complement.

    The plan factors one diagonal block P and the Schur complement S of the
    other. Five substitutions read these two factorizations. Lean checks the
    frozen arithmetic against the original block equation for each returned
    column with `Structax.IR.Block.Lower.sound` or `Structax.IR.Block.Upper.sound`.
    Exact LU factorizations of P and S, a regular factor of P and the triangular
    equations of every substitution on a passing column are premises. The row
    blocks, zero padding and identity enter as start slots. No floating-point
    accuracy bound is inferred.

    Experimental: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        _delegate(self, plan, lean_root=lean_root, timeout=timeout, evidence=evidence)

    def results(self, query: Apply, /) -> Result[np.ndarray]:
        """Execute the frozen program once and retain its per-column diagnostics."""
        (answer,) = self.run(query).results
        return answer
