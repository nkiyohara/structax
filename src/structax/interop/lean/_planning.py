"""Require an exact forward certificate while selecting an executable plan."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, overload

import numpy as np

from ...api import Library, default_rules
from ...errors import Unsupported
from ...limits import Limits
from ...planner.assemble import Assembled
from ...planner.differentiate import objective, operands
from ...planner.structure import separate_inputs
from ...planner.verification import CheckerUnavailable, VerificationReport, select_verified
from ...queries import Query
from ...result import Result
from ...rules import Rules
from ...rules.library import select
from ._bounds import VerifiedRun
from ._checked import CheckerProtocolError, _CheckedProgram, checked_targets
from ._guarantees import Guarantee


@dataclass(frozen=True, slots=True, repr=False)
class VerifiedPlan:
    """A checked executable and the observations that determined its selection.

    Experimental in v0.4.0: the scope, signature and evidence format may change.

    `outputs` lists the certified roots in query order. `report` describes the
    policies tried, their prices and offline checker time. `rational_entries` counts
    the selected program's solve entries and distinct product witnesses.
    Arbitrary-precision verification is separate from numerical kernel costs.
    """

    _execution: _CheckedProgram = field(repr=False)
    report: VerificationReport

    @property
    def outputs(self) -> tuple[int, ...]:
        return tuple(t.output for t in self._execution.targets)

    @property
    def source(self) -> str:
        return self._execution.source

    @property
    def fingerprint(self) -> str:
        return self._execution.fingerprint

    @property
    def rational_entries(self) -> int:
        return self._execution.rational_entries

    def run(self, query: Query | tuple[Query, ...], /) -> VerifiedRun:
        """Run once, retaining the numerical evidence for every selected output."""
        return self._execution.run(query)

    @overload
    def results(self, query: Query, /) -> Result[np.ndarray]: ...

    @overload
    def results(self, query: tuple[Query, ...], /) -> tuple[Result, ...]: ...

    def results(self, query: Query | tuple[Query, ...], /) -> Result | tuple[Result, ...]:
        """Run the shared program once and validate the selected results."""
        answers = self.run(query).results
        return answers if isinstance(query, tuple) else answers[0]

    @property
    def guarantees(self) -> tuple[Guarantee, ...]:
        return self._execution.guarantees

    def __repr__(self) -> str:
        return f"VerifiedPlan\n{self.explain()}"

    def explain(self) -> str:
        """Show the scope, costs, rejections and conditional optimality claim."""
        return (
            f"Checked forward diagonal outputs {list(self.outputs)}\n"
            "Exact rational checks of solution columns and product witnesses "
            f"on up to {self.rational_entries} entries per call\n"
            + self.report.explain()
            + "\n"
            + self._execution.explain()
        )


def plan(
    query: Query | tuple[Query, ...],
    /,
    *,
    lean_root: str | Path,
    outputs: Iterable[int] | None = None,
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
    """Choose a minimum-cost program satisfying the selected diagonal contracts.

    Supply a single query or a flat tuple. By default all roots must be
    real NumPy diagonal solves with a matrix RHS or main diagonals of products
    of diagonal factors and their inverses. A solve coefficient may be a
    product of plain diagonal factors. Use `outputs` to explicitly require
    proofs for a nonempty subset of the zero-based output indices. Other outputs
    keep their ordinary statuses. All kernels must be supported. Each call
    expands alternatives afresh, ranks feasible final programs and passes
    them to Lean in cost order. A missing proof never enables ordinary execution.

    `optimize="joint"` also prices reverse work. Select bound operands with
    `wrt=(b,)`, or omit `wrt` for all differentiable inputs. When supplying
    experimental `arguments` and `derived` edges explicitly, select argument
    indices instead. The certificate covers the forward result only.

    `max_attempts` includes unsupported translations. The overall `timeout` and
    optional per-candidate `attempt_timeout` are seconds. A timeout on an earlier
    candidate leaves `report.optimal` false. If no candidate passes, inspect the
    `VerificationError` reason and report. Expansion and resource limits keep
    their usual planning errors.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The returned `VerifiedPlan` carries two kinds of evidence: Lean proves before
    execution that the frozen program computes the selected outputs in exact
    arithmetic, and `VerifiedPlan.run` evaluates conditional error bounds on each
    call. Derivatives are not certified.
    """
    chosen, _ = select(library, rules, None, default_rules)
    layout, arrays = separate_inputs(query)
    indices = tuple(t.output for t in checked_targets(layout, outputs))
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

    def verify(assembled: Assembled, remaining: float) -> _CheckedProgram:
        try:
            return _CheckedProgram(
                layout, assembled.program, indices, lean_root=lean_root, timeout=remaining
            )
        except CheckerProtocolError as error:
            raise CheckerUnavailable(str(error)) from error

    checked, report = select_verified(
        layout,
        chosen,
        limits,
        target,
        verify,
        max_attempts=max_attempts,
        timeout=timeout,
        attempt_timeout=attempt_timeout,
    )
    return VerifiedPlan(checked, report)
