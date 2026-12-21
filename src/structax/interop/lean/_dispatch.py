"""One entry point that checks an existing plan, whichever checker covers its query."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, overload, runtime_checkable

from ...api import Plan
from ...errors import Unsupported
from ...ir import Program
from ...ir.layout import InputLayout
from ...queries import Query
from ...result import Result
from ._actions import CheckedActions
from ._block import CheckedBlockSolve
from ._bounds import VerifiedRun
from ._checked import _CheckedExecution, _CheckedProgram, checked_slots, selected_outputs
from ._gram import CheckedGramSolve
from ._guarantees import Guarantee, TcbTier
from ._kronecker import CheckedKroneckerAction, CheckedKroneckerSolve
from ._mixed import CheckedMixedPlan
from ._shifted_cholesky import CheckedDefiniteSolve, LargeDefiniteSolve
from ._woodbury import CheckedWoodburyPair, CheckedWoodburySolve

# Only the two solves with a low-rank update overlap. `covering` then decides by the
# request, so the order affects only messages.
_CHECKERS: tuple[type[_CheckedExecution], ...] = (
    _CheckedProgram,
    CheckedActions,
    CheckedWoodburySolve,
    CheckedGramSolve,
    CheckedWoodburyPair,
    CheckedBlockSolve,
    CheckedKroneckerAction,
    CheckedKroneckerSolve,
    CheckedMixedPlan,
    CheckedDefiniteSolve,
    LargeDefiniteSolve,
)


@runtime_checkable
class Checked(Protocol):
    """A frozen program that Lean accepted, and what each call on it can establish.

    `check` and `plan` return this interface. `guarantees` and `bound_available`
    describe every call in advance, one entry per index in `outputs`. They say
    nothing about a particular call. `run(query).bounds` holds what one call
    established and is computed again each time. A failed column has no bound, and a
    `Result` never records that a program was checked.

    Experimental: the members may change.
    """

    __slots__ = ()

    @property
    def outputs(self) -> tuple[int, ...]:
        """The zero-based query indices that were checked, in query order."""
        ...

    @property
    def guarantees(self) -> tuple[Guarantee, ...]:
        """The strongest checked contract for each index in `outputs`."""
        ...

    @property
    def bound_available(self) -> tuple[bool, ...]:
        """Whether a call can establish a bound for each index in `outputs`."""
        ...

    @property
    def rational_entries(self) -> int:
        """Number of entries subject to exact checks per call, zero for exact agreement alone."""
        ...

    @property
    def source(self) -> str:
        """The Lean file that was accepted."""
        ...

    @property
    def fingerprint(self) -> str:
        """The digest that binds the program, kernels, proof and Lean environment."""
        ...

    def program(self) -> Program:
        """A copy of the frozen program that Lean checked and `run` executes."""
        ...

    def run(self, query: Query | tuple[Query, ...], /) -> VerifiedRun:
        """Execute once. Return the results of every query and the bounds of this call."""
        ...

    @overload
    def results(self, query: Query, /) -> Result[Any]: ...

    @overload
    def results(self, query: tuple[Query, ...], /) -> tuple[Result[Any], ...]: ...

    def results(self, query: Query | tuple[Query, ...], /) -> Result[Any] | tuple[Result[Any], ...]:
        """Execute once. Return one result for a query and a tuple for a tuple."""
        answers = self.run(query).results
        return answers if isinstance(query, tuple) else answers[0]

    def explain(self) -> str:
        """The guarantee, trust and unmet premises of each output, and what is not covered."""
        ...

    def save_evidence(self, path: str | Path) -> None:
        """Save the static binding, for comparison through `evidence=` on a fresh check."""
        ...


@dataclass(frozen=True, slots=True, repr=False)
class Issued(Checked):
    """Present any accepted execution through the common interface."""

    _execution: _CheckedExecution = field(repr=False)

    @property
    def outputs(self) -> tuple[int, ...]:
        return self._execution.outputs

    @property
    def guarantees(self) -> tuple[Guarantee, ...]:
        return self._execution.guarantees

    @property
    def bound_available(self) -> tuple[bool, ...]:
        return self._execution.bound_available

    @property
    def rational_entries(self) -> int:
        return self._execution.rational_entries

    @property
    def source(self) -> str:
        return self._execution.source

    @property
    def fingerprint(self) -> str:
        return self._execution.fingerprint

    def program(self) -> Program:
        return self._execution.program()

    def run(self, query: Query | tuple[Query, ...], /) -> VerifiedRun:
        return self._execution.run(query)

    def explain(self) -> str:
        return self._execution.explain()

    def save_evidence(self, path: str | Path) -> None:
        self._execution.save_evidence(path)

    def __repr__(self) -> str:
        return f"Checked\n{self.explain()}"


def require_full_checks(checks: object) -> None:
    if not isinstance(checks, str) or checks not in ("full", "fast"):
        raise ValueError('checks must be "full" or "fast"')
    if checks == "fast":
        raise Unsupported('Checked execution requires checks="full"')


def requirement(require: object) -> Guarantee:
    """Read the request by type first. An equal object, or a subclass of `str`, is no request."""
    if (type(require) is str or isinstance(require, Guarantee)) and require in tuple(Guarantee):
        return Guarantee(require)
    raise ValueError(f'require must be "bound" or "exact", not {require!r}')


def admit(checker: type[_CheckedExecution], outputs: tuple[int, ...], required: Guarantee) -> None:
    """Refuse a weaker or unverified contract before any program is lowered or proved."""
    where = f"Outputs {list(outputs)}"
    if not checker._tier.verified:
        raise Unsupported(
            f"{where} have only {checker._tier} evidence. require={required.value!r} needs "
            f"{TcbTier.INDEPENDENTLY_CHECKED} or {TcbTier.KERNEL_REPLAYED}. "
            f"They form {checker._subject}"
        )
    if required is Guarantee.EXACT and not checker._agreement:
        raise Unsupported(
            f"{where} form {checker._subject}, which has an error bound and no proof of exact "
            'agreement. Pass require="bound"'
        )
    if required is Guarantee.BOUND and checker._guarantee is not Guarantee.BOUND:
        raise Unsupported(
            f"{where} form {checker._subject}, which has a proof of exact agreement and no "
            'error bound. Pass require="exact" to accept the weaker guarantee'
        )


def covering(
    checkers: tuple[type[_CheckedExecution], ...],
    layout: InputLayout,
    outputs: tuple[int, ...],
    required: Guarantee,
) -> tuple[type[_CheckedExecution] | None, tuple[Unsupported, ...]]:
    """Choose by the query and the request, or return the reason of every checker.

    The program is not read. Prefer the contract that was asked for. Without one, return a
    checker that admits the query, and let `admit` compare its contract with the request.
    """
    admitted, refusals = [], []
    for checker in checkers:
        try:
            checker._admits(layout, outputs)
        except Unsupported as error:
            refusals.append(error)
        else:
            admitted.append(checker)
    if not admitted:
        return None, tuple(refusals)
    return next((c for c in admitted if c._guarantee is required), admitted[0]), ()


def _select(
    layout: InputLayout, outputs: tuple[int, ...], required: Guarantee
) -> type[_CheckedExecution]:
    """A program that the chosen checker cannot lower is refused later."""
    checker, refusals = covering(_CHECKERS, layout, outputs, required)
    if checker is not None:
        return checker
    reasons = (f"As {c._subject}: {e}" for c, e in zip(_CHECKERS, refusals, strict=True))
    raise Unsupported("\n".join((f"No checker covers outputs {list(outputs)}.", *reasons)))


def check(
    plan: Plan,
    *,
    lean_root: str | Path,
    checks: Literal["full", "fast"] = "full",
    outputs: Iterable[int] | None = None,
    require: Guarantee | Literal["bound", "exact"] = "bound",
    evidence: str | Path | None = None,
    timeout: float = 120,
) -> Checked:
    """Have Lean check the program of an existing NumPy plan, then run only that program.

    The checker is chosen from the query and `require`. Real diagonal solves and
    products have exact agreement and a conditional error bound. So does one solve of
    a positive diagonal plus `low_rank(U)`, where each successful column gets both sides
    of its errors as a `SolveErrors`. So does a product with a Kronecker product beside a
    solve of that product with a diagonal and a dense block. Its solve has a bound only
    while the dense block is diagonally dominant. Dense actions, a solve with any other
    low-rank update, a low-rank solve with its logdet, a 2 × 2 block solve, and a product
    or definite solve with a two-term Kronecker pencil have exact agreement only. A solve
    with a dense or banded positive definite matrix has an error bound only, up to a fixed
    size. A larger one has no verified evidence and is refused.

    Only `checks="full"` is supported. Fast checks raise `Unsupported`.

    `require="bound"` needs a bound for every requested output and raises
    `Unsupported` before running Lean if any has none. Pass `require="exact"` to
    accept exact agreement instead. Neither accepts unverified evidence. The
    result's `guarantees` always report the strongest contract that was proved.

    `outputs` selects the zero-based query indices that must be covered, all by
    default. Only diagonal solves and products may stand beside unsupported queries.
    Every other checker proves the whole tuple. `lean_root` is a trusted, built Structax Lean
    project and `timeout` is in seconds. `evidence` is a file from `save_evidence`
    that must match the new check.

    A missing checker raises `Unsupported`, a rejected proof `ValueError` and an
    expired deadline `TimeoutError`. No unchecked plan is returned. Every call
    executes the frozen program once. Floating-point rounding inside the
    computation and derivatives are not covered.

    Experimental: the scope, signature and evidence format may change.

    Examples:
        Dense actions support only `require="exact"`. The default request for
        a bound fails before Lean runs.

        >>> from structax.interop import lean
        >>> with stx.use_backend("numpy"):
        ...     plan = stx.plan(stx.apply(stx.dense(np.eye(2)), np.ones(2)))
        >>> lean.check(plan, lean_root="lean")
        Traceback (most recent call last):
            ...
        structax.errors.Unsupported: ...no error bound. Pass require="exact"...
    """
    require_full_checks(checks)
    required = requirement(require)
    layout = plan._layout
    selected = selected_outputs(layout, outputs)
    # Every checker sorts or indexes the slots.
    checked_slots(layout)
    checker = _select(layout, selected, required)
    admit(checker, selected, required)
    if not plan._assembled.graph.verify_residuals:
        raise Unsupported("Checked execution requires runtime checks")
    return Issued(
        checker(
            layout,
            plan._program,
            selected,
            lean_root=lean_root,
            timeout=timeout,
            evidence=evidence,
        )
    )
