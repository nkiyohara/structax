"""Cost-ordered selection with an explicit obligation on the assembled program."""

from collections.abc import Callable, Hashable, Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real
from time import monotonic
from typing import Any, Literal, TypeVar

from ..backends import by_name
from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..ir import Program, Region, Value
from ..ir.layout import InputLayout
from ..ir.program import instructions
from ..ir.trace import project
from ..kernels.cost import JointCost
from ..limits import Limits
from ..rules import Rules
from .assemble import Assembled
from .differentiate import Objective, joint_cost, joint_score
from .extract import DAGScore, dag_score, exact_number, feasible_candidates
from .goals import GoalGraph
from .report import rules_used
from .search import search

_Evidence = TypeVar("_Evidence")
_Outcome = Literal["accepted", "unsupported", "rejected", "timeout", "unavailable"]
_Number = int | Fraction


class ProofRejected(ValueError):
    """The checker ran and rejected this candidate's proof."""


class CheckerUnavailable(Unsupported):
    """The requested checker cannot run in this environment."""


@dataclass(frozen=True, slots=True)
class VerificationAttempt:
    """One final program, its recurring cost and the outcome of checking it offline.

    Every call pays `forward_flops`. They include `check_flops` for residuals and
    output validation, the same figure as the checks row of `stx.cost`.
    `reused_flops` is the forward work that separate programs for the outputs would
    repeat. `check_seconds` is offline time, paid once and never part of a price.

    `outcome` is `accepted`, `unsupported` when the program has no translation,
    `rejected` when the checker ran and refused the proof, `timeout` when it gave no
    verdict in time, or `unavailable` when it is missing or did not confirm its run.
    """

    rules: tuple[str, ...]
    forward_flops: _Number
    reverse_flops: _Number
    stored_entries: _Number
    instructions: int
    action_calls: _Number | None
    estimated_seconds: Fraction | None
    outcome: _Outcome
    reason: str
    check_seconds: float
    check_flops: _Number
    reused_flops: _Number


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Evidence for a choice over the generated feasible policies, in attempt order.

    Several policies can assemble the same final program. `programs` counts the distinct
    ones among the `priced` policies. Each is attempted at most once, at its lowest price.
    """

    objective: Objective
    feasible: int
    priced: int
    attempts: tuple[VerificationAttempt, ...]
    programs: int

    @property
    def undecided(self) -> tuple[int, ...]:
        """Positions in `attempts` that timed out, each priced no higher than its successors."""
        return tuple(i for i, a in enumerate(self.attempts) if a.outcome == "timeout")

    @property
    def optimal(self) -> bool:
        """A cheaper timeout leaves optimality over the checker-accepted set open."""
        return (
            bool(self.attempts) and self.attempts[-1].outcome == "accepted" and not self.undecided
        )

    @property
    def check_seconds(self) -> float:
        return sum(a.check_seconds for a in self.attempts)

    def explain(self) -> str:
        lines = [
            self.objective.explain(),
            f"Priced {self.priced} of {self.feasible} feasible policies, "
            f"{self.programs} distinct programs",
        ]
        for i, a in enumerate(self.attempts, 1):
            cost = f"{a.forward_flops} forward FLOPs"
            if self.objective.optimize == "joint":
                cost += f" + {a.reverse_flops} reverse FLOPs"
            if a.estimated_seconds is not None:
                cost += f", {float(a.estimated_seconds):.6g} estimated seconds"
            if a.action_calls:
                cost += f", {a.action_calls} action calls"
            labels = ", ".join(a.rules) or "structural"
            lines.append(f"{i}. {labels}   {cost}   {a.outcome} ({a.check_seconds:.3g} s offline)")
            lines.append(
                f"   {a.check_flops} of the forward FLOPs are runtime checks. "
                f"Sharing between outputs saves {a.reused_flops}."
            )
            if a.reason:
                lines.append(f"   {a.reason}")
        if self.optimal:
            lines.append("Minimum cost among generated policies accepted by this checker.")
        else:
            lines.append("Cost optimality unknown.")
            if self.undecided:
                numbers = ", ".join(str(i + 1) for i in self.undecided)
                lines.append(f"No verdict on {numbers}, priced no higher than any later program.")
        return "\n".join(lines)


class VerificationError(PlanningError):
    """No checked result was selected. The report retains every attempted policy."""

    def __init__(self, reason: str, message: str, report: VerificationReport):
        self.reason = reason
        self.report = report
        super().__init__(
            "plan",
            "verification",
            (message,),
            (),
            details={
                "reason": reason,
                "feasible": report.feasible,
                "priced": report.priced,
                "programs": report.programs,
                "attempts": [asdict(a) for a in report.attempts],
            },
        )


@dataclass(frozen=True, slots=True)
class _Policy:
    assembled: Assembled
    score: DAGScore
    joint: JointCost | None

    @property
    def rank(self) -> tuple[Any, ...]:
        return self.score if self.joint is None else (joint_score(self.joint),)

    def record(self, outcome: _Outcome, reason: str, elapsed: float) -> VerificationAttempt:
        primary, forward, stored, size = self.score
        target = self.assembled.graph.limits.cost_model
        seconds = Fraction(primary) if target is not None else None
        if self.joint is not None:
            seconds = self.joint.seconds
        reverse = self.joint.reverse if self.joint is not None else None
        return VerificationAttempt(
            tuple(rule.name for rule in rules_used(self.assembled)),
            forward,
            reverse.flops.value if reverse is not None else 0,
            stored,
            size,
            primary if target is None else None,
            seconds,
            outcome,
            reason,
            elapsed,
            exact_number(sum(ins.work.flops for ins in self.assembled.checks)),
            self._reused(),
        )

    def _reused(self) -> _Number:
        """Work of one program per output, less the program that shares between them."""
        program = self.assembled.program
        answers = program.results[: len(self.assembled.graph.roots)]
        together = project(program, answers).work.flops
        return exact_number(sum((project(program, [r]).work.flops for r in answers), -together))


def _annotations(program: Program) -> Hashable:
    """What a checker can read from an assembled program and a fingerprint leaves out.

    A fingerprint numbers the values and describes each one. It omits the operand that a
    guard remaps, the repetition of a value and the mark of a safety mask. It also cannot
    tell one value from outside the program from another, or see which values an outlined
    body connects. Such values and bodies stay in the key as themselves.
    """
    body = tuple(instructions(program.body))
    declared = list(program.inputs)
    for ins in body:
        declared.extend(v for x in ins.inputs if isinstance(x, Region) for v in x.params)
        declared.extend(ins.outputs)
    places = {v: i for i, v in enumerate(dict.fromkeys(declared))}

    def place(value: Value | None) -> Hashable:
        return None if value is None else places.get(value, value)

    values = tuple((place(v.source), v.repeats, tuple(map(place, v.guards))) for v in places)
    return values, tuple((ins.safety_mask, ins.outlined) for ins in body)


class _Selection:
    """Keep a bounded stable prefix. Local prices cannot bound a shared final DAG."""

    def __init__(self, objective: Objective, timeout: float):
        self.objective = objective
        self.deadline = monotonic() + timeout
        self.feasible = self.priced = 0
        self.attempts: list[VerificationAttempt] = []
        self.programs: set[Hashable] = set()

    def report(self) -> VerificationReport:
        return VerificationReport(
            self.objective, self.feasible, self.priced, tuple(self.attempts), len(self.programs)
        )

    def remaining(self) -> float:
        left = self.deadline - monotonic()
        if left <= 0:
            raise VerificationError("timeout", "verification deadline expired", self.report())
        return left

    def policies(self, graph: GoalGraph) -> Iterator[_Policy]:
        backend = by_name(graph.structure.backend)
        for assembled in feasible_candidates(graph, checkpoint=self.remaining):
            self.feasible += 1
            self.remaining()
            score = dag_score(graph, assembled)
            price = None
            if self.objective.optimize == "joint":
                try:
                    price = joint_cost(assembled, backend, self.objective.selected)
                except SearchBudgetExceeded:
                    raise
                except (Unsupported, PlanningError):
                    continue
            self.priced += 1
            yield _Policy(assembled, score, price)

    def cheapest(
        self, graph: GoalGraph, identify: Callable[[Assembled], Hashable] | None, count: int
    ) -> list[_Policy]:
        """The first policy at the lowest price of each distinct program, in cost order.

        An evicted program is dearer than `count` others, whose prices only fall. It
        returns if a later policy assembles it at a price that still qualifies.
        """
        kept: dict[Hashable, tuple[Any, int, _Policy]] = {}
        for order, policy in enumerate(self.policies(graph)):
            key: Hashable = order
            if identify is not None:
                assembled = policy.assembled
                key = identify(assembled), _annotations(assembled.program)
            self.programs.add(key)
            ranked = policy.rank, order, policy
            if key not in kept or policy.rank < kept[key][0]:
                kept[key] = ranked
            if len(kept) > count:
                del kept[max(kept, key=lambda k: kept[k][:2])]
        return [policy for *_, policy in sorted(kept.values(), key=lambda entry: entry[:2])]

    def attempt(
        self,
        policy: _Policy,
        check: Callable[[Assembled, float], _Evidence],
        attempt_timeout: float,
    ) -> _Evidence | None:
        start = monotonic()
        allowance = min(self.remaining(), attempt_timeout)
        outcome: _Outcome
        evidence = None
        try:
            evidence = check(policy.assembled, allowance)
        except CheckerUnavailable as error:
            outcome, reason = "unavailable", str(error)
        except Unsupported as error:
            outcome, reason = "unsupported", str(error)
        except ProofRejected as error:
            outcome, reason = "rejected", str(error)
        except TimeoutError as error:
            outcome, reason = "timeout", str(error)
        else:
            if evidence is None:
                raise TypeError("A verifier must return evidence or explicitly reject the policy")
            outcome, reason = "accepted", ""
        elapsed = monotonic() - start
        if elapsed > allowance and outcome not in ("unavailable", "timeout"):
            outcome, reason = "timeout", "checker returned after its deadline"
        self.attempts.append(policy.record(outcome, reason, elapsed))
        if outcome == "unavailable":
            raise VerificationError("checker_unavailable", reason, self.report())
        return evidence if outcome == "accepted" else None


def _seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number of seconds")
    return float(value)


def select_verified(
    layout: InputLayout,
    rules: Rules,
    limits: Limits,
    objective: Objective,
    check: Callable[[Assembled, float], _Evidence],
    *,
    max_attempts: int,
    timeout: float,
    attempt_timeout: float | None = None,
    identify: Callable[[Assembled], Hashable] | None = None,
) -> tuple[_Evidence, VerificationReport]:
    """Rank the complete feasible set before spending a bounded verification budget.

    The checker sees the same immutable assembly that was priced. Evidence belongs to
    that specific assembly, so no proof results are reused across calls or programs.
    `identify` returns what the evidence binds. Policies share an attempt if they agree
    on it and on the value metadata that a checker can read, since they would repeat one
    check. Without `identify` every policy has its own attempt.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, Integral) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    timeout = _seconds("timeout", timeout)
    per_check = timeout if attempt_timeout is None else _seconds("attempt_timeout", attempt_timeout)
    engine = _Selection(objective, timeout)
    backend = by_name(layout.backend)
    with rules.bind(backend).use():
        graph = search(
            layout,
            rules,
            limits,
            verify_residuals=True,
            default_dtype=backend.default_dtype,
            alternatives="preserve",
        )
        engine.remaining()
        first = engine.cheapest(graph, identify, int(max_attempts))
        engine.remaining()
        for policy in first:
            evidence = engine.attempt(policy, check, per_check)
            if evidence is not None:
                return evidence, engine.report()
            engine.remaining()
    report = engine.report()
    if not report.priced:
        raise VerificationError(
            "no_joint_policy", "no policy supports the requested reverse work", report
        )
    if any(a.outcome == "timeout" for a in report.attempts):
        raise VerificationError("timeout", "a verification attempt timed out", report)
    if report.programs > len(report.attempts):
        raise VerificationError(
            "attempt_limit", f"verification budget of {max_attempts} attempts exhausted", report
        )
    raise VerificationError(
        "exhausted", "the checker accepted none of the generated policies", report
    )
