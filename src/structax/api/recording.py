"""Scoped execution inspection and duplicate factorization reports."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from html import escape
from sys import _getframe
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

from ..kernels.cost import Cost
from ..planner import report
from ..properties import Property
from ..rules.forms import dense as dense_form
from ._batch_cost import _batch_cost

if TYPE_CHECKING:
    from .plans import Plan

_inspection: ContextVar["PlanRecording | None"] = ContextVar("structax_inspection", default=None)


def _promises_html(verified, relied_on) -> str:
    rows = []
    for label, pairs in (("Verified", verified), ("Relied on", relied_on)):
        promises = ", ".join(f"{path} {prop.name}" for path, prop in pairs)
        rows.append(f"<dt>{label}</dt><dd>{escape(promises) if promises else 'None'}</dd>")
    entries = "".join(rows)
    return f'<section aria-label="Promises"><strong>Promises</strong><dl>{entries}</dl></section>'


@dataclass(frozen=True)
class RecordedCall:
    """A plan execution and its Python call site, as `filename:line`."""

    location: str
    plan: Plan
    batch_shape: tuple[int, ...] = ()

    @cached_property
    def cost(self) -> Cost:
        """The plan's cost, with shared work charged once."""
        result = self.plan.cost()
        return (
            _batch_cost(result, self.batch_shape, self.plan.backend.name)
            if self.batch_shape
            else result
        )

    @cached_property
    def _promises(self):
        return self.plan.verified, self.plan.relied_on

    @property
    def verified(self) -> tuple[tuple[str, Property], ...]:
        """Promises this plan checks at run time."""
        return self._promises[0]

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """Promises this plan uses without checking them."""
        return self._promises[1]


@dataclass(frozen=True)
class DuplicateFactorization:
    """A repeated form and the locations of the calls that computed it."""

    form: str
    locations: tuple[str, ...]

    @property
    def remedy(self) -> str:
        """Ways to share the factorization."""
        return "Combine in one stx.compute((q1, q2)) or reuse F = stx.factor(K, for_queries=...)."


class PlanRecording:
    """The calls observed by one `stx.api.record_plans()` block, in execution order."""

    def __init__(self):
        self._runs: list[tuple[RecordedCall, tuple[object, ...]]] = []
        self._inputs = {}

    def __repr__(self) -> str:
        calls, duplicates = len(self._runs), len(self.duplicate_factorizations)
        counts = f"{calls} {'call' if calls == 1 else 'calls'}"
        if duplicates:
            counts += f", {duplicates} {'duplicate' if duplicates == 1 else 'duplicates'}"
        return f"PlanRecording({counts})"

    def _identity(self, array):
        if array is None:
            return object()
        address = id(array)
        previous = self._inputs.get(address)
        if previous is not None:
            source, identity = previous
            original = source() if isinstance(source, ReferenceType) else source
            if original is array:
                return identity
        identity = object()
        # Track arrays and tracers weakly. Some inputs, such as NumPy scalars,
        # only support a strong reference, kept until the block ends.
        try:
            source = ref(array)
        except TypeError:
            source = array
        self._inputs[address] = source, identity
        return identity

    def _record(self, planned, arrays, *, batch_shape=()):
        frame = _getframe(1)
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module != "structax" and not module.startswith("structax."):
                break
            frame = frame.f_back
        location = f"{frame.f_code.co_filename}:{frame.f_lineno}" if frame else "<unknown>"
        call = RecordedCall(location, planned, batch_shape)
        self._runs.append((call, tuple(self._identity(array) for array in arrays)))

    @property
    def calls(self) -> tuple[RecordedCall, ...]:
        """Executions, with their call sites, plans, costs and promise reports."""
        return tuple(call for call, _ in self._runs)

    @property
    def plans(self) -> tuple[Plan, ...]:
        """Distinct plans in order of first execution."""
        return tuple(dict.fromkeys(call.plan for call, _ in self._runs))

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """Distinct `(path, property)` pairs used without verification."""
        return tuple(dict.fromkeys(pair for call, _ in self._runs for pair in call.relied_on))

    @property
    def formed_dense_matrix(self) -> bool:
        """Whether any observed plan uses the `materialize_dense` rule."""
        return any(
            rule.name == "materialize_dense" for plan in self.plans for rule in plan.rules_used
        )

    @property
    def warnings(self) -> tuple[str, ...]:
        """Column loops and duplicate factorizations in observed plans."""
        return tuple(
            dict.fromkeys(
                [
                    message
                    for plan in self.plans
                    if hasattr(plan, "_assembled")
                    for message in report.warnings(plan._assembled)
                ]
                + [
                    f"Duplicate {item.form} factorization. {item.remedy}"
                    for item in self.duplicate_factorizations
                ]
            )
        )

    @property
    def duplicate_factorizations(self) -> tuple[DuplicateFactorization, ...]:
        """Repeated forms whose operands share the same input array objects and structure."""
        locations: dict[tuple, list[str]] = {}
        for call, identities in self._runs:
            plan = call.plan
            # Form operands use the assembled program's SSA values. Input slot
            # numbers may differ between two plans for the same operator.
            if not hasattr(plan, "_assembled"):
                continue
            inputs = dict(zip(plan._program.inputs, identities, strict=True))
            seen = set()
            for form, (result, positions) in plan._assembled.forms.items():
                source = form.operators
                if form.shape == dense_form or not all(v in inputs for v in source.values):
                    continue
                if all(plan._program.results[i].value in inputs for i in positions):
                    continue
                operands = tuple(inputs[v] for v in source.values)
                key = form.shape, source.structure, result, operands
                if key not in seen:
                    locations.setdefault(key, []).append(call.location)
                    seen.add(key)
        return tuple(
            DuplicateFactorization(shape.name, tuple(sites))
            for (shape, *_), sites in locations.items()
            if len(sites) > 1
        )

    def __str__(self) -> str:
        calls = self.calls
        lines = [f"Structax inspection ({len(calls)} calls)"]
        for call in calls:
            lines.append(call.location)
            lines.extend(f"  {line}" for line in str(call.cost).splitlines())
            if call.relied_on:
                promises = ", ".join(f"{path} {prop.name}" for path, prop in call.relied_on)
                lines.append(f"  Relied on {promises}")
        for repeat in self.duplicate_factorizations:
            sites = ", ".join(repeat.locations)
            lines.append(f"Duplicate {repeat.form} factorization at {sites}. {repeat.remedy}")
        lines.extend(
            f"Warning: {message}"
            for message in dict.fromkeys(
                message
                for plan in self.plans
                if hasattr(plan, "_assembled")
                for message in report.warnings(plan._assembled)
            )
        )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Show calls, their costs and promises, and repeated factorizations."""
        calls = self.calls
        runs = "".join(
            f"<details><summary><code>{escape(call.location)}</code></summary>"
            f"{call.cost._repr_html_()}{_promises_html(call.verified, call.relied_on)}</details>"
            for call in calls
        )
        repeats = "".join(
            f"<li>{escape(repeat.form)} at {escape(', '.join(repeat.locations))}. "
            f"{escape(repeat.remedy)}</li>"
            for repeat in self.duplicate_factorizations
        )
        duplicates = f"<ul>{repeats}</ul>" if repeats else "<p>None</p>"
        warnings = "".join(
            f"<li>{escape(message)}</li>"
            for message in dict.fromkeys(
                message
                for plan in self.plans
                if hasattr(plan, "_assembled")
                for message in report.warnings(plan._assembled)
            )
        )
        warnings = f"<p>Warnings</p><ul>{warnings}</ul>" if warnings else ""
        return (
            f"<div><strong>Structax inspection ({len(calls)} calls)</strong>{runs}"
            f"<p>Duplicate factorizations</p>{duplicates}{warnings}</div>"
        )


@contextmanager
def record_plans() -> Iterator[PlanRecording]:
    """Record `stx.compute`, `stx.factor` and direct `Plan` executions in an `PlanRecording`.

    Only the innermost active block records a call. Leaving it resumes the outer
    report, even if the inner block raises. Under `jax.jit`, inspection records the
    first Python trace. A warm call to an already compiled function skips Python.

    Examples:
        Three eager calls of the same structure share one plan:

        >>> log_volume = stx.compute(lambda d: stx.logdet(stx.diag(d, stx.positive_definite)))
        >>> with stx.api.record_plans() as recording:
        ...     for scale in (1.0, 2.0, 3.0):
        ...         _ = log_volume(np.full(3, scale))
        >>> print(len(recording.plans), len(recording.calls))
        1 3
    """
    inspection = PlanRecording()
    token = _inspection.set(inspection)
    try:
        yield inspection
    finally:
        _inspection.reset(token)
        inspection._inputs.clear()


__all__ = ["RecordedCall", "PlanRecording", "DuplicateFactorization", "record_plans"]
