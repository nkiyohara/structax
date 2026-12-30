"""Measure a checked product DAG once, retaining rational vectors only until last use."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from math import prod

import numpy as np

from ...certification.rationals import finite as _finite
from ...certification.rationals import fractions as _fractions
from ...ir import Instruction, Program
from ...result import Diagnostics, Result, Status
from ._bounds import ProductBound
from ._product import Step


def steps(roots: Iterable[Step]) -> tuple[Step, ...]:
    """Distinct input and arithmetic witnesses, with shared uses preserved on edges."""
    seen: dict[Step, None] = {}

    def visit(step: Step) -> None:
        if step not in seen:
            for child in step.operands:
                visit(child)
            seen[step] = None

    for root in roots:
        visit(root)
    return tuple(seen)


@dataclass(frozen=True, slots=True)
class _Sample:
    entries: tuple[Fraction, ...]
    bound: ProductBound


def _measure(step: Step, value: np.ndarray, operands: tuple[_Sample, ...]) -> _Sample | None:
    if not _finite(value):
        return None
    entries = _fractions(value)
    bounds = tuple(x.bound for x in operands)
    if step.operation == "input":
        upper = max(map(abs, entries))
        local = error = Fraction()
    elif step.operation == "reciprocal":
        (d,) = operands
        if not all(d.entries):
            return None
        target = tuple(1 / x for x in d.entries)
        upper = max(map(abs, target))
        local = error = max(abs(y - x) for y, x in zip(entries, target, strict=True))
    else:
        a, b = bounds
        left, right = operands
        local = max(
            abs(z - x * y) for z, x, y in zip(entries, left.entries, right.entries, strict=True)
        )
        upper = a.norm_upper * b.norm_upper
        error = local + a.error * b.norm_upper + a.norm_upper * b.error + a.error * b.error
    return _Sample(entries, ProductBound(step.index, step.operation, bounds, upper, local, error))


class Observations:
    """Execution-local snapshots of only the sites bound by the checked terms."""

    def __init__(self, program: Program, inputs: tuple[np.ndarray, ...], roots: tuple[Step, ...]):
        schedule = steps(roots)
        self._inputs = inputs
        self._remaining = Counter(child for s in schedule for child in s.operands)
        self._remaining.update(roots)
        self._samples: dict[Step, _Sample | None] = {}
        self._roots = {s: program.body[s.index].outputs[0] for s in roots}
        self._watch = {
            program.body[s.index].outputs[0]: s for s in schedule if s.operation != "input"
        }
        for step in schedule:
            if step.operation == "input":
                self._samples[step] = _measure(step, inputs[step.index], ())

    def observe(self, ins: Instruction, value: np.ndarray) -> None:
        if not ins.outputs or (step := self._watch.get(ins.outputs[0])) is None:
            return
        operands = []
        for child in step.operands:
            sample = self._samples.get(child)
            if sample is not None:
                operands.append(sample)
            self._remaining[child] -= 1
            if not self._remaining[child]:
                self._samples.pop(child, None)
        self._samples[step] = None
        output = ins.outputs[0]
        if (
            len(operands) == len(step.operands)
            and value.dtype == output.dtype
            and value.shape == tuple(map(int, output.shape))
        ):
            self._samples[step] = _measure(step, value, tuple(operands))

    def _direct_error(
        self, factors: tuple[tuple[int, bool], ...], returned: tuple[Fraction, ...]
    ) -> Fraction:
        """Compare each row with the query. No intermediate result or norm enters."""
        slots = {slot: _fractions(self._inputs[slot]) for slot, _ in factors}
        columns = [
            tuple(1 / x for x in slots[slot]) if inverse else slots[slot]
            for slot, inverse in factors
        ]
        return max(
            abs(y - prod(row, start=Fraction(1)))
            for y, row in zip(returned, zip(*columns, strict=True), strict=True)
        )

    def validate(self, step: Step, record, factors: tuple[tuple[int, bool], ...]):
        """The returned vector must equal the measured root before publishing its bound.

        `factors` lists the input slots and inverse flags of the query in order.
        """
        sample = self._samples.get(step)
        value = record.value.copy()
        status = np.array(record.status, copy=True)
        expected = self._roots[step]
        if (
            status.shape
            or status.dtype != np.dtype("int32")
            or value.shape != tuple(map(int, expected.shape))
            or value.dtype != expected.dtype
        ):
            raise ValueError("Unexpected checked product output type or shape")
        bound = None
        if status == Status.OK:
            if sample is not None and _finite(value) and _fractions(value) == sample.entries:
                # An accepted root has finite inputs and nonzero reciprocals.
                direct = self._direct_error(factors, sample.entries)
                bound = replace(sample.bound, direct_error=direct)
            else:
                status[...] = Status.UNRESOLVED
        if bound is None:
            value.fill(np.nan)
        return Result(value, status, Diagnostics(), _masked=True), (bound,)
