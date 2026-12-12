"""Discover repeated storage dependencies before offering paid intermediate forms."""

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class SharedInputs:
    """SSA slots used by more than one root invocation in the same scope."""

    values: frozenset

    def covers(self, source):
        return bool(source) and all(value in self.values for value in source)


def discover(roots):
    """Count a repeated argument once per invocation, never by equal array content."""
    users = Counter()
    for _, args in roots:
        users.update(set(args))
    return SharedInputs(frozenset(value for value, count in users.items() if count > 1))


def _fragments(candidate, actuals, numbers):
    """Value-number local SSA after binding a call to its actual arguments."""
    from ..ir import Value
    from ..ir.program import live

    if not candidate.body:
        return
    output = candidate.result.value
    values = output if isinstance(output, tuple) else (output,)
    arguments = tuple(v for _, args, _, _, times in candidate.holes if times for v in args)
    # Match the work counted by fragment(). Common status checks must not
    # trigger a search through unrelated policies.
    numeric, _ = live(candidate.body, (*values, *arguments), values_only=True)
    priced = {id(ins) for ins in numeric}
    bound = dict(zip(candidate.params, actuals))
    dependent = set(bound)
    for ins in candidate.body:
        # Regions have their own binding scope. Do not equate a captured
        # value or a result of a subgoal with an outer parameter.
        if not all(isinstance(v, Value) and v in bound for v in ins.inputs):
            continue
        operands = tuple(bound[v] for v in ins.inputs)
        key = ins.op, ins.static, operands
        number = numbers.setdefault(key, len(numbers))
        for slot, result in enumerate(ins.outputs):
            bound[result] = number, slot
        if not dependent.isdisjoint(ins.inputs):
            dependent.update(ins.outputs)
            if (
                id(ins) in priced
                and ins.work.flops > 0
                and any(v.dtype != "key" and v.dtype.kind in "iufc" for v in ins.outputs)
            ):
                yield number


def repeated_fragments(graph):
    """Root choices that can share one local expression after binding.

    All users of the same goal must agree on a producer. Multiple shared
    steps of one expression often have the same producers, so each distinct
    restriction is considered once. Unconditional sharing needs no search.
    """
    if len(graph.roots) < 2:
        return ()
    numbers = {}
    owners = {}
    for goal, actuals in graph.roots:
        choices = {}
        for index, candidate in enumerate(graph.candidates.get(goal, ())):
            for number in _fragments(candidate, actuals, numbers):
                choices.setdefault(number, set()).add(index)
        for number, indices in choices.items():
            owners.setdefault(number, []).append((goal, indices))

    proposals = {}
    for users in owners.values():
        if len(users) < 2:
            continue
        allowed = {}
        for goal, indices in users:
            if len(indices) < len(graph.candidates[goal]):
                allowed[goal] = allowed[goal] & indices if goal in allowed else indices
        if not allowed or not all(allowed.values()):
            continue
        key = tuple((goal, tuple(sorted(indices))) for goal, indices in allowed.items())
        if key not in proposals:
            proposals[key] = {
                goal: tuple(graph.candidates[goal][i] for i in indices) for goal, indices in key
            }
    return tuple(proposals.values())


@dataclass(frozen=True)
class Use:
    """Stable SSA positions for local checks and their direct prerequisites."""

    index: int
    operation: str
    reads: tuple[int, ...]
    writes: tuple[int, ...]
    references: tuple[int, ...]
    check: bool


def uses(assembled):
    """Number inputs first and instructions in program order, including region captures."""
    from ..ir import Region

    program = assembled.program
    slots = {v: i for i, v in enumerate(program.inputs)}
    checks = {id(ins) for ins in assembled.checks}
    counts = Counter(v for result in program.results for v in result.leaves())
    records = []
    for index, instruction in enumerate(program.body):
        args = tuple(
            v for x in instruction.inputs for v in (x.captures if isinstance(x, Region) else (x,))
        )
        counts.update(args)
        for value in instruction.outputs:
            slots[value] = len(slots)
        records.append((index, instruction, tuple(slots[v] for v in args)))
    return tuple(
        Use(
            i,
            str(ins.op),
            args,
            tuple(slots[v] for v in ins.outputs),
            tuple(counts[v] for v in ins.outputs),
            id(ins) in checks,
        )
        for i, ins, args in records
    )
