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


def repeated_fragments(graph):
    """Find unpriced local products of the same SSA inputs in distinct invocations.

    Calls and form requests already have dedicated graph edges. A local
    instruction can also be common after substituting actual arguments.
    """
    if len(graph.roots) < 2 or len({goal for goal, _ in graph.roots}) != 1:
        return False
    owners = {}
    for i, (goal, actuals) in enumerate(graph.roots):
        group = graph.candidates.get(goal, ())
        if len(group) < 2:
            continue
        for candidate in group:
            bound = dict(zip(candidate.params, actuals))
            for ins in candidate.body:
                if ins.op != "matmul" or not all(v in bound for v in ins.inputs):
                    continue
                if any(len(v.shape) != 2 or v.repeats for v in ins.inputs):
                    continue
                key = ins.op, ins.static, tuple(bound[v] for v in ins.inputs)
                if owners.setdefault(key, i) != i:
                    return True
    return False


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
