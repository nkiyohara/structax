"""Running a program on a backend."""

from functools import lru_cache
from typing import Any

from ..backends import Backend
from .program import Output, Program, Region

Array = Any


def run_batch(program: Program, arrays: tuple[Array, ...], backend: Backend, *, count: int):
    """Execute a NumPy program with native leading-axis kernels where available.

    Every SSA array has one extra leading axis. Regions and unsupported kernels
    use scalar slices, preserving all checks and diagnostics without changing IR.
    Empty batches allocate from IR types and execute no numerical instructions.
    """
    import numpy as np

    def execute(ins):
        if count == 0:
            return tuple(np.empty((0, *map(int, v.shape)), dtype=v.dtype) for v in ins.outputs)
        result = NotImplemented
        if not any(isinstance(v, Region) for v in ins.inputs):
            result = backend.batch_kernel(
                ins.op,
                tuple(values[v] for v in ins.inputs),
                tuple(tuple(map(int, v.shape)) for v in ins.inputs),
                dict(ins.static),
                count,
            )
        if result is not NotImplemented:
            return result
        outputs = []
        for i in range(count):
            local = {
                v: values[v][i]
                for arg in ins.inputs
                for v in (arg.captures if isinstance(arg, Region) else (arg,))
            }
            _execute((ins,), local, backend, ins.outputs)
            outputs.append(tuple(local[v] for v in ins.outputs))
        return tuple(np.stack(parts) for parts in zip(*outputs, strict=True))

    values = dict(zip(program.inputs, arrays, strict=True))
    retained = tuple(
        v
        for result in program.results
        for v in (
            *(result.value if isinstance(result.value, tuple) else (result.value,)),
            result.status,
            *(v for _, v in result.diagnostics),
        )
    )
    with np.errstate(all="ignore"):
        for ins, release in zip(program.body, _last_uses(program.body, retained), strict=True):
            result = execute(ins)
            values.update(zip(ins.outputs, _leaves(result), strict=True))
            del result
            for value in release:
                del values[value]

    def read(result):
        value = result.value
        return Output(
            tuple(values[v] for v in value) if isinstance(value, tuple) else values[value],
            values[result.status],
            tuple((name, values[v]) for name, v in result.diagnostics),
        )

    return tuple(map(read, program.results))


def run(program: Program, arrays: tuple[Array, ...], backend: Backend) -> tuple[Any, ...]:
    """The results of `program` for these input arrays.

    Each instruction is handed to the backend operation of its name, in order; a region
    is passed as a function of its parameters. The result is a pure function of
    `arrays` with static control flow, which the backend can compile, batch and
    differentiate.
    """
    values = dict(zip(program.inputs, arrays, strict=True))
    retained = tuple(
        v
        for result in program.results
        for v in (
            *(result.value if isinstance(result.value, tuple) else (result.value,)),
            result.status,
            *(v for _, v in result.diagnostics),
        )
    )
    _execute(program.body, values, backend, retained)

    def read(result):
        value = result.value
        actual = tuple(values[v] for v in value) if isinstance(value, tuple) else values[value]
        return Output(
            actual,
            values[result.status],
            tuple((name, values[v]) for name, v in result.diagnostics),
        )

    return tuple(read(result) for result in program.results)


def _last_uses(body, retained):
    """Static release schedule, including captures consumed by nested regions."""
    edges = tuple(
        (
            ins.outputs,
            tuple(
                v
                for arg in ins.inputs
                for v in (arg.captures if isinstance(arg, Region) else (arg,))
            ),
        )
        for ins in body
    )
    return _release_schedule(edges, retained)


@lru_cache(maxsize=256)
def _release_schedule(edges, retained):
    keep = frozenset(retained)
    last = {}
    for index, (outputs, dependencies) in enumerate(edges):
        for value in (*outputs, *dependencies):
            if value not in keep:
                last[value] = index
    releases = [[] for _ in edges]
    for value, index in last.items():
        releases[index].append(value)
    return tuple(tuple(values) for values in releases)


def _execute(body, values, backend, retained):
    def function(region):
        captures = {v: values[v] for v in region.captures}

        def call(*args):
            local = {**captures, **dict(zip(region.params, args, strict=True))}
            _execute(region.body, local, backend, (*region.results, region.status))
            values = tuple(local[v] for v in region.results)
            return (values[0] if len(values) == 1 else values), local[region.status]

        def empty_mapped(like):
            def empty(value):
                return backend.kernels["zeros"](
                    like, shape=(0, *map(int, value.shape)), dtype=value.dtype
                )

            results = tuple(map(empty, region.results))
            return (results[0] if len(results) == 1 else results), empty(region.status)

        call.empty_mapped = empty_mapped
        return call

    for ins, release in zip(body, _last_uses(body, retained), strict=True):
        operands = tuple(function(v) if isinstance(v, Region) else values[v] for v in ins.inputs)
        result = backend.kernels[ins.op](*operands, **dict(ins.static))
        values.update(zip(ins.outputs, _leaves(result), strict=True))
        del operands, result
        for value in release:
            del values[value]


def _leaves(result):
    if isinstance(result, tuple):
        for part in result:
            yield from _leaves(part)
    else:
        yield result
