"""Running a program on a backend."""

from typing import Any

from ..backends import Backend
from .program import Output, Program, Region

Array = Any


def run(program: Program, arrays: tuple[Array, ...], backend: Backend) -> tuple[Any, ...]:
    """The results of `program` for these input arrays.

    Each instruction is handed to the backend operation of its name, in order; a region
    is passed as a function of its parameters. The result is a pure function of
    `arrays` with static control flow, which the backend can compile, batch and
    differentiate.
    """
    values = dict(zip(program.inputs, arrays, strict=True))
    _execute(program.body, values, backend)

    def read(result):
        value = result.value
        actual = tuple(values[v] for v in value) if isinstance(value, tuple) else values[value]
        return Output(
            actual,
            values[result.status],
            tuple((name, values[v]) for name, v in result.diagnostics),
        )

    return tuple(read(result) for result in program.results)


def _execute(body, values, backend):
    def function(region):
        captures = {v: values[v] for v in region.captures}

        def call(*args):
            local = {**captures, **dict(zip(region.params, args, strict=True))}
            _execute(region.body, local, backend)
            values = tuple(local[v] for v in region.results)
            return (values[0] if len(values) == 1 else values), local[region.status]

        return call

    for ins in body:
        operands = tuple(function(v) if isinstance(v, Region) else values[v] for v in ins.inputs)
        result = backend.kernels[ins.op](*operands, **dict(ins.static))
        values.update(zip(ins.outputs, _leaves(result), strict=True))


def _leaves(result):
    if isinstance(result, tuple):
        for part in result:
            yield from _leaves(part)
    else:
        yield result
