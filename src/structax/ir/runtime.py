"""Running a program on a backend."""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..backends import Backend, snapshot
from ..errors import Unsupported
from ..kernels.declare import routine
from .program import Instruction, Output, Program, Region

Array = Any


def validate_execution(program: Program, binding, *, mode: str | tuple[str, ...], symbolic=False):
    """Check the frozen instruction DAG, including regions and outlined calls."""
    binding.check_current()
    seen = set()

    def visit(block, path):
        if id(block) in seen:
            return
        seen.add(id(block))
        for ins in block.body:
            here = (*path, str(ins.op))
            for child in ins.blocks():
                visit(child, here)
            dtypes = tuple(v.dtype for v in ins.inputs if hasattr(v, "dtype"))
            support = binding.supports(ins.op, dtypes=dtypes, mode=mode)
            if symbolic and getattr(ins.op, "deferred", False):
                continue
            if support is not True:
                reason = "unsupported" if support is False else "unverified"
                raise Unsupported(
                    f"{' -> '.join(here)} is {reason} for {mode} execution. "
                    f"To select an alternative, replan with "
                    f"rules.with_kernels(rules.kernels, mode={mode!r})"
                )

    visit(program, ())


def run_batch(program: Program, arrays: tuple[Array, ...], backend: Backend, *, count: int):
    """Execute a NumPy program with native leading-axis kernels where available.

    Every SSA array has one extra leading axis. Regions and unsupported kernels
    use scalar slices, preserving all checks and diagnostics without changing IR.
    Empty batches allocate from IR types and execute no numerical instructions.
    """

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
            _execute((ins,), local, backend, ((),))
            outputs.append(tuple(local[v] for v in ins.outputs))
        return tuple(np.stack(parts) for parts in zip(*outputs, strict=True))

    values = dict(zip(program.inputs, arrays, strict=True))
    with np.errstate(all="ignore"):
        for ins, release in zip(program.body, program.releases, strict=True):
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


def run(
    program: Program,
    arrays: tuple[Array, ...],
    backend: Backend,
    *,
    observe: Callable[[Instruction, Array], None] | None = None,
) -> tuple[Any, ...]:
    """The results of `program` for these input arrays.

    Each instruction is handed to the backend operation of its name, in order; a region
    is passed as a function of its parameters. The result is a pure function of
    `arrays` with static control flow, which the backend can compile, batch and
    differentiate. An optional eager observer sees top-level instruction results
    before their operands are released. It must treat all arrays as read-only.
    """
    values = dict(zip(program.inputs, arrays, strict=True))
    for slot, array in values.items():
        if isinstance(array, (np.ndarray, np.generic)):
            values[slot] = backend.bind_host_input(array, slot.dtype)
    _execute(program.body, values, backend, program.releases, observe)

    def read(result):
        value = result.value
        actual = tuple(values[v] for v in value) if isinstance(value, tuple) else values[value]
        return Output(
            actual,
            values[result.status],
            tuple((name, values[v]) for name, v in result.diagnostics),
        )

    return tuple(read(result) for result in program.results)


def _execute(body, values, backend, releases, observe=None):
    def function(region):
        captures = {v: values[v] for v in region.captures}
        if backend.is_compiling():
            # A compiled loop or branch refuses inputs that share storage, as a
            # matrix does with its diagonal or adjoint. Give each capture its own.
            captures = {v: snapshot(array) for v, array in captures.items()}

        def call(*args):
            local = {**captures, **dict(zip(region.params, args, strict=True))}
            _execute(region.body, local, backend, region.releases)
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

    for ins, release in zip(body, releases, strict=True):
        operands = tuple(function(v) if isinstance(v, Region) else values[v] for v in ins.inputs)
        result = routine(backend, ins.op)(*operands, **dict(ins.static))
        values.update(zip(ins.outputs, _leaves(result), strict=True))
        if observe is not None:
            observe(ins, result)
        del operands, result
        for value in release:
            del values[value]


def _leaves(result):
    if isinstance(result, tuple):
        for part in result:
            yield from _leaves(part)
    else:
        yield result
