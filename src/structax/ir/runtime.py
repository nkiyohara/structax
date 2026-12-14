"""Running a program on a backend."""

from typing import Any

import numpy as np

from ..backends import Backend, snapshot
from ..errors import Unsupported
from ..kernels.declare import routine
from .program import Output, Program, Region

Array = Any


def validate_execution(program: Program, binding, *, mode: str, symbolic=False):
    """Check the frozen instruction DAG, including regions and outlined calls."""
    binding.check_current()
    seen = set()

    def visit(block, path):
        if id(block) in seen:
            return
        seen.add(id(block))
        for ins in block.body:
            here = (*path, str(ins.op))
            for arg in ins.inputs:
                if isinstance(arg, Region):
                    visit(arg, here)
            if ins.op == "subprogram":
                visit(dict(ins.static)["body"].program, here)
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


def run(program: Program, arrays: tuple[Array, ...], backend: Backend) -> tuple[Any, ...]:
    """The results of `program` for these input arrays.

    Each instruction is handed to the backend operation of its name, in order; a region
    is passed as a function of its parameters. The result is a pure function of
    `arrays` with static control flow, which the backend can compile, batch and
    differentiate.
    """
    values = dict(zip(program.inputs, arrays, strict=True))
    if getattr(backend, "name", None) == "jax":
        # An identity fold may pass a host array straight to a device-aware
        # kernel or return it directly. Bind it to the same backend as computed SSA.
        for slot, array in values.items():
            if isinstance(array, (np.ndarray, np.generic)):
                dtype = array.dtype if slot.dtype == "key" else slot.dtype
                values[slot] = backend.kernels["astype"](array, dtype=dtype)
    _execute(program.body, values, backend, program.releases)

    def read(result):
        value = result.value
        actual = tuple(values[v] for v in value) if isinstance(value, tuple) else values[value]
        return Output(
            actual,
            values[result.status],
            tuple((name, values[v]) for name, v in result.diagnostics),
        )

    return tuple(read(result) for result in program.results)


def _execute(body, values, backend, releases):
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
        del operands, result
        for value in release:
            del values[value]


def _leaves(result):
    if isinstance(result, tuple):
        for part in result:
            yield from _leaves(part)
    else:
        yield result
