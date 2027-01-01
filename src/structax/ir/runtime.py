"""Running a program on a backend."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends import Backend, capturing_graph, snapshot
from ..backends.batching import column_call
from ..backends.table import KernelTable, describe_target
from ..errors import Unsupported
from ..kernels.declare import KernelRef, routine
from ..kernels.library import current_binding
from .program import Instruction, Output, Program, Region, Value, instructions

Array = Any


def validate_execution(program: Program, binding, *, mode: str | tuple[str, ...], symbolic=False):
    """Check the frozen instruction DAG, including regions and outlined calls.

    Every instruction must support the whole target: the ordered modes and the
    binding's device and TF32 request, through each kernel dependency.
    """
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
                reason = binding.table.refusal(
                    ins.op, mode=mode, device=binding.device, dtypes=dtypes, tf32=binding.tf32
                )
                raise Unsupported(
                    f"{' -> '.join(here)} is {'unsupported' if support is False else 'unverified'}"
                    f" for {describe_target(mode, binding.device, binding.tf32)}: {reason}. "
                    f"To select an alternative, replan with {replan_hint(mode, binding)}"
                )

    visit(program, ())
    if program.independent is not None:
        visit(program.independent, ())


def requested_mode(planned: str | tuple[str, ...], transform: str) -> str | tuple[str, ...]:
    """The modes a frozen plan must support when Structax applies `transform` to it.

    A plan searched for an ordered combination that includes the transform keeps that
    whole request. Otherwise the transform is checked on its own. Structax cannot
    observe external transforms: declare them in the mode tuple before planning.
    """
    modes = planned if isinstance(planned, tuple) else (planned,)
    return planned if transform in modes and len(modes) > 1 else transform


def validate_target(program: Program, binding, *, mode: str | tuple[str, ...]):
    """Validate the existing choices of a frozen program for a target. Never replan.

    Checks every instruction as `validate_execution` does, then the precision the
    backend can provide now for the program's floating dtypes. A backend that would
    silently narrow them, such as JAX without x64, refuses before any tracing.
    """
    validate_execution(program, binding, mode=mode)
    dtypes = {
        np.dtype(v.dtype)
        for ins in instructions(program.body)
        for v in (*ins.inputs, *ins.outputs)
        if isinstance(v, Value) and getattr(v.dtype, "kind", None) in ("f", "c")
    }
    dtypes |= {
        np.dtype(v.dtype) for v in program.inputs if getattr(v.dtype, "kind", None) in ("f", "c")
    }
    refusal = binding.backend.precision_requirement(tuple(sorted(dtypes, key=str)))
    if refusal:
        reason, remedy = refusal
        names = ", ".join(sorted(d.name for d in dtypes))
        raise Unsupported(
            f"The plan's {names} arithmetic is unavailable for "
            f"{describe_target(mode, binding.device, binding.tf32)}: {reason}. "
            f"To run its existing choices, {remedy}. Otherwise replan for a precision "
            f"the target provides"
        )


def replan_hint(mode, binding) -> str:
    """The `with_kernels` call that searches for alternatives on the same target."""
    options = [f"mode={mode!r}"]
    if binding.device is not None:
        options.append(f"device={binding.device!r}")
    if binding.tf32:
        options.append("tf32=True")
    return f"rules.with_kernels(rules.kernels, {', '.join(options)})"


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

    def execute(schedule, args):
        values = dict(zip(schedule.inputs, args, strict=True))
        for slot, array in values.items():
            if isinstance(array, (np.ndarray, np.generic)):
                values[slot] = backend.bind_host_input(array, slot.dtype)
        bound = _bound_steps(schedule, backend)
        _execute(schedule.body, values, backend, schedule.releases, observe, bound)
        return values

    independent = program.independent
    if independent is None or observe is not None or backend.is_compiling():
        values = execute(program, arrays)
    else:

        def flat(schedule, args):
            values = execute(schedule, args)
            return tuple(values[v] for v in schedule.output_slots())

        def mapped_outputs(mapped):
            fixed = independent.invariant_values(not flag for flag in mapped)
            return tuple(v not in fixed for v in independent.output_slots())

        result = column_call(
            backend,
            lambda *xs: flat(program, xs),
            lambda *xs: flat(independent, xs),
            mapped_outputs,
            arrays,
        )
        values = dict(zip(program.output_slots(), result, strict=True))

    return tuple(record.map(values.__getitem__) for record in program.results)


@dataclass(frozen=True, slots=True)
class _Step:
    """An instruction's kernel and options, resolved against one library binding.

    `binding` is what resolved the kernel, or None for a native routine.
    """

    kernel: Callable
    options: dict[str, Any]
    binding: Any
    name: str
    regions: bool


@dataclass(frozen=True, slots=True, eq=False)
class _BoundSteps:
    """The steps that one program or region has resolved so far, in instruction order.

    The schedule owns its latest instance, so the steps live no longer than the
    program and a change of backend or library replaces them.
    """

    backend: Backend
    table: KernelTable
    active: Any
    steps: list[_Step | None]

    def matches(self, backend: Backend) -> bool:
        """Whether resolving a kernel now would read the same backend, table and library."""
        return (
            self.backend is backend
            and self.table is backend.kernels
            and self.active is current_binding()
        )

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return type(None), ()


def _bound_steps(schedule: Program | Region, backend: Backend) -> _BoundSteps | None:
    """The cached steps of a schedule for this backend and the active library binding.

    A plain kernel name resolves through the active binding, so the program and the
    backend alone do not identify a step. Graph capture resolves each instruction as
    it is traced. So does a backend whose table can still change.
    """
    table = backend.kernels
    if not isinstance(table, KernelTable) or backend.is_compiling() or capturing_graph():
        return None
    bound = schedule.__dict__.get("_bound")
    if bound is None or not bound.matches(backend):
        bound = _BoundSteps(backend, table, current_binding(), [None] * len(schedule.body))
        object.__setattr__(schedule, "_bound", bound)
    return bound


def _step(ins: Instruction, kernel: Callable, options: dict[str, Any], active) -> _Step | None:
    """Keep a resolved kernel, unless only binding its library again can validate it."""
    op = ins.op
    binding = getattr(op, "binding", None) or active
    if binding is None and isinstance(op, KernelRef) and op.library is not None:
        return None
    regions = any(isinstance(v, Region) for v in ins.inputs)
    return _Step(kernel, options, binding, str(op), regions)


def _execute(body, values, backend, releases, observe=None, bound=None):
    def function(region):
        captures = {v: values[v] for v in region.captures}
        if backend.is_compiling():
            # A compiled loop or branch refuses inputs that share storage, as a
            # matrix does with its diagonal or adjoint. Give each capture its own.
            captures = {v: snapshot(array) for v, array in captures.items()}

        def call(*args):
            local = {**captures, **dict(zip(region.params, args, strict=True))}
            bound = _bound_steps(region, backend)
            _execute(region.body, local, backend, region.releases, None, bound)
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

    for i, (ins, release) in enumerate(zip(body, releases, strict=True)):
        # An observer or a kernel can replace the table or the library between instructions.
        current = bound is not None and bound.matches(backend)
        step = bound.steps[i] if current else None
        if step is None:
            kernel, options, regions = routine(backend, ins.op), dict(ins.static), True
            if current:
                bound.steps[i] = _step(ins, kernel, options, bound.active)
        else:
            # A cached kernel runs only while its binding and captures are current.
            if step.binding is not None:
                step.binding.check_current(step.name)
            kernel, options, regions = step.kernel, step.options, step.regions
        if regions:
            operands = [function(v) if isinstance(v, Region) else values[v] for v in ins.inputs]
        else:
            operands = [values[v] for v in ins.inputs]
        result = kernel(*operands, **options)
        if len(ins.outputs) == 1 and not isinstance(result, tuple):
            values[ins.outputs[0]] = result
        else:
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
