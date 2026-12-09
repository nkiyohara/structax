"""Running a program on a backend."""

from functools import lru_cache
from typing import Any

import numpy as np

from ..backends import Backend
from .program import Output, Program, Region

Array = Any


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
            _execute((ins,), local, backend, ins.outputs)
            outputs.append(tuple(local[v] for v in ins.outputs))
        return tuple(np.stack(parts) for parts in zip(*outputs, strict=True))

    values = dict(zip(program.inputs, arrays, strict=True))
    retained = tuple(v for result in program.results for v in result.leaves())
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


def run(
    program: Program, arrays: tuple[Array, ...], backend: Backend, *, native_autodiff=True
) -> tuple[Any, ...]:
    """The results of `program` for these input arrays.

    Each instruction is handed to the backend operation of its name, in order; a region
    is passed as a function of its parameters. The result is a pure function of
    `arrays` with static control flow, which the backend can compile, batch and
    differentiate. Callers providing their own derivative program can run iterative
    kernels directly by setting `native_autodiff=False`.
    """
    values = dict(zip(program.inputs, arrays, strict=True))
    if getattr(backend, "name", None) == "jax":
        # An identity fold may pass a host array straight to a device-aware
        # kernel or return it directly. Bind it to the same backend as computed SSA.
        for slot, array in values.items():
            if isinstance(array, (np.ndarray, np.generic)):
                dtype = array.dtype if slot.dtype == "key" else slot.dtype
                values[slot] = backend.kernels["astype"](array, dtype=dtype)
    retained = tuple(v for result in program.results for v in result.leaves())
    _execute(program.body, values, backend, retained, native_autodiff=native_autodiff)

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


def _jax_krylov(backend, routine, operands, options):
    """Differentiate the solved equation while retaining the primal convergence diagnostics."""
    from jax.lax import custom_linear_solve

    action, rhs, *precondition = operands
    kernels = backend.kernels

    def forward(_, b):
        value, *info = routine(action, b, *precondition, **options)
        return value, tuple(info)

    def transposed(matvec, b):
        ok = kernels["constant"](b, value=0, dtype="int32")
        pre = None
        if precondition:
            zero = kernels["zeros"](b, shape=b.shape, dtype=b.dtype)

            def pre(x):
                # Backend VJPs use the Hermitian pairing. The linear-solve
                # primitive supplies a plain transpose, including for complex data.
                value, status = backend.vjp(precondition[0], zero, x.conj(), has_aux=True)
                return value.conj(), status

        value, converged, iterations, status = routine(lambda x: (matvec(x), ok), b, pre, **options)
        return kernels["where"](converged & (status == 0), value, float("nan")), (
            converged,
            iterations,
            status,
        )

    def column(b):
        return custom_linear_solve(lambda x: action(x)[0], b, forward, transposed, has_aux=True)

    if rhs.ndim == 1:
        return column(rhs)
    if not rhs.shape[1]:
        return routine(*operands, **options)
    values, info = kernels["map"](column, rhs.T, count=rhs.shape[1])
    return values.T, info


def _execute(body, values, backend, retained, *, native_autodiff=False):
    def function(region):
        captures = {v: values[v] for v in region.captures}

        def call(*args):
            local = {**captures, **dict(zip(region.params, args, strict=True))}
            _execute(
                region.body,
                local,
                backend,
                (*region.results, region.status),
                native_autodiff=native_autodiff,
            )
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
        routine = backend.kernels[ins.op]
        options = dict(ins.static)
        if (
            native_autodiff
            and ins.op in ("conjugate_gradient", "gmres", "minres")
            and backend.name == "jax"
        ):
            result = _jax_krylov(backend, routine, operands, options)
        else:
            result = routine(*operands, **options)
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
