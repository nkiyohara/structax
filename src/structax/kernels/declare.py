"""Declaring a kernel."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import partial, wraps
from inspect import signature
from math import prod
from numbers import Number
from typing import Any, Literal, NamedTuple, Protocol, cast

import numpy as np

from ..backends import backend_of, canonical_dtype, working_dtype
from ..errors import Unsupported
from .cost import Poly, Work
from .library import KernelRef, KernelSpec, current_binding, routine


class ProgramBuilder(Protocol):
    """Tracing services provided by the caller of the kernel layer."""

    def emit(self, op: str, *inputs: Any, **static: Any) -> tuple[Any, ...]: ...

    def outline(self, function, inputs, options): ...

    def definition_order(self, value: "SymbolicValue") -> tuple[int, int] | None: ...


active_builder: ContextVar[ProgramBuilder] = ContextVar("structax_builder")


def target_backend(*operands):
    """The backend that will run an instruction on these operands.

    Symbolic operands carry no storage, so the binding of the active trace decides.
    """
    binding = getattr(active_builder.get(None), "binding", None) or current_binding()
    return backend_of(*operands) if binding is None else binding.backend


class SymbolicValue:
    """An operand whose kernel calls belong to a symbolic builder."""


class RegionArgument(NamedTuple):
    """A function a kernel takes, as a region: where it is in the arguments,
    what its parameters look like, and how many times the kernel runs it.
    `independent_columns` marks actions a fusion may pack across queries.
    `depth_times` is the sequential invocation count, defaulting to `times`;
    independent maps set it to one while their arithmetic repeats `times` times."""

    position: int
    name: str
    parameters: tuple[tuple[Any, tuple[int | Poly, ...]], ...]
    times: int | Poly
    independent_columns: bool = False
    depth_times: int | Poly | None = None


def _no_regions(*inputs, **static):
    return ()


def _eager_region(function, ok, *args):
    values = function(*args)
    if isinstance(values, tuple) and len(values) == 1:
        values = values[0]
    return values, ok


def inexact(*operands):
    return working_dtype(*(canonical_dtype(x) if hasattr(x, "dtype") else x for x in operands))


def real_inexact(*operands):
    dtype = inexact(*operands)
    return "real" if isinstance(dtype, str) else np.empty((), dtype=dtype).real.dtype


def resolve_dtype(token, operands, default_dtype):
    """Resolve a result dtype from its operands and the plan's default real precision.
    Regions take no part in the promotion."""
    if isinstance(token, str) and token == "index":
        return np.dtype(np.int32)
    if token is not None and not (isinstance(token, str) and token in ("real", "complex")):
        return canonical_dtype(token)
    if default_dtype is None:
        default_dtype = backend_of(*operands).default_dtype
    types = []
    for operand in operands:
        if isinstance(operand, type) and issubclass(operand, (Number, np.generic)):
            types.append(operand)
        elif not callable(operand):
            if hasattr(operand, "dtype"):
                dtype = canonical_dtype(operand)
                if dtype != "key":
                    types.append(dtype)
            elif np.isscalar(operand) or isinstance(operand, np.dtype):
                types.append(operand)
    if token is None:
        if not types:
            return np.dtype(default_dtype)
        floating = [t for t in types if np.result_type(t).kind in "fc"]
        return np.result_type(*(floating or types))
    floating = [t for t in map(np.result_type, types) if np.issubdtype(t, np.inexact)]
    precision = np.result_type(*floating) if floating else default_dtype
    real = np.empty((), dtype=precision).real.dtype
    return real if token == "real" else np.promote_types(real, np.complex64)


def describe(declared, op: str, *inputs, default_dtype=None, **static):
    _validate_keys(op, inputs, declared.key_positions)
    outputs = declared.result(*inputs, **static)
    if outputs is None:
        raise Unsupported(f"The result of {op} requires a region")
    # A single result is (shape, dtype); multiple results are a tuple of such pairs.
    if len(outputs) == 2 and not isinstance(outputs[1], tuple):
        outputs = (outputs,)

    types = tuple(
        (tuple(map(Poly.constant, shape)), resolve_dtype(dtype, inputs, default_dtype))
        for shape, dtype in outputs
    )
    if op == "subprogram":
        # Preserve the throughput classes and the work of each use of the body.
        return types, static["body"].work
    flops = declared.flops(*inputs, **static)
    if declared.memory is None:
        memory = sum(prod(shape) for shape, _ in types)
    else:
        memory = declared.memory(*inputs, **static)
    nested = Work()
    region_depth = Poly.constant(0)
    region_steps = Poly.constant(0)
    for spec in declared.regions(*inputs, **static):
        if spec.position >= len(inputs) or inputs[spec.position] is None:
            continue
        region = inputs[spec.position]
        body = sum((ins.work for ins in region.body), Work())
        nested += Work(
            body.flops * spec.times,
            0,
            0,
            tuple((name, amount * spec.times) for name, amount in body.kernel_flops),
        )
        times = spec.times if spec.depth_times is None else spec.depth_times
        region_depth += body.depth * times
        region_steps = max(region_steps, Poly.constant(times))
    own_flops = flops - nested.flops
    if own_flops != 0:
        region_depth += region_steps
    depth = (
        declared.depth(*inputs, **static)
        if declared.depth is not None
        else region_depth
        if declared.regions is not _no_regions
        else int(flops != 0 or memory != 0)
    )
    category = declared.kernel_class
    category = category(*inputs, **static) if callable(category) else category
    classes = (*nested.kernel_flops, (category, Poly.constant(own_flops)))
    return types, Work(flops, memory, depth, classes)


def _validate_keys(name, inputs, positions):
    for i, value in enumerate(inputs):
        if i in positions:
            canonical_dtype(value, key=True)
        elif hasattr(value, "dtype") and canonical_dtype(value) == "key":
            raise TypeError(f"{name} cannot use a random key as a numerical operand")


class DeclaredKernel(Protocol):
    """A kernel after decoration, including its dispatch and work contracts."""

    result: Callable
    flops: Callable
    memory: Callable | None
    kind: Literal["factorization", "iteration"] | None
    depth: Callable | None
    kernel_class: str | Callable[..., str]
    key_positions: tuple[int, ...]
    regions: Callable[..., tuple[RegionArgument, ...]]
    per_column_status: bool
    describe: Callable
    tracing: Callable[[], bool]
    spec: KernelSpec

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


def kernel(
    *,
    name: str | None = None,
    result: Callable[..., Any],
    flops: Callable[..., Any],
    memory: Callable[..., Any] | None = None,
    kind: Literal["factorization", "iteration"] | None = None,
    depth: Callable[..., Any] | None = None,
    kernel_class: str | Callable[..., str] = "other",
    regions: Callable[..., tuple[RegionArgument, ...]] | None = None,
    per_column_status: bool = False,
    kernel_id: str | None = None,
    version: int = 1,
    requires: tuple[str, ...] = (),
    modes: tuple[str, ...] = ("eager",),
    config: tuple = (),
    portable: bool = True,
    combinations: tuple[tuple[str, ...], ...] = (),
    _portable: bool = False,
) -> Callable[[Callable], DeclaredKernel]:
    """Declare the function below as a kernel, using its function name by default.

    `result` gives the shapes and dtypes of the outputs from those of the arguments;
    `flops`, `memory` and optional `depth` give the cost from the same.
    Default depth is one for work, zero for views, and the sequential region depth
    for kernels with regions. `kernel_class` names a throughput class (or computes
    one from shapes); nested region arithmetic keeps its original classes. The body of the decorated
    function is never run: on arrays the call goes to the backend's routine of the
    same name, and on `ir.Value`s it emits an instruction into the current builder.
    `kind` marks a kernel as a factorization or an iteration; a pullback may not
    differentiate through either. `regions` describes each function argument from
    the operands and static options. A region's parameters are (source, shape) pairs
    and inherit each source's dtype. The last result of a kernel with regions is its
    status. `per_column_status` marks a separate status for each right-hand side.
    An optional region may be left out or given as None at the end of the arguments;
    nothing else may stand where a region is expected.
    """
    if kind not in (None, "factorization", "iteration"):
        raise ValueError(f"Unknown kernel kind {kind!r}")

    def declare(function: Callable) -> DeclaredKernel:
        target = function.func if isinstance(function, partial) else function
        op = name or target.__name__
        parameters = tuple(signature(function).parameters)

        key_positions = tuple(i for i, arg in enumerate(parameters) if arg == "key")

        @wraps(function)
        def dispatch(*inputs, **static):
            # Numerical promises unwrap here, before symbolic dispatch, so their
            # checks remain ordinary kernel instructions without upward imports.
            data = inputs[1:] if op == "where" else inputs
            inputs = tuple(
                x.__structax_value__(
                    like=next((y for y in data if y is not x and hasattr(y, "dtype")), None)
                )
                if hasattr(x, "__structax_value__")
                else x
                for x in inputs
            )
            _validate_keys(op, inputs, key_positions)
            specs = regions(*inputs, **static) if regions is not None else ()
            positions = {spec.position: spec.name for spec in specs}
            for i, arg in enumerate(inputs):
                if i in positions:
                    if arg is None and i == len(inputs) - 1:
                        inputs = inputs[:-1]
                        specs = regions(*inputs, **static)
                    elif not callable(arg):
                        raise TypeError(f"{op} expects a function for region {positions[i]!r}")
                elif arg is None:
                    label = parameters[i] if i < len(parameters) else str(i + 1)
                    raise TypeError(f"{op} argument {label!r} cannot be None")
            traced = any(isinstance(x, SymbolicValue) for x in inputs)
            if traced or not inputs:
                builder = active_builder.get(None)
                if builder is not None:
                    outputs = builder.emit(KernelRef(call.spec), *inputs, **static)
                    return outputs[0] if len(outputs) == 1 else outputs
                if traced:
                    raise Unsupported(f"Symbolic {op} needs an active Builder")
            backend = backend_of(*inputs)
            implementation = routine(
                backend,
                KernelRef(call.spec),
                dtypes=tuple(x.dtype for x in inputs if hasattr(x, "dtype")) if _portable else (),
            )
            if "dtype" in static:
                static["dtype"] = resolve_dtype(static["dtype"], inputs, backend.default_dtype)
            if regions is not None:
                ok = backend.kernels["constant"](value=0, dtype=np.int32)
                arguments = list(inputs)
                for spec in specs:
                    if spec.position < len(inputs):
                        arguments[spec.position] = partial(_eager_region, inputs[spec.position], ok)
                *values, _ = implementation(*arguments, **static)
                return values[0] if len(values) == 1 else tuple(values)
            return implementation(*inputs, **static)

        call = cast(DeclaredKernel, dispatch)
        call.result, call.flops, call.memory, call.kind = result, flops, memory, kind
        call.depth, call.kernel_class = depth, kernel_class
        call.key_positions = key_positions
        call.regions = _no_regions if regions is None else regions
        call.per_column_status = per_column_status
        call.describe = partial(describe, call, op)
        call.tracing = lambda: active_builder.get(None) is not None
        call.spec = KernelSpec(
            op,
            kernel_id or f"{target.__module__}.{op}",
            version,
            call,
            function if _portable else None,
            tuple(requires),
            tuple(modes),
            regions is not None,
            config,
            portable,
            tuple(tuple(group) for group in combinations),
        )
        call.spec.contract()
        return call

    return declare


def composite_kernel(**options):
    """Declare a costed instruction whose body computes it on concrete arrays.

    Eager calls and the IR interpreter use the same implementation. A
    keyword-only `backend` parameter receives the executing backend, including
    when a saved program runs outside its original selection context. Symbolic
    calls record the declared work and outputs as one instruction.

    Portable declarations fingerprint the body and metadata callbacks, including
    defaults and closure cells. Keep captured arrays and partial arguments constant.
    Move mutable state to inputs, use immutable literals for config, or declare
    portable=False. Version changes to globals and external helpers explicitly.
    """

    def declare(function):
        operation = kernel(_portable=True, **options)(function)
        implementation = signature(function)
        needs_backend = "backend" in implementation.parameters
        if needs_backend:
            operation.__signature__ = implementation.replace(
                parameters=[p for p in implementation.parameters.values() if p.name != "backend"]
            )

        return operation

    return declare


def elementwise(name: str, arity: int) -> Callable[..., Any]:
    """An elementwise kernel with NumPy broadcasting, costing one flop per output entry.
    The arithmetic operators of `ir.Value` are these."""
    numpy_names = {
        "sub": "subtract",
        "mul": "multiply",
        "div": "true_divide",
        "neg": "negative",
        "lt": "less",
        "le": "less_equal",
        "gt": "greater",
        "ge": "greater_equal",
        "eq": "equal",
        "ne": "not_equal",
    }
    numpy_name = numpy_names.get(name, name)

    def output(*args):
        if len(args) != arity:
            raise TypeError(f"{name} takes {arity} operands")
        shape = broadcast(*(getattr(x, "shape", ()) for x in args))
        if name in ("log", "sqrt", "cos", "exp", "div"):
            return shape, inexact(*args)
        if name == "abs":
            return shape, real_inexact(*args)
        if name in ("add", "sub", "mul", "maximum"):
            return shape, None
        if name == "where":
            return shape, resolve_dtype(None, args[1:], np.float32)
        if name == "conj":
            return shape, canonical_dtype(args[0]) if hasattr(args[0], "dtype") else np.asarray(
                args[0]
            ).dtype
        scalars = tuple(
            np.ones((), dtype=canonical_dtype(x)) if hasattr(x, "dtype") else x for x in args
        )
        dtype = np.asarray(getattr(np, numpy_name)(*scalars)).dtype
        return shape, dtype

    def declared(*args):
        pass

    declared.__name__ = name
    return kernel(
        result=output, flops=lambda *args: prod(output(*args)[0]), kernel_class="elementwise"
    )(declared)


def broadcast(*shapes):
    from_shape = max((len(shape) for shape in shapes), default=0)
    aligned = [(1,) * (from_shape - len(shape)) + tuple(shape) for shape in shapes]
    result = []
    for sizes in zip(*aligned, strict=True):
        size = next((s for s in sizes if s != 1), sizes[0])
        if any(s != 1 and s != size for s in sizes):
            raise ValueError(f"Cannot broadcast {shapes}")
        result.append(size)
    return tuple(result)
