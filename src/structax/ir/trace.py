"""Recording what a rule body does.

A `Builder` is the program under construction. While one is active, kernels called on
`Value`s add instructions to it instead of computing, and the four functions below are
what a body uses besides kernels.
"""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from fractions import Fraction
from math import prod
from typing import Any

import numpy as np

from .. import kernels
from ..backends import backend_of, working_dtype
from ..fields import array_leaves, literal_key
from ..kernels import declare
from ..operators import Operator
from ..properties import Property
from ..queries import Query
from ..result import DIAGNOSTIC_FIELDS, DiagnosticName, Status
from .program import Instruction, Output, Program, Region, Value, deepest_repeats

_active = ContextVar("structax_builder")


class Builder:
    """A program being built, with instructions shared by structure.

    `properties` maps an operator to its inferred properties, defaulting to its
    declared ones when the builder is used on its own. `check` enables optional
    independent residual checks in rule bodies.
    """

    def __init__(self, inputs=(), *, properties=None, default_dtype=None, check: bool = True):
        self.inputs = tuple(inputs)
        self.repeats = deepest_repeats(self.inputs)
        self.default_dtype = backend_of().default_dtype if default_dtype is None else default_dtype
        self.properties = properties if properties is not None else lambda a: a.properties
        self.check = check
        self.body = []
        self.holes = []
        self.verified = []
        self.diagnostics = {}
        self.held = {}
        self.norm_direction = None
        self._known = {}
        self._defined = set(self.inputs)
        self._outer = None

    def __enter__(self):
        self._token = _active.set(self)
        return self

    def __exit__(self, *error):
        _active.reset(self._token)

    def visible(self, value):
        """Whether `value` is defined in this builder or in one that encloses it."""
        return value in self._defined or (self._outer is not None and self._outer.visible(value))

    def emit(self, op: str, *inputs: Any, **static: Any) -> tuple[Value, ...]:
        """The outputs of `op` on these inputs: an existing instruction's when an equal
        one was emitted before, a new instruction's otherwise. Shapes, dtypes and work
        come from the kernel named `op`, and each output inherits the guards of every
        input, so a value always carries the conditions of all it was computed from."""
        declaration = kernels.declaration(op)
        per_column = static.pop("per_column", False)
        callbacks = [
            spec
            for spec in declaration.regions(*inputs, **static)
            if spec.position < len(inputs) and callable(inputs[spec.position])
        ]
        if callbacks:
            arguments = list(inputs)
            for spec in callbacks:
                params = tuple(
                    Value(shape, source.dtype, repeats=source.repeats)
                    for source, shape in spec.parameters
                )
                arguments[spec.position] = self.region(
                    inputs[spec.position],
                    params,
                    times=spec.times,
                    columns=declaration.per_column_status,
                )
            *values, status = self.emit(op, *arguments, **static)
            if not declaration.per_column_status:
                status = self.whole_status(status)
            return tuple(self.emit("guard", v, *v.guards, status)[0] for v in values)
        if "dtype" in static:
            static["dtype"] = kernels.resolve_dtype(static["dtype"], inputs, self.default_dtype)
        if op == "ldexp" and not isinstance(inputs[1], Value):
            # The integer exponent keeps its type beside a floating mantissa.
            inputs = (inputs[0], self.constant(inputs[1]))
        data = inputs[1:] if op == "where" else inputs
        like = next((v for v in data if isinstance(v, Value)), None)
        operands = tuple(
            v if isinstance(v, (Value, Region)) else self.constant(v, like) for v in inputs
        )
        if self._outer is not None and not any(v in self._defined for v in dependencies(operands)):
            return self._outer.emit(op, *operands, per_column=per_column, **static)
        options = tuple(sorted(static.items()))
        if op == "constant":
            scalar = np.asarray(static["value"], dtype=static["dtype"])
            key = op, scalar.dtype, scalar.tobytes()
        else:
            key = op, operands, literal_key(options) if options else (), per_column
        if key not in self._known:
            descriptions, work = kernels.describe(
                op, *operands, default_dtype=self.default_dtype, **static
            )
            guards = tuple(
                dict.fromkeys(
                    g for v in operands if isinstance(v, Value) for g in v.guards if self.visible(g)
                )
            )
            if op == "guard":
                guards = tuple(dict.fromkeys(operands[1:]))
            source = (
                (operands[0].source if operands[0].source is not None else operands[0])
                if op == "guard" and not per_column and isinstance(operands[0], Value)
                else None
            )
            repeats = deepest_repeats(dependencies(operands))
            outputs = tuple(
                Value(
                    tuple(shape),
                    dtype,
                    guards,
                    per_column
                    or (
                        declaration.per_column_status and bool(shape) and i == len(descriptions) - 1
                    ),
                    repeats,
                    source if i == 0 else None,
                )
                for i, (shape, dtype) in enumerate(descriptions)
            )
            self._known[key] = outputs
            self._defined.update(outputs)
            self.body.append(Instruction(op, operands, options, outputs, work))
        return self._known[key]

    def dtype(self, dtype):
        """Resolve a typeless operator's result in the backend's default precision."""
        return kernels.resolve_dtype(dtype, (), self.default_dtype)

    def constant(self, value, like=None):
        """Emit a scalar constant, adopting the dtype of a compatible operand."""
        if type(value) in (float, complex):
            dtype = self.dtype(working_dtype(value, None if like is None else like.dtype))
        else:
            source = getattr(value, "dtype", value)
            dtype = np.result_type(source) if like is None else np.result_type(like.dtype, source)
        return self.emit("constant", value=value, dtype=dtype)[0]

    def region(
        self, function: Callable[..., Any], params: tuple[Value, ...], *, times=1, columns=False
    ) -> Region:
        """Trace `function` on `params` into a region. Instructions that do not depend
        on `params` are emitted into this builder and captured."""
        enclosing = max(self.repeats, deepest_repeats(params), key=len)
        params = tuple(replace(v, repeats=(*enclosing, times)) for v in params)
        child = Builder(
            params, properties=self.properties, default_dtype=self.default_dtype, check=self.check
        )
        child._outer = self
        with child:
            result = function(*params)
            values = result if isinstance(result, tuple) else (result,)
            if columns:
                status = child.result(values).status
            else:
                status = child._worst(child.whole_status(g) for v in values for g in v.guards)
        needed = [*values, status]
        if child.holes:
            # A local ask's arguments will be substituted when the region is assembled.
            needed.extend(v for ins in child.body for v in ins.outputs)
        # A hole is defined inside the region; its query's operands can be captures.
        defined = list(params)
        for query, answer, _, _ in child.holes:
            parts = answer if isinstance(answer, tuple) else (answer,)
            if parts[0] in child._defined:
                defined.extend(parts)
                needed.extend(v for v in array_leaves(query) if isinstance(v, Value))
        body, captures = live(child.body, needed, defined)
        self.holes.extend((q, v, cols, n * times) for q, v, cols, n in child.holes)
        self.verified.extend(child.verified)
        return Region(params, captures, body, values, status)

    def descriptions(self, query):
        """The shape and concrete dtype of each component of a query's answer."""
        description = query.result(self.properties(query.operator))
        specs = description if isinstance(description[-1], tuple) else (description,)
        return tuple((shape, self.dtype(dtype)) for shape, dtype in specs)

    def hole(self, query: Query, *, columns=False) -> Value | tuple[Value, ...]:
        """A subquery whose answer is supplied by the plan."""
        repeats = deepest_repeats(v for v in array_leaves(query) if isinstance(v, Value))
        values = tuple(
            Value(shape, dtype, repeats=repeats) for shape, dtype in self.descriptions(query)
        )
        self._defined.update(values)
        result = values[0] if len(values) == 1 else values
        self.holes.append((query, result, columns, 1))
        return result

    def result(self, value, diagnostics=(), *, columns=None, rule=None):
        """Collect the worst status on all components of a query's value."""
        parts = value if isinstance(value, tuple) else (value,)
        guards = {}
        for part in parts:
            for status in part.guards:
                if columns is not None and status.per_column and status.shape != columns:
                    raise ValueError(
                        f"{rule}: column status has shape {status.shape}, expected {columns}"
                    )
                if not status.per_column or columns == ():
                    status = self.whole_status(status)
                guards[status] = None
        status = self._worst(guards)
        if columns and not status.per_column:
            zero = self.emit("zeros", shape=tuple(columns), dtype=np.dtype(np.int32))[0]
            status = self.emit("maximum", status, zero, per_column=True)[0]
        return Output(value, status, diagnostics)

    def boundary(self, value, columns):
        """Transport just this component's guards across a sub-query boundary."""
        if columns or not any(g.per_column for g in value.guards):
            return value
        statuses = tuple(self.whole_status(g) for g in value.guards)
        return self.emit("guard", value, *statuses)[0]

    def whole_status(self, status):
        """Reduce a status to one scalar, with OK for an empty set of columns."""
        if 0 in status.shape:
            return self._worst(())
        if status.shape or status.per_column:
            return self.emit("max", status)[0]
        return status

    def _worst(self, statuses):
        unique = iter(dict.fromkeys(statuses))
        status = next(unique, None)
        if status is None:
            return self.emit("constant", value=int(Status.OK), dtype=np.dtype(np.int32))[0]
        for other in unique:
            status = self.emit(
                "maximum", status, other, per_column=status.per_column or other.per_column
            )[0]
        return status

    def finish(self, results: Any) -> Program:
        """The program computing `results`, without instructions they do not need."""
        if isinstance(results, (Value, Output)):
            results = (results,)
        records = []
        needed = set()
        for item in results:
            if not isinstance(item, Output):
                item = self.result(item)
            records.append(item)
            needed.update(item.value if isinstance(item.value, tuple) else (item.value,))
            needed.add(item.status)
            needed.update(v for _, v in item.diagnostics)
        body, _ = live(self.body, needed, self.inputs)
        return Program(self.inputs, body, tuple(records))


def dependencies(operands):
    """The enclosing SSA values read by array and region operands."""
    return tuple(
        v for part in operands for v in (part.captures if isinstance(part, Region) else (part,))
    )


def project(program, results):
    """The instructions and original input slots required by these results."""
    outputs = tuple(
        v
        for r in results
        for v in (
            *(r.value if isinstance(r.value, tuple) else (r.value,)),
            r.status,
            *(v for _, v in r.diagnostics),
        )
    )
    body, required = live(program.body, outputs, ())
    return Program(tuple(v for v in program.inputs if v in required), body, tuple(results))


def live(body, results, params=(), *, values_only=False):
    """The live instructions and captures, optionally following only the value of a guard."""
    needed = dict.fromkeys(results)
    live = []
    for instruction in reversed(body):
        if any(v in needed for v in instruction.outputs):
            guard = values_only and instruction.op == "guard"
            if not guard:
                live.append(instruction)
            for v in instruction.outputs:
                needed.pop(v, None)
            needed.update(
                dict.fromkeys(dependencies(instruction.inputs[:1] if guard else instruction.inputs))
            )
    return tuple(reversed(live)), tuple(v for v in needed if v not in params)


def operand_bytes(value):
    """Logical bytes in an array operand. Keys have backend-specific opaque storage."""
    return 0 if value.dtype == "key" else prod(map(int, value.shape)) * value.dtype.itemsize


def estimated_seconds(target, flops, operand_bytes, instructions, *, depth=0, kernel_flops=()):
    """An exact nonnegative score, so rounding in the search cannot invalidate pruning."""
    if target is None:
        return 0
    value = target.estimate(
        getattr(flops, "value", flops),
        operand_bytes,
        instructions,
        depth=getattr(depth, "value", depth),
        kernel_flops=tuple(
            (name, getattr(amount, "value", amount)) for name, amount in kernel_flops
        ),
    )
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("Expected seconds")
        if isinstance(value, np.generic):
            value = value.item()
        seconds = Fraction(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("A target must estimate finite, nonnegative seconds") from error
    if seconds < 0:
        raise ValueError("A target must estimate finite, nonnegative seconds")
    return seconds


def target_time(target, body, work):
    if target is None:
        return 0

    def counts(body):
        traffic = events = 0
        for ins in body:
            traffic += sum(
                operand_bytes(v) for v in (*ins.inputs, *ins.outputs) if isinstance(v, Value)
            )
            events += 1
            for spec in kernels.declaration(ins.op).regions(*ins.inputs, **dict(ins.static)):
                if spec.position < len(ins.inputs) and isinstance(
                    ins.inputs[spec.position], Region
                ):
                    nested_bytes, nested_events = counts(ins.inputs[spec.position].body)
                    traffic += int(spec.times) * nested_bytes
                    events += int(spec.times) * nested_events
        return traffic, events

    return estimated_seconds(
        target, work.flops, *counts(body), depth=work.depth, kernel_flops=work.kernel_flops
    )


def fragment(body, values, arguments, checks, default_dtype, target=None):
    """Keep a rule's live instructions and score the ones that compute its numerical values."""
    arguments = frozenset(arguments)

    def prune(body, outputs, params, values_only):
        projected = []
        for ins in body:
            if any(isinstance(arg, Region) for arg in ins.inputs):
                operands = []
                for arg in ins.inputs:
                    if isinstance(arg, Region):
                        needed = arg.results if values_only else (*arg.results, arg.status)
                        inner, captures = prune(arg.body, needed, arg.params, values_only)
                        # An unfilled hole is local. Its external operands, if used,
                        # were recorded as captures when this region was traced.
                        used = arguments.union(captures)
                        arg = replace(
                            arg, body=inner, captures=tuple(v for v in arg.captures if v in used)
                        )
                    operands.append(arg)
                _, work = kernels.describe(
                    ins.op, *operands, default_dtype=default_dtype, **dict(ins.static)
                )
                ins = replace(ins, inputs=tuple(operands), work=work)
            projected.append(ins)
        local_args = (v for ins in body for v in ins.outputs if v in arguments)
        return live(projected, (*outputs, *local_args), params, values_only=values_only)

    body, _ = prune(body, (*values, *checks), (), False)
    numeric, _ = prune(body, values, (), True)
    work = sum((ins.work for ins in numeric), kernels.Work())
    return body, work, len(numeric), target_time(target, numeric, work)


def variation(body, inputs, *, recomputed=frozenset()):
    """The values reached from varying inputs, and any factorization or iteration they reach.
    A kernel's outputs all vary when any of its inputs, or any result of its regions, varies.

    `recomputed` are the forms that a derivative declared with `holds_forms=False`
    recomputes from the varied inputs. A factorization that computes one of them is
    admitted; any other factorization, and every iteration, is reported."""
    allowed = set(live(body, recomputed)[0]) if recomputed else set()
    moving, forbidden = set(inputs), set()
    for ins in body:
        declaration = kernels.declaration(ins.op)
        if declaration.kind == "iteration":
            depends = not moving.isdisjoint(dependencies(ins.inputs))
        else:
            depends = not moving.isdisjoint(ins.inputs)
            for spec in declaration.regions(*ins.inputs, **dict(ins.static)):
                if spec.position >= len(ins.inputs):
                    continue
                region = ins.inputs[spec.position]
                varied = moving.intersection(region.captures)
                for param, (source, _) in zip(region.params, spec.parameters, strict=True):
                    if source in moving:
                        varied.add(param)
                permitted = (*region.results, region.status) if ins in allowed else ()
                local, unsafe = variation(region.body, varied, recomputed=permitted)
                forbidden.update(unsafe)
                depends |= not local.isdisjoint((*region.results, region.status))
        if depends:
            moving.update(ins.outputs)
            if declaration.kind is not None and not (
                declaration.kind == "factorization" and ins in allowed
            ):
                forbidden.add(ins.op)
    return moving, forbidden


def current() -> Builder:
    """The builder a rule body is recording into."""
    return _active.get()


def hold(name: str, value: Value) -> Value:
    """Keep a named forward value for this query's derivative and tangent rules."""
    if not isinstance(name, str) or not name:
        raise ValueError("hold needs a non-empty string name")
    held = current().held
    if name in held:
        raise ValueError(f"duplicate held value {name!r}")
    held[name] = value
    return value


def norm_witness(direction: Value) -> None:
    """Supply v for a least-squares check to measure ‖A v‖ / ‖v‖ on its original operator."""
    current().norm_direction = direction


def measure(name: DiagnosticName, value: Value) -> None:
    """Record a diagnostic of the answer being computed. It appears in the answer's
    `Diagnostics`."""
    if name not in DIAGNOSTIC_FIELDS:
        raise ValueError(
            f"unknown diagnostic {name!r}; expected one of {sorted(DIAGNOSTIC_FIELDS)}"
        )
    current().diagnostics[name] = value


def ask(query: Query, *, columns: bool = False) -> Value | tuple[Value, ...]:
    """The value or tuple of values of a smaller query, to be answered by the plan.

    The planner decides how after the body returns, choosing among all the ways to
    answer it so that work shared across the whole plan is counted once. The statuses
    of that answer become guards of the returned value.
    With `columns=True` its columns must be the caller's columns in order; otherwise
    their statuses are reduced to a single worst status.
    """
    return current().hole(query, columns=columns)


def require(holds: Value, otherwise: Status = Status.UNRESOLVED, *, per_column=False) -> Value:
    """A status value that is `OK` where `holds` is true and `otherwise` elsewhere.
    With `per_column=True`, `holds` has exactly the shape of the query's columns."""
    return current().emit("check", holds, otherwise=int(otherwise), per_column=per_column)[0]


def verify_promise(property: Property, of: Operator, holds: Value, *, per_column=False) -> Value:
    """A status value that is `VIOLATED` where the values refute a promised property of
    `of`. The plan lists the property as verified instead of relied on."""
    builder = current()
    builder.verified.append((of, property))
    return builder.emit(
        "verify",
        holds,
        property=property.name,
        otherwise=int(Status.VIOLATED),
        per_column=per_column,
    )[0]


def guard(value: Value, *statuses: Value, per_column=False) -> Value:
    """Attach status values to an answer, one per column when `per_column=True`."""
    builder = current()

    def visible(v):
        # A fragment's parameters acquire their enclosing guards when instantiated.
        return tuple(g for g in v.guards if builder.visible(g))

    if per_column:
        statuses = tuple(
            s if s.per_column else builder.emit("guard", s, *visible(s), per_column=True)[0]
            for s in statuses
        )
    return builder.emit("guard", value, *dict.fromkeys((*visible(value), *statuses)))[0]


def _emit(op, *inputs, **static):
    builder = _active.get(None)
    return None if builder is None else builder.emit(op, *inputs, **static)


declare.symbolic(lambda x: isinstance(x, Value), _emit)


__all__ = [
    "Builder",
    "Instruction",
    "ask",
    "require",
    "current",
    "guard",
    "hold",
    "measure",
    "verify_promise",
]
