"""Recording what a rule body does.

A `Builder` is the program under construction. While one is active, kernels called on
`Value`s add instructions to it instead of computing, and the four functions below are
what a body uses besides kernels.
"""

from collections.abc import Callable, Iterable
from contextvars import Token
from dataclasses import replace
from fractions import Fraction
from math import prod
from typing import Any

import numpy as np

from .. import kernels
from ..backends import backend_of, working_dtype
from ..errors import Declined, Unsupported
from ..fields import array_leaves, literal_key, map_leaves
from ..kernels import Poly
from ..kernels.declare import ProgramBuilder, active_builder
from ..kernels.library import current_binding
from ..limits import ExecutionCost, Limits, price_cost
from ..operators import Operator
from ..operators.guarded import diagonal_checks
from ..properties import Property
from ..queries import Apply, Query
from ..result import DIAGNOSTIC_FIELDS, DiagnosticName, Status
from .optimize import Rewrite
from .program import (
    Instruction,
    Output,
    Program,
    Region,
    Value,
    deepest_repeats,
    dependencies,
    live,
)
from .runtime import run


class OutlinedBody:
    """A closed, shared SSA body with a scalar status and one or more values."""

    def __init__(self, program):
        self.program = program
        self.work = program.work
        (result,) = program.results
        self.outputs = tuple((v.shape, v.dtype) for v in (*result.value, result.status))
        self._calls = {}

    def execute(self, backend, *arrays):
        if backend not in self._calls:

            def invoke(*args):
                (result,) = run(self.program, args, backend)
                return (*result.value, result.status)

            self._calls[backend] = backend.outline(invoke)
        return self._calls[backend](*arrays)


class Builder:
    """A program being built, with instructions shared by structure.

    `properties` maps an operator to its inferred properties, defaulting to its
    declared ones when the builder is used on its own. `verify_residuals` enables optional
    independent residual checks in rule bodies. Search supplies its effective
    dense-entry allowance so contractions can price intermediate formations.
    """

    def __init__(
        self,
        inputs=(),
        *,
        properties=None,
        binding=None,
        symbolic=False,
        default_dtype=None,
        dense_entry_limit: int | None = None,
        preserve_alternatives: bool = False,
        limits: Limits = Limits(),
        verify_residuals: bool = True,
    ):
        self.symbolic = symbolic
        self.binding = (
            binding or getattr(active_builder.get(None), "binding", None) or current_binding()
        )
        self.inputs = tuple(inputs)
        self.repeats = deepest_repeats(self.inputs)
        self.default_dtype = backend_of().default_dtype if default_dtype is None else default_dtype
        self.properties = properties if properties is not None else lambda a: a.properties
        self.verify_residuals = verify_residuals
        self.limits = limits
        self.dense_entry_limit = dense_entry_limit
        self.preserve_alternatives = preserve_alternatives
        self.body: list[Instruction] = []
        self.holes: list[tuple[Query, Value | tuple[Value, ...], bool, int | Poly]] = []
        self.verified: list[tuple[Operator, Property]] = []
        self.certificates: list[tuple[Operator, Property, Value]] = []
        self.diagnostics: dict[DiagnosticName, Value] = {}
        self.held: dict[str, Value] = {}
        self.norm_direction: Value | None = None
        self._known: dict[tuple, tuple[Value, ...]] = {}
        self.outlines: dict[tuple, OutlinedBody] = {}
        self._defined: dict[Value, int] = {}
        self._define(self.inputs)
        self._outer: Builder | None = None
        self._tokens: list[tuple[Token[ProgramBuilder], tuple[dict[Value, int], ...]]] = []

    def __enter__(self):
        parent = active_builder.get(None)
        enclosing = parent._tokens[-1][1] if parent is not None else ()
        self._tokens.append((active_builder.set(self), (*enclosing, self._defined)))
        return self

    def __exit__(self, *error):
        token, _ = self._tokens.pop()
        active_builder.reset(token)

    def visible(self, value):
        """Whether `value` is defined in this builder or in one that encloses it."""
        return value in self._defined or (self._outer is not None and self._outer.visible(value))

    def _define(self, values):
        for value in values:
            self._defined.setdefault(value, len(self._defined))

    def definition_order(self, value):
        """The scope and position of an SSA definition in the active traces."""
        # A trial builder can inspect the inputs of a surrounding trace without
        # treating them as local definitions or hoisting instructions into it.
        _, scopes = self._tokens[-1]
        for depth, definitions in enumerate(reversed(scopes)):
            if value in definitions:
                return -depth, definitions[value]
        return None

    def outline(self, function, inputs, options):
        """Intern specialized bodies within this program, retaining per-call costs."""
        signature = tuple((v.dtype, v.shape) for v in inputs)
        key = (function, function.algorithm_id, signature, literal_key(options))
        if key not in self.outlines:
            params = tuple(Value(shape, dtype) for dtype, shape in signature)
            child = Builder(
                params,
                default_dtype=self.default_dtype,
                limits=self.limits,
                binding=self.binding,
                dense_entry_limit=self.dense_entry_limit,
                preserve_alternatives=self.preserve_alternatives,
                verify_residuals=self.verify_residuals,
            )
            child.outlines = self.outlines
            with child:
                value = function.__wrapped__(*params, **options)
                values = value if isinstance(value, tuple) else (value,)
                record = child.result(values)
                program = child.raw_program(record)
            defined = {*params, *(v for ins in program.body for v in ins.outputs)}
            required = {v for ins in program.body for v in dependencies(ins.inputs)}
            if child.holes or not (required | set(record.leaves())) <= defined:
                raise ValueError("Pass all subprogram operands explicitly")
            self.outlines[key] = OutlinedBody(program)
        body = self.outlines[key]
        *results, status = self.emit(
            kernels.KernelRef(kernels.CORE.specs["subprogram"]),
            *inputs,
            body=body,
        )
        guarded = tuple(self.emit("guard", v, *v.guards, status)[0] for v in results)
        return guarded[0] if len(guarded) == 1 else guarded

    def emit(self, op: str, *inputs: Any, **static: Any) -> tuple[Value, ...]:
        """The outputs of `op` on these inputs: an existing instruction's when an equal
        one was emitted before, a new instruction's otherwise. Shapes, dtypes and work
        come from the kernel named `op`, and each output inherits the guards of every
        input, so a value always carries the conditions of all it was computed from."""
        return self._emit(op, inputs, static, safety_mask=False)

    def _emit(self, op, inputs, static, *, safety_mask):
        if isinstance(op, kernels.KernelRef):
            binding = self.binding or op.binding
            if binding is not None:
                if op in binding.table or op.spec.body is not None:
                    dtypes = tuple(x.dtype for x in inputs if hasattr(x, "dtype"))
                    op = binding.resolve(
                        op, dtypes=dtypes if op.spec.body else (), symbolic=self.symbolic
                    )
            elif op.spec.body is not None:
                if kernels.CORE.specs.get(op) is not op.spec:
                    raise Unsupported(f"Unbound portable kernel {op}")
                # A standalone core IR can defer backend choice until run().
                op = kernels.KernelRef(op.spec, library=kernels.CORE)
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
            return self._outer._emit(
                op, operands, dict(static, per_column=per_column), safety_mask=safety_mask
            )
        options = tuple(sorted(static.items()))
        if op == "constant":
            scalar = np.asarray(static["value"], dtype=static["dtype"])
            key = op, operands, scalar.dtype, scalar.shape, scalar.tobytes()
        else:
            key = op, operands, literal_key(options) if options else (), per_column, safety_mask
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
            elif op == "flip" and guards:
                shape = operands[0].shape
                axes = static.get("axis", 0)
                axes = (axes,) if isinstance(axes, (int, np.integer)) else axes
                flip_columns = axes is None or -1 in axes or len(shape) - 1 in axes
                guards = tuple(self._flipped_guard(g, shape, flip_columns) for g in guards)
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
            self._define(outputs)
            self.body.append(
                Instruction(op, operands, options, outputs, work, safety_mask=safety_mask)
            )
        return self._known[key]

    def _flipped_guard(self, guard, shape, flip_columns):
        if not guard.per_column:
            return guard
        # A column guard from a differently shaped intermediate has no
        # reliable correspondence with this operand's trailing RHS axis.
        if not guard.shape or guard.shape != shape[-1:]:
            return self.whole_status(guard)
        if flip_columns:
            return self.emit("flip", guard, axis=-1, per_column=True)[0]
        return guard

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
            params,
            properties=self.properties,
            symbolic=self.symbolic,
            default_dtype=self.default_dtype,
            verify_residuals=self.verify_residuals,
            limits=self.limits,
            dense_entry_limit=self.dense_entry_limit,
            preserve_alternatives=self.preserve_alternatives,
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
        self.certificates.extend(child.certificates)
        return Region(params, captures, body, values, status)

    def descriptions(self, query):
        """The shape and concrete dtype of each component of a query's answer."""
        description = query.output_spec(self.properties(query.operator))
        specs = description if isinstance(description[-1], tuple) else (description,)
        return tuple((shape, self.dtype(dtype)) for shape, dtype in specs)

    def hole(self, query: Query, *, columns=False) -> Value | tuple[Value, ...]:
        """A subquery whose answer is supplied by the plan."""
        repeats = deepest_repeats(v for v in array_leaves(query) if isinstance(v, Value))
        values = tuple(
            Value(shape, dtype, repeats=repeats) for shape, dtype in self.descriptions(query)
        )
        self._define(values)
        result = values[0] if len(values) == 1 else values
        self.holes.append((query, result, columns, 1))
        if columns and isinstance(query, Apply) and not isinstance(query.vector, Operator):
            # Matrix rules forward flat RHS columns. A tensor domain with a
            # singleton axis can also read that shape as one tensor coordinate.
            rhs = query.vector.shape
            if len(rhs) == 2 and rhs[0] == query.operator.shape[1]:
                shape = (query.operator.shape[0], rhs[1])
                if isinstance(result, tuple):
                    raise ValueError("A matrix action must have exactly one output")
                if result.shape != shape:
                    result = result.reshape(shape)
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

    def raw_program(self, results: Any) -> Program:
        """The program computing `results`, without instructions they do not need."""
        if isinstance(results, (Value, Output)):
            results = (results,)
        records = []
        needed = set()
        for item in results:
            if not isinstance(item, Output):
                item = self.result(item)
            records.append(item)
            needed.update(item.leaves())
        body, _ = live(self.body, needed, self.inputs)
        return Program(self.inputs, body, tuple(records))

    def finish(self, results: Any) -> Program:
        """Finalize executable IR, retaining substitutions for planner bookkeeping."""
        self.rewrite = Rewrite()
        return self.rewrite.program(self.raw_program(results))


def project(program: Program, results: Iterable[Output]) -> Program:
    """The instructions and original input slots required by these results."""
    results = tuple(results)
    outputs = (v for r in results for v in r.leaves())
    body, required = live(program.body, outputs, ())
    alternate = None
    if (other := program.independent) is not None:
        # A precision boundary can give corresponding outputs distinct SSA names.
        slots = dict(zip(program.output_slots(), other.output_slots(), strict=True))
        records = tuple(r.map(slots.__getitem__) for r in results)
        instructions, extra = live(other.body, (v for r in records for v in r.leaves()))
        required = (*required, *extra)
    inputs = tuple(v for v in program.inputs if v in required)
    if other is not None:
        alternate = Program(inputs, instructions, records)
    return Program(inputs, body, results, independent=alternate)


def operand_bytes(value):
    """Logical bytes in an array operand. Keys have backend-specific opaque storage."""
    return (
        0 if value.dtype == "key" else prod(map(int, value.shape)) * np.dtype(value.dtype).itemsize
    )


def estimated_seconds(target, flops, operand_bytes, instructions, *, depth=0, kernel_flops=()):
    """An exact nonnegative score, so rounding in the search cannot invalidate pruning."""
    if target is None:
        return 0

    def measured(amount):
        value = getattr(amount, "value", amount)
        return float(value) if isinstance(value, Fraction) else value

    cost = ExecutionCost(
        measured(flops),
        operand_bytes,
        instructions,
        depth=measured(depth),
        kernel_flops=tuple((name, measured(amount)) for name, amount in kernel_flops),
    )
    return price_cost(target, cost)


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

    `recomputed` are the forms that a derivative declared with `differentiates_forms=True`
    recomputes from the varied inputs. A factorization that computes one of them is
    admitted; any other factorization, and every iteration, is reported."""
    allowed = set(live(body, recomputed)[0]) if recomputed else set()
    moving, forbidden = set(inputs), set()
    for ins in body:
        if (program := ins.outlined) is not None:
            varied = {
                slot
                for slot, actual in zip(program.inputs, ins.inputs, strict=True)
                if actual in moving
            }
            if varied:
                (record,) = program.results
                results = tuple(record.leaves())
                permitted = results if ins in allowed else ()
                local, unsafe = variation(program.body, varied, recomputed=permitted)
                forbidden.update(unsafe)
                moving.update(
                    out for out, value in zip(ins.outputs, results, strict=True) if value in local
                )
            continue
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
    builder = active_builder.get()
    if not isinstance(builder, Builder):
        raise Unsupported("A rule needs a Structax program builder")
    return builder


class FormationRefusal(Declined):
    """A rule would exceed its dense formation allowance."""

    def __init__(self, entries: int, limit: int, reason: str | None = None):
        self.entries = entries
        self.limit = limit
        if reason is None:
            reason = (
                f"forming the matrix needs {entries:,} entries; "
                f"Limits.max_dense_entries is {limit:,}"
            )
        super().__init__(reason)

    def __reduce__(self):
        return type(self), (self.entries, self.limit, self.reason)


class _FromBuilder:
    pass


_FROM_BUILDER = _FromBuilder()


def form_dense(
    shape,
    *,
    limit: int | None | _FromBuilder = _FROM_BUILDER,
    explicit_only: bool = False,
    reason: str | None = None,
) -> None:
    """Check a planned formation, or pass an explicit limit for an eager operation.

    Internal workspaces subject only to an explicit cap use explicit_only.
    Operator formations also respect the search's effective readout budget.
    Passing `limit` (including `None` for unbounded) checks that eager cap
    without requiring an active `Builder`.
    """
    if isinstance(limit, _FromBuilder):
        builder = current()
        resolved = builder.limits.max_dense_entries
        if resolved is None and not explicit_only:
            resolved = builder.dense_entry_limit
    else:
        resolved = limit
    if resolved is not None and (entries := prod(map(int, shape))) > resolved:
        raise FormationRefusal(entries, resolved, reason)


def can_form_dense(
    shape,
    *,
    limit: int | None | _FromBuilder = _FROM_BUILDER,
    explicit_only: bool = True,
    require_explicit: bool = False,
) -> bool:
    """Probe a formation without declining the rule's alternatives.

    By default only an explicit cap constrains optional workspaces.
    Set require_explicit for paths that need the caller's opt-in.
    Passing `limit` (including `None` for unbounded) probes that eager cap
    without requiring an active `Builder`.
    """
    if require_explicit and (
        current().limits.max_dense_entries is None
        if isinstance(limit, _FromBuilder)
        else limit is None
    ):
        return False
    try:
        form_dense(shape, limit=limit, explicit_only=explicit_only)
    except FormationRefusal:
        return False
    return True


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
    """Supply v to measure ‖A v‖ / ‖v‖ on the original least-squares operator."""
    current().norm_direction = direction


def measure(name: DiagnosticName, value: Value) -> None:
    """Record a diagnostic of the answer being computed. It appears in the answer's
    `Diagnostics`."""
    if name not in DIAGNOSTIC_FIELDS:
        raise ValueError(
            f"unknown diagnostic {name!r}; expected one of {sorted(DIAGNOSTIC_FIELDS)}"
        )
    current().diagnostics[name] = value


def ask(query: Query, *, per_column: bool = False) -> Value | tuple[Value, ...]:
    """The value or tuple of values of a smaller query, to be answered by the plan.

    The planner decides how after the body returns, choosing among all the ways to
    answer it so that work shared across the whole plan is counted once. The statuses
    of that answer become guards of the returned value.
    With `per_column=True` its columns must be the caller's columns in order; otherwise
    their statuses are reduced to a single worst status.
    """
    return current().hole(query, columns=per_column)


def require(holds: Value, otherwise: Status = Status.UNRESOLVED, *, per_column=False) -> Value:
    """A status value that is `OK` where `holds` is true and `otherwise` elsewhere.
    With `per_column=True`, `holds` has exactly the shape of the query's columns."""
    return current().emit("check", holds, otherwise=int(otherwise), per_column=per_column)[0]


def verify_promises(a, result):
    """Guard every result leaf with the checks recorded for its source operator."""
    statuses = tuple(verify_promise(prop, part, holds) for prop, part, holds in diagonal_checks(a))
    if not statuses:
        return result
    return map_leaves(result, lambda _, value: guard(value, *statuses))


def verify_promise(property: Property, of: Operator, holds: Value, *, per_column=False) -> Value:
    """A status value that is `VIOLATED` where the values refute a promised property of
    `of`. The plan lists the property as verified instead of relied on."""
    builder = current()
    builder.verified.append((of, property))
    status = builder.emit(
        "verify",
        holds,
        property=property.name,
        otherwise=int(Status.VIOLATED),
        per_column=per_column,
    )[0]
    builder.certificates.append((of, property, status))
    return status


def checked_input(value: Value, valid: Value) -> Value:
    """Substitute one before division or log where a separate check rejects the answer.

    On every successful path the operand is unchanged. Only the numerical score of
    the rule can bypass this mask. Execution, differentiation and limits see a where.
    """
    where = kernels.KernelRef(kernels.CORE.specs["where"])
    return current()._emit(where, (valid, value, 1), {}, safety_mask=True)[0]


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
