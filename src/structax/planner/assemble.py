"""Joining the chosen candidates into one program."""

from dataclasses import dataclass, field, replace
from math import prod

from .. import checks, kernels, methods
from ..backends import by_name
from ..backends.table import CapabilityRefusal
from ..calculus import update_parts as updates
from ..calculus.spectral import kept_singular_values, singular_parts
from ..errors import PlanningContext, PlanningError, Unsupported
from ..fields import map_leaves
from ..ir import Builder, Instruction, Output, Program, Region, Value, guard, require
from ..ir.columns import lower_columns
from ..ir.layout import Operand, bind_tree_occurrences
from ..ir.program import column_loops, live
from ..ir.runtime import validate_execution
from ..ir.trace import current
from ..operators import Operator, coefficient, index_statuses, operators_in
from ..queries import (
    Apply,
    LeastSquares,
    Norm,
    QuadraticForm,
    ScalarExpression,
    action_shape,
    promoted_working_dtype,
    scalar_terms,
)
from ..result import Status
from ..rules import forms, infer
from ..rules.core import Rule
from .formation import forms_coefficient
from .goals import (
    Candidate,
    Form,
    Goal,
    GoalGraph,
    Refusal,
    answer_call,
    make_query,
    operand,
    query_leaves,
)
from .internal_queries import JointQuery, RightHandSideEntries
from .saturate import readout_allowance
from .scalar import measurements, scalar_arithmetic
from .structure import InputLayout, bind_inputs, input_slots, separate_inputs


@dataclass(frozen=True)
class Assembled:
    """A plan as a program, together with the forms it chose.

    The program's results are the answers, one per query, followed by one result for
    each array of each chosen form, with its own status; `forms` gives, for each chosen
    form goal, the operator's structure and the positions of its arrays among those results.
    `requested_forms` are the forms the answers asked for, as instantiated, including
    those hoisted out of loops. When a stronger form serves a request, it is the one
    recorded, and forms used only to build it are not. These are what `stx.factor` keeps
    and what `cost` charges to its factor row.
    `held` gives the producer and residual positions for each root and each call to
    which its differential delegates, identified by the path of delegating differential rules.
    `working` retains the elevated assembly before the public dtype boundary; its
    unrounded answers follow the other retained arrays in the public program.
    """

    graph: GoalGraph
    choice: dict[Goal, Candidate]
    program: Program
    forms: dict
    requested_forms: frozenset[Form]
    checks: tuple[Instruction, ...]
    held: tuple[dict[tuple[Rule | int, ...], tuple[Candidate, dict[str, int]]], ...] = field(
        default=()
    )
    working: "Assembled | None" = field(default=None, repr=False, compare=False)

    def check_limits(self):
        """Check the public answers and the residuals held for their derivatives."""
        check_limits(self.graph, self.program, answers=self.program.results, held=self.held)

    def witnesses(self):
        """Read the selected producers without executing or repeating a factorization."""
        scope = self.graph
        builder = Builder(
            scope.inputs,
            properties=lambda op: infer(op, scope.rules),
            binding=scope.rules.bind(by_name(scope.structure.backend)),
            default_dtype=scope.default_dtype,
        )
        result = []
        with builder:
            for goal, (layout, positions) in self.forms.items():
                selected = self.choice.get(goal)
                source = goal.operators.read()
                outputs = tuple(self.program.results[i] for i in positions)
                operator = bind_inputs(layout, tuple(record.value for record in outputs))
                parts = scope.rules.recognize(goal.shape, operator)
                producer = selected.rule if selected else None
                result.append(
                    forms.Factorization(
                        goal.shape,
                        source,
                        parts if parts is not None else components(operator),
                        producer,
                        getattr(source, "orientation", "plain"),
                        tuple(dict.fromkeys(record.status for record in outputs)),
                        producer.gauge if producer else None,
                        operator,
                    )
                )
        return tuple(result)

    def __post_init__(self):
        if self.working is not None:
            # Feasibility trials replace the graph to restore resource caps.
            # Keep its public bindings and the derivative graph in sync.
            if self.graph.inputs != self.program.inputs:
                object.__setattr__(
                    self, "graph", bind_graph_inputs(self.graph, self.program.inputs)
                )
            if self.working.graph.limits != self.graph.limits:
                object.__setattr__(
                    self,
                    "working",
                    replace(
                        self.working, graph=replace(self.working.graph, limits=self.graph.limits)
                    ),
                )


def assemble(graph: GoalGraph, choice: dict[Goal, Candidate]) -> Assembled:
    """The program for a choice of candidates in the graph.

    Every candidate is replayed into one builder: its parameters are bound to the
    arrays it is used on, and each hole to the result of the candidate chosen for that
    goal, so equal instructions merge. Regions are rebuilt in the same builder, which
    is when a factorization asked for inside a loop moves out of it. A `Factored`
    operator contributes its stored form, with its status as a guard on every leaf.
    Each root's status is the worst of the guards of its value, and its value is NaN
    where that is not `OK`. The program is then checked against the limits; a plan
    over a limit is refused, with its cost.
    """
    boundary = None
    if graph.limits.working_dtype is not None:
        boundary = _precision_inputs(graph)
        elevated = tuple(
            Value(v.shape, promoted_working_dtype(v.dtype, graph.limits.working_dtype))
            if getattr(v.dtype, "kind", None) in ("f", "c")
            and promoted_working_dtype(v.dtype, graph.limits.working_dtype) != v.dtype
            else v
            for v in graph.inputs
        )
        graph = bind_graph_inputs(graph, elevated)
    builder = Builder(
        graph.inputs,
        properties=lambda op: infer(op, graph.rules),
        binding=graph.rules.bind(by_name(graph.structure.backend)),
        default_dtype=graph.default_dtype,
        verify_residuals=graph.verify_residuals,
    )
    with builder:
        assembled = Fragments(builder, graph, choice).finish(boundary)
    if boundary is not None:
        assembled = precision_boundary(assembled, boundary)
    validate_execution(assembled.program, builder.binding, mode=graph.rules.mode)
    assembled.check_limits()
    return assembled


def bind_graph_inputs(graph, inputs):
    """Bind the same candidate graph to input slots at a precision boundary."""
    mapping = dict(zip(graph.inputs, inputs, strict=True))
    return replace(
        graph,
        inputs=inputs,
        roots=tuple((goal, tuple(mapping[v] for v in args)) for goal, args in graph.roots),
        saved_inputs=frozenset(mapping.get(v, v) for v in graph.saved_inputs),
    )


def cast_precision(value, dtype, table=kernels):
    """Cast a boundary value, projecting complex cotangents onto real inputs."""
    astype = table.astype if table is kernels else table["astype"]
    real = table.real if table is kernels else table["real"]
    if dtype != "key":
        if dtype.kind != "c":
            value = real(value)
        value = astype(value, dtype=dtype)
    return value


def _precision_inputs(graph):
    """Resolve public dtypes before promoting the working slots."""

    original = tuple(
        Value(v.shape, slot.dtype)
        for v, slot in zip(graph.inputs, input_slots(graph.structure), strict=True)
    )
    builder = Builder(
        original,
        binding=graph.rules.bind(by_name(graph.structure.backend)),
        properties=lambda op: infer(op, graph.rules),
        default_dtype=by_name(graph.structure.backend).default_dtype,
        verify_residuals=graph.verify_residuals,
    )
    queries = tuple(query_leaves(bind_inputs(graph.structure, original)))
    with builder:
        return builder, tuple(builder.descriptions(q) for q in queries)


def _cast_program(assembled, source_program, builder, descriptions):
    """Retain unrounded answers for AD and return the checked public casts."""
    graph = assembled.graph
    original = builder.inputs
    with builder:
        bound = {
            v: kernels.astype(source, dtype=v.dtype) if v.dtype != source.dtype else source
            for v, source in zip(graph.inputs, original, strict=True)
        }
        resolve = Fragments(builder, graph, assembled.choice).resolver(
            source_program.body, bound, ()
        )
        records = [result.map(resolve) for result in source_program.results]
        mapped_checks = {resolve(v) for ins in assembled.checks for v in ins.outputs if v in bound}
        internal_checks = tuple(
            ins for ins in builder.body if any(v in mapped_checks for v in ins.outputs)
        )
        start_checks = len(builder.body)
        results = []
        for specs, record in zip(descriptions, records):
            parts = tuple(
                cast_precision(v, dtype)
                for v, (_, dtype) in zip(components(record.value), specs, strict=True)
            )
            finite = kernels.constant(value=True, dtype=bool)
            columns = record.status.shape
            for value in parts:
                if value.dtype.kind in "biu":
                    continue
                holds = kernels.isfinite(value)
                trailing = bool(columns) and value.shape[-len(columns) :] == columns
                axes = tuple(range(value.ndim - len(columns) if trailing else value.ndim))
                finite = finite & (kernels.all(holds, axis=axes) if axes else holds)
            valid = require(
                kernels.where(kernels.eq(record.status, int(Status.OK)), finite, True),
                per_column=True,
            )
            # The working result already scoped every internal solve to its public
            # columns. Only its recorded status and cast finiteness cross this boundary.
            checked = tuple(builder.emit("guard", v, record.status, valid)[0] for v in parts)
            result = builder.result(
                checked if isinstance(record.value, tuple) else checked[0],
                record.diagnostics,
                columns=columns,
            )
            mask = kernels.eq(result.status, int(Status.OK))
            parts = tuple(
                kernels.where(mask, v, 0 if v.dtype.kind in "biu" else float("nan"))
                for v in checked
            )
            results.append(
                replace(result, value=parts if isinstance(record.value, tuple) else parts[0])
            )
        results.extend(records[len(descriptions) :])
        for record in records[: len(descriptions)]:
            results.extend(Output(v, record.status) for v in components(record.value))
        program = builder.finish(results)
    check_ids = {id(ins) for ins in (*internal_checks, *builder.body[start_checks:])}
    checks = tuple(ins for ins in program.body if id(builder.rewrite.origin(ins)) in check_ids)
    return program, checks


def precision_boundary(assembled, boundary):
    """Give both schedules the same public inputs and checked output layout."""
    graph = assembled.graph
    builder, descriptions = boundary
    original = builder.inputs
    program, checks = _cast_program(assembled, assembled.program, builder, descriptions)
    if (independent := assembled.program.independent) is not None:
        other = Builder(
            original,
            binding=builder.binding,
            properties=builder.properties,
            default_dtype=builder.default_dtype,
            verify_residuals=builder.verify_residuals,
        )
        alternate, _ = _cast_program(assembled, independent, other, descriptions)
        program = replace(program, independent=alternate)
    originals = dict(zip(graph.inputs, original, strict=True))
    forms = {
        form: Form(
            operand(
                bind_inputs(
                    form.operators.structure,
                    tuple(originals.get(v, v) for v in form.operators.values),
                ),
                graph.structure.backend,
            ),
            form.shape,
        )
        for form in assembled.forms
    }
    return replace(
        assembled,
        graph=bind_graph_inputs(graph, original),
        program=program,
        forms={forms[form]: value for form, value in assembled.forms.items()},
        requested_forms=frozenset(forms[form] for form in assembled.requested_forms),
        checks=checks,
        working=assembled,
    )


def working_arguments(assembled, arrays, backend):
    """Convert external arrays or their tangents to the working input slots."""
    return tuple(
        backend.kernels["astype"](array, dtype=slot.dtype)
        if array is not None and getattr(slot.dtype, "kind", None) in ("f", "c")
        else array
        for array, slot in zip(arrays, assembled.working.program.inputs, strict=True)
    )


def working_results(assembled, output):
    """Recover unrounded answers from the public program's retained values."""
    records, held = output
    count = len(records)
    kept = len(assembled.working.program.results) - count
    values = iter(held[kept:])
    working = []
    for (_, status, diagnostics), record in zip(
        records, assembled.working.program.results[:count], strict=True
    ):
        parts = tuple(next(values) for _ in components(record.value))
        working.append(
            (parts if isinstance(record.value, tuple) else parts[0], status, diagnostics)
        )
    return tuple(working), held[:kept]


def exceeds_work_limits(limits, work):
    return (limits.max_flops is not None and work.flops > limits.max_flops) or (
        limits.max_stored_entries is not None and work.stored_entries > limits.max_stored_entries
    )


@dataclass(frozen=True)
class ResourceLimit(PlanningContext):
    work: kernels.Work | None


def resource_limit_error(graph, *, work=None, column_loops=None):
    """Report the resource cap and retain symbolic work for the diagnostic pass."""
    if column_loops is not None:
        where = "column maps"
        reasons = (f"column_loops requires {column_loops}, limit {graph.limits.max_column_loops}",)
        options = (
            f"increase Limits.max_column_loops to {column_loops} or supply a structured reduction",
        )
    else:
        where = "program"
        reasons = tuple(
            f"{name} requires {getattr(work, name)}, limit {limit}"
            for name, limit in (
                ("flops", graph.limits.max_flops),
                ("stored_entries", graph.limits.max_stored_entries),
            )
            if limit is not None and getattr(work, name) > limit
        )
        options = ("increase the exceeded Limits",)
    return PlanningError(
        "plan",
        where,
        reasons,
        options,
        details={"column_loops": column_loops},
        context=ResourceLimit(work),
    )


class FormationError(PlanningError):
    """This combination of individually legal fragments exceeds the formation cap."""

    def rejected_graph(self, graph: GoalGraph) -> GoalGraph:
        """Describe an exhausted policy search without mutating its candidate graph."""
        details = self.details()
        goal, _ = graph.roots[details["root"]]
        refusal = Refusal(goal, None, self.missing[0], entries=details["entries"])
        return replace(
            graph,
            candidates=graph.candidates | {goal: ()},
            refusals=graph.refusals | {goal: (refusal,)},
        )


def _check_formation(graph, program, answers, held):
    """Replay exposes data flow across answer and form boundaries."""
    terms = tuple(
        (index, term)
        for index, (goal, args) in enumerate(graph.roots)
        for term in scalar_terms(make_query(goal, args, selected=False))
    )
    dimension = max((max(map(int, q.operator.shape)) for _, q in terms), default=0)
    limit = graph.limits.dense_entry_limit(graph.inputs, dimension=dimension)
    rhs = tuple(getattr(q, "vector", None) for _, q in terms)
    targets: dict[Operand, tuple[int, Operator]] = {}
    readouts: set[Value] = set()
    factors: set[Value] = set()
    for index, q in terms:
        # Mapped blocks have an extra storage axis until bound in their region.
        for op in operators_in(q.operator, mapped=False):
            # The selected columns may have the transposed shape of a
            # selection. Its indices address entries of a different operand.
            if op.index_storage is not None or op.stored_matrix is not None:
                continue
            if prod(map(int, op.shape)) > limit:
                targets.setdefault(operand(op, graph.structure.backend), (index, op))
        if answers and getattr(q, "vector", None) is None:
            # Decompositions return several arrays and may keep a scaled
            # copy of a basis for AD. Include only this root's residuals.
            parts = components(answers[index].value)
            if len(parts) > 1:
                factors.update(v for v in parts if v.ndim == 2)
                if held:
                    for _, slots in held[index].values():
                        for slot in slots.values():
                            factors.update(
                                v for v in components(answers[slot].value) if v.ndim == 2
                            )
        # Only the SSA values that produce an authorized readout may be
        # reused by another answer. A sibling sharing inputs has its own cap.
        size = prod(map(int, q.operator.shape))
        if answers and limit < size <= readout_allowance(q, graph.limits):
            readouts.update(components(answers[index].value))

    def forms_matrix(operator, body):
        return forms_coefficient(
            operator, body, (), limit, rhs=rhs, readouts=readouts, factors=factors
        )

    for index, operator in targets.values():
        if forms_matrix(operator, program.body):
            # Shared operators are checked once. On refusal, identify the
            # answer that actually depends on the assembly, if there is one.
            if answers and len(graph.roots) > 1:
                for root, answer in enumerate(answers[: len(graph.roots)]):
                    body, _ = live(program.body, answer.leaves())
                    if forms_matrix(operator, body):
                        index = root
                        break
            entries = prod(map(int, operator.shape))
            raise FormationError(
                "plan",
                "program",
                (
                    f"forming the matrix needs {entries:,} entries; "
                    f"Limits.max_dense_entries is {limit:,}",
                ),
                (),
                details={"root": index, "entries": entries},
            )


def check_limits(graph, program, *, answers=(), held=()):
    """Enforce resource caps without invoking search or diagnostic trials."""
    if program.independent is not None:
        check_limits(graph, program.independent, answers=answers, held=held)
    _check_formation(graph, program, answers, held)
    count = column_loops(program)
    if graph.limits.max_column_loops is not None and count > graph.limits.max_column_loops:
        raise resource_limit_error(graph, column_loops=count)
    if exceeds_work_limits(graph.limits, program.work):
        raise resource_limit_error(graph, work=program.work)


def components(value):
    """The SSA values of a single- or multiple-output instruction or query."""
    return value if isinstance(value, tuple) else (value,)


class Fragments:
    """Instantiate the selected fragments into a common builder and share their calls."""

    def __init__(self, builder, graph, choice):
        self.builder = builder
        self.graph = graph
        self.choice = choice
        self.calls = {}
        self.forms = {}
        self.requested_forms = set()
        self.norm_directions = {}
        self.held = {}

    def finish(self, boundary=None):
        """Assemble root answers and retained factor arrays into this builder."""
        roots = self.graph.roots
        answers = [self.instantiate(self.choice[g], args) for g, args in roots]
        results, checked = [], []
        for index, ((goal, actuals), result) in enumerate(zip(roots, answers, strict=True)):
            query = make_query(goal, actuals)
            statuses = tuple(
                dict.fromkeys(
                    code
                    for term in scalar_terms(query)
                    for op in operators_in(term.operator)
                    for code in op.stored_statuses
                )
            )
            # A simplification can remove an operator without reading its indices.
            # Its check still decides the answer, unless the answer has no entries.
            # An action that read the indices already carries the same check.
            values = components(result.value)
            if not all(0 in v.shape for v in values):
                carried = set.intersection(*(set(v.guards) for v in values))
                statuses += tuple(
                    code
                    for term in scalar_terms(query)
                    for code in index_statuses((term.operator, getattr(term, "vector", None)))
                    if code not in carried
                )
            if statuses:
                parts = tuple(guard(v, *statuses) for v in components(result.value))
                value = parts if isinstance(result.value, tuple) else parts[0]
                result = self.builder.result(value, result.diagnostics, columns=result.status.shape)
            if self.graph.verify_residuals:
                start = len(self.builder.body)
                dtype = boundary[1][index][0][1] if boundary is not None else None
                result = self.checked(query, result, index, dtype)
                checked.extend(self.builder.body[start:])
            start = len(self.builder.body)
            values = components(result.value)
            # Finiteness is an output contract, independent of optional residual
            # checks. Reduce event axes only; a bad column must not poison its peers.
            finite = kernels.constant(value=True, dtype=bool)
            columns = result.status.shape
            for value in values:
                if value.dtype.kind in "biu":
                    continue
                holds = kernels.isfinite(value)
                trailing = bool(columns) and value.shape[-len(columns) :] == columns
                axes = tuple(range(value.ndim - len(columns) if trailing else value.ndim))
                if axes:
                    holds = kernels.all(holds, axis=axes)
                finite = finite & holds
            valid = require(
                kernels.where(kernels.eq(result.status, int(Status.OK)), finite, True),
                per_column=True,
            )
            parts = tuple(guard(value, valid) for value in values)
            value = parts if isinstance(result.value, tuple) else parts[0]
            result = self.builder.result(value, result.diagnostics, columns=columns)
            values = components(result.value)
            if any(v.guards for v in values):
                valid = kernels.eq(result.status, int(Status.OK))
                masked = tuple(
                    kernels.where(
                        valid,
                        v,
                        kernels.constant(
                            value=0 if v.dtype.kind in "biu" else float("nan"), dtype=v.dtype
                        ),
                    )
                    for v in values
                )
                value = masked if isinstance(result.value, tuple) else masked[0]
                result = Output(value, result.status, result.diagnostics)
            checked.extend(self.builder.body[start:])
            results.append(result)
        forms = {}
        positions = {}
        primal = self.builder.raw_program(results)
        live = {out for ins in primal.body for out in ins.outputs}
        live.update(v for result in primal.results for v in components(result.value))
        for goal, form in self.forms.items():
            structure, leaves = separate_inputs(form, backend=goal.operators.structure.backend)
            if not any(v in live for v in leaves):
                continue
            for value in leaves:
                if value not in positions:
                    positions[value] = len(results)
                    results.append(self.builder.result(value))
            forms[goal] = structure, tuple(positions[v] for v in leaves)
        held = self._retained(roots, positions, results)
        program = self.builder.finish(results)
        check_ids = {id(ins) for ins in checked}
        checks = tuple(
            ins for ins in program.body if id(self.builder.rewrite.origin(ins)) in check_ids
        )
        program, checks = lower_columns(program, checks)
        return Assembled(
            self.graph,
            self.choice,
            program,
            forms,
            frozenset(self.requested_forms.intersection(forms)),
            checks,
            held,
        )

    def _retained(self, roots, positions, results):
        """Keep residuals for exactly the selected calls named by a differential."""
        delegating = {}
        for rule in self.graph.rules:
            if rule.via is not None:
                for kind in rule.query_types:
                    delegating.setdefault(kind, set()).add(rule.kind)

        def visit(goal, args, path, ancestors, records):
            candidate = self.choice.get(goal)
            key = candidate, args
            if key not in self.calls or key in ancestors:
                return
            indices = {}
            for name, value in self.held.get(key, {}).items():
                if value not in positions:
                    positions[value] = len(results)
                    results.append(self.builder.result(value))
                indices[name] = positions[value]
            records[path] = candidate, indices
            if goal.query is ScalarExpression:
                for i, child in enumerate(make_query(goal, args).children):
                    subgoal, actuals = answer_call(child, self.graph.structure.backend)
                    visit(subgoal, actuals, (*path, i), ancestors | {key}, records)
            elif goal.query in delegating:
                query = make_query(goal, args)
                kinds = (
                    (path[-1].kind,)
                    if path and isinstance(path[-1], Rule)
                    else sorted(delegating[goal.query])
                )
                for kind in kinds:
                    try:
                        rule = self.graph.rules.differential(kind, query, producer=candidate.rule)
                    except Unsupported:
                        # This mode remains unavailable when the primal is differentiated.
                        continue
                    child = rule.via(query) if rule.via is not None else None
                    if child is not None:
                        subgoal, actuals = answer_call(child, self.graph.structure.backend)
                        visit(subgoal, actuals, (*path, rule), ancestors | {key}, records)

        held = []
        for goal, args in roots:
            records = {}
            visit(goal, args, (), set(), records)
            held.append(records)
        return tuple(held)

    def checked(self, query, result, index, output_dtype):
        """Measure a root solve against its original coefficient, column by column."""
        least_squares = isinstance(query, LeastSquares)
        if not isinstance(query, (Apply, LeastSquares)):
            return result
        a = query.operator if least_squares else coefficient(query.operator)
        if a is None:
            return result

        def action(operator, vector, *, adjoint=False):
            goal = self.graph.residuals.get((index, adjoint))
            if goal is not None:
                _, args = answer_call(
                    Apply(operator=operator, vector=vector), self.graph.structure.backend
                )
                return self.instantiate(self.choice[goal], args).value
            try:
                return operator.matvec(vector)
            except Unsupported as error:
                name = "lstsq" if least_squares else "solve"
                raise PlanningError(
                    f"{name}(K, b)",
                    "K",
                    (f"cannot measure the backward error of the original coefficient: {error}",),
                    ("provide a coefficient with a direct action, or pass verify_residuals=False",),
                ) from error

        def coefficient_norm():
            # Frobenius/sqrt(rank upper bound) is a lower bound on ||A||₂.
            # A loose upper bound cannot validate a joint backward-error claim.
            try:
                bound = a.norm_bound() if least_squares else a.norm_bounds().lower
            except CapabilityRefusal:
                # Search planned the norm helper because the target refuses this bound.
                bound = None
            if bound is None and not least_squares:
                for source in updates.gram_norm_sources(a):
                    retained = self.forms.get(
                        Form(operand(source, self.graph.structure.backend), forms.dense)
                    )
                    if retained is not None and (lower := retained.norm_bounds().lower) is not None:
                        return lower
                bound = updates.shifted_product_lower_bound(a)
            goal = self.graph.residuals.get((index, None))
            if bound is None and goal is not None:
                _, args = answer_call(Norm(operator=a), self.graph.structure.backend)
                frobenius = self.instantiate(self.choice[goal], args).value
                return (
                    frobenius
                    if least_squares
                    else frobenius / max(1, min(map(int, a.shape))) ** 0.5
                )
            return bound

        b = query.vector
        backend = self.graph.structure.backend
        if isinstance(b, Operator):
            goal = self.graph.residuals[index, "rhs"]
            _, args = answer_call(RightHandSideEntries(operator=b), backend)
            b = self.instantiate(self.choice[goal], args).value
        # Measure the value the caller will receive, with the residual arithmetic
        # still in working precision. Keep the unrounded value for AD and reuse.
        solution = result.value
        if output_dtype is None:
            output_dtype = solution.dtype
        elif output_dtype != solution.dtype:
            solution = cast_precision(cast_precision(solution, output_dtype), solution.dtype)
        if isinstance(query, Apply):
            columns = action_shape(query.operator, query.vector)[1]
            # Residual norms use one flat vector per RHS, even when the result is
            # presented in the tensor domain of a matrix cut.
            b = b.reshape((a.shape[0], *columns))
            solution = solution.reshape((a.shape[1], *columns))
        # A method may require wider residual arithmetic for this solve alone.
        # This must check the rounded public answer against the original inputs.
        floor = getattr(query.method, "residual_dtype", None)
        if floor is not None:
            dtype = promoted_working_dtype(solution.dtype, floor)
            solution = kernels.astype(solution, dtype=dtype)
            b = kernels.astype(b, dtype=dtype)
            a = map_leaves(
                a,
                lambda _, v: kernels.astype(v, dtype=dtype) if v.dtype.kind in "fc" else v,
            )
        ax = action(a, solution)
        if least_squares and query.rtol is not None:
            form = Form(operand(a, self.graph.structure.backend), forms.isometric)
            left, magnitudes, _ = singular_parts(self.forms.get(form, a))
            keep = kept_singular_values(magnitudes, query.rtol)
            projected = left.H.matvec(b - ax)
            mask = keep if len(projected.shape) == 1 else keep[:, None]
            projected = kernels.where(mask, projected, 0)
            maximum = kernels.max(magnitudes) if int(magnitudes.shape[0]) else 0
            error = checks.projected_error(projected, solution, b, maximum)
        elif least_squares:
            witness = None
            if query.method is not None:
                goal, args = self.graph.roots[index]
                direction = self.norm_directions.get((self.choice[goal], args))
                witness = (direction, action(a, direction)) if direction is not None else None
            # The physical Aᴴ r can underflow and pass as stationary. Apply Aᴴ to scaled parts.
            norm = coefficient_norm()
            bounds = [(checks.quotient(ax, solution),)]
            if query.method is None and norm is not None:
                bounds.append((norm,))
            if witness is not None:
                bounds.append((checks.quotient(witness[1], witness[0]),))
            residual = checks.residual(ax, b, bounds)
            images = tuple(action(a.H, vector, adjoint=True) for _, vector in residual.parts)
            normal = checks.combine(residual, images)
            power, normal_residual = normal[0]
            error = checks.least_squares_error(ax, normal_residual, solution, b, norm, power=power)
        else:
            error, residual_norm, rhs_norm = checks.backward_error_metrics(
                ax, solution, b, coefficient_norm()
            )
        diagnostics = (*result.diagnostics, ("backward_error", error))
        if not least_squares:
            diagnostics = (
                *diagnostics,
                ("residual_norm", residual_norm),
                ("rhs_norm", rhs_norm),
            )
        if query.method is None:
            # Least squares tests stationarity with Aᴴr/‖A‖ or the retained
            # Uᴴr. Both have the scale of a residual and vanish at a minimizer,
            # even when r itself is nonzero. Only the relative cutoff is shared.
            cutoff = checks.solve_tolerance(max(a.shape, key=int), output_dtype)
            valid = require(error <= cutoff, per_column=True)
        else:
            method = query.method
            rtol = methods.iteration_tolerance(method, output_dtype)
            if least_squares:
                holds = checks.least_squares_converged(
                    ax,
                    normal,
                    result.value,
                    b,
                    rtol,
                    method.atol,
                    residual=residual,
                    witness=witness,
                )
            else:
                holds = checks.within_tolerance(ax, b, rtol, method.atol)
            valid = require(holds, Status.NOT_CONVERGED, per_column=True)
        return self.builder.result(
            guard(result.value, valid),
            diagnostics,
            columns=b.shape[1:],
        )

    def resolver(self, body, bound, calls, forwarded=None, saved=None):
        """Resolve fragment values, substituting its inputs and its sub-query calls."""
        holes = {
            out: (goal, arguments, components(answer), columns)
            for goal, arguments, answer, columns, _ in calls
            for out in components(answer)
        }
        instructions = {out: ins for ins in body for out in ins.outputs}

        def region(old, params, times, columns):
            def trace(*params):
                nested = Fragments(current(), self.graph, self.choice)
                inner = dict(bound)
                inner.update(zip(old.params, params, strict=True))
                get = nested.resolver((*body, *old.body), inner, calls, saved=saved)
                outputs = tuple(guard(get(v), get(old.status)) for v in old.results)
                if nested.forms:
                    outer = set(self.builder.inputs)
                    outer.update(v for ins in self.builder.body for v in ins.outputs)
                    for form, result in nested.forms.items():
                        _, leaves = separate_inputs(
                            result, backend=form.operators.structure.backend
                        )
                        if outer.issuperset(leaves) and outer.issuperset(form.operators.values):
                            self.forms[form] = result
                            if form in nested.requested_forms:
                                self.requested_forms.add(form)
                return outputs

            return self.builder.region(trace, tuple(params), times=times, columns=columns)

        def replay(value):
            if value in holes:
                goal, arguments, outputs, columns = holes[value]
                actuals = []
                for argument in arguments:
                    actuals.append(self.builder.boundary((yield argument), columns))
                result = self.instantiate(self.choice[goal], tuple(actuals), saved)
                if forwarded is not None:
                    forwarded.update(result.diagnostics)
                mapped = tuple(self.builder.boundary(v, columns) for v in components(result.value))
            else:
                ins = instructions[value]
                outputs = ins.outputs
                declaration = kernels.declaration(ins.op)
                specs = declaration.regions(*ins.inputs, **dict(ins.static))
                regions = {spec.position: spec for spec in specs}
                operands = []
                for i, v in enumerate(ins.inputs):
                    if isinstance(v, Region):
                        spec = regions[i]
                        params = []
                        for source, shape in spec.parameters:
                            params.append(
                                Value(shape, source.dtype, repeats=(yield source).repeats)
                            )
                        operands.append(
                            region(v, params, spec.times, declaration.per_column_status)
                        )
                    else:
                        operands.append((yield v))
                if ins.op == "guard":
                    first, *guards = operands
                    # A subquery boundary may have reduced column guards to scalars.
                    replaced = {
                        bound[g]
                        for g in ins.inputs[0].guards
                        if g in bound and g not in ins.inputs[1:]
                    }
                    inherited = (g for g in first.guards if g not in replaced)
                    operands = (first, *dict.fromkeys((*inherited, *guards)))
                mapped = self.builder.emit(
                    ins.op, *operands, per_column=ins.outputs[0].per_column, **dict(ins.static)
                )
            bound.update(zip(outputs, mapped, strict=True))

        def resolve(value):
            if value in bound:
                return bound[value]
            # Resume each instruction after visiting its operands in their original order.
            stack = [(value, replay(value))]
            resolved = None
            while stack:
                current_value, visit = stack[-1]
                try:
                    dependency = visit.send(resolved)
                except StopIteration:
                    stack.pop()
                    resolved = bound[current_value]
                else:
                    if dependency in bound:
                        resolved = bound[dependency]
                    else:
                        stack.append((dependency, replay(dependency)))
                        resolved = None
            return bound[value]

        return resolve

    def _mapped_form(self, candidate, arrays, saved):
        backend = self.graph.structure.backend
        stack = bind_inputs(candidate.goal.operators.structure, arrays)
        ((need, pinned),) = candidate.forms
        producer = pinned or self.choice[need]
        template, leaves = separate_inputs(producer.result, backend=backend)
        if not leaves:
            return stack.with_block(bind_inputs(template, ()))

        layout = template

        def factor_block(*slices):
            nonlocal layout
            block = stack.bind_block(slices if arrays else ())
            inputs = operand(block, backend).values
            nested = Fragments(current(), self.graph, self.choice)
            form = nested.instantiate(producer, inputs, saved)
            # The arrays of a form can coincide, so its own layout reads the mapped results.
            bind_tree_occurrences(producer.result, form)
            layout, values = separate_inputs(form, backend=backend)
            return values

        outputs = kernels.map(
            factor_block, arrays or (kernels.arange(n=stack.num_blocks),), count=stack.num_blocks
        )
        return stack.with_block(bind_inputs(layout, components(outputs)))

    def instantiate(self, candidate, actuals, saved=None):
        key = candidate, actuals
        if key in self.calls:
            return self.calls[key]
        bound = dict(zip(candidate.params, actuals, strict=True))
        if self.graph.saved_inputs:
            # A retained form lives on the enclosing Factored operator. Keep its
            # input bindings available when a rule delegates to a smaller operand.
            saved = (saved or {}) | {v: x for v, x in bound.items() if v in self.graph.saved_inputs}
            bound = saved | bound
        # A dependency on the element form requires a map. A dependency on the
        # same each(form) of an equivalent stack already supplies all its blocks.
        if isinstance(candidate.goal, Form) and any(
            form.shape == candidate.goal.shape.element for form, _ in candidate.forms
        ):
            self.calls[key] = self._mapped_form(candidate, actuals, saved)
            return self.calls[key]
        backend = candidate.operator.structure.backend
        forwarded = {} if candidate.forwarded_call is not None else None
        resolve = self.resolver(candidate.body, bound, candidate.holes, forwarded, saved)
        for form, producer in candidate.forms:
            inputs = tuple(resolve(v) for v in form.operators.values)
            chosen = producer or self.choice[form]
            actual_form = self.instantiate(chosen, inputs, saved)
            if not isinstance(candidate.goal, Form) and form not in candidate.intermediate_forms:
                while chosen.rule is None and chosen.forms:
                    (stronger,) = chosen.forms
                    chosen = self.choice[stronger[0]]
                source = bind_inputs(form.operators.structure, inputs)
                self.requested_forms.add(Form(operand(source, backend), chosen.goal.shape))
            template = producer.result if producer is not None else self.graph.placeholders[form]
            bound.update(bind_tree_occurrences(template, actual_form))
        result = candidate.result
        if isinstance(result, Output):
            values = tuple(resolve(v) for v in components(result.value))
            if candidate.rule is scalar_arithmetic:
                children = [
                    self.calls[self.choice[g], tuple(bound[v] for v in args)]
                    for g, args, *_ in candidate.holes
                ]
                diagnostics = measurements(make_query(candidate.goal, actuals), children)
            else:
                diagnostics = tuple((n, resolve(v)) for n, v in result.diagnostics)
            value = values if isinstance(result.value, tuple) else values[0]
            if forwarded:
                diagnostics = tuple((forwarded | dict(diagnostics)).items())
            columns = ()
            for name, rhs in candidate.goal.arguments:
                if name == "vector":
                    if candidate.goal.query in (Apply, QuadraticForm):
                        if isinstance(rhs, InputLayout):
                            rhs = rhs.tree
                        _, columns = action_shape(candidate.goal.operator.structure.tree, rhs)
                    else:
                        columns = rhs.shape[1:]
                    break
            if candidate.goal.query is JointQuery:
                # The projection of each answer will collect its component guards.
                output = Output(value, resolve(result.status))
            else:
                output = self.builder.result(
                    value,
                    diagnostics,
                    columns=columns,
                    rule=candidate.rule.name if candidate.rule else candidate.goal.query.__name__,
                )
            if candidate.norm_direction is not None:
                self.norm_directions[key] = resolve(candidate.norm_direction)
            if candidate.held:
                self.held[key] = {name: resolve(v) for name, v in candidate.held.items()}
        else:
            structure, values = separate_inputs(result, backend=backend)
            output = bind_inputs(
                structure, tuple(self.builder.boundary(resolve(v), False) for v in values)
            )
            if isinstance(candidate.goal, Form) and candidate.rule is not None:
                source = bind_inputs(candidate.goal.operators.structure, actuals)
                form = Form(operand(source, backend), candidate.goal.shape)
                self.forms[form] = output
        self.calls[key] = output
        return output
