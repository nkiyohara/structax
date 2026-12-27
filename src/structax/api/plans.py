"""Compiled plans and their execution boundary."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cached_property, lru_cache, partial
from html import escape
from math import prod
from types import MappingProxyType
from typing import Any, Literal, overload

from ..algebra import TensorNetwork
from ..algebra.canonical import canonicalize
from ..backends import by_name
from ..backends.base import Backend
from ..backends.batching import batch_implicit, execute_chunks
from ..errors import PlanningContext, PlanningError, SearchBudgetExceeded
from ..fields import map_container
from ..ir import Diagram, Output, Program, ProgramText, Value, format_program, run
from ..ir.layout import input_slots
from ..ir.program import dependencies, live
from ..ir.runtime import requested_mode, run_batch, validate_target
from ..kernels.cost import Cost, JointCost, Work
from ..limits import Limits, strict_bool
from ..methods import Method
from ..operators import Operator
from ..operators.expressions import is_real
from ..planner import report
from ..planner.assemble import Assembled, FormationError, ResourceLimit
from ..planner.autotune import (
    StageTelemetry,
    TuningResult,
)
from ..planner.diagnose import planning_error
from ..planner.differentiate import FORWARD, Objective, joint, slot_objective
from ..planner.extract import assemble_feasible, extract
from ..planner.forward import Forward
from ..planner.goals import Candidate, Goal, GoalGraph, RewriteStep, operand
from ..planner.pullback import Reverse
from ..planner.search import search
from ..planner.semantics import DerivativeSemantics
from ..planner.structure import (
    Batch,
    InputLayout,
    bind_inputs,
    separate_inputs,
    separated_slots,
    strong_arrays,
)
from ..properties import Property, hermitian, symmetric
from ..queries import Query
from ..result import Diagnostics, Result, result_values
from ..rules import Rule, Rules
from ._batch_cost import _batch_cost, _batch_work
from ._derivative_diagram import derivative_graph
from ._types import _K, _Q, ResultTree, _QueryRoot, _Tree
from .recording import _inspection, _promises_html


def _error_policy(errors):
    if errors not in ("nan", "raise", "warn"):
        raise ValueError('errors must be "nan", "raise" or "warn"')
    return errors


def clear_plan_caches():
    """Discard cached plans."""
    _compile_plan.cache_clear()
    _requested_plan.cache_clear()
    Plan._named.cache_clear()


@lru_cache(maxsize=128)
def _compile_plan(
    structure, rules, limits, verify_residuals, default_dtype, binding=None, mask=None
):
    """Include the immutable execution environment in the static cache key."""
    environment = binding or rules.bind(by_name(structure.backend))
    with environment.use():
        return _build_plan(structure, rules, limits, verify_residuals, default_dtype, mask)


@lru_cache(maxsize=128)
def _requested_plan(plan, objective):
    """Share an assembly by mask and keep each caller's explanation immutable."""
    if plan.objective == objective:
        return plan
    if plan.objective.mask != objective.mask:
        raise ValueError("The cached plan has a different optimization objective")
    return replace(plan, objective=objective)


@dataclass(frozen=True)
class _PlanFailure(PlanningContext):
    graph: GoalGraph
    work: Work | None


@contextmanager
def _diagnose_plan(resolve_names):
    """Resolve caller-specific names only on failure, outside the static plan cache."""
    try:
        yield
    except PlanningError as error:
        context = error.context
        if not isinstance(context, _PlanFailure):
            raise
        graph = context.graph
        with graph.rules.bind(by_name(graph.structure.backend)).use():
            names = resolve_names(graph) if resolve_names else None
            if error.details().get("no_policy") or context.work is not None:
                error = planning_error(graph, work=context.work, names=names, context=context)
            raise report.with_key_options(graph, error) from None


def _build_plan(structure, rules, limits, verify_residuals, default_dtype, mask):
    graph = search(
        structure,
        rules,
        limits,
        verify_residuals=verify_residuals,
        default_dtype=default_dtype,
        alternatives="preserve" if mask is not None else "defer",
    )
    try:
        if mask is None:
            assembled = assemble_feasible(graph, extract(graph))
            price = None
        else:
            assembled, price = joint(graph, by_name(structure.backend), mask)
    except SearchBudgetExceeded:
        raise
    except PlanningError as error:
        work = error.context.work if isinstance(error.context, ResourceLimit) else None
        details = error.details()
        if isinstance(error, FormationError) and mask is None:
            # Replay has exhausted the alternatives. Validate remedies against
            # the complete forward request, including its other resource caps.
            graph = error.rejected_graph(graph)
            details = {"no_policy": True}
        raise PlanningError(
            error.query,
            error.where,
            error.missing,
            error.options,
            details=details,
            context=_PlanFailure(graph, work),
        ) from None
    return Plan(
        structure,
        assembled,
        rules,
        limits,
        objective=slot_objective(structure, mask),
        joint_cost=price,
    )


@contextmanager
def _diagnose_limits(graph):
    """Translate measured resource failures at the public derivative boundary."""
    try:
        yield
    except PlanningError as error:
        if isinstance(error.context, ResourceLimit) and error.context.work is not None:
            raise planning_error(graph, work=error.context.work) from None
        raise


def _pack(template, leaves):
    if isinstance(template, Mapping):
        return {key: _pack(child, leaves) for key, child in template.items()}
    if isinstance(template, (list, tuple)):
        return map_container(template, lambda _, child: _pack(child, leaves))
    return next(leaves)


def _records(outputs):
    return tuple((r.value, r.status, tuple(v for _, v in r.diagnostics)) for r in outputs)


def _partition(program, shared):
    """Split at the live boundary of the invariant subgraph, including region captures."""
    if not any(shared):
        return Program((), (), ()), program
    invariant = {v for v, keep in zip(program.inputs, shared, strict=True) if keep}
    once, mapped = [], []
    for ins in program.body:
        if invariant.issuperset(dependencies(ins.inputs)):
            invariant.update(ins.outputs)
            once.append(ins)
        else:
            mapped.append(ins)
    roots = tuple(v for result in program.results for v in result.leaves())
    _, boundary = live(mapped, roots, program.inputs)
    # These registers are raw intermediates. The mapped program still owns
    # every status join and mask, including those reading invariant checks.
    prefix = Program(
        tuple(v for v in program.inputs if v in invariant),
        tuple(once),
        (Output(boundary, boundary[0]),) if boundary else (),
    )
    lanes = Program((*program.inputs, *boundary), tuple(mapped), program.results)
    return prefix, lanes


def _shared_inputs(query):
    return tuple(prod(a.shape[:n]) == 1 for a, n in zip(query.arrays, query.ndims, strict=True))


def _output_labels(tree):
    def labels(value, prefix):
        if isinstance(value, Mapping):
            return [
                label
                for k, v in value.items()
                for label in labels(v, f"{prefix}.{k}" if prefix else str(k))
            ]
        if isinstance(value, (tuple, list)):
            return [label for i, v in enumerate(value) for label in labels(v, f"{prefix}[{i}]")]
        return [prefix]

    return labels(tree, "")


@dataclass(frozen=True, repr=False, eq=False)
class Plan:
    """A way to answer queries of one structure, made without looking at values.

    Call it with queries of that structure to get their values, as `stx.compute`
    returns them, or use `results` to keep each status. A plan is static: it holds no
    arrays, so `jax.jit` can close over it, and one plan answers every set of arrays
    of its structure.
    """

    _layout: InputLayout
    _assembled: Assembled
    rules: Rules
    limits: Limits
    tuning: TuningResult | None = None
    objective: Objective = FORWARD
    joint_cost: JointCost | None = None
    _names: tuple = ()
    _batch_text: str | None = None
    _abstract: Literal["single", "batch", "builder"] | None = None

    @lru_cache(maxsize=128)
    def _named(self, paths, batch_text):
        return replace(self, _names=paths, _batch_text=batch_text)

    _backend: Backend = field(init=False)
    _reverse: Reverse = field(init=False)
    _forward: Forward = field(init=False)
    _call: Callable[..., Any] = field(init=False)
    _rules_used: tuple[Rule, ...] = field(init=False)
    _methods: tuple[type[Method], ...] = field(init=False)

    def __post_init__(self):
        backend = by_name(self._layout.backend)
        reverse, forward = Reverse(self._assembled, backend), Forward(self._assembled, backend)
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "_reverse", reverse)
        object.__setattr__(self, "_forward", forward)
        object.__setattr__(self, "_rules_used", report.rules_used(self._assembled))
        object.__setattr__(self, "_methods", report.methods_used(self._assembled))
        object.__setattr__(
            self,
            "_call",
            backend.implicit(
                self._primal, vjp=self._backward, jvp=self._tangent, second=self._mixed_rule
            ),
        )
        self._prepare_binding()

    @property
    def backend(self) -> Backend:
        return self._backend

    @cached_property
    def _cancellations(self):
        """Orthonormal generators the network canonicalizer contracted before planning.

        Each is a promise the plan relies on, with the rule that consumed it. The
        generator is no longer part of the structure, so its step names no operands.
        """
        records = []
        for location, op in report.locations(self._assembled.graph).items():
            if isinstance(op, TensorNetwork):
                for coeff in op._coefficients:
                    for prop, side in coeff.cancellations:
                        rule = Rule(
                            kind="rewrite",
                            name=f"{prop.name}_cancel",
                            body=canonicalize,
                            statement=f"Contract orthonormal {side}.",
                            proof=(
                                "Structax.Hypergraph.isometry_cancel"
                                if prop.name == "isometric"
                                else "Structax.Hypergraph.unitary_cancel"
                            ),
                            when=prop,
                        )
                        path = f"{location} (cancelled with its adjoint)"
                        records.append(((path, prop), RewriteStep(rule, None, None, None, None)))
        return tuple(records)

    def __repr__(self) -> str:
        queries, rules = self._root_count, len(self.rules_used)
        counts = f"{queries} {'query' if queries == 1 else 'queries'}, "
        counts += f"{rules} {'rule' if rules == 1 else 'rules'}"
        methods = ", ".join(method.__name__ for method in self.methods)
        mode = f"methods=({methods})" if methods else "exact"
        return f"Plan({counts}, {mode})"

    def compile(self, **kwargs) -> "CompiledPlan":
        """Compile flat numerical calls while binding shared query inputs on the host.

        Keywords go to `jax.jit` or `torch.compile`. NumPy has no compiler; its
        compiled plan runs this plan, behind the same interface. On compiler
        backends the existing choices must support the requested target: compiled
        execution, or the plan's ordered mode combination that includes it, on its
        device and TF32 setting, at the precision the backend provides now. An
        unsupported choice raises Unsupported before tracing and names the
        instruction. Compilation never searches again: to search for alternatives,
        plan with rules.with_kernels(rules.kernels, mode="compiled").
        """
        if self._abstract:
            raise TypeError(
                "Cannot compile a jax.ShapeDtypeStruct plan. Plan with real arrays first."
            )
        compile_call = self.backend.compiler
        if compile_call is None:
            return CompiledPlan(self, self._call, self._batch_records)
        validate_target(
            self._program,
            self.rules.bind(self.backend),
            mode=requested_mode(self.rules.mode, "compiled"),
        )

        # A scalar plan can serve different batch layouts. Bind each mapped
        # pullback before compiler capture, without closing over any tensors.
        @lru_cache(maxsize=16)
        def bind(shape, ndims, width, shared):
            return compile_call(self._bind_batch(shape, ndims, width, shared), **kwargs)

        def batch_call(queries, arrays):
            return self._batch_records(queries, arrays, bind=bind)

        return CompiledPlan(self, compile_call(self._call, **kwargs), batch_call)

    def _primal(self, *arrays):
        """Run the plan: each answer's value, status and diagnostics, then the arrays of
        the forms it chose, which the derivatives hold."""
        records = run(self._program, arrays, self.backend)
        answers = _records(records[: self._root_count])
        return answers, tuple(r.value for r in records[self._root_count :])

    def _empty_batch(self, *arrays):
        def empty(value):
            if isinstance(value, tuple):
                return tuple(map(empty, value))
            return self.backend.kernels["zeros"](
                arrays[0], shape=(0, *map(int, value.shape)), dtype=value.dtype
            )

        count = self._root_count
        return (
            tuple(
                (empty(r.value), empty(r.status), tuple(empty(v) for _, v in r.diagnostics))
                for r in self._program.results[:count]
            ),
            tuple(empty(r.value) for r in self._program.results[count:]),
        )

    def _check_batch_work(self, count, work=None, *, resolve_names=None):
        if self.limits.max_flops is None and self.limits.max_stored_entries is None:
            return
        if work is None:
            work = self.joint_cost.total if self.joint_cost is not None else self._program.work
        for name in ("flops", "stored_entries"):
            limit = self.limits.max_flops if name == "flops" else self.limits.max_stored_entries
            measured = count * getattr(work, name)
            if limit is not None and measured > limit:
                graph = self._assembled.graph
                names = resolve_names(graph) if resolve_names else None
                raise planning_error(graph, work=_batch_work(work, count), names=names)

    def _validate_batched_target(self):
        """A plan searched for a mode tuple with "batched" keeps that target when mapped.

        Other plans map through the backend's own transforms, as before. Check on
        every batched call: available precision, such as JAX x64, can change between
        calls. Never replans.
        """
        modes = self.rules.mode if isinstance(self.rules.mode, tuple) else (self.rules.mode,)
        if "batched" in modes:
            validate_target(
                self._program,
                self.rules.bind(self.backend),
                mode=requested_mode(self.rules.mode, "batched"),
            )

    def _batch_records(self, queries, arrays, *, bind=None):
        # Batch layout belongs to this binding, not the cached scalar plan or
        # checkpoint. Compiled and eager callers both enter here.
        self._validate_batched_target()
        count = prod(queries.shape)
        self._check_batch_work(count)
        width = min(count, getattr(queries, "chunk_size", count))
        if bind is None:
            bind = self._bind_batch
        return bind(queries.shape, queries.ndims, width, _shared_inputs(queries))(arrays)

    def _bind_batch(self, shape, ndims, width, shared):
        count = prod(shape)
        prefix, lanes = _partition(self._program, shared if count else ())
        backend = self.backend
        call = self._mapped_call(lanes, count) if backend.supports_implicit_ad else None

        def prepare(*args):
            return run(prefix, args, backend)[0].value

        def execute(*args):
            if call is not None:
                return call(*args)[0]
            outputs = run_batch(lanes, args, backend, count=args[0].shape[0])
            return _records(outputs[: self._root_count])

        def restore(value):
            if isinstance(value, tuple):
                return tuple(map(restore, value))
            return value.reshape(shape + tuple(value.shape[1:]))

        def evaluate(arrays):
            fixed = ()
            if prefix.results:
                inputs = tuple(
                    a.reshape(a.shape[n:])
                    for a, n, keep in zip(arrays, ndims, shared, strict=True)
                    if keep
                )
                fixed = backend.cache_factors(prepare, *inputs).restore()
            return restore(execute_chunks(backend, execute, arrays, ndims, shape, width, fixed))

        return evaluate

    def __call__(self, queries, /, *arrays, errors: Literal["nan", "raise", "warn"] = "nan"):
        """Return values using the failure policy of `stx.compute`."""
        if arrays or (
            self._abstract and hasattr(queries, "dtype") and not isinstance(queries, Query)
        ):
            if self._abstract == "builder":
                raise TypeError(
                    "The plan slots differ from the builder arguments. "
                    "Pass f.build_queries(...) to the plan or call f(...) directly."
                )
            if self._abstract == "batch":
                raise TypeError("Pass stx.batch(...) with real arrays to this batch plan")
            if not self._abstract or len(arrays) + 1 != len(input_slots(self._layout)):
                raise TypeError("Expected one real array per input slot of a ShapeDtypeStruct plan")
            queries = bind_inputs(self._layout, (queries, *arrays))
        policy = _error_policy(errors)
        return self._values(self.results(queries), policy)

    @cached_property
    def _solve_tolerances(self):
        return report.solve_tolerances(self._assembled)

    def _values(self, results, policy):
        describe = policy in ("raise", "warn") and not self.backend.is_compiling()
        tolerances = self._solve_tolerances if describe else ()
        return result_values(results, policy, tolerances)

    @overload
    def results(self, queries: Query | TensorNetwork, /) -> Result[Any]: ...

    @overload
    def results(self, queries: tuple[Query, Query], /) -> tuple[Result[Any], Result[Any]]: ...

    @overload
    def results(
        self, queries: tuple[Query, Query, Query], /
    ) -> tuple[Result[Any], Result[Any], Result[Any]]: ...

    @overload
    def results(
        self, queries: tuple[Query, Query, Query, Query], /
    ) -> tuple[Result[Any], Result[Any], Result[Any], Result[Any]]: ...

    @overload
    def results(self, queries: tuple[Query, ...], /) -> tuple[Result[Any], ...]: ...

    @overload
    def results(self, queries: list[_Q], /) -> list[Result[Any]]: ...

    @overload
    def results(self, queries: Mapping[_K, Query], /) -> dict[_K, Result[Any]]: ...

    @overload
    def results(self, queries: _QueryRoot[_Tree], /) -> ResultTree: ...

    def results(self, queries: _QueryRoot, /) -> ResultTree:
        """Answer queries of this plan's structure, keeping each status.

        Args:
            queries: A query tree of the structure the plan was made for, with any
                arrays of matching shapes and dtypes.

        Returns:
            A `Result` for each query, in the shape of `queries`.
        """
        return self._answer_queries(queries, call=self._call, batch_call=self._batch_records)

    def diagram(
        self,
        *,
        format: Literal["mermaid", "dot"] = "mermaid",
        show_checks: bool = False,
        derivative: Literal["reverse", "forward"] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
    ) -> Diagram:
        """Draw the plan's computation as a graph of kernels, from inputs to outputs.

        Args:
            format: The default text form, ``"mermaid"`` or Graphviz ``"dot"``.
            show_checks: Set to True to include every
                check, diagnostic and status.
            derivative: ``"reverse"`` or ``"forward"`` to draw the derivative
                program instead.
            input_names: Labels for the inputs, in order.
            output_names: Labels for the outputs, in order.

        Returns:
            A `Diagram`, which renders in notebooks and saves as Mermaid, DOT, SVG,
            PNG or PDF.

        Examples:
            >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
            >>> diagram = stx.plan(stx.solve(K, np.ones(2))).diagram()
            >>> print(repr(diagram))
            Diagram(format='mermaid', nodes=10)
            >>> print(diagram.source.splitlines()[:3])
            ['flowchart LR', '  v0["K: f32[n]"]', '  v1["y: f32[n]"]']
            >>> print(diagram.save("solve.mmd"))
            solve.mmd
        """
        from ..ir import render_diagram

        program, input_names, output_names = self._display_program(
            derivative, input_names, output_names
        )
        return render_diagram(
            program,
            objective=self._objective_label(),
            format=format,
            show_checks=strict_bool(show_checks, "show_checks"),
            input_names=input_names,
            output_names=output_names,
        )

    def program(
        self,
        *,
        show_checks: bool = False,
        derivative: Literal["reverse", "forward"] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
    ) -> ProgramText:
        """Show the plan's program as experimental, display-only SSA text.

        Nothing is executed. Each line assigns one kernel instruction to a register,
        with its work in the input sizes as a trailing comment. The options are those
        of `diagram`, without ``format``.

        Args:
            show_checks: False omits the check instructions and marks each value
                with the checks that guard it, after a first line
                ``// checks omitted: use show_checks=True``. True includes the
                checks, diagnostics and statuses.
            derivative: ``"reverse"`` or ``"forward"`` to show the derivative program.
            input_names: Labels for the inputs, including derivative seeds, in order.
                Repeated labels receive numeric suffixes. Internal registers skip input names.
            output_names: Labels for the outputs, in order.

        Returns:
            A `ProgramText` for notebooks or text files. The text has no stable
            syntax, parser or round trip, and a hash of it is not a verification
            fingerprint.

        Examples:
            >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
            >>> plan = stx.plan(stx.solve(K, np.ones(2)))
            >>> print(plan.program(output_names=["x"]))
            // checks omitted: use show_checks=True
            program(K: f32[n], y: f32[n]) {  # n=2
              %0 = isfinite(K)  # n
              %1 = constant(dtype=f32, value=0)
              %2 = ne(K, %1)  # n
              %3 = logical_and(%0, %2)  # n
              %4 = constant(dtype=f32, value=1)
              %5 = where(%3, K, %4)  # n
              %6 = div(y, %5)  ! unresolved, positive_definite, residual, finite  # n
              return (x=%6)
            }
            >>> full = plan.program(show_checks=True)
            >>> print("backward_error=" in full.source)
            True
        """
        show_checks = strict_bool(show_checks, "show_checks")
        # Only the requested derivative engine needs a private compilation cache.
        view = self if derivative is None else copy(self)
        if derivative == "reverse":
            object.__setattr__(view, "_reverse", Reverse(self._assembled, self.backend))
        elif derivative == "forward":
            object.__setattr__(view, "_forward", Forward(self._assembled, self.backend))
        program, input_names, output_names = view._display_program(
            derivative, input_names, output_names
        )
        source = format_program(
            program,
            show_checks=show_checks,
            input_names=input_names,
            output_names=output_names,
        )
        if not show_checks:
            source = "// checks omitted: use show_checks=True\n" + source

        def reference():
            from ..serialization.summary import plan_reference

            # Saving may cache explanation metadata. Keep it on a shallow copy.
            return plan_reference(copy(self))

        return ProgramText(source, reference)

    def _display_program(self, derivative, input_names, output_names):
        tree = self._layout.tree
        names = (
            _output_labels(tree)
            if isinstance(tree, Mapping)
            else [f"output {i}" for i in range(self._root_count)]
        )
        primal_names = report.input_labels(self._assembled.graph)
        if derivative is None:
            input_names = primal_names if input_names is None else input_names
            program = replace(self._program, results=self._program.results[: self._root_count])
            if output_names is None and isinstance(tree, Mapping):
                output_names = names
        else:
            if input_names is not None and len(input_names) >= len(primal_names):
                primal_names = input_names[: len(primal_names)]
            program, inputs, outputs = derivative_graph(self, derivative, names, primal_names)
            input_names = inputs if input_names is None else input_names
            output_names = outputs if output_names is None else output_names
        return program, input_names, output_names

    def _prepare_binding(self):
        bind, call = self.backend.prepare_binding(
            self._layout.tree, len(input_slots(self._layout)), self._call
        )
        object.__setattr__(self, "_bind_tensors", bind)
        object.__setattr__(self, "_call", call)

    def _bind_queries(self, queries):
        if (
            self._bind_tensors is not None
            and not isinstance(queries, Batch)
            and self.backend.is_compiling()
        ):
            return self._layout, self._bind_tensors(queries)
        return separate_inputs(queries)

    def _answer_queries(self, queries, *, call, batch_call):
        structure, arrays = self._bind_queries(queries)
        if structure != self._layout:
            paths = separated_slots(self._layout, structure)
            if paths:
                message = (
                    f"This plan shares one array at queries{paths[0]} and queries{paths[1]}. "
                    "The call supplied distinct values at those paths."
                )
                message += by_name(structure.backend).shared_input_hint
                raise ValueError(message)
            raise ValueError("The query structure differs from this plan")
        if (inspection := _inspection.get()) is not None:
            inspection._record(
                self, arrays, batch_shape=queries.shape if isinstance(queries, Batch) else ()
            )
        arrays = strong_arrays(arrays, self.backend, self._layout)
        if isinstance(queries, Batch):
            records = batch_call(queries, arrays)
        else:
            records, _ = call(*arrays)
        answers = []
        for template, (value, status, measured) in zip(
            self._program.results[: len(records)], records, strict=True
        ):
            diagnostics = dict(zip((n for n, _ in template.diagnostics), measured, strict=True))
            axes = ("batch",) * len(queries.shape) if isinstance(queries, Batch) else ()
            if template.status.shape:
                axes += ("column",)
            answer = Result(
                value, status, Diagnostics(**diagnostics), _masked=True, status_axes=axes
            )
            answers.append(answer)
        template = self._layout.tree if isinstance(queries, Batch) else queries
        return _pack(template, iter(answers))

    @cached_property
    def telemetry(self) -> tuple[StageTelemetry, ...]:
        """Immutable stage work; tuning additionally reports planning and execution time.

        Static planning never reads a clock. Stage work is available during tracing;
        measured execution is the whole program, so stage times remain unspecified.
        """
        cost = self.cost()
        stages = [
            StageTelemetry("factor", cost.factor),
            *(StageTelemetry(name, work) for name, work in cost.queries.items()),
            StageTelemetry("checks", cost.checks),
        ]
        if self.tuning is not None:
            stages.insert(0, StageTelemetry("plan", seconds=self.tuning.plan_seconds))
            selected = next(t for t in self.tuning.candidates if t.index == self.tuning.selected)
            stages.append(StageTelemetry("execute", self._program.work, selected.seconds))
        return tuple(stages)

    @cached_property
    def _second(self):
        return Reverse(self._assembled, self.backend, second=True)

    def _mixed(self, *args):
        with _diagnose_limits(self._assembled.graph):
            return self._second.mixed(*args)

    @property
    def _mixed_rule(self):
        """The mixed rule, with the refusal a backend raises before any outer transform."""
        rule = partial(self._mixed)
        rule.refusal = self._reverse.second_order_refusal
        rule.estimated = self._reverse.estimated()
        rule.activity = True
        rule.floating_outputs = self._reverse.floating_outputs()
        return rule

    def _backward(self, *args):
        with _diagnose_limits(self._assembled.graph):
            return self._reverse.backward(*args)

    def _tangent(self, *args):
        with _diagnose_limits(self._assembled.graph):
            return self._forward.tangent(*args)

    @property
    def _program(self) -> Program:
        return self._assembled.program

    @property
    def factorizations(self):
        """Producer, source, parts and status references for each retained factorization."""
        return _snapshot(self._assembled.witnesses())

    @property
    def _forms(self) -> Mapping:
        """An isolated, read-only mapping of retained forms for inspection."""
        return MappingProxyType(_snapshot(self._assembled.forms))

    @property
    def _graph(self) -> GoalGraph:
        """An isolated snapshot; edits never affect this plan or its cached peers."""
        return _snapshot(self._assembled.graph)

    @property
    def _choice(self) -> Mapping[Goal, Candidate]:
        """A read-only mapping with independent candidate metadata."""
        return MappingProxyType(_snapshot(self._assembled.choice))

    @property
    def _root_count(self):
        return len(self._assembled.graph.roots)

    def _mapped_call(self, lanes, count):
        def primal(*args):
            outputs = run(lanes, args, self.backend)
            answers = _records(outputs[: self._root_count])
            return answers, tuple(r.value for r in outputs[self._root_count :])

        def validate(mode, _size):
            if self.limits.max_flops is not None or self.limits.max_stored_entries is not None:
                self._check_batch_work(count, self._derivative_program(mode).work)

        return batch_implicit(
            self.backend,
            primal,
            self._backward,
            self._tangent,
            self._mixed_rule,
            input_count=len(self._program.inputs),
            validate=validate,
            empty=self._empty_batch,
        )

    def explain(
        self,
        *,
        brief: bool = False,
        derivative: Literal["reverse", "forward", "hvp", "hessian"] | None = None,
    ) -> str:
        """The rules chosen, as an indented tree, with the statement and source of
        each rule, the promises relied on, and the cost.

        Args:
            brief: Show only the tree.
            derivative: Show the ``"reverse"``, ``"forward"``, ``"hvp"`` or ``"hessian"``
                program, compiled without executing arrays. Its factors are
                retained from the primal plan.

        Returns:
            The explanation.

        Examples:
            >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
            >>> print(stx.plan(stx.solve(K, np.ones(2))).explain())
            solve(K, y)
              solve_diagonal  (K)
            <BLANKLINE>
            Rules
            solve_diagonal  diag(d)⁻¹ x = x / d. ...  [Structax.Closure.inv_diagonal]
            verified  K positive_definite
            stage       | flops | stored entries | depth
            solve(K, y) |    27 |             27 |    15
            checks      |   115 |            119 |    80
            checks: full (verify_residuals=True) — compute 27 flops vs checks 115 flops; ...
        """
        if self._batch_text is not None and not brief and derivative is None:
            return self._batch_text
        return self._explain(dict(self._names) or None, brief=brief, derivative=derivative)

    def _derivative_program(self, derivative):
        if derivative in ("hvp", "hessian"):
            return self._second.scalar_program
        if derivative not in (None, "reverse", "forward"):
            raise ValueError('derivative must be "reverse", "forward", "hvp", "hessian", or None')
        with _diagnose_limits(self._assembled.graph):
            if derivative == "reverse":
                return self._reverse.scalar_program
            if derivative == "forward":
                return self._forward.program
        return None

    def _objective_label(self):
        if self.joint_cost is None:
            return ""
        return f"{self.objective.explain()}\n{self.joint_cost}"

    def _explain(self, names=None, *, brief=False, derivative=None):
        program = self._derivative_program(derivative)
        primal = report.explain(
            self._assembled,
            names,
            brief=brief,
            cancellations=self._cancellations,
            extra_relied_on=self.relied_on,
            summarize=program is None,
            derivatives=program is None,
        )
        if label := self._objective_label():
            primal = f"{label}\n{primal}"
        if program is None:
            return primal
        heading = (
            "Reverse mode (cost includes a 3× estimate for backend VJP work)"
            if derivative == "reverse"
            else "Forward mode"
        )
        engine = self._reverse if derivative == "reverse" else self._forward
        if derivative in ("hvp", "hessian"):
            engine = self._second
            heading = f"{derivative.upper()} (mixed variation, slots {engine.floating})"
        lines = ["Primal", primal, "", heading]
        assembled = self._assembled.working or self._assembled
        lines.extend(report.derivative_tree(assembled, program, engine.rules_used, names))
        lines.extend(report.derivative_lines(self._assembled, names))
        from ..ir.program import column_loops

        if count := column_loops(program):
            lines.append(f"Warning: {count} derivative column loop(s), potentially O(n^2) work")
        if not brief:
            stages = self._cost(labels=names, derivative=derivative)
            lines.extend((str(stages), report.checks_summary(self._assembled, stages)))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Show the rule tree, rule sources and promises in a notebook."""
        tree = self.explain(brief=True)
        entries = []
        for rule in self.rules_used:
            sources = "".join(
                f"<div>{label} <code>{escape(source)}</code></div>"
                for label, source in (("Proof", rule.proof), ("Reference", rule.reference))
                if source
            )
            entries.append(
                f"<dt><code>{escape(rule.name)}</code></dt>"
                f"<dd>{escape(rule.statement)}{sources}</dd>"
            )
        rules = f"<dl>{''.join(entries)}</dl>" if entries else "<p>None</p>"
        return (
            '<div><pre aria-label="Rule tree" style="overflow:auto;white-space:pre">'
            f"{escape(tree) if tree else 'No queries'}</pre>"
            f"<details><summary>Rule legend</summary>{rules}</details>"
            f"{_promises_html(self.verified, self.relied_on)}</div>"
        )

    def cost(
        self, *, derivative: Literal["reverse", "forward", "hvp", "hessian"] | None = None
    ) -> Cost:
        """Flops, stored entries and depth per stage; see `stx.cost`.

        Args:
            derivative: Price ``"reverse"``, ``"forward"``, ``"hvp"`` or ``"hessian"``.

        Examples:
            >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
            >>> cost = stx.plan(stx.solve(K, np.ones(2))).cost()
            >>> print(repr(cost))
            Cost(factor=0 flops, queries={'solve(K, y)': 27 flops}, checks=115 flops)
        """
        return self._cost(derivative=derivative)

    def _cost(
        self,
        *,
        paths: Mapping[str, str] | None = None,
        labels: Mapping[str, str] | None = None,
        batch=None,
        derivative: Literal["reverse", "forward", "hvp", "hessian"] | None = None,
    ) -> Cost:
        """The cost as a formula in the input sizes. `paths` gives a letter to the size
        of the operator at a path, as in `{"K.terms[0].factors[0]": "m"}`. A composite's
        size is a formula in its stored leaves. Name right-hand sides by `y` or
        `y[i]`. To use the objects themselves, pass them to `stx.cost(queries, names=…)`.
        `derivative` includes the primal and derivative stages. Reverse cost estimates
        backend VJP work at three times the differentiated scalar regions. `batch`
        charges every lane of a batch, and the output of its joint Hessian once."""
        if paths is not None and (
            not isinstance(paths, Mapping) or any(not isinstance(path, str) for path in paths)
        ):
            raise TypeError("To name operands, use stx.cost(queries, names={A: 'm'}).")
        program = self._derivative_program(derivative)
        stages = {}
        if derivative in ("hvp", "hessian"):
            n = sum(prod(self._program.inputs[i].shape) for i in self._second.floating)
            # Each full Hessian sweep maps over all lanes. Count independent
            # coordinates before broadcast, including cross-lane output zeros.
            size = (
                n
                if batch is None
                else sum(prod(batch.arrays[i].shape) for i in self._second.floating)
            )
            count = size if derivative == "hessian" else 1
            # One scalar cotangent contraction. Budget for a varying seed,
            # including the first pullback of its tangent, even at a zero seed.
            stages["gradient (estimate)"] = self._reverse.work
            sweep = self._second.work + self._forward.program.work + self._reverse.work + Work(n, n)
            stages["HVP sweeps (estimate)"] = Work(
                count * sweep.flops, count * sweep.stored_entries, sweep.depth
            )
            if derivative == "hessian":
                stages["Hessian output"] = Work(stored_entries=size * size)
        cost = report.cost(
            self._assembled,
            paths,
            labels=labels,
            derivative=program,
            mode=derivative,
            stages=stages,
            derivative_work=self._reverse.work if derivative == "reverse" else None,
        )
        if self.joint_cost is not None:
            cost = replace(cost, joint=self.joint_cost)
        if batch is None:
            return cost
        # The Hessian stage is sized over all lanes above. The report prefixes primal
        # labels under a derivative, so no output key can match it.
        unscaled = ("Hessian output",) if derivative == "hessian" else ()
        return _batch_cost(cost, batch.shape, batch.layout.backend, unscaled=unscaled)

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """The promises the plan uses without verifying them, as `(path, property)`
        pairs such as `("K.terms[0].factors[1]", positive_definite)`."""
        return (*report.promises(self._assembled)[1], *(pair for pair, _ in self._cancellations))

    @cached_property
    def precision(self) -> tuple[report.Precision, ...]:
        """Arithmetic and residual evidence per query, in public output order."""
        return report.precision(self._assembled)

    @property
    def derivative_semantics(self) -> tuple[DerivativeSemantics, ...]:
        """What the first derivative of each output computes, in public output order.

        Each entry has a `kind`: `"exact"`; `"approximation"`, the derivative of a
        returned random estimate with its key fixed; `"target"`, the derivative of the
        estimated quantity rather than of the estimate; or `"surrogate"`, that target
        only up to an inner tolerance. Its `order` is 1 when second derivatives are
        refused, and `parts` names the estimator behind each non-exact kind.
        """
        return self._reverse.semantics

    @property
    def exact(self) -> bool:
        """Whether every selected rule is exact."""
        return all(method.exact for method in self.methods) and all(
            rule.guarantee in {"exact", "definitional"} for rule in self.rules_used
        )

    @property
    def methods(self) -> tuple[type[Method], ...]:
        """The concrete named method classes used by this plan, each once."""
        return self._methods

    @property
    def rules_used(self) -> tuple[Rule, ...]:
        """The rules the plan uses, each once, in the order `explain` lists them, the
        facts behind the properties it relies on last, in the order of the rule set."""
        return (*self._rules_used, *(s.rule for _, s in self._cancellations))

    @property
    def rewrite_steps(self) -> tuple[RewriteStep, ...]:
        """The selected rewrite applications, with symbolic operands and their choices."""
        return (*report.rewrite_steps(self._assembled), *(s for _, s in self._cancellations))

    @property
    def verified(self) -> tuple[tuple[str, Property], ...]:
        """The promises the plan verifies at run time, reported as `VIOLATED` when false."""
        verified = report.promises(self._assembled)[0]
        locations = report.locations(self._assembled.graph)
        declared = []
        for path, prop in verified:
            op = locations.get(path)
            if op is not None and is_real(op.dtype):
                if prop == hermitian and symmetric in op.properties:
                    prop = symmetric
                elif prop == symmetric and hermitian in op.properties:
                    prop = hermitian
            declared.append((path, prop))
        return tuple(declared)


def _named_paths(graph, arrays, names, *, builder=False):
    if not names:
        return {}
    symbols = {id(v): s for v, s in zip(arrays, graph.inputs, strict=True) if s.dtype != "key"}
    backend = graph.structure.backend
    named = {}
    for op, name in names.items() if isinstance(names, Mapping) else names:
        if not isinstance(name, str) or not name:
            raise ValueError("An operand name must be a nonempty string")
        if not isinstance(op, Operator):
            symbol = symbols.get(id(op))
            if symbol is None:
                if builder:
                    continue
                raise ValueError("A named right-hand side is not part of these queries")
            named[symbol] = name
            continue
        structure, leaves = separate_inputs(op, backend=backend)
        try:
            symbolic = bind_inputs(structure, tuple(symbols[id(v)] for v in leaves))
        except KeyError:
            if builder:
                continue
            raise ValueError("A named operator is not part of these queries") from None
        named[operand(symbolic, backend)] = name
    paths, found = {}, set()
    operators = ((path, operand(op, backend)) for path, op in report.locations(graph).items())
    for locations in (operators, report.right_hand_sides(graph).items()):
        for path, subject in locations:
            if subject in named:
                paths[path] = named[subject]
                found.add(subject)
    if builder:
        # A builder may wrap an array in an operator, for example dense(A) or diag(d).
        for path, op in report.locations(graph).items():
            subject = operand(op, backend)
            if len(subject.values) == 1 and subject.values[0] in named:
                paths.setdefault(path, named[subject.values[0]])
        return paths
    if missing := named.keys() - found:
        kind = "right-hand side" if all(isinstance(v, Value) for v in missing) else "operator"
        raise ValueError(f"A named {kind} is not part of these queries")
    return paths


@dataclass(frozen=True, repr=False, eq=False)
class CompiledPlan:
    """A plan whose numerical calls run through its backend's compiler.

    Call it with queries of the plan's structure, as you would the plan. `plan` is
    the single inspection surface. Use compiled.results to keep status and diagnostics.
    """

    plan: Plan
    _call: Callable[..., Any]
    _batch_call: Callable[..., Any]

    def __call__(self, queries, /, *, errors: Literal["nan", "raise", "warn"] = "nan"):
        """Return values using the failure policy of `stx.compute`."""
        policy = _error_policy(errors)
        return self.plan._values(self.results(queries), policy)

    def results(self, queries, /) -> ResultTree:
        """Answer queries of the plan's structure through the compiled program."""
        self.plan.rules.bind(self.plan.backend).check_current()
        return self.plan._answer_queries(queries, call=self._call, batch_call=self._batch_call)

    def __repr__(self) -> str:
        return f"Compiled{self.plan!r}"


__all__ = ["CompiledPlan", "Plan"]


def _snapshot(value):
    """Copy mutable compiler containers, preserving immutable symbolic identities."""
    memo = {}
    seen = set()

    def visit(item):
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, (Value, Rule)):
            memo[id(item)] = item
        elif is_dataclass(item) and not isinstance(item, type):
            for descriptor in fields(item):
                visit(getattr(item, descriptor.name))
        elif isinstance(item, dict):
            for key, part in item.items():
                visit(key)
                visit(part)
        elif isinstance(item, (tuple, list, set, frozenset)):
            for part in item:
                visit(part)

    visit(value)
    return deepcopy(value, memo)
