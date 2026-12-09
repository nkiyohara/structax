"""Compiled plans and their execution boundary."""

import abc
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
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
from ..backends.batching import batch_implicit
from ..errors import PlanningError, SearchBudgetExceeded
from ..fields import map_container
from ..ir import Diagram, Program, Region, Value, run
from ..ir.runtime import run_batch
from ..kernels.cost import Cost
from ..limits import Limits
from ..methods import Method
from ..operators import Operator
from ..operators.expressions import is_real, operators_in
from ..planner import report
from ..planner.assemble import Assembled, LimitExceeded
from ..planner.autotune import (
    StageTelemetry,
    TuningResult,
)
from ..planner.diagnose import planning_error
from ..planner.extract import NoPlan, assemble_feasible, extract
from ..planner.forward import Forward
from ..planner.goals import Candidate, Goal, GoalGraph, RewriteStep, operand, require_query
from ..planner.pullback import Reverse
from ..planner.search import search
from ..planner.structure import (
    Batch,
    InputLayout,
    bind_inputs,
    separate_inputs,
    separated_slots,
    strong_arrays,
    torch_input_binding,
)
from ..properties import Property, hermitian, symmetric
from ..queries import Query
from ..result import Diagnostics, Result, values
from ..rules import Rule, Rules
from ._batch_cost import _batch_work
from ._derivative_diagram import derivative_graph
from ._types import _K, _Q, ResultTree, _QueryRoot, _Tree
from .recording import _inspection, _promises_html

_plan_caches = []


def _plan_cache(build):
    cached = lru_cache(maxsize=128)(build)
    _plan_caches.append(cached)
    return cached


def clear_plan_caches():
    """Discard all cached rule and network plans."""
    for cached in _plan_caches:
        cached.cache_clear()


@_plan_cache
def _compile_rule_plan(structure, rules, limits, verify_residuals, default_dtype):
    graph = search(
        structure, rules, limits, verify_residuals=verify_residuals, default_dtype=default_dtype
    )
    try:
        assembled = assemble_feasible(graph, extract(graph))
    except SearchBudgetExceeded:
        raise
    except PlanningError as error:
        if isinstance(error, NoPlan):
            error = planning_error(graph)
        elif isinstance(error, LimitExceeded) and error.work is not None:
            error = planning_error(graph, work=error.work)
        explained = report.with_key_options(graph, error)
        explained._graph = graph
        raise explained from None
    return _RulePlan(structure, assembled, rules, limits)


@contextmanager
def _diagnose_limits(graph):
    """Translate measured resource failures at the public derivative boundary."""
    try:
        yield
    except LimitExceeded as error:
        if error.work is not None:
            raise planning_error(graph, work=error.work) from None
        raise


def _pack(template, leaves):
    if isinstance(template, (Mapping, list, tuple)):
        return map_container(template, lambda _, child: _pack(child, leaves))
    require_query(template)
    return next(leaves)


def _records(outputs):
    return tuple((r.value, r.status, tuple(v for _, v in r.diagnostics)) for r in outputs)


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


class Plan(abc.ABC):
    """A reusable, value-independent plan for a tree of checked answers."""

    backend: Backend
    structure: InputLayout
    limits: Limits

    @abc.abstractmethod
    def __call__(self, queries, /, *, errors: Literal["nan", "raise"] = "nan"):
        """Execute the plan and project the checked answers onto values."""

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

    @abc.abstractmethod
    def results(self, queries, /) -> ResultTree:
        """Execute the plan and retain statuses and diagnostics."""

    @abc.abstractmethod
    def diagram(
        self,
        *,
        format: Literal["mermaid", "dot"] = "mermaid",
        checks: Literal["fold", "show"] = "fold",
        derivative: Literal["reverse", "forward"] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
    ) -> Diagram:
        """Render the plan's computation graph."""

    @abc.abstractmethod
    def explain(self, *, brief=False, derivative=None) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def cost(self, *, derivative=None) -> Cost:
        raise NotImplementedError

    @abc.abstractmethod
    def compile(self, **kwargs):
        """Return a backend-compiled callable (`jax.jit` or `torch.compile`) for this plan."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def relied_on(self):
        """Promises assumed during execution."""

    @property
    @abc.abstractmethod
    def verified(self):
        """Promises checked during execution."""

    @property
    @abc.abstractmethod
    def rules_used(self):
        """Rules selected by the planner."""

    @property
    @abc.abstractmethod
    def rewrite_steps(self):
        """Selected equality transformations."""

    @property
    @abc.abstractmethod
    def methods(self):
        """Selected numerical method classes."""

    @property
    @abc.abstractmethod
    def exact(self):
        """Whether every method is exact."""

    @property
    @abc.abstractmethod
    def telemetry(self):
        """Work associated with each selected stage."""

    @abc.abstractmethod
    def _repr_html_(self):
        """Render the plan for notebook display."""


class _ProgramPlan(Plan):
    """Shared execution, batching, telemetry and result packing for compiled programs."""

    _native_autodiff = False

    @cached_property
    def _cancellations(self):
        records = []
        for op in operators_in(self.structure.tree):
            if isinstance(op, TensorNetwork):
                for coeff in op._coefficients:
                    for prop, side in coeff.cancellations:
                        rows = side == "rows"
                        rule = Rule(
                            kind="rewrite",
                            name=f"{prop.name}_cancel",
                            body=canonicalize,
                            statement="Contract orthonormal rows."
                            if rows
                            else "Contract orthonormal columns.",
                            proof=f"Structax.Hypergraph.{prop.name}_cancel",
                            when=prop,
                        )
                        path = f"cancelled generator[{len(records)}]"
                        source = "A @ A.H" if rows else "A.H @ A"
                        records.append(((path, prop), RewriteStep(rule, None, None, source, "I")))
        return tuple(records)

    def __repr__(self) -> str:
        queries, rules = self._root_count, len(self.rules_used)
        counts = f"{queries} {'query' if queries == 1 else 'queries'}, "
        counts += f"{rules} {'rule' if rules == 1 else 'rules'}"
        methods = ", ".join(method.__name__ for method in self.methods)
        mode = f"methods=({methods})" if methods else "exact"
        return f"Plan({counts}, {mode})"

    def compile(self, **kwargs):
        """Compile flat numerical calls while binding shared query inputs on the host."""
        if self.backend.name == "jax":
            from jax import jit as compile_call
        elif self.backend.name == "torch":
            from torch import compile as compile_call
        else:
            return self
        return partial(
            self._compiled_values,
            call=compile_call(self.call, **kwargs),
            batch_call=partial(
                self._batch_records, flat_call=compile_call(self._batch_call, **kwargs)
            ),
        )

    def _primal(self, *arrays):
        """Run the plan: each answer's value, status and diagnostics, then the arrays of
        the forms it chose, which the derivatives hold."""
        records = run(self._program, arrays, self.backend, native_autodiff=self._native_autodiff)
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

    def _check_batch_work(self, count, work=None):
        if self.limits.max_flops is None and self.limits.max_memory_entries is None:
            return
        if work is None:
            work = self._program.work
        for name in ("flops", "memory"):
            limit = self.limits.max_flops if name == "flops" else self.limits.max_memory_entries
            measured = count * getattr(work, name)
            if limit is not None and measured > limit:
                raise LimitExceeded(self, work=_batch_work(work, count))

    def _batch_records(self, queries, arrays, *, flat_call=None):
        count = prod(queries.shape)
        self._check_batch_work(count)
        table = self.backend.kernels
        prepared = tuple(
            table["reshape"](
                table["broadcast_to"](a, shape=queries.shape + tuple(a.shape[n:])),
                shape=(count, *a.shape[n:]),
            )
            for a, n in zip(arrays, queries.ndims, strict=True)
        )
        if self.backend.name == "numpy":
            records = self._numpy_batch(prepared, count)
        else:
            records, _ = (flat_call or self._batch_call)(*prepared)

        def restore(value):
            if isinstance(value, tuple):
                return tuple(map(restore, value))
            return table["reshape"](value, shape=queries.shape + tuple(value.shape[1:]))

        return restore(records)

    def _numpy_batch(self, arrays, count):
        outputs = run_batch(self._program, arrays, self.backend, count=count)
        return _records(outputs[: self._root_count])

    def __call__(self, queries, /, *, errors: Literal["nan", "raise"] = "nan"):
        return values(self.results(queries), errors=errors)

    def results(self, queries, /) -> ResultTree:
        return self._answer_queries(queries, call=self.call, batch_call=self._batch_records)

    def _compiled_values(self, queries, /, *, errors="nan", call, batch_call):
        return values(
            self._answer_queries(queries, call=call, batch_call=batch_call), errors=errors
        )

    def diagram(
        self,
        *,
        format: Literal["mermaid", "dot"] = "mermaid",
        checks: Literal["fold", "show"] = "fold",
        derivative: Literal["reverse", "forward"] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
    ) -> Diagram:
        from ..ir import render_diagram

        tree = self.structure.tree
        names = (
            _output_labels(tree)
            if isinstance(tree, Mapping)
            else [f"output {i}" for i in range(self._root_count)]
        )
        if derivative is None:
            program = replace(self._program, results=self._program.results[: self._root_count])
            if output_names is None and isinstance(tree, Mapping):
                output_names = names
        else:
            program, inputs, outputs = derivative_graph(self, derivative, names)
            input_names = inputs if input_names is None else input_names
            output_names = outputs if output_names is None else output_names
        return render_diagram(
            program,
            format=format,
            checks=checks,
            input_names=input_names,
            output_names=output_names,
        )

    def _prepare_binding(self):
        if self.structure.backend == "torch":
            from ._torch import trace_flat_call

            object.__setattr__(self, "_bind_tensors", torch_input_binding(self.structure))
            object.__setattr__(self, "call", trace_flat_call(self.call))

    def _bind_queries(self, queries):
        if self.structure.backend == "torch" and not isinstance(queries, Batch):
            from torch.compiler import is_compiling

            if is_compiling():
                return self.structure, self._bind_tensors(queries)
        return separate_inputs(queries)

    def _answer_queries(self, queries, *, call, batch_call):
        structure, arrays = self._bind_queries(queries)
        if structure != self.structure:
            paths = separated_slots(self.structure, structure)
            if paths:
                message = (
                    f"This plan shares one array at queries{paths[0]} and queries{paths[1]}. "
                    "The call supplied distinct values at those paths."
                )
                if structure.backend == "jax":
                    message += (
                        " Under jax.jit, each occurrence of a passed array becomes its own value. "
                        "Build the queries from the shared array inside the jitted function, "
                        "then call stx.compute(queries) or plan(queries)."
                    )
                raise ValueError(message)
            raise ValueError("The query structure differs from this plan")
        if (inspection := _inspection.get()) is not None:
            inspection._record(
                self, arrays, batch_shape=queries.shape if isinstance(queries, Batch) else ()
            )
        arrays = strong_arrays(arrays, self.backend, self.structure)
        if isinstance(queries, Batch):
            records = batch_call(queries, arrays)
        else:
            records, _ = call(*arrays)
        answers = []
        for template, (value, status, measured) in zip(
            self._program.results[: len(records)], records, strict=True
        ):
            diagnostics = dict(zip((n for n, _ in template.diagnostics), measured, strict=True))
            answer = Result(value, status, Diagnostics(**diagnostics), _masked=True)
            answers.append(answer)
        template = self.structure.tree if isinstance(queries, Batch) else queries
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
            StageTelemetry("check", cost.checks),
        ]
        if self.tuning is not None:
            stages.insert(0, StageTelemetry("plan", seconds=self.tuning.plan_seconds))
            selected = next(t for t in self.tuning.candidates if t.index == self.tuning.selected)
            stages.append(StageTelemetry("execute", self._program.work, selected.seconds))
        return tuple(stages)


@dataclass(frozen=True, repr=False, eq=False)
class _RulePlan(_ProgramPlan):
    """A way to answer queries of one structure, made without looking at values.

    Call it with queries of that structure to run it. A plan is static: it can be
    closed over by compiled functions and holds no arrays.
    """

    structure: InputLayout
    _assembled: Assembled
    rules: Rules
    limits: Limits
    tuning: TuningResult | None = None
    backend: Backend = field(init=False)
    reverse: Reverse = field(init=False)
    forward: Forward = field(init=False)
    call: Callable[..., Any] = field(init=False)
    _rules_used: tuple[Rule, ...] = field(init=False)
    _methods: tuple[type[Method], ...] = field(init=False)

    def __post_init__(self):
        backend = by_name(self.structure.backend)
        reverse, forward = Reverse(self._assembled, backend), Forward(self._assembled, backend)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "reverse", reverse)
        object.__setattr__(self, "forward", forward)
        object.__setattr__(self, "_rules_used", report.rules_used(self._assembled))
        object.__setattr__(self, "_methods", report.methods_used(self._assembled))
        object.__setattr__(
            self, "call", backend.implicit(self._primal, vjp=self._backward, jvp=self._tangent)
        )
        self._prepare_binding()

    def _backward(self, *args):
        with _diagnose_limits(self._assembled.graph):
            return self.reverse.backward(*args)

    def _tangent(self, *args):
        with _diagnose_limits(self._assembled.graph):
            return self.forward.tangent(*args)

    @property
    def _program(self) -> Program:
        return self._assembled.program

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

    @cached_property
    def _batch_call(self):
        def validate(mode, count):
            if self.limits.max_flops is not None or self.limits.max_memory_entries is not None:
                self._check_batch_work(count, self._derivative_program(mode).work)

        return batch_implicit(
            self.backend,
            self._primal,
            self._backward,
            self._tangent,
            validate=validate,
            empty=self._empty_batch,
        )

    def explain(
        self, *, brief: bool = False, derivative: Literal["reverse", "forward"] | None = None
    ) -> str:
        """The rules chosen, as an indented tree, with what the queries share, each
        rule's statement and source, the promises relied on, and the cost.
        With `brief=True`, show only the tree. `derivative` compiles a reverse or
        forward derivative IR without executing arrays; its factors are retained
        from the primal plan."""
        return self._explain(brief=brief, derivative=derivative)

    def _derivative_program(self, derivative):
        if derivative not in (None, "reverse", "forward"):
            raise ValueError('derivative must be "reverse", "forward", or None')
        with _diagnose_limits(self._assembled.graph):
            if derivative == "reverse":
                return self.reverse.scalar_program
            if derivative == "forward":
                return self.forward.program
        return None

    def _explain(self, names=None, *, brief=False, derivative=None):
        program = self._derivative_program(derivative)
        primal = report.explain(self._assembled, names, brief=brief)
        if program is None:
            return primal
        lines = [
            "Primal",
            primal,
            "",
            f"Derivative ({derivative})",
        ]
        forms = sorted({form.shape.name for form in self._assembled.requested_forms})
        residuals = sorted(
            {
                name
                for group in self._assembled.held
                for _, retained in group.values()
                for name in retained
            }
        )
        if forms:
            lines.append("Retained primal factors [shared]: " + ", ".join(forms))
        if residuals:
            lines.append("Retained primal contractions [shared]: " + ", ".join(residuals))
        if derivative == "reverse":
            lines.append(
                "Scalar contraction IR; cost includes a 3x VJP estimate for differentiated work."
            )

        def describe(body, depth=1):
            for ins in body:
                lines.append("  " * depth + ins.op)
                for value in ins.inputs:
                    if isinstance(value, Region):
                        describe(value.body, depth + 1)

        describe(program.body)
        from ..ir.program import column_loops

        if count := column_loops(program):
            lines.append(f"Warning: {count} derivative column loop(s), potentially O(n^2) work")
        if not brief:
            lines.append(str(self._cost(paths=names, derivative=derivative)))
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
        verified, relied_on = report.promises(self._assembled)
        return (
            '<div><pre aria-label="Rule tree" style="overflow:auto;white-space:pre">'
            f"{escape(tree) if tree else 'No queries'}</pre>"
            f"<details><summary>Rule legend</summary>{rules}</details>"
            f"{_promises_html(verified, relied_on)}</div>"
        )

    def cost(self, *, derivative=None) -> Cost:
        return self._cost(derivative=derivative)

    def _cost(
        self,
        *,
        paths: Mapping[str, str] | None = None,
        derivative: Literal["reverse", "forward"] | None = None,
    ) -> Cost:
        """The cost as a formula in the input sizes. `paths` gives a letter to the size
        of the operator at a path, as in `{"K.terms[0].factors[0]": "m"}`. A composite's
        size is a formula in its stored leaves. Name right-hand sides by `y` or
        `y[i]`. To use the objects themselves, pass them to `stx.cost(queries, names=…)`.
        `derivative` includes the primal and derivative stages. Reverse cost estimates
        backend VJP work at three times the differentiated scalar regions."""
        if paths is not None and (
            not isinstance(paths, Mapping) or any(not isinstance(path, str) for path in paths)
        ):
            raise TypeError("To name operands, use stx.cost(queries, names={A: 'm'}).")
        program = self._derivative_program(derivative)
        return report.cost(
            self._assembled,
            paths,
            derivative=program,
            mode=derivative,
            derivative_work=self.reverse.work if derivative == "reverse" else None,
        )

    @property
    def relied_on(self) -> tuple[tuple[str, Property], ...]:
        """The promises the plan uses without verifying them, as `(path, property)`
        pairs such as `("K.terms[0].factors[1]", positive_definite)`."""
        return (*report.promises(self._assembled)[1], *(pair for pair, _ in self._cancellations))

    @property
    def exact(self) -> bool:
        """Whether every selected rule is exact."""
        return all(method.exact for method in self.methods)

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


def restore_rule_plan(layout, assembled, rules, limits, tuning=None):
    """Bind a deserialized rule program after its schema and limits have been validated."""
    return _RulePlan(layout, assembled, rules, limits, tuning)


def _named_paths(graph, arrays, names):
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
                raise ValueError("A named right-hand side is not part of these queries")
            named[symbol] = name
            continue
        structure, leaves = separate_inputs(op, backend=backend)
        try:
            symbolic = bind_inputs(structure, tuple(symbols[id(v)] for v in leaves))
        except KeyError:
            raise ValueError("A named operator is not part of these queries") from None
        named[operand(symbolic, backend)] = name
    paths, found = {}, set()
    operators = ((path, operand(op, backend)) for path, op in report.locations(graph).items())
    for locations in (operators, report.right_hand_sides(graph).items()):
        for path, subject in locations:
            if subject in named:
                paths[path] = named[subject]
                found.add(subject)
    if missing := named.keys() - found:
        kind = "right-hand side" if all(isinstance(v, Value) for v in missing) else "operator"
        raise ValueError(f"A named {kind} is not part of these queries")
    return paths


__all__ = ["Plan"]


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
            for field in fields(item):
                visit(getattr(item, field.name))
        elif isinstance(item, dict):
            for key, part in item.items():
                visit(key)
                visit(part)
        elif isinstance(item, (tuple, list, set, frozenset)):
            for part in item:
                visit(part)

    visit(value)
    return deepcopy(value, memo)
