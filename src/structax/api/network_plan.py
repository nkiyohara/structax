"""Adapt typed contraction plans to the public Plan and Result tree interface."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from html import escape
from math import prod

import numpy as np

from .. import kernels
from ..algebra import TensorNetwork
from ..backends import by_name
from ..egraph import EGraph, ExtractedPlan, execute, extract, saturate
from ..egraph.lower import lower_query
from ..errors import PlanningError, Unsupported
from ..fields import Structured, dataclass_fields, map_container, map_leaves, map_nodes
from ..kernels.cost import Cost, Work
from ..kernels.declare import resolve_dtype
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner.autotune import StageTelemetry
from ..planner.goals import RewriteStep
from ..planner.structure import InputLayout, InputSlot, bind_inputs, input_slots, separate_inputs
from ..properties import hermitian, implied
from ..queries import (
    Apply,
    Diag,
    Eigvals,
    LogAbsDet,
    Matrix,
    Query,
    Sample,
    SLogDet,
    entry_dtype,
    promoted_working_dtype,
)
from ..rules.schur_values import magnitude_order
from .plans import Plan, _compile_rule_plan, _plan_cache, _raw_value
from .recording import _inspection, _promises_html


def contains_network(tree):
    if isinstance(tree, TensorNetwork):
        return True
    if isinstance(tree, Structured):
        return any(
            contains_network(getattr(tree, f.name))
            for f in dataclass_fields(type(tree))
            if not f.metadata.get("static")
        )
    if isinstance(tree, (Mapping, list, tuple)):
        return any(map(contains_network, tree.values() if isinstance(tree, Mapping) else tree))
    return False


def _uses_rule_kernels(tree):
    if isinstance(tree, TensorNetwork):
        return bool(
            tree.entrywise_operands
            or tree.traced_generator
            or tree.tucker_gram_factor() is not None
            or (tree.tucker_modes and any(isinstance(n.value, Operator) for n in tree.nodes))
        )
    if isinstance(tree, Structured):
        return any(
            _uses_rule_kernels(getattr(tree, f.name))
            for f in dataclass_fields(type(tree))
            if not f.metadata.get("static")
        )
    if isinstance(tree, (list, tuple)):
        return any(map(_uses_rule_kernels, tree))
    return False


def _declared_promises(op, graph, path="K"):
    if id(op) in graph.promise_sources:
        source = graph.promise_sources[id(op)]
        for prop in sorted(op.properties, key=lambda p: p.name):
            yield source, path, prop
    if isinstance(op, Structured):
        for f in dataclass_fields(type(op)):
            if not f.metadata.get("static"):
                yield from _declared_promises(getattr(op, f.name), graph, f"{path}.{f.name}")
    elif isinstance(op, tuple):
        for index, part in enumerate(op):
            yield from _declared_promises(part, graph, f"{path}[{index}]")


def _map_roots(tree, visit):
    if isinstance(tree, (Query, Operator)):
        return visit(tree)
    if isinstance(tree, (Mapping, list, tuple)):
        return map_container(tree, lambda _, child: _map_roots(child, visit))
    raise TypeError("Expected an operator, query, or tree of queries")


def _answer(query, result):
    """Present typed tensor results in the coordinates of the calling API."""
    v = result.value
    if isinstance(query, (Apply, Matrix, Sample, Diag)):
        v = v.reshape(query.result(frozenset())[0])
    elif isinstance(query, SLogDet):
        v = (v[0], kernels.real(v[1]))
    elif isinstance(query, LogAbsDet):
        v = kernels.real(v[1])
    elif isinstance(query, Eigvals):
        v = v.reshape((-1,))
        if hermitian in implied(query.operator.properties):
            v = kernels.sort(kernels.real(v))
            if query.k:
                v = v[-query.k :] if query.which == "largest" else v[: query.k]
        else:
            v = kernels.astype(v, dtype=query.result(frozenset())[1])
            v = kernels.gather(v, magnitude_order(v, query.which))
            if query.k:
                v = v[: query.k]
    return replace(result, value=v)


@dataclass(frozen=True, repr=False, eq=False)
class _NetworkOutputSlot(Dense):
    """A materialized network value with its upstream execution status."""

    status: object

    @property
    def _stored_statuses(self):
        return (self.status,)


@dataclass(frozen=True)
class _FallbackStage:
    """A fallback query kernel over checked outputs of the extracted DAG."""

    plan: Plan
    inputs: tuple[int, ...]
    contractions: tuple[tuple[int, tuple], ...]

    def run(self, arrays, results):
        extra = tuple(
            value
            for i, shape in self.contractions
            for value in (results[i].value.reshape(shape), results[i].status)
        )
        values = arrays + extra
        queries = bind_inputs(self.plan.structure, tuple(values[i] for i in self.inputs))
        token = _inspection.set(None)
        try:
            return self.plan(queries, return_result=True)
        finally:
            _inspection.reset(token)


@dataclass(frozen=True, eq=False)
class _NetworkPlan(Plan):
    structure: InputLayout
    _program: ExtractedPlan
    _storage: dict
    limits: Limits
    check: bool
    output_bindings: tuple
    fallback_stage: _FallbackStage | None
    _verified: tuple = ()
    _relied_on: tuple = ()

    def compile(self, **kwargs):
        return super().compile(**kwargs)

    @property
    def exact(self):
        return all(method.exact for method in self.methods)

    @property
    def methods(self):
        fallback = self.fallback_stage.plan.methods if self.fallback_stage else ()
        return tuple(dict.fromkeys((*self._program.methods, *fallback)))

    @property
    def rewrite_steps(self):
        steps = tuple(
            RewriteStep(rule, None, None, source, result)
            for rule, source, result in self._program.rewrite_steps
        )
        return steps + (self.fallback_stage.plan.rewrite_steps if self.fallback_stage else ())

    @property
    def rules_used(self):
        fallback = self.fallback_stage.plan.rules_used if self.fallback_stage else ()
        return tuple(dict.fromkeys((*[s.rule for s in self.rewrite_steps], *fallback)))

    @property
    def verified(self):
        return self._verified + (self.fallback_stage.plan.verified if self.fallback_stage else ())

    @property
    def relied_on(self):
        return self._relied_on + (self.fallback_stage.plan.relied_on if self.fallback_stage else ())

    @property
    def telemetry(self):
        cost = self.cost()
        return (
            StageTelemetry("factor", cost.factor),
            *(StageTelemetry(name, work) for name, work in cost.queries.items()),
            StageTelemetry("check", cost.checks),
        )

    def _repr_html_(self):
        promises = _promises_html(self.verified, self.relied_on)
        return f"<div><pre>{escape(self.explain())}</pre>{promises}</div>"

    def __repr__(self):
        roots = len(self.output_bindings)
        return f"Plan({roots} network roots, {len(self._program.chosen)} operations)"

    @cached_property
    def backend(self):
        return by_name(self.structure.backend)

    def __call__(self, queries, *, return_result: bool = False):
        structure, arrays = separate_inputs(queries)
        if structure != self.structure:
            raise ValueError("The query structure differs from this plan")
        recording = _inspection.get()
        if recording is not None:
            recording._record(self, arrays)
        bindings = map_leaves(self._storage, lambda _, slot: arrays[slot.index])
        results = execute(self._program, bindings, verify_residuals=self.check)
        fallback = self.fallback_stage.run(arrays, results) if self.fallback_stage else ()
        output_bindings = iter(self.output_bindings)

        def answer(q):
            native, i = next(output_bindings)
            result = _answer(q, results[i]) if native else fallback[i]
            return result if return_result else _raw_value(result)

        return _map_roots(queries, answer)

    def explain(self, *, brief=False, derivative=None):
        if derivative is not None:
            raise Unsupported("Relational plans use native backend differentiation")
        description = self._program.explain()
        if brief:
            description = description.rsplit("\n", 1)[0]
        if self.fallback_stage:
            description += "\n" + self.fallback_stage.plan.explain(brief=brief)
        return description

    def cost(self, *, paths=None, derivative=None):
        if derivative is not None:
            raise Unsupported("Derivative costs are unavailable for relational plans")
        roots = set(self._program.roots)
        setup = sum(
            (work for i, work in self._program._numerical_work.items() if i not in roots), Work()
        )
        queries = {f"%{i}": self._program._numerical_work[i] for i in self._program.roots}
        if self.fallback_stage:
            stage = self.fallback_stage.plan.cost(paths=paths)
            return Cost(
                setup + stage.factor,
                queries | stage.queries,
                stage.checks + self._program._check_work,
                stage.sizes,
            )
        return Cost(setup, queries, self._program._check_work, {})


def named_sizes(queries, names):
    """Resolve names against the actual expression, including its generator storage."""
    reachable = set()

    def visit(node):
        reachable.add(id(node))
        if isinstance(node, Structured):
            for f in dataclass_fields(type(node)):
                if not f.metadata.get("static"):
                    visit(getattr(node, f.name))
        elif isinstance(node, (Mapping, tuple, list)):
            for child in node.values() if isinstance(node, Mapping) else node:
                visit(child)

    visit(queries)
    sizes = {}
    for operand, name in names.items() if isinstance(names, Mapping) else names:
        if id(operand) not in reachable or not hasattr(operand, "shape"):
            raise ValueError("A named operand is not part of these queries")
        if not isinstance(name, str) or not name:
            raise ValueError("An operand name must be a nonempty string")
        sizes[name] = max(operand.shape, default=1)
    return sizes


@_plan_cache
def _compile_network_plan(structure, rules, limits, check, default_dtype):
    # Operator wrappers can be rebuilt independently at each occurrence by separate_inputs().
    # Intern their slot-based structures so both query roots share the same generator.
    storage_ids = {}

    def storage_key(value):
        return "input", storage_ids.setdefault(
            InputLayout(value, structure.backend), len(storage_ids)
        )

    graph = EGraph(storage_key=storage_key)
    roots, output_bindings, fallback = [], [], []
    promises = []
    bound = input_slots(structure)
    if limits.working_dtype is not None and structure.backend == "jax":
        import jax

        if not jax.config.x64_enabled and any(
            promoted_working_dtype(dtype, limits.working_dtype).name in ("float64", "complex128")
            for dtype in (
                default_dtype,
                *(s.dtype for s in bound if getattr(s.dtype, "kind", None) in ("f", "c")),
            )
        ):
            raise PlanningError(
                "plan",
                "working_dtype",
                ("requested working precision requires jax_enable_x64",),
                ("enable jax_enable_x64 before planning",),
            )
    contractions = {}

    output_dtypes = {}

    def append(root, query):
        if isinstance(query, Operator):
            dtype = entry_dtype(query)
        elif isinstance(query, (LogAbsDet, SLogDet)):
            # Both roots use the signed determinant's packed (phase, magnitude) tensor.
            dtype = SLogDet(operator=query.operator).result(frozenset())[0][1]
        else:
            dtype = query.result(implied(query.operator.properties))[1]
        output_dtypes[len(roots)] = resolve_dtype(dtype, (), default_dtype)
        index = len(roots)
        roots.append(root)
        return index

    def materialize(op):
        if not isinstance(op, TensorNetwork) or _uses_rule_kernels(op):
            return op
        root = lower_query(graph, op)
        if root not in contractions:
            contractions[root] = append(root, op), op.shape
        # Keep the status as a separate dynamic input to the fallback program.
        index = len(bound) + 2 * list(contractions).index(root)
        return _NetworkOutputSlot(
            InputSlot(index, op.shape, entry_dtype(op)),
            InputSlot(index + 1, (), np.dtype("int32")),
            properties=op.properties,
        )

    def lower(q):
        if isinstance(q, Operator) or (
            contains_network(q) and rules.network_rewrites and not _uses_rule_kernels(q)
        ):
            try:
                output_bindings.append((True, append(lower_query(graph, q), q)))
                op = q if isinstance(q, Operator) else q.operator

                promises.extend(_declared_promises(op, graph))
                return
            except Unsupported:
                if isinstance(q, Operator):
                    raise
        output_bindings.append((False, len(fallback)))
        fallback.append(map_nodes(q, materialize))

    _map_roots(structure.tree, lower)
    if not roots:
        return _compile_rule_plan(structure, rules, limits, check, default_dtype)
    saturate(graph, rules.network_rewrites)
    # Only explicitly requested tensor outputs enlarge the implicit form bound.
    if limits.form is None and contractions:
        requested = [graph[roots[i]].signature for native, i in output_bindings if native]
        allowance = max(
            [
                *(prod(s.shape) for s in bound),
                *(sig.inputs.size * sig.outputs.size for sig in requested),
                *(max(opshape) for _, opshape in contractions.values()),
            ]
        )
        extraction_limits = replace(limits, form=allowance)
    else:
        extraction_limits = limits
    program = extract(graph, roots, extraction_limits, target=limits.target, check=check)
    program._output_dtypes.update((program.roots[i], dtype) for i, dtype in output_dtypes.items())
    stage = None
    if fallback:
        inputs = {}

        def compact(_, slot):
            return replace(slot, index=inputs.setdefault(slot.index, len(inputs)))

        template = InputLayout(map_leaves(tuple(fallback), compact), structure.backend)
        remaining = replace(
            limits,
            **{
                resource: getattr(limits, resource) - int(getattr(program.total_work, resource))
                for resource in ("memory", "flops")
                if getattr(limits, resource) is not None
            },
        )
        stage = _FallbackStage(
            _compile_rule_plan(template, rules, remaining, check, default_dtype),
            tuple(inputs),
            tuple(contractions.values()),
        )
    checked = program.verified_properties
    verified, relied_on = [], []
    for source, path, prop in promises:
        root = graph.find(source)
        if (root, prop) in checked:
            verified.append((path, prop))
        elif any((root, p) in program.required_properties for p in implied((prop,))):
            relied_on.append((path, prop))
    return _NetworkPlan(
        structure,
        program,
        graph.storage,
        limits,
        check,
        tuple(output_bindings),
        stage,
        tuple(dict.fromkeys(verified)),
        tuple(dict.fromkeys(relied_on)),
    )
