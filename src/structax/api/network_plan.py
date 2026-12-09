"""Adapt typed contraction plans to the public Plan and Result tree interface."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from html import escape
from itertools import islice
from math import prod
from time import perf_counter

import numpy as np

from .. import kernels
from ..algebra import TensorNetwork
from ..backends import by_name
from ..backends.batching import map_batch
from ..egraph import EGraph, ExtractedPlan, compile_network_program, saturate
from ..egraph.extraction import ranked_extractions
from ..egraph.lower import lower_operator, lower_query
from ..errors import PlanningError, Unsupported
from ..fields import Structured, dataclass_fields, map_container, map_leaves, map_nodes
from ..ir import Program, Region, run
from ..ir.runtime import run_batch
from ..ir.trace import live, target_time
from ..kernels.cost import Cost, Work
from ..kernels.declare import resolve_dtype
from ..limits import Limits
from ..operators import Dense, Operator
from ..operators.expressions import is_real
from ..planner.assemble import LimitExceeded, check_limits
from ..planner.autotune import (
    CandidateTiming,
    TuningResult,
    array_device,
    measure,
    require_concrete,
    tune_plan,
    validate_count,
)
from ..planner.extract import feasible_candidates
from ..planner.goals import RewriteStep, require_query
from ..planner.structure import (
    InputLayout,
    InputSlot,
    input_slots,
    strong_arrays,
)
from ..properties import hermitian, implied, symmetric
from ..queries import (
    Apply,
    Contract,
    DenseEntries,
    DiagonalEntries,
    Eigenvalues,
    LogAbsDet,
    Query,
    Sample,
    SLogDet,
    entry_dtype,
    promoted_working_dtype,
)
from ..rules import Rules, infer
from ..rules.schur_values import magnitude_order
from .calibrate import calibrate_hardware
from .plans import (
    _compile_rule_plan,
    _output_labels,
    _plan_cache,
    _ProgramPlan,
    _records,
    _RulePlan,
)
from .recording import _promises_html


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
            yield source, path, prop, op.dtype
    if isinstance(op, Structured):
        for f in dataclass_fields(type(op)):
            if not f.metadata.get("static"):
                yield from _declared_promises(getattr(op, f.name), graph, f"{path}.{f.name}")
    elif isinstance(op, tuple):
        for index, part in enumerate(op):
            yield from _declared_promises(part, graph, f"{path}[{index}]")


def _map_roots(tree, visit):
    if isinstance(tree, (Query, TensorNetwork)):
        return visit(tree)
    if isinstance(tree, (Mapping, list, tuple)):
        return map_container(tree, lambda _, child: _map_roots(child, visit))
    return require_query(tree)


def _answer(query, result, properties):
    """Present typed tensor results in the coordinates of the calling API."""
    v = result.value
    if isinstance(query, (Apply, DenseEntries, Sample, DiagonalEntries)):
        v = v.reshape(query.output_spec(frozenset())[0])
    elif isinstance(query, SLogDet):
        v = (v[0], kernels.real(v[1]))
    elif isinstance(query, LogAbsDet):
        v = kernels.real(v[1])
    elif isinstance(query, Eigenvalues):
        v = v.reshape((-1,))
        if hermitian in properties:
            v = kernels.sort(kernels.real(v))
            if query.k:
                v = v[-query.k :] if query.which == "largest" else v[: query.k]
        else:
            v = kernels.astype(v, dtype=query.output_spec(frozenset())[1])
            order = magnitude_order(v, "largest" if query.k is None else query.which)[: query.k]
            v = kernels.gather(v, order)
    return replace(result, value=v)


@dataclass(frozen=True, repr=False, eq=False)
class _NetworkOutputSlot(Dense):
    """A materialized network value with its upstream execution status."""

    status: object

    @property
    def _stored_statuses(self):
        return (self.status,)


@dataclass(frozen=True, eq=False, repr=False)
class _NetworkPlan(_ProgramPlan):
    structure: InputLayout
    _network: Program
    _extracted: ExtractedPlan
    rules: Rules
    limits: Limits
    verify_residuals: bool
    stage: _RulePlan | None
    _stage_inputs: tuple[int, ...]
    _outputs: tuple[tuple[bool, int], ...]
    _verified: tuple
    _relied_on: tuple
    tuning: TuningResult | None = None

    def __post_init__(self):
        self._prepare_binding()
        # Prepare inspection metadata before Dynamo traces the numerical call.
        object.__setattr__(self, "_program", self._composed_program())

    @property
    def _root_count(self):
        return len(self._outputs)

    @cached_property
    def _native_count(self):
        return sum(native for native, _ in self._outputs)

    def _arguments(self, arrays, records):
        intermediates = tuple(v for r in records[self._native_count :] for v in r[:2])
        available = (*arrays, *intermediates)
        return tuple(available[i] for i in self._stage_inputs)

    def _select(self, network, rules):
        return tuple(network[i] if native else rules[i] for native, i in self._outputs)

    def _composed_program(self):
        """Connect the two SSA programs for budgeting, attribution and display."""
        network = self._network
        if self.stage is None:
            return network
        program = self.stage._program
        records = tuple((r.value, r.status) for r in network.results)
        args = self._arguments(network.inputs, records)
        bound = dict(zip(program.inputs, args, strict=True))

        def bind(v):
            if isinstance(v, tuple):
                return tuple(map(bind, v))
            if isinstance(v, Region):
                return replace(
                    v,
                    captures=bind(v.captures),
                    body=body(v.body),
                    results=bind(v.results),
                    status=bind(v.status),
                )
            return bound.get(v, v)

        def body(instructions):
            return tuple(replace(ins, inputs=bind(ins.inputs)) for ins in instructions)

        outputs = tuple(
            replace(
                r,
                value=bind(r.value),
                status=bind(r.status),
                diagnostics=tuple((n, bind(v)) for n, v in r.diagnostics),
            )
            for r in program.results
        )
        return Program(
            network.inputs,
            network.body + body(program.body),
            self._select(network.results, outputs),
        )

    def _network_call(self, *arrays):
        return _records(run(self._network, arrays, self.backend))

    def call(self, *arrays):
        records = self._network_call(*arrays)
        rules = self.stage.call(*self._arguments(arrays, records))[0] if self.stage else ()
        return self._select(records, rules), ()

    def _batch_call(self, *arrays):
        count = arrays[0].shape[0]
        if not count:
            return self._empty_batch(*arrays)
        if self.backend.name == "torch":
            records = self.backend.kernels["map"](self._network_call, *arrays, count=count)
        else:
            records = map_batch(self._network_call, arrays, self.backend)
        rules = ()
        if self.stage is not None:
            args = self._arguments(arrays, records)
            if args:
                rules, _ = self.stage._batch_call(*args)
            else:
                # A constant rule query has no mapped argument to supply the batch extent.
                rules = map_leaves(
                    self.stage.call()[0],
                    lambda _, v: self.backend.kernels["broadcast_to"](v, shape=(count, *v.shape)),
                )
        return self._select(records, rules), ()

    def _numpy_batch(self, arrays, count):
        records = _records(run_batch(self._network, arrays, self.backend, count=count))
        rules = (
            self.stage._numpy_batch(self._arguments(arrays, records), count) if self.stage else ()
        )
        return self._select(records, rules)

    @property
    def exact(self):
        return all(method.exact for method in self.methods)

    @property
    def methods(self):
        return tuple(
            dict.fromkeys((*self._extracted.methods, *(self.stage.methods if self.stage else ())))
        )

    @property
    def rewrite_steps(self):
        steps = tuple(
            RewriteStep(rule, None, None, source, result)
            for rule, source, result in self._extracted.rewrite_steps
        )
        return (
            *steps,
            *(s for _, s in self._cancellations),
            *(self.stage.rewrite_steps if self.stage else ()),
        )

    @property
    def rules_used(self):
        return tuple(
            dict.fromkeys(
                (
                    *[s.rule for s in self.rewrite_steps],
                    *(self.stage.rules_used if self.stage else ()),
                )
            )
        )

    @property
    def verified(self):
        return self._verified

    @property
    def relied_on(self):
        return (*self._relied_on, *(pair for pair, _ in self._cancellations))

    def _repr_html_(self):
        promises = _promises_html(self.verified, self.relied_on)
        return f"<div><pre>{escape(self.explain())}</pre>{promises}</div>"

    @cached_property
    def backend(self):
        return by_name(self.structure.backend)

    def explain(self, *, brief=False, derivative=None):
        description = self._extracted.explain().rsplit("\n", 1)[0]
        for (path, prop), step in self._cancellations:
            description += f"\n  {step.rule.name}: {step.source} = I (relies on {path} {prop.name})"
        if isinstance(self.structure.tree, Mapping):
            description += "\nOutputs: " + ", ".join(_output_labels(self.structure.tree))
        if derivative is not None:
            self._validate_derivative(derivative)
            description += f"\nNetwork {derivative} derivative: native AD (backend-dependent work)"
        if self.stage:
            description += "\nRule stage\n" + self.stage.explain(brief=True, derivative=derivative)
        return description if brief else f"{description}\n{self.cost(derivative=derivative)}"

    def cost(self, *, derivative=None):
        if derivative is None:
            return self._instruction_cost
        self._validate_derivative(derivative)
        cost = self._instruction_cost
        queries = dict(cost.queries)
        sizes = {}
        if self.stage:
            report = self.stage.cost(derivative=derivative)
            queries.update(
                (name, work)
                for name, work in report.queries.items()
                if not name.startswith("primal: ")
            )
            sizes.update(report.sizes)
        return _NetworkDerivativeCost(cost.factor, queries, cost.checks, sizes)

    @staticmethod
    def _validate_derivative(mode):
        if mode not in ("forward", "reverse"):
            raise ValueError('derivative must be "reverse", "forward", or None')

    @cached_property
    def _instruction_cost(self):
        # Status and diagnostic dependencies which do not also compute numerical
        # answers belong to checks. Ignore the mask predicate at output boundaries.
        program = self._network
        checks, _ = live(
            program.body,
            [v for r in program.results for v in (r.status, *(v for _, v in r.diagnostics))],
        )
        status_values = {v for ins in checks for v in ins.outputs}
        dependencies = {v: ins for ins in program.body for v in ins.outputs}
        uses = {}
        for i, result in enumerate(program.results):
            pending = list(result.value if isinstance(result.value, tuple) else (result.value,))
            seen = set()
            while pending:
                value = pending.pop()
                ins = dependencies.get(value)
                if ins is None or id(ins) in seen:
                    continue
                seen.add(id(ins))
                if ins.op == "where":
                    predicate = dependencies.get(ins.inputs[0])
                    if (
                        predicate is not None
                        and predicate.op == "eq"
                        and predicate.inputs[0] in status_values
                    ):
                        # The query masks invalid output using its execution status.
                        pending.append(ins.inputs[1])
                        continue
                uses.setdefault(id(ins), []).append(i)
                args = ins.inputs[:1] if ins.op == "guard" else ins.inputs
                pending.extend(v for arg in args for v in getattr(arg, "captures", (arg,)))
        shared, checks = [], []
        queries = [[] for _ in program.results]
        for ins in program.body:
            owners = uses.get(id(ins), ())
            bucket = checks if not owners else shared if len(owners) > 1 else queries[owners[0]]
            bucket.append(ins.work)
        amounts = tuple(map(Work.sum, queries))
        factor = Work.sum((*shared, *amounts[self._native_count :]))
        check_work = Work.sum(checks)
        sizes = {}
        stage_work = ()
        if self.stage:
            stage_cost = self.stage.cost()
            factor += stage_cost.factor
            check_work += stage_cost.checks
            sizes = stage_cost.sizes
            stages = tuple(stage_cost.queries.values())
            stage_work = stages[: self.stage._root_count]
            factor += Work.sum(stages[self.stage._root_count :])
        labels = (
            _output_labels(self.structure.tree)
            if isinstance(self.structure.tree, Mapping)
            else [f"%{i}" for i in range(self._root_count)]
        )
        return Cost(
            factor,
            dict(zip(labels, self._select(amounts, stage_work), strict=True)),
            check_work,
            sizes,
        )


class _NetworkDerivativeCost(Cost):
    def _rows(self):
        yield from super()._rows()
        yield (
            "native network derivative",
            "backend-dependent",
            "backend-dependent",
            "backend-dependent",
        )


def is_network_plan(plan):
    return isinstance(plan, _NetworkPlan)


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
def _compile_network_plan(structure, rules, limits, verify_residuals, default_dtype):
    return _network_candidates(structure, rules, limits, verify_residuals, default_dtype, count=1)[
        0
    ]


def _network_candidates(structure, rules, limits, verify_residuals, default_dtype, *, count):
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

    def properties(query):
        if isinstance(query, Operator):
            return frozenset()
        if isinstance(query, Eigenvalues):
            return graph[lower_operator(graph, query.operator)].facts.properties
        return infer(query.operator, rules)

    native_queries = []

    def append(root, query):
        if isinstance(query, Operator):
            dtype = entry_dtype(query)
        elif isinstance(query, (LogAbsDet, SLogDet)):
            # Both roots use the signed determinant's packed (phase, magnitude) tensor.
            dtype = SLogDet(operator=query.operator).output_spec(frozenset())[0][1]
        else:
            dtype = query.output_spec(properties(query))[1]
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
        if isinstance(q, Contract):
            # Contract reductions match the original generator and boundary structure.
            output_bindings.append((False, len(fallback)))
            fallback.append(q)
            return
        if isinstance(q, Operator) or (
            contains_network(q) and rules.network_rewrites and not _uses_rule_kernels(q)
        ):
            try:
                i = append(lower_query(graph, q), q)
                output_bindings.append((True, len(native_queries)))
                native_queries.append((q, i, properties(q)))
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
        return (_compile_rule_plan(structure, rules, limits, verify_residuals, default_dtype),)
    saturate(graph, rules.network_rewrites)
    # Only explicitly requested tensor outputs enlarge the implicit form bound.
    if limits.max_dense_entries is None and contractions:
        requested = [graph[roots[i]].signature for _, i, _ in native_queries]
        allowance = max(
            [
                *(prod(s.shape) for s in bound),
                *(sig.inputs.size * sig.outputs.size for sig in requested),
                *(max(opshape) for _, opshape in contractions.values()),
            ]
        )
        extraction_limits = replace(limits, max_dense_entries=allowance)
    else:
        extraction_limits = limits
    stage = None
    inputs = {}
    if fallback:

        def compact(_, slot):
            return replace(slot, index=inputs.setdefault(slot.index, len(inputs)))

        template = InputLayout(map_leaves(tuple(fallback), compact), structure.backend)
        stage = _compile_rule_plan(template, rules, limits, verify_residuals, default_dtype)

    def finalize(_builder, records):
        return (
            *(_answer(q, records[i], props) for q, i, props in native_queries),
            *(
                replace(records[i], value=records[i].value.reshape(shape))
                for i, shape in contractions.values()
            ),
        )

    def compile_policy(program, stage=stage):
        program._output_dtypes.update(
            (program.roots[i], dtype) for i, dtype in output_dtypes.items()
        )
        executable = compile_network_program(
            program,
            InputLayout(graph.storage, structure.backend),
            slots=bound,
            default_dtype=default_dtype,
            working_dtype=limits.working_dtype,
            verify_residuals=verify_residuals,
            finalize=finalize,
        )
        checked = program.verified_properties
        verified, relied_on = [], []
        for source, path, prop, dtype in promises:
            root = graph.find(source)
            equivalent = {prop}
            if prop in (symmetric, hermitian) and is_real(dtype):
                equivalent.update((symmetric, hermitian))
            if any((root, p) in checked for p in equivalent):
                verified.append((path, prop))
            elif any((root, p) in program.required_properties for p in implied(equivalent)):
                relied_on.append((path, prop))
        planned = _NetworkPlan(
            structure,
            executable,
            program,
            rules,
            limits,
            verify_residuals,
            stage,
            tuple(inputs),
            tuple(output_bindings),
            tuple(dict.fromkeys((*verified, *(stage.verified if stage else ())))),
            tuple(dict.fromkeys((*relied_on, *(stage.relied_on if stage else ())))),
        )
        check_limits(planned, planned._program)
        return planned

    # Formation constrains representation selection. FLOP and storage budgets
    # apply to the complete SSA including casts, checks and the rule stage.
    if (
        limits.max_flops is None
        and limits.max_memory_entries is None
        and limits.max_column_loops is None
    ):
        return tuple(
            compile_policy(p)
            for p in ranked_extractions(
                graph,
                roots,
                extraction_limits,
                limits.cost_model,
                verify_residuals=verify_residuals,
                count=count,
            )
        )

    def feasible(policy):
        try:
            return compile_policy(policy)
        except LimitExceeded:
            if stage is not None:
                alternatives = feasible_candidates(stage._assembled.graph, stage._assembled.choice)
                for choice in islice(alternatives, 1, None):
                    try:
                        return compile_policy(policy, replace(stage, _assembled=choice))
                    except LimitExceeded:
                        continue
            return None

    return ranked_extractions(
        graph,
        roots,
        replace(extraction_limits, max_flops=None, max_memory_entries=None),
        limits.cost_model,
        verify_residuals=verify_residuals,
        count=count,
        compile_feasible=feasible,
    )


def tune_network_plan(
    structure, arrays, rules, limits, verify_residuals, *, tune_candidates, tune_repeats
):
    count = validate_count("tune_candidates", tune_candidates)
    repeats = validate_count("tune_repeats", tune_repeats)
    require_concrete(arrays)
    start = perf_counter()
    backend = by_name(structure.backend)
    base = _compile_network_plan.__wrapped__(
        structure, rules, limits, verify_residuals, backend.default_dtype
    )
    if not isinstance(base, _NetworkPlan):
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            verify_residuals,
            tune_candidates=count,
            tune_repeats=repeats,
            make_runner=_compile_rule_plan.__wrapped__,
            calibrate_hardware=calibrate_hardware,
        )
    slots = input_slots(structure)
    numeric = next((s for s in slots if getattr(s.dtype, "kind", None) in ("f", "c")), None)
    dtype = numeric.dtype if numeric else backend.default_dtype
    device = array_device(arrays[numeric.index]) if numeric else None
    target = limits.cost_model or calibrate_hardware(
        backend=backend.name, device=device, dtype=dtype, size=64, repeats=repeats
    )
    limits = replace(limits, cost_model=target)
    candidates = _network_candidates(
        structure, rules, limits, verify_residuals, backend.default_dtype, count=count
    )
    inputs = strong_arrays(arrays, backend, structure)
    timings = []
    for index, candidate in enumerate(candidates):
        records, _ = candidate.call(*inputs)
        if all(bool((status == 0).all()) for _, status, _ in records):
            seconds = measure(lambda: candidate.call(*inputs), repeats=repeats)
            program = candidate._program
            timings.append(
                CandidateTiming(
                    index,
                    tuple(r.name for r in candidate.rules_used),
                    seconds,
                    float(target_time(target, program.body, program.work)),
                    program.work,
                )
            )
    if not timings:
        raise ValueError("No tuned candidate returned OK on the supplied values")
    selected = min(timings, key=lambda t: t.seconds).index
    tuning = TuningResult(
        target,
        tuple(timings),
        selected,
        repeats,
        perf_counter() - start,
        str(device or "default"),
        str(dtype),
    )
    return replace(candidates[selected], tuning=tuning)
