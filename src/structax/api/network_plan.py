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
from ..egraph.lower import lower_query
from ..errors import PlanningError, Unsupported
from ..fields import Structured, dataclass_fields, map_container, map_leaves, map_nodes
from ..ir import Output, Program
from ..ir.trace import live, target_time
from ..kernels.cost import Cost, Work
from ..kernels.declare import resolve_dtype
from ..limits import Limits
from ..operators import Dense, Operator
from ..planner.assemble import Fragments, LimitExceeded, check_limits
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
from ..planner.goals import RewriteStep
from ..planner.structure import (
    Batch,
    InputLayout,
    InputSlot,
    input_slots,
    strong_arrays,
    torch_input_binding,
)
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
from ..rules import Rules
from ..rules.schur_values import magnitude_order
from .calibrate import calibrate_target
from .plans import _compile_rule_plan, _plan_cache, _ProgramPlan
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


@dataclass(frozen=True, eq=False)
class _NetworkPlan(_ProgramPlan):
    _native_autodiff = True

    structure: InputLayout
    _program: Program
    _extracted: ExtractedPlan
    rules: Rules
    limits: Limits
    check: bool
    _fallback_description: str
    _fallback_steps: tuple
    _fallback_rules: tuple
    _fallback_methods: tuple
    _verified: tuple
    _relied_on: tuple
    tuning: TuningResult | None = None

    def __post_init__(self):
        if self.structure.backend == "torch":
            object.__setattr__(self, "_bind_tensors", torch_input_binding(self.structure))

    def _bind_queries(self, queries):
        if self.structure.backend == "torch" and not isinstance(queries, Batch):
            from torch.compiler import is_compiling

            if is_compiling():
                return self.structure, self._bind_tensors(queries)
        return super()._bind_queries(queries)

    @property
    def _root_count(self):
        return len(self._program.results)

    def call(self, *arrays):
        return self._primal(*arrays)

    def _batch_call(self, *arrays):
        if arrays[0].shape[0] == 0:
            return self._empty_batch(*arrays)
        if self.backend.name == "torch":
            # Inputs are already flat and the primal returns only nested tuples.
            return self.backend.kernels["map"](self._primal, *arrays, count=arrays[0].shape[0])
        return map_batch(self._primal, arrays, self.backend)

    @property
    def exact(self):
        return all(method.exact for method in self.methods)

    @property
    def methods(self):
        return tuple(dict.fromkeys((*self._extracted.methods, *self._fallback_methods)))

    @property
    def rewrite_steps(self):
        steps = tuple(
            RewriteStep(rule, None, None, source, result)
            for rule, source, result in self._extracted.rewrite_steps
        )
        return steps + self._fallback_steps

    @property
    def rules_used(self):
        return tuple(dict.fromkeys((*[s.rule for s in self.rewrite_steps], *self._fallback_rules)))

    @property
    def verified(self):
        return self._verified

    @property
    def relied_on(self):
        return self._relied_on

    def _repr_html_(self):
        promises = _promises_html(self.verified, self.relied_on)
        return f"<div><pre>{escape(self.explain())}</pre>{promises}</div>"

    def __repr__(self):
        roots = self._root_count
        return f"Plan({roots} network roots, {len(self._program.body)} operations)"

    @cached_property
    def backend(self):
        return by_name(self.structure.backend)

    def explain(self, *, brief=False, derivative=None):
        if derivative is not None:
            raise Unsupported("Relational plans use native backend differentiation")
        description = self._extracted.explain().rsplit("\n", 1)[0]
        if self._fallback_description:
            description += "\n" + self._fallback_description
        return description if brief else f"{description}\n{self.cost()}"

    def cost(self, *, paths=None, derivative=None):
        if derivative is not None:
            raise Unsupported("Derivative costs are unavailable for relational plans")
        return self._instruction_cost

    @cached_property
    def _instruction_cost(self):
        # Status and diagnostic dependencies which do not also compute numerical
        # answers belong to checks. Ignore the mask predicate at output boundaries.
        program = self._program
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
        return Cost(
            Work.sum(shared),
            {f"%{i}": Work.sum(q) for i, q in enumerate(queries)},
            Work.sum(checks),
            {},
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
def _compile_network_plan(structure, rules, limits, check, default_dtype):
    return _network_candidates(structure, rules, limits, check, default_dtype, count=1)[0]


def _network_candidates(structure, rules, limits, check, default_dtype, *, count):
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
        return (_compile_rule_plan(structure, rules, limits, check, default_dtype),)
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
    stage = None
    inputs = {}
    if fallback:

        def compact(_, slot):
            return replace(slot, index=inputs.setdefault(slot.index, len(inputs)))

        template = InputLayout(map_leaves(tuple(fallback), compact), structure.backend)
        # Only its query outputs survive fusion. Standalone rule programs retain
        # additional factors for differentiation, which do not count here.
        stage_limits = replace(limits, flops=None, memory=None, column_loops=None)
        stage = _compile_rule_plan(template, rules, stage_limits, check, default_dtype)

    def finalize(builder, records, stage):
        rule_outputs = []
        if stage:
            extra = tuple(
                value
                for i, shape in contractions.values()
                for value in (records[i].value.reshape(shape), records[i].status)
            )
            values = builder.inputs + extra
            bound = dict(zip(stage._program.inputs, (values[i] for i in inputs), strict=True))
            resolve = Fragments(builder, stage._assembled.graph, stage._assembled.choice).resolver(
                stage._program.body, bound, ()
            )
            for r in stage._program.results[: len(fallback)]:
                value = (
                    tuple(map(resolve, r.value)) if isinstance(r.value, tuple) else resolve(r.value)
                )
                rule_outputs.append(
                    Output(
                        value, resolve(r.status), tuple((n, resolve(v)) for n, v in r.diagnostics)
                    )
                )
        outputs = []
        binding = iter(output_bindings)

        def output(q):
            native, i = next(binding)
            outputs.append(_answer(q, records[i]) if native else rule_outputs[i])

        _map_roots(structure.tree, output)
        return outputs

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
            verify_residuals=check,
            finalize=lambda builder, records: finalize(builder, records, stage),
        )
        checked = program.verified_properties
        verified, relied_on = [], []
        for source, path, prop in promises:
            root = graph.find(source)
            if (root, prop) in checked:
                verified.append((path, prop))
            elif any((root, p) in program.required_properties for p in implied((prop,))):
                relied_on.append((path, prop))
        planned = _NetworkPlan(
            structure,
            executable,
            program,
            rules,
            limits,
            check,
            stage.explain(brief=True) if stage else "",
            stage.rewrite_steps if stage else (),
            stage.rules_used if stage else (),
            stage.methods if stage else (),
            tuple(dict.fromkeys((*verified, *(stage.verified if stage else ())))),
            tuple(dict.fromkeys((*relied_on, *(stage.relied_on if stage else ())))),
        )
        check_limits(planned, executable)
        return planned

    # Formation constrains representation selection. FLOP and storage budgets
    # apply to the complete SSA including casts, checks and the rule stage.
    if limits.flops is None and limits.memory is None and limits.column_loops is None:
        return tuple(
            compile_policy(p)
            for p in ranked_extractions(
                graph, roots, extraction_limits, limits.target, check=check, count=count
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
        replace(extraction_limits, flops=None, memory=None),
        limits.target,
        check=check,
        count=count,
        compile_feasible=feasible,
    )


def tune_network_plan(structure, arrays, rules, limits, check, *, tune_candidates, tune_repeats):
    count = validate_count("tune_candidates", tune_candidates)
    repeats = validate_count("tune_repeats", tune_repeats)
    require_concrete(arrays)
    start = perf_counter()
    backend = by_name(structure.backend)
    base = _compile_network_plan.__wrapped__(structure, rules, limits, check, backend.default_dtype)
    if not isinstance(base, _NetworkPlan):
        return tune_plan(
            structure,
            arrays,
            rules,
            limits,
            check,
            tune_candidates=count,
            tune_repeats=repeats,
            make_runner=_compile_rule_plan.__wrapped__,
            calibrate_target=calibrate_target,
        )
    slots = input_slots(structure)
    numeric = next((s for s in slots if getattr(s.dtype, "kind", None) in ("f", "c")), None)
    dtype = numeric.dtype if numeric else backend.default_dtype
    device = array_device(arrays[numeric.index]) if numeric else None
    target = limits.target or calibrate_target(
        backend=backend.name, device=device, dtype=dtype, size=64, repeats=repeats
    )
    limits = replace(limits, target=target)
    candidates = _network_candidates(
        structure, rules, limits, check, backend.default_dtype, count=count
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
