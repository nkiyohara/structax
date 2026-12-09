"""Adapt typed contraction plans to the public Plan and Result tree interface."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from math import prod

import numpy as np

from .. import kernels
from ..algebra import OpenHypergraph
from ..answers import values
from ..backends import by_name
from ..egraph import EGraph, ExtractedPlan, execute, extract, saturate
from ..egraph.lower import query_node
from ..errors import Unsupported
from ..fields import Structured, dataclass_fields, map_container, map_leaves, map_nodes
from ..kernels.cost import Cost, Work
from ..limits import Limits
from ..operators import Dense, Factored, Operator
from ..planner.structure import Slot, Structure, join, slots, split
from ..properties import hermitian, implied
from ..queries import Apply, Diag, Eigvals, LogAbsDet, Matrix, Query, Sample, SLogDet, entry_dtype
from ..rules.schur_values import magnitude_order
from .plan import Plan, _compile
from .registry import default_rules


def contains_contraction(tree):
    if isinstance(tree, OpenHypergraph):
        return True
    if isinstance(tree, Structured):
        return any(
            contains_contraction(getattr(tree, f.name))
            for f in dataclass_fields(type(tree))
            if not f.metadata.get("static")
        )
    if isinstance(tree, (Mapping, list, tuple)):
        return any(map(contains_contraction, tree.values() if isinstance(tree, Mapping) else tree))
    return False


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


@dataclass(frozen=True)
class _QueryStage:
    """A legacy query kernel over checked outputs of the extracted DAG."""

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
        queries = join(self.plan.structure, tuple(values[i] for i in self.inputs))
        return self.plan(queries, return_result=True)


@dataclass(frozen=True, eq=False)
class RelationalPlan(Plan):
    structure: Structure
    _program: ExtractedPlan
    _storage: dict
    limits: Limits
    check: bool
    routes: tuple
    query_stage: _QueryStage | None

    @property
    def program(self):
        """An isolated snapshot of the selected contraction and factorization DAG."""
        return deepcopy(self._program)

    @property
    def exact(self):
        return not {"cg", "gmres"}.intersection(self._program.strategies.values()) and (
            self.query_stage is None or self.query_stage.plan.exact
        )

    def __repr__(self):
        return f"Plan({len(self.routes)} relational roots, {len(self._program.chosen)} operations)"

    @cached_property
    def backend(self):
        return by_name(self.structure.backend)

    def __call__(self, queries, *, return_result: bool = False):
        structure, arrays = split(queries)
        if structure != self.structure:
            raise ValueError("The query structure differs from this plan")
        bindings = map_leaves(self._storage, lambda _, slot: arrays[slot.index])
        results = execute(self._program, bindings, check=self.check)
        legacy = self.query_stage.run(arrays, results) if self.query_stage else ()
        routes = iter(self.routes)

        def answer(q):
            native, i = next(routes)
            return _answer(q, results[i]) if native else legacy[i]

        tree = _map_roots(queries, answer)
        return tree if return_result else values(tree)

    def explain(self, *, brief=False, derivative=None):
        if derivative is not None:
            raise Unsupported("Relational plans use native backend differentiation")
        description = self._program.explain()
        if brief:
            description = description.rsplit("\n", 1)[0]
        if self.query_stage:
            description += "\n" + self.query_stage.plan.explain(brief=brief)
        return description

    def cost(self, *, paths=None, derivative=None):
        if derivative is not None:
            raise Unsupported("Derivative costs are unavailable for relational plans")
        roots = set(self._program.roots)
        setup = sum(
            (work for i, work in self._program.local_work.items() if i not in roots), Work()
        )
        queries = {f"%{i}": self._program.local_work[i] for i in self._program.roots}
        if self.query_stage:
            stage = self.query_stage.plan.cost(paths=paths)
            return Cost(setup + stage.factor, queries | stage.queries, stage.checks, stage.sizes)
        return Cost(setup, queries, Work(), {})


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


@lru_cache(maxsize=128)
def relational_plan(structure, rules, limits, check, default_dtype):
    # Operator wrappers can be rebuilt independently at each occurrence by split().
    # Intern their slot-based structures so both query roots share the same generator.
    storage_ids = {}

    def storage_key(value):
        return "input", storage_ids.setdefault(
            Structure(value, structure.backend), len(storage_ids)
        )

    graph = EGraph(storage_key=storage_key)
    roots, routes, legacy = [], [], []
    bound = slots(structure)
    contractions = {}

    def append(root):
        index = len(roots)
        roots.append(root)
        return index

    def materialize(op):
        if not isinstance(op, OpenHypergraph):
            return op
        root = query_node(graph, op)
        if root not in contractions:
            contractions[root] = append(root), op.shape
        # Factored propagates the contraction's status through existing query kernels.
        index = len(bound) + 2 * list(contractions).index(root)
        value = Dense(Slot(index, op.shape, entry_dtype(op)), properties=op.properties)
        return Factored(
            value, value, Slot(index + 1, (), np.dtype("int32")), properties=op.properties
        )

    def lower(q):
        if isinstance(q, Operator) or (contains_contraction(q) and rules == default_rules):
            try:
                routes.append((True, append(query_node(graph, q))))
                return
            except Unsupported:
                if isinstance(q, Operator):
                    raise
        routes.append((False, len(legacy)))
        legacy.append(map_nodes(q, materialize))

    _map_roots(structure.tree, lower)
    saturate(graph)
    # Only explicitly requested tensor outputs enlarge the implicit form bound.
    if limits.form is None and contractions:
        requested = [graph[roots[i]].signature for native, i in routes if native]
        allowance = max(
            [
                *(prod(s.shape) for s in bound),
                *(sig.dom.size * sig.cod.size for sig in requested),
                *(max(opshape) for _, opshape in contractions.values()),
            ]
        )
        extraction_limits = replace(limits, form=allowance)
    else:
        extraction_limits = limits
    program = extract(graph, roots, extraction_limits, target=limits.target)
    stage = None
    if legacy:
        inputs = {}

        def compact(_, slot):
            return replace(slot, index=inputs.setdefault(slot.index, len(inputs)))

        template = Structure(map_leaves(tuple(legacy), compact), structure.backend)
        remaining = replace(
            limits,
            **{
                resource: getattr(limits, resource) - int(getattr(program.total_work, resource))
                for resource in ("memory", "flops")
                if getattr(limits, resource) is not None
            },
        )
        stage = _QueryStage(
            _compile(template, rules, remaining, check, default_dtype),
            tuple(inputs),
            tuple(contractions.values()),
        )
    return RelationalPlan(structure, program, graph.storage, limits, check, tuple(routes), stage)
