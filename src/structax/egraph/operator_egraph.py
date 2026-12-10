"""Congruence closure for storage-backed operator expressions and their rewrite proofs."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from ..algebra import TensorNetwork
from ..algebra.canonical import incidence_order
from ..backends import backend_of
from ..errors import Unsupported
from ..fields import Structured, dataclass_fields, literal_key, map_leaves
from ..ir import Builder, Value
from ..ir.layout import Operand, bind_inputs, separate_storage
from ..limits import Limits
from ..operators import MappedDirectSum, Operator, Sum
from ..properties import Property
from ..rules import Rule, Rules, core_rules, infer
from ..rules.core import RewriteStep


@dataclass(frozen=True)
class OperatorClass:
    """Snapshot rooted at the first interned member, with a proof for each member."""

    class_id: int
    members: tuple[Operator, ...]
    steps: dict[Operator, tuple[RewriteStep, ...]]
    properties: frozenset[Property]


@dataclass(frozen=True)
class _Term:
    operator: Operator
    head: tuple
    children: tuple[int, ...]
    properties: frozenset[Property]


class OperatorEGraph:
    """Intern operators by structure and storage identity, without comparing arrays.

    Each term has a stable id. Two terms with the same constructor, metadata and
    equivalent children belong to the same class. Proof edges connect actual terms,
    independently of union-find path compression.
    """

    def __init__(self, rules: Rules = core_rules, *, backend: str | None = None):
        self.rules = rules
        self.backend = backend
        self.complete = True
        self._terms: list[_Term] = []
        self._parent: list[int] = []
        self._members: dict[int, list[int]] = {}
        self._properties: dict[int, frozenset[Property]] = {}
        self._ids: dict[Operator, int] = {}
        self._exact: dict[tuple, int] = {}
        self._congruent: dict[tuple, int] = {}
        self._colors: dict[tuple, int] = {}
        self._edges: list[list[tuple[int, tuple[RewriteStep, ...]]]] = []
        self._memo: dict = {}
        self._structural: set[tuple[int, Rule]] = set()

    def find(self, i: int) -> int:
        """Canonical class id of an interned term."""
        while i != self._parent[i]:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def _intern(self, op: Operator) -> int:
        if op in self._ids:
            return self._ids[op]
        children = []

        def fields_of(node):
            parts = []
            for f in dataclass_fields(type(node)):
                value = getattr(node, f.name)
                parts.append(literal_key(value) if f.metadata.get("static") else key(value))
            return type(node), tuple(parts)

        def key(value):
            if isinstance(value, Operator):
                children.append(self._intern(value))
                return Operator
            if isinstance(value, Structured):
                return fields_of(value)
            if isinstance(value, (list, tuple)):
                return type(value), tuple(map(key, value))
            if isinstance(value, dict):
                return dict, tuple((literal_key(k), key(v)) for k, v in value.items())
            if hasattr(value, "shape") and hasattr(value, "dtype"):
                return type(value), id(value)
            return literal_key(value)

        if isinstance(op, MappedDirectSum):
            # The block is a template over batched storage. Only its slices are
            # matrix operators on which facts and equalities can be evaluated.
            layout, arrays = separate_storage(op, backend=self.backend or backend_of().name)
            head = type(op), layout, tuple(map(id, arrays))
        else:
            head = fields_of(op)
        parts = tuple(children)
        exact = head, parts
        if exact in self._exact:
            i = self._exact[exact]
        else:
            i = len(self._terms)
            props = infer(op, self.rules, memo=self._memo)
            self._terms.append(_Term(op, head, parts, props))
            self._parent.append(i)
            self._members[i] = [i]
            self._properties[i] = props
            self._edges.append([])
            self._exact[exact] = i
            signature, _ = self._signature(self._terms[i])
            if signature in self._congruent:
                self._join_parents(self._congruent[signature], i)
            else:
                self._congruent[signature] = i
        self._ids[op] = i
        return i

    def _sum_form(self, term: _Term, *, proof: bool = False):
        """Collect literal-weight sums through known equalities, retaining proof paths."""
        weights = {}
        steps = []
        active = set()

        def visit(i, weight):
            root = self.find(i)
            witness = next(
                (
                    j
                    for j in self._members[root]
                    if _literal_sum(self._terms[j]) and not self._terms[j].operator.properties
                ),
                None,
            )
            if witness is None or root in active:
                if proof and i != root:
                    steps.extend(self._paths(i)[root])
                weights[root] = weights.get(root, 0) + weight
                return
            if proof and i != witness:
                steps.extend(self._paths(i)[witness])
            active.add(root)
            expand(self._terms[witness], weight)
            active.remove(root)

        def expand(node, scale):
            for weight, child in zip(node.operator.weights, node.children, strict=True):
                visit(child, scale * weight)

        expand(term, 1)
        op = term.operator
        return (Sum, op.shape, op.dtype, op.properties, tuple(sorted(weights.items()))), tuple(
            steps
        )

    def _signature(self, term: _Term) -> tuple[tuple, tuple[int, ...]]:
        op = term.operator
        if _literal_sum(term):
            return self._sum_form(term)[0], ()
        if not isinstance(op, TensorNetwork):
            return (term.head, tuple(map(self.find, term.children))), term.children

        def color(*parts):
            return self._colors.setdefault(parts, len(self._colors))

        # Changing a generator's operator kind can renumber both generators and wires.
        # Label incidence by current e-classes, keeping the exact occurrence alignment
        # so a congruence proof uses the corresponding children on the two boundaries.
        children = iter(term.children)
        operators = {}
        nodes = []
        for j, node in enumerate(op._generators):
            value = node.value
            if isinstance(value, Operator):
                operators[j] = next(children)
                storage = Operator, self.find(operators[j])
            else:
                storage = type(value), id(value)
            nodes.append(
                color(
                    type(node),
                    storage,
                    node.signature,
                    node.properties,
                    node.conjugated,
                    tuple(map(id, getattr(node, "_statuses", ()))),
                    getattr(node, "cancellations", ()),
                )
            )
        wires = tuple(color(w.axis, id(w.weight), w.conjugated) for w in op.wires)
        incidence, order = incidence_order(op, nodes, wires)
        key = type(op), op.signature, op.properties, literal_key(op.coefficient), incidence
        return key, tuple(operators[j] for j in order if j in operators)

    def add(self, op: Operator) -> int:
        if not isinstance(op, Operator):
            raise TypeError("OperatorEGraph.add expects an Operator")
        return self.find(self._intern(op))

    def _join(self, a: int, b: int, steps: tuple[RewriteStep, ...]) -> None:
        left, right = sorted((self.find(a), self.find(b)))
        if left == right:
            return
        self._edges[a].append((b, steps))
        self._edges[b].append((a, tuple(s.reverse() for s in reversed(steps))))
        self._parent[right] = left
        self._members[left].extend(self._members.pop(right))
        self._properties[left] |= self._properties.pop(right)

    def _paths(self, seed: int) -> dict[int, tuple[RewriteStep, ...]]:
        paths: dict[int, tuple[RewriteStep, ...]] = {seed: ()}
        pending = deque([seed])
        while pending:
            i = pending.popleft()
            for j, steps in self._edges[i]:
                if j not in paths:
                    paths[j] = paths[i] + steps
                    pending.append(j)
        return paths

    def _join_parents(self, a: int, b: int) -> None:
        if _literal_sum(self._terms[a]):
            left = self._sum_form(self._terms[a], proof=True)[1]
            right = self._sum_form(self._terms[b], proof=True)[1]
            self._join(a, b, (*left, *(step.reverse() for step in reversed(right))))
            return
        # Congruence uses the child equalities in field order, including repeated uses.
        steps = tuple(
            step
            for x, y in zip(
                self._signature(self._terms[a])[1], self._signature(self._terms[b])[1], strict=True
            )
            if x != y
            for step in self._paths(x)[y]
        )
        self._join(a, b, steps)

    def rebuild(self) -> None:
        """Close all existing parents under the latest child equalities."""
        while True:
            table = {}
            changed = False
            for i, term in enumerate(self._terms):
                key, _ = self._signature(term)
                other = table.setdefault(key, i)
                if self.find(other) != self.find(i):
                    self._join_parents(other, i)
                    changed = True
            if not changed:
                self._congruent = table
                return

    def union(self, a: int, b: int, step: RewriteStep | None = None) -> int:
        if self._terms[a].operator.shape != self._terms[b].operator.shape:
            raise ValueError("cannot equate operators with different matrix shapes")
        if step is not None:
            source, result = self._intern(step.source), self._intern(step.result)
            if self.find(source) != self.find(a) or self.find(result) != self.find(b):
                raise ValueError("rewrite endpoints must belong to the supplied classes")
            a, b = source, result
        if self.find(a) != self.find(b):
            self._join(a, b, (step,) if step else ())
            self.rebuild()
        return self.find(a)

    def __getitem__(self, i: int) -> OperatorClass:
        root = self.find(i)
        steps = dict(self.equivalents(self._terms[root].operator))
        return OperatorClass(root, tuple(steps), steps, self._properties[root])

    def equivalents(self, op: Operator) -> tuple[tuple[Operator, tuple[RewriteStep, ...]], ...]:
        """Enumerate canonical members with paths starting at the supplied expression."""
        paths = self._paths(self._intern(op))
        return tuple((self._terms[i].operator, path) for i, path in paths.items())

    def properties(self, op: Operator) -> frozenset[Property]:
        return self._properties[self.add(op)]

    def handles(self, op: Operator, rule: Rule) -> bool:
        """Whether saturation already explored this entire structural rewrite."""
        return (self._intern(op), rule) in self._structural

    def property_source(self, op: Operator, prop: Property) -> Operator:
        """Member whose own inference proves a property used on this expression."""
        i = self._intern(op)
        if prop in self._terms[i].properties:
            return op
        for j in self._members[self.find(i)]:
            if prop in self._terms[j].properties:
                return self._terms[j].operator
        raise KeyError(prop)

    def _applications(self, op: Operator, rule: Rule) -> Iterator[RewriteStep | None]:
        # Trace on SSA placeholders even for standalone callers with concrete arrays.
        # Only storage-preserving equalities are bidirectional. Rewrites that emit
        # instructions (including status checks) belong to directed candidate traces.
        layout, storage = separate_storage(op, backend=self.backend or backend_of().name)
        values = tuple(v if isinstance(v, Value) else Value(v.shape, v.dtype) for v in storage)
        bound = {id(v): a for v, a in zip(values, storage, strict=True)}
        subject = op if all(isinstance(a, Value) for a in storage) else bind_inputs(layout, values)
        bound.update((id(a), a) for a in storage)

        def unbind(node):
            try:
                return map_leaves(node, lambda _, v: bound[id(v)])
            except KeyError as exc:
                raise ValueError(f"{rule.name} introduced storage outside its operand") from exc

        with Builder(values, properties=lambda a: infer(a, self.rules)) as trace:
            if rule.where and not rule.where(subject):
                return
            choices = rule.choices(subject) if rule.choices else ((None, None),)
            for index, (label, choice) in enumerate(choices):
                if rule.choices:
                    yield None  # Charge even a choice that supplies no equality.
                try:
                    args = {"choice": choice} if label else {}
                    if rule.equivalent_when and not rule.equivalent_when(subject, **args):
                        yield None
                        continue
                    for other in rule.body(subject, **args):
                        if trace.body or trace.holes:
                            if rule.kind == "equivalence":
                                raise ValueError(f"{rule.name} must yield structural equalities")
                            yield None
                            continue
                        result = unbind(other)
                        named = None
                        if label:
                            part = unbind(label[1])
                            named = (
                                label[0],
                                Operand(*separate_storage(part, backend=layout.backend)),
                            )
                        yield RewriteStep(rule, named, choice, op, result, index)
                except Unsupported:
                    if label is None:
                        raise

    def saturate(self, rules: Rules, limits: Limits) -> None:
        """Apply structural equalities in registration order until stable or out of fuel."""
        if rules != self.rules:
            # Already proved equalities may depend on earlier facts. Additional
            # saturation extends that evidence for existing and future members.
            retained = tuple(f for f in self.rules.of_kind("fact") if f not in rules.rules)
            self.rules = rules.extend(*retained) if retained else rules
            self._properties = dict.fromkeys(self._members, frozenset())
            for i, term in enumerate(self._terms):
                props = infer(term.operator, self.rules, memo=self._memo)
                self._terms[i] = replace(term, properties=props)
                self._properties[self.find(i)] |= props
        tried = set()
        self._structural.clear()
        remaining = limits.search_budget
        self.complete = False
        while True:
            count = len(tried)
            for i, term in enumerate(self._terms):
                for rule in rules.equivalences_for(type(term.operator)):
                    needed = (rule.when,) if isinstance(rule.when, Property) else rule.when
                    if (i, rule) in tried or not self._properties[self.find(i)].issuperset(needed):
                        continue
                    if remaining == 0:
                        return
                    remaining -= 1
                    tried.add((i, rule))
                    structural = rule.choices is None
                    for n, step in enumerate(self._applications(term.operator, rule)):
                        if n and remaining == 0:
                            return
                        if n:
                            remaining -= 1
                        if step is not None:
                            self.union(i, self.add(step.result), step)
                        else:
                            structural = False
                    if structural:
                        self._structural.add((i, rule))
            if len(tried) == count:
                self.complete = True
                return


def _literal_sum(term: _Term) -> bool:
    return type(term.operator) is Sum and all(
        type(w) in (int, float, complex) for w in term.operator.weights
    )


def saturate_operators(
    operators: Operator | Iterable[Operator],
    rules: Rules,
    limits: Limits,
    *,
    backend: str | None = None,
) -> OperatorEGraph:
    """Build and saturate the shared classes for these roots."""
    graph = OperatorEGraph(rules, backend=backend)
    for op in (operators,) if isinstance(operators, Operator) else operators:
        graph.add(op)
    graph.saturate(rules, limits)
    return graph
