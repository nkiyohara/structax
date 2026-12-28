"""Congruence closure for storage-backed operator expressions and their rewrite proofs."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from sys import float_info
from typing import TypeVar

from ..algebra import TensorNetwork
from ..algebra.canonical import incidence_order
from ..backends import backend_key, by_name
from ..calculus.facts import stack_facts
from ..calculus.literal_sums import (
    checks_inverse_domain,
    coalesced_sum,
    collect_literal_sum,
    finite_weights,
    multiply_weight,
    without_zero_terms,
)
from ..errors import Declined, Unsupported
from ..fields import (
    PyTreeNode,
    array_leaves,
    literal_key,
    map_leaves,
)
from ..ir import Builder, Value
from ..ir.layout import Operand, bind_inputs, separate_storage
from ..limits import Limits
from ..operators import (
    Operator,
    operators_in,
    same,
)
from ..operators.leaves import matrix_view, zero_map
from ..properties import Property, assume
from ..rules import Rule, Rules, infer
from ..rules.core import RewriteStep
from ..tensors.topology import Meter, active_meter

_T = TypeVar("_T")


def _traced(items: Iterator[_T], trace: Builder) -> Iterator[_T]:
    """Advance a lazy rule in its trace and suspend it outside the builder."""
    while True:
        with trace:
            try:
                item = next(items)
            except StopIteration:
                return
        yield item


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
    weights: tuple[tuple[Fraction, Fraction], ...] | None
    opaque: bool
    generators: tuple[tuple[int, int], ...] = ()
    symbols: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class _Evidence:
    term: int
    premises: tuple[tuple[PyTreeNode, Property, _Evidence | None], ...] = ()


def _reverse(steps):
    return tuple(step.reverse() for step in reversed(steps))


def _check_equivalence(left, right, *, matrix_cut=False):
    """An equality may move existing storage, never manufacture a value or shed a guard."""
    if left.dtype is not None and right.dtype is not None and left.dtype != right.dtype:
        raise ValueError("An equivalence must preserve dtype")
    if (
        not matrix_cut
        and isinstance(left, TensorNetwork)
        and isinstance(right, TensorNetwork)
        and left.signature != right.signature
    ):
        raise ValueError("An equivalence must preserve the tensor signature")

    def obligations(a):
        return {id(v) for op in operators_in(a) for v in op.stored_statuses}

    if obligations(left) != obligations(right):
        raise ValueError("An equivalence must preserve status tokens")
    # A cancellation may eliminate promised generators. It cannot add storage.
    if not {id(v) for v in array_leaves(right)} <= {id(v) for v in array_leaves(left)}:
        raise ValueError("An equivalence must preserve storage")
    if checks_inverse_domain(left) != checks_inverse_domain(right):
        raise ValueError("An equivalence must preserve the inverse domain")


class OperatorEGraph:
    """Hash-consed constructor applications over e-classes, with concrete proof witnesses."""

    def __init__(self, rules: Rules, *, backend: str | None = None):
        self.rules = rules
        self.backend = backend if backend is not None else backend_key()
        self.complete = True
        self._terms: list[_Term] = []
        self._parent: list[int] = []
        self._members: dict[int, list[int]] = {}
        self._evidence: dict[int, dict[Property, _Evidence]] = {}
        self._ids: dict[Operator, int] = {}
        self._slices: dict[int, Value] = {}
        self._exact: dict[tuple, int] = {}
        self._nodes: dict[tuple, dict[int, None]] = {}
        self._node_keys: dict[int, tuple] = {}
        self._normal_forms: dict[tuple, dict[int, None]] = {}
        self._normal_keys: dict[int, tuple] = {}
        self._sum_witness: dict[int, int] = {}
        self._zeros: dict[int, int] = {}
        self._sum_reads: dict[int, tuple[int, ...]] = {}
        self._sum_users: dict[int, dict[int, None]] = {}
        self._uses: dict[int, dict[int, None]] = {}
        self._dirty: OrderedDict[int, None] = OrderedDict()
        self._facts: OrderedDict[int, None] = OrderedDict()
        self._colors: dict[tuple, int] = {}
        self._edges: list[list[tuple[int, tuple[RewriteStep, ...]]]] = []
        self._lift_edges: list[list[tuple[int, tuple[RewriteStep, ...]]]] = []
        self._memo: dict = {}
        self._rewrites: Rules | None = None
        self._limits: Limits | None = None
        # Callers' operators and unions. Rebuilding under narrower limits keeps
        # only these and lets saturation rederive every rule's equality.
        self._seeds: dict[Operator, None] = {}
        self._unions: list[tuple[Operator, Operator, RewriteStep | None]] = []
        self._pending: OrderedDict[int, None] = OrderedDict()
        self._tried: set[tuple[int, Rule]] = set()
        self._declines: dict[Operand, list[tuple[Rule, str]]] = {}
        self._structural: set[tuple[int, Rule]] = set()
        self._directed: set[tuple[int, Rule]] = set()
        self._remaining = Limits().search_budget
        self._running: Iterator | None = None
        self._lift_exhausted = False
        self.deferred_rewrites = False
        self._lifted: dict[int, dict[tuple[int, ...], bool]] = {}
        self._lift_versions: dict[int, tuple] = {}

    def lookup_index(self):
        """Copy congruence and proof indexes for local lookups, without a rewrite session.

        A derivative may intern new views while its forward graph is shared or
        suspended. The copied index owns its mutable buckets. Terms, rewrite
        witnesses and storage identities are immutable and remain shared.
        """
        other = type(self)(self.rules, backend=self.backend)
        other._seeds = self._seeds.copy()
        other._unions = self._unions.copy()
        other._terms = self._terms.copy()
        other._parent = self._parent.copy()
        other._members = {key: ids.copy() for key, ids in self._members.items()}
        other._evidence = {key: proofs.copy() for key, proofs in self._evidence.items()}
        other._ids = self._ids.copy()
        other._slices = self._slices.copy()
        other._exact = self._exact.copy()
        other._nodes = {key: ids.copy() for key, ids in self._nodes.items()}
        other._node_keys = self._node_keys.copy()
        other._normal_forms = {key: ids.copy() for key, ids in self._normal_forms.items()}
        other._normal_keys = self._normal_keys.copy()
        other._sum_witness = self._sum_witness.copy()
        other._zeros = self._zeros.copy()
        other._sum_reads = self._sum_reads.copy()
        other._sum_users = {key: ids.copy() for key, ids in self._sum_users.items()}
        other._uses = {key: ids.copy() for key, ids in self._uses.items()}
        other._dirty = self._dirty.copy()
        other._facts = self._facts.copy()
        other._colors = self._colors.copy()
        other._edges = [edges.copy() for edges in self._edges]
        other._lift_edges = [edges.copy() for edges in self._lift_edges]
        other._memo = {key: facts.copy() for key, facts in self._memo.items()}
        return other

    def fork(self):
        """Continue an independent search from a quiescent rewrite session."""
        if self._running is not None:
            raise RuntimeError(
                "Cannot fork a suspended saturation. Resume it or use lookup_index()."
            )
        other = self.lookup_index()
        other.complete = self.complete
        other._rewrites = self._rewrites
        other._limits = self._limits
        other._pending = self._pending.copy()
        other._tried = self._tried.copy()
        other._declines = {op: reasons.copy() for op, reasons in self._declines.items()}
        other._structural = self._structural.copy()
        other._directed = self._directed.copy()
        other._remaining = self._remaining
        other._lift_exhausted = self._lift_exhausted
        other.deferred_rewrites = self.deferred_rewrites
        other._lifted = {key: seen.copy() for key, seen in self._lifted.items()}
        other._lift_versions = self._lift_versions.copy()
        if self._rewrites is not None:
            other._budget = self._budget
            meter = self._incidence
            other._incidence = replace(
                meter, incidence=meter.incidence.copy(), layouts=meter.layouts.copy()
            )
        return other

    def find(self, i: int) -> int:
        """Canonical class id of an interned term."""
        while i != self._parent[i]:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def _intern(self, op: Operator) -> int:
        existing = self._ids.get(op)
        if existing is not None:
            return existing
        children = []
        head: tuple

        if (stack := op.mapped_blocks) is not None:
            # The template's arrays have a batch axis. Give each slice its own
            # stable structural input so it can participate in ordinary congruence.
            layout, arrays = separate_storage(op, backend=self.backend)
            head = type(op), layout, tuple(map(id, arrays))
            children.append(self._intern(stack.bind_block(tuple(map(self._slice, stack.arrays())))))
        else:
            children.extend(self._intern(child) for child in op.operands())
            head = op.structure_key(), tuple(map(id, op.own_storage()))
        parts = tuple(children)
        exact = head, parts
        i = self._exact.get(exact)
        if i is None:
            generators = []
            if isinstance(op, TensorNetwork):
                ordered = iter(parts)
                for position, node in enumerate(op.generators):
                    if isinstance(node.value, Operator):
                        generators.append((position, next(ordered)))
                    elif (
                        len(node.value.shape) == 2
                        and getattr(node.value.dtype, "kind", None) != "b"
                    ):
                        # A plain matrix stored as a tensor has the same generator
                        # as a Dense wrapper around that exact storage.
                        generators.append((position, self._intern(matrix_view(node.value))))
            i = len(self._terms)
            props = infer(op, self.rules, memo=self._memo)
            weights = None
            symbols: tuple[tuple[int, ...], ...] = ()
            weighted = op.weighted_terms
            if weighted is not None:
                coefficients, _ = weighted
                # Track scalar slots as formal indeterminates, including multiplicity.
                # Do not execute a scalar multiplication when indexing a sum.
                symbols = tuple(
                    () if type(w) in (int, float, complex) else (id(w),) for w in coefficients
                )
                weights = finite_weights(
                    tuple(1 if slot else w for slot, w in zip(symbols, coefficients, strict=True))
                )
            # A zero map never applies its source. The answer joins the source's checks.
            opaque = op.erased_source is None and (
                bool(op.stored_statuses)
                or weighted is not None
                and weights is None
                or any(self._terms[j].opaque for j in parts)
            )
            self._terms.append(
                _Term(op, head, parts, props, weights, opaque, tuple(generators), symbols)
            )
            self._parent.append(i)
            self._members[i] = [i]
            self._evidence[i] = {p: _Evidence(i) for p in props}
            self._edges.append([])
            self._lift_edges.append([])
            self._exact[exact] = i
            for child in (*parts, *(j for _, j in generators)):
                self._uses.setdefault(self.find(child), {})[i] = None
            self._dirty[i] = self._facts[i] = self._pending[i] = None
        self._ids[op] = i
        return i

    def _slice(self, array):
        ident = id(array)
        if ident not in self._slices:
            self._slices[ident] = Value(array.shape[1:], array.dtype)
        return self._slices[ident]

    def _signature(self, i: int) -> tuple[tuple, tuple[int, ...]]:
        term = self._terms[i]
        op = term.operator
        if (stack := op.mapped_blocks) is not None:
            layout = type(op), stack.num_blocks, op.shape, op.dtype, op.properties
            return (layout, tuple(map(self.find, term.children))), term.children
        if not isinstance(op, TensorNetwork):
            return (
                term.head,
                op.shape,
                op.dtype,
                tuple(map(self.find, term.children)),
            ), term.children

        def color(*parts):
            return self._colors.setdefault(parts, len(self._colors))

        # Generator kind can renumber wires. Canonicalize incidence using child
        # e-classes and keep the witness order for proofs through corresponding ports.
        operators = dict(term.generators)
        nodes = []
        for j, node in enumerate(op.generators):
            value = node.value
            if j in operators:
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
                    tuple(map(id, array_leaves(getattr(node, "_checked", ())))),
                    getattr(node, "cancellations", ()),
                )
            )
        wires = tuple(color(w.axis, id(w.weight), w.conjugated) for w in op.wires)
        incidence, order = incidence_order(op, nodes, wires)
        key = (
            type(op),
            op.signature,
            op.dtype,
            op.properties,
            literal_key(op.coefficient),
            incidence,
        )
        return key, tuple(operators[j] for j in order if j in operators)

    def _sum_form(self, i: int, *, proof: bool = False):
        """Normalize a finite sum in Gaussian rationals and retain its substitutions."""
        weights: dict[tuple[int, tuple[int, ...]], tuple[Fraction, Fraction]] = {}
        steps = []
        reads = {}
        active = {self.find(i)}
        zero = Fraction(0), Fraction(0)

        def expand(j, scale, monomial=()):
            term = self._terms[j]
            for weight, child, symbol in zip(
                term.weights, term.children, term.symbols, strict=True
            ):
                visit(child, multiply_weight(scale, weight), tuple(sorted(monomial + symbol)))

        def visit(j, weight, monomial):
            if weight == zero:
                return
            root = self.find(j)
            reads[root] = None
            witness = self._sum_witness.get(root)
            if witness is not None and root not in active:
                if proof and j != witness:
                    steps.extend(self._paths(j, witness)[witness])
                active.add(root)
                expand(witness, weight, monomial)
                active.remove(root)
            elif root not in self._zeros:
                if proof and j != root:
                    steps.extend(self._paths(j, root)[root])
                key = root, monomial
                wr, wi = weights.get(key, zero)
                weights[key] = wr + weight[0], wi + weight[1]
            elif proof and j != self._zeros[root]:
                zero_witness = self._zeros[root]
                steps.extend(self._paths(j, zero_witness)[zero_witness])

        term = self._terms[i]
        op = term.operator
        if term.weights is not None:
            expand(i, (Fraction(1), Fraction(0)))
        operands = tuple(
            sorted(
                ((root, symbols), w)
                for (root, symbols), w in weights.items()
                if w != zero or symbols or checks_inverse_domain(self._terms[root].operator)
            )
        )
        return (op.shape, op.dtype, op.properties, operands), tuple(steps), tuple(reads)

    def add(self, op: Operator) -> int:
        if not isinstance(op, Operator):
            raise TypeError("OperatorEGraph.add expects an Operator")
        self._seeds.setdefault(op)
        return self._added(op)

    def _added(self, op: Operator) -> int:
        i = self._intern(op)
        self.rebuild()
        return self.find(i)

    def _paths(
        self, seed: int, target: int | None = None, *, compact: bool = False
    ) -> dict[int, tuple[RewriteStep, ...]]:
        paths: dict[int, tuple[RewriteStep, ...]] = {seed: ()}
        pending = deque([seed])
        edges = self._lift_edges if compact else self._edges
        while pending:
            i = pending.popleft()
            for j, steps in edges[i]:
                if j not in paths:
                    paths[j] = paths[i] + steps
                    if j == target:
                        return paths
                    pending.append(j)
        return paths

    def _join(self, a: int, b: int, steps: tuple[RewriteStep, ...]) -> None:
        left, right = sorted((self.find(a), self.find(b)))
        if left == right:
            return
        forward, reverse = (b, steps), (a, _reverse(steps))
        self._edges[a].append(forward)
        self._edges[b].append(reverse)
        if all(step.rule.kind != "rewrite" for step in steps):
            self._lift_edges[a].append(forward)
            self._lift_edges[b].append(reverse)
        self._parent[right] = left
        self._members[left].extend(self._members.pop(right))
        evidence = self._evidence[left]
        other = self._evidence.pop(right)
        gained_left = other.keys() - evidence.keys()
        gained_right = evidence.keys() - other.keys()
        for prop, proof in other.items():
            evidence.setdefault(prop, proof)

        left_uses = self._uses.setdefault(left, {})
        right_uses = self._uses.pop(right, {})
        self._dirty.update(right_uses)
        self._facts.update(right_uses)
        if gained_left:
            self._facts.update(left_uses)
        left_uses.update(right_uses)
        if gained_left or gained_right:
            self._pending.update(dict.fromkeys(self._members[left]))

        sum_uses = self._sum_users.setdefault(left, {})
        right_sums = self._sum_users.pop(right, {})
        for definitions in (self._sum_witness, self._zeros):
            if right in definitions:
                witness = definitions.pop(right)
                if witness < definitions.get(left, len(self._terms)):
                    definitions[left] = witness
                    self._dirty.update(sum_uses)
        self._dirty.update(right_sums)
        sum_uses.update(right_sums)

    @staticmethod
    def _index(i, key, keys, index):
        if i in keys:
            old = keys[i]
            if old == key:
                return index[key]
            bucket = index[old]
            del bucket[i]
            if not bucket:
                del index[old]
        keys[i] = key
        return index.setdefault(key, {})

    def _repair(self, i):
        key, children = self._signature(i)
        bucket = self._index(i, key, self._node_keys, self._nodes)
        for other in bucket:
            if self.find(i) != self.find(other) and self._signature(other)[0] == key:
                _, matches = self._signature(other)
                steps = tuple(
                    step
                    for x, y in zip(matches, children, strict=True)
                    if x != y
                    for step in self._paths(x, y)[y]
                )
                self._join(other, i, steps)
                break
        bucket[i] = None

        term = self._terms[i]
        op = term.operator
        if term.weights is None and not op.zero_map:
            return

        # Keep failure statuses, nonfinite literals, and explicit zeros in their original form.
        if term.opaque:
            return
        root = self.find(i)
        definitions = self._zeros if op.zero_map else self._sum_witness
        if not op.properties and i < definitions.get(root, len(self._terms)):
            definitions[root] = i
            self._dirty.update(self._sum_users.get(root, {}))

        normal, _, reads = self._sum_form(i)
        for child in self._sum_reads.get(i, ()):
            self._sum_users.get(self.find(child), {}).pop(i, None)
        for child in reads:
            self._sum_users.setdefault(child, {})[i] = None
        self._sum_reads[i] = reads
        operands = normal[-1]
        if any(abs(part) > float_info.max for _, weight in operands for part in weight):
            return
        bucket = self._index(i, normal, self._normal_keys, self._normal_forms)
        for other in bucket:
            if self.find(other) != self.find(i) and self._sum_form(other)[0] == normal:
                _, previous, _ = self._sum_form(other, proof=True)
                _, current, _ = self._sum_form(i, proof=True)
                step = RewriteStep(collect_literal_sum, None, None, self._terms[other].operator, op)
                self._join(other, i, (*previous, *_reverse(current), step))
                break
        bucket[i] = None
        if not op.properties:
            # Let the normal-form index prove the equality. Checks still come
            # from the original query, even when a rule uses the smaller sum.
            if operands and (reduced := without_zero_terms(op)) is not None:
                self._intern(reduced)
            if not operands and term.weights is not None:
                # Keep a concrete witness for reductions that match Zero directly.
                self._intern(zero_map(op.shape, op.dtype))
            elif len(operands) == 1:
                (((child, symbols), weight),) = operands
                operand = self._terms[child].operator
                if (
                    not symbols
                    and weight == (1, 0)
                    and (op.shape, op.dtype) == (operand.shape, operand.dtype)
                    and self.find(i) != child
                ):
                    _, steps, _ = self._sum_form(i, proof=True)
                    collection = RewriteStep(collect_literal_sum, None, None, op, operand)
                    self._join(i, child, (*steps, collection))

    def _analyze(self, i):
        term = self._terms[i]
        if not term.children or not (
            term.operator.guarded_source is not None or self.rules.facts_for(type(term.operator))
        ):
            return
        known = {}

        def visit(subject):
            if subject in known:
                return known[subject]
            if subject is term.operator:
                intrinsic = term.properties
            else:
                j = self._ids.get(subject)
                if j is not None:
                    root = self.find(j)
                    self._uses.setdefault(root, {})[i] = None
                    result = {
                        p: ((subject, p, evidence),) for p, evidence in self._evidence[root].items()
                    }
                    known[subject] = result
                    return result
                intrinsic = infer(subject, self.rules, memo=self._memo)
            result = {p: ((subject, p, None),) for p in intrinsic}
            known[subject] = result
            if getattr(subject, "guarded_source", None) is not None:
                for prop, premises in visit(subject.operator).items():
                    result.setdefault(prop, premises)
            while True:
                count = len(result)
                for fact in self.rules.facts_for(type(subject)):
                    required, some, required_set, some_set, conclusions = fact._fact_properties
                    if not fact.preserves and conclusions <= result.keys():
                        continue
                    if fact.where and not fact.where(subject):
                        continue
                    if subject is term.operator and fact in stack_facts:
                        parts = (visit(self._terms[term.children[0]].operator),)
                    else:
                        parts = tuple(visit(part) for part in fact.body(subject))
                    if fact.preserves:
                        (part,) = parts
                        for prop, premises in part.items():
                            result.setdefault(prop, premises)
                        continue
                    if not all(required_set <= part.keys() for part in parts):
                        continue
                    witness = next((part for part in parts if some_set <= part.keys()), None)
                    if some and parts and witness is None:
                        continue
                    premises = tuple(p for part in parts for prop in required for p in part[prop])
                    if some and witness is not None:
                        premises += tuple(p for prop in some for p in witness[prop])
                    for prop in conclusions:
                        result.setdefault(prop, premises)
                if len(result) == count:
                    return result

        evidence = self._evidence[self.find(i)]
        inferred = visit(term.operator)
        added = inferred.keys() - evidence.keys()
        if added:
            for prop in added:
                evidence[prop] = _Evidence(i, inferred[prop])
            self._facts.update(self._uses.get(self.find(i), {}))
            self._pending.update(dict.fromkeys(self._members[self.find(i)]))

    def rebuild(self) -> None:
        """Repair enodes and propagate facts through the parents affected by class changes."""
        while self._dirty or self._facts:
            while self._dirty:
                i, _ = self._dirty.popitem(last=False)
                self._repair(i)
            if self._facts:
                i, _ = self._facts.popitem(last=False)
                self._analyze(i)

    def union(self, a: int, b: int, step: RewriteStep | None = None) -> int:
        """Equate two classes on the caller's authority, kept across a rebuild."""
        left, right = self._terms[a].operator, self._terms[b].operator
        root = self._union(a, b, step)
        # Record only a union that passed validation, so a rebuild never replays a refusal.
        self._unions.append((left, right, step))
        return root

    def _union(self, a: int, b: int, step: RewriteStep | None = None) -> int:
        if self._terms[a].operator.shape != self._terms[b].operator.shape:
            raise ValueError("cannot equate operators with different matrix shapes")
        if step is not None and step.rule.kind == "equivalence":
            _check_equivalence(step.source, step.result, matrix_cut=step.rule.matrix_cut)
        if step is not None:
            source, result = self._intern(step.source), self._intern(step.result)
            self.rebuild()
            if self.find(source) != self.find(a) or self.find(result) != self.find(b):
                raise ValueError("rewrite endpoints must belong to the supplied classes")
            a, b = source, result
        self._join(a, b, (step,) if step else ())
        self.rebuild()
        return self.find(a)

    def __getitem__(self, i: int) -> OperatorClass:
        root = self.find(i)
        paths = self._paths(root)
        steps = {self._terms[j].operator: path for j, path in paths.items()}
        return OperatorClass(root, tuple(steps), steps, frozenset(self._evidence[root]))

    def equivalents(
        self, op: Operator, *, defer_rewrites: bool = False
    ) -> tuple[tuple[Operator, tuple[RewriteStep, ...]], ...]:
        """Enumerate representations from this expression, including lazy constructor lifts."""
        i = self._intern(op)
        self.rebuild()
        self._drain()
        while self.complete:
            size = len(self._terms), len(self._members)
            self._lift(i, set(), defer_rewrites)
            if (len(self._terms), len(self._members)) == size:
                break
        paths = self._paths(i, compact=defer_rewrites)
        return tuple((op if j == i else self._terms[j].operator, path) for j, path in paths.items())

    def properties(self, op: Operator) -> frozenset[Property]:
        return frozenset(self._evidence[self.add(op)])

    def declines(self, operand: Operand) -> tuple[tuple[Rule, str], ...]:
        """Saturation refusals for an operand, even if no reduction uses it."""
        return tuple(self._declines.get(operand, ()))

    def handles(self, op: Operator, rule: Rule, *, defer_rewrites: bool = False) -> bool:
        """Whether saturation already explored this entire structural rewrite."""
        key = self._intern(op), rule
        return key in self._structural and not (defer_rewrites and key in self._directed)

    def property_source(self, op: Operator, prop: Property) -> Operator:
        """An equivalent expression supporting the requested class property."""
        i = self._intern(op)
        if prop in self._terms[i].properties:
            return op
        self.rebuild()
        for j in self._members[self.find(i)]:
            if prop in self._terms[j].properties:
                return self._terms[j].operator
        return self._terms[self._evidence[self.find(i)][prop].term].operator

    def property_evidence(self, op: Operator, prop: Property):
        """Return rewrite steps and intrinsic premises justifying a class property."""
        i = self._intern(op)
        self.rebuild()
        if prop in self._terms[i].properties:
            return (), ((op, prop),)
        steps = []
        premises = {}
        seen = set()

        def visit(subject, prop, proof):
            if proof is None:
                premises[subject, prop] = None
                return
            start = self._ids[subject]
            key = start, prop, id(proof)
            if key in seen:
                return
            seen.add(key)
            if start != proof.term:
                steps.extend(self._paths(start, proof.term)[proof.term])
            if proof.premises:
                for part, needed, evidence in proof.premises:
                    visit(part, needed, evidence)
            else:
                premises[self._terms[proof.term].operator, prop] = None

        visit(op, prop, self._evidence[self.find(i)][prop])
        return tuple(steps), tuple(premises)

    def _lift_members(self, i, defer_rewrites):
        members = self._members[self.find(i)]
        if not defer_rewrites or len(members) == 1:
            return members
        # Directed algorithms remain available at their own goals. Propagate
        # structural equalities first so repeated subexpressions keep a shared
        # strategy when the planner expands their parents.
        seen = {i: None}
        pending = [i]
        while pending:
            for j, _ in self._lift_edges[pending.pop()]:
                if j not in seen:
                    seen[j] = None
                    pending.append(j)
        if len(seen) < len(members):
            self.deferred_rewrites = True
        return seen

    def _lift(self, i, active, defer_rewrites):
        root = self.find(i)
        if any(root == self.find(k) for k in active) or not self.complete:
            return
        active.add(root)
        templates = {}
        for j in self._lift_members(i, defer_rewrites):
            templates.setdefault(self._node_keys[j], j)

        for j in templates.values():
            term = self._terms[j]
            if not term.children:
                continue
            op = term.operator
            if (
                j not in self._lifted
                and (source := op.inverse_source) is not None
                and (factors := source.composition) is not None
                and all(int(m) == int(n) for m, n in (p.shape for p in factors))
            ):
                # Link a raw inverse to the distributed inverse before lifting
                # its parents. Cancellation can otherwise keep reinstalling a
                # product whose recursive class appears only after distribution.
                if self._lift_one(j, term.children) is None:
                    break
                self._lifted[j] = {term.children: True}

            def choices(child):
                self._lift(child, active, defer_rewrites)
                child_root = self.find(child)
                ancestors = {self.find(k) for k in active}
                if child_root in ancestors:
                    return (child,)
                op = self._terms[child].operator
                representatives = {}
                for k in self._lift_members(child, defer_rewrites):
                    if k == child or self._terms[k].operator.dtype != op.dtype:
                        continue
                    if self._contains_class(k, ancestors | {child_root}):
                        continue
                    # Keep the first concrete witness even when it has the
                    # original enode. A later lift may obscure its inner form.
                    # Inverse reductions inspect the factors of individual sum
                    # terms (Woodbury and matrix pencils). Congruent sum nodes
                    # can expose different stored factorizations to those rules.
                    key = self._node_keys[k]
                    if term.operator.inverse_source is not None and op.weighted_terms is not None:
                        key = (key, tuple(self._terms[c].head for c in self._terms[k].children))
                    representatives.setdefault(key, k)
                return child, *representatives.values()

            options = tuple(choices(child) for child in term.children)
            if not self.complete:
                break
            if options == self._lift_versions.get(j):
                continue
            self._lift_versions[j] = options
            seen = self._lifted.setdefault(j, {term.children: True})
            seen.update(
                (self._terms[k].children, True)
                for k in self._nodes.get(self._node_keys[j], ())
                if self._terms[k].head == term.head
            )
            # Walk the slots in order to produce a canonical representation and
            # intermediate witnesses in linear work rather than a Cartesian product.
            selected = list(term.children)
            for slot, alternatives in enumerate(options):
                for alternative in alternatives[1:]:
                    children = (*selected[:slot], alternative, *selected[slot + 1 :])
                    if children not in seen and self.complete:
                        valid = self._lift_one(j, children)
                        if valid is not None:
                            seen[children] = valid
                    if seen.get(children):
                        selected[slot] = alternative
                    if not self.complete:
                        break
                if not self.complete:
                    break
            if (
                self.complete
                and self._rewrites
                and self._rewrites.saturation_rules_for(type(term.operator))
            ):
                for children in product(*options):
                    if children not in seen:
                        valid = self._lift_one(j, children)
                        if valid is not None:
                            seen[children] = valid
                        if not self.complete:
                            break
            if not self.complete:
                self._lift_versions.pop(j)
                break
        active.remove(root)

    def _lift_one(self, i, children):
        if not self._remaining:
            self._lift_exhausted = True
            self.complete = False
            return None
        self._remaining -= 1
        term = self._terms[i]
        constructed = self._construct(term, children)
        if constructed is None:
            return False
        replacement, collection = constructed
        other = self._intern(replacement)
        self.rebuild()
        if self.find(other) != self.find(i):
            steps = tuple(
                step
                for a, b in zip(term.children, children, strict=True)
                if a != b
                for step in self._paths(a, b)[b]
            )
            self._join(i, other, (*steps, *collection))
            self.rebuild()
        self._drain()
        return True

    def _contains_class(self, i, classes):
        pending = list(self._terms[i].children)
        seen = set()
        while pending:
            j = pending.pop()
            if self.find(j) in classes:
                return True
            if j not in seen:
                seen.add(j)
                pending.extend(self._terms[j].children)
        return False

    def _construct(self, term, children):
        if term.operator.mapped_blocks is not None:
            stack = self._construct_stack(term.operator, self._terms[children[0]].operator)
            return (stack, ()) if stack is not None else None
        candidates = tuple(self._terms[j].operator for j in children)
        opaque = term.opaque or any(self._terms[j].opaque for j in children)
        available = {id(a): a for op in (term.operator, *candidates) for a in array_leaves(op)}
        inputs = tuple(a for a in available.values() if isinstance(a, Value))
        try:
            if len(inputs) != len(available):
                # Preflight concrete constructors on placeholders as well. A
                # canonical constructor can otherwise dispatch an eager kernel.
                placeholders = {
                    key: array if isinstance(array, Value) else Value(array.shape, array.dtype)
                    for key, array in available.items()
                }
                symbolic = map_leaves(term.operator, lambda _, a: placeholders[id(a)])
                replacements = iter(
                    map_leaves(candidate, lambda _, a: placeholders[id(a)])
                    for candidate in candidates
                )
                with Builder(
                    tuple(placeholders.values()), default_dtype=by_name(self.backend).default_dtype
                ) as trial:
                    self._canonical_constructor(
                        symbolic.with_operands(replacements), term, opaque=opaque
                    )
                if trial.body or trial.holes:
                    return None

            # Structured fields can require a particular representation.
            with Builder(inputs, default_dtype=by_name(self.backend).default_dtype) as trace:
                raw = term.operator.with_operands(candidates)
                other = self._canonical_constructor(raw, term, opaque=opaque)
                same_type = (other.shape, other.dtype) == (term.operator.shape, term.operator.dtype)
        except (TypeError, Unsupported, ValueError):
            return None
        if (
            not trace.body
            and not trace.holes
            and same_type
            and all(id(a) in available for a in array_leaves(other))
        ):
            collection = ()
            if raw.weighted_terms is not None and other is not raw and term.weights is not None:
                collection = (RewriteStep(collect_literal_sum, None, None, raw, other),)
            return other, collection
        return None

    @staticmethod
    def _canonical_constructor(op, term, *, opaque):
        if (
            op.weighted_terms is not None
            and term.weights is not None
            and not opaque
            and not any(term.symbols)
        ):
            result = coalesced_sum(op, term.weights)
        else:
            result = op.canonical()
            if result is op:
                return op
        return assume(result, *op.properties) if op.properties else result

    def _construct_stack(self, stack, block):
        originals = {id(self._slice(array)): array for array in stack.arrays()}
        try:
            template = map_leaves(block, lambda _, array: originals[id(array)])
            lifted = replace(stack, block=template, orientation="plain")
            if (lifted.shape, lifted.dtype) == (stack.shape, stack.dtype):
                return lifted
        except (KeyError, TypeError, Unsupported, ValueError):
            pass
        return None

    def _rewrite_inputs(self, op):
        # Trace even concrete input on placeholders. Instructions and status checks
        # can only be used in a directed candidate trace.
        arrays = array_leaves(op)
        if all(isinstance(a, Value) for a in arrays):
            return op, arrays, {id(a): a for a in arrays}
        layout, storage = separate_storage(op, backend=self.backend)
        values = tuple(v if isinstance(v, Value) else Value(v.shape, v.dtype) for v in storage)
        bound = {id(v): a for v, a in zip(values, storage, strict=True)}
        bound.update((id(a), a) for a in storage)
        return bind_inputs(layout, values), values, bound

    def _applications(self, op: Operator, rule: Rule, inputs) -> Iterator[RewriteStep | None]:
        subject, values, bound = inputs

        def unbind(node):
            if subject is op:
                for array in array_leaves(node):
                    bound[id(array)]
                return node
            return map_leaves(node, lambda _, v: bound[id(v)])

        trace = Builder(
            values,
            default_dtype=by_name(self.backend).default_dtype,
            properties=lambda a: infer(a, self.rules, memo=self._memo),
        )
        with trace:
            if not rule.matches(subject, budget=self._remaining):
                return
            choices = iter(rule.choices(subject) if rule.choices else ((None, None),))
        for index, (label, choice) in enumerate(_traced(choices, trace)):
            if rule.choices:
                yield None
            try:
                args = {"choice": choice} if label else {}
                with trace:
                    applies = not rule.equivalent_when or rule.equivalent_when(subject, **args)
                    results = iter(rule.invoke(subject, **args)) if applies else iter(())
                if not applies:
                    yield None
                else:
                    for other in _traced(results, trace):
                        with trace:
                            if trace.body or trace.holes:
                                if rule.kind == "equivalence":
                                    raise ValueError(
                                        f"{rule.name} must yield structural equalities"
                                    )
                                step = None
                            else:
                                try:
                                    result = unbind(other)
                                    named = None
                                    if label:
                                        part = unbind(label[1])
                                        named = (
                                            label[0],
                                            Operand(*separate_storage(part, backend=self.backend)),
                                        )
                                except KeyError as exc:
                                    raise ValueError(
                                        f"{rule.name} introduced storage outside its operand"
                                    ) from exc
                                step = RewriteStep(rule, named, choice, op, result, index)
                        yield step
            except Declined as exc:
                key = Operand(*separate_storage(op, backend=self.backend))
                self._declines.setdefault(key, []).append((rule, exc.reason))
                # A labelled application has already charged its attempt above.
                if label is None:
                    yield None

    def _work(self):
        while self._pending:
            i, _ = self._pending.popitem(last=False)
            try:
                yield from self._rewrite_term(i)
            except Exception:
                # Failed generators cannot resume. Revisit just the unfinished
                # rules on this term before continuing with the other terms.
                self._pending[i] = None
                self._pending.move_to_end(i, last=False)
                raise

    def _rewrite_term(self, i):
        op = self._terms[i].operator
        inputs = None
        for rule in self._rewrites.saturation_rules_for(type(op)):
            if self._limits is not None and not self._limits.admits(rule):
                # Never union through a refused rule: it would hide permitted paths.
                continue
            needed = (rule.when,) if isinstance(rule.when, Property) else rule.when
            if (i, rule) in self._tried or not all(
                prop in self._evidence[self.find(i)] for prop in needed
            ):
                continue
            while self._remaining == 0:
                yield
            structural = rule.choices is None
            if inputs is None:
                inputs = self._rewrite_inputs(op)
            results = self._applications(op, rule, inputs)
            end = object()
            result = next(results, end)
            while result is not end:
                self._remaining -= 1
                if result is None:
                    structural = False
                else:
                    other = self._added(result.result)
                    if rule.kind == "rewrite":
                        self._directed.add((i, rule))
                    self._union(i, other, result)
                while self._remaining == 0:
                    yield
                result = next(results, end)
            self._tried.add((i, rule))
            if structural:
                self._structural.add((i, rule))

    def _drain(self):
        if self._rewrites is None:
            return
        if self._running is None:
            self._running = self._work()
        end = object()
        token = active_meter.set(self._incidence)
        try:
            saturated = next(self._running, end) is end
        except Exception:
            self._running = None
            self.complete = False
            raise
        finally:
            active_meter.reset(token)
        self.complete = saturated and not self._lift_exhausted
        if saturated:
            self._running = None

    def saturate(self, rules: Rules, limits: Limits) -> None:
        """Start or continue saturation, sharing the budget with subsequent lookups.

        Limits that refuse a rule behind an existing union rebuild the graph from
        the callers' operators first. Class ids from before a rebuild are stale.
        """
        if any(
            not limits.admits(step.rule)
            for edges in self._edges
            for _, path in edges
            for step in path
        ):
            self._rebuild(limits)
        if self._rewrites != rules or (
            self._limits is not None and self._limits.stability != limits.stability
        ):
            self._running = None
            self._tried.clear()
            self._declines.clear()
            self._structural.clear()
            self._directed.clear()
            self._pending.update(dict.fromkeys(range(len(self._terms))))
            self._remaining = limits.search_budget
            self._incidence = Meter(limits.search_budget)
            self._budget = limits.search_budget
            self._rewrites = rules
            self._limits = limits
            self._lift_exhausted = False
        elif self._budget != limits.search_budget:
            if limits.search_budget > self._budget:
                self._lift_exhausted = False
            self._incidence.remaining = max(
                0, self._incidence.remaining + limits.search_budget - self._budget
            )
            self._remaining = max(0, self._remaining + limits.search_budget - self._budget)
            self._budget = limits.search_budget

        if rules != self.rules:
            # Retain facts that earlier equalities depended on.
            retained = tuple(f for f in self.rules.of_kind("fact") if f not in rules.rules)
            self.rules = rules.extend(*retained) if retained else rules
            for i, term in enumerate(self._terms):
                props = infer(term.operator, self.rules, memo=self._memo)
                self._terms[i] = replace(term, properties=props)
                evidence = self._evidence[self.find(i)]
                for prop in props:
                    if prop not in evidence or evidence[prop].premises:
                        evidence[prop] = _Evidence(i)
            self._facts.update(dict.fromkeys(range(len(self._terms))))
        self.rebuild()
        self._drain()

    def _rebuild(self, limits: Limits) -> None:
        """Forget every equality, keeping only the callers' operators and unions.

        A union-find cannot split a class, so a refused rule's union would keep
        shadowing permitted proof paths, and the properties it carried would
        satisfy later premises. Saturation rederives every rule's equality,
        rechecking each premise under the new limits.
        """
        if self._running is not None:
            raise RuntimeError("Cannot change the stability tier of a suspended saturation")
        fresh = type(self)(self.rules, backend=self.backend)
        for op in self._seeds:
            fresh.add(op)
        for left, right, step in self._unions:
            if step is None or limits.admits(step.rule):
                fresh.union(fresh._added(left), fresh._added(right), step)
        vars(self).clear()
        vars(self).update(vars(fresh))


class EGraph(OperatorEGraph):
    """Strict union for public clients. Legacy manual assumptions use OperatorEGraph."""

    def union(self, a, b, step=None):
        if step is None:
            left, right = self._terms[a].operator, self._terms[b].operator
            _check_equivalence(left, right)
            _check_equivalence(right, left)

            # An unproved union cannot exchange inverse domains, even
            # when both expressions have the very same storage.
            def domains(op):
                return tuple(part for part in operators_in(op) if part.requires_domain_check)

            x, y = domains(left), domains(right)
            if not all(
                any(same(p, q) for q in other) for terms, other in ((x, y), (y, x)) for p in terms
            ):
                raise ValueError("An equivalence must preserve the inverse domain")
        return super().union(a, b, step)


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
