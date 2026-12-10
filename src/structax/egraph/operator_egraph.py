"""Congruence closure for storage-backed operator expressions and their rewrite proofs."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from sys import float_info

from ..algebra import TensorNetwork
from ..algebra.canonical import incidence_order
from ..backends import backend_of
from ..errors import Unsupported
from ..fields import (
    Structured,
    array_leaves,
    dataclass_fields,
    literal_key,
    map_container,
    map_leaves,
)
from ..ir import Builder, Value
from ..ir.layout import Operand, bind_inputs, separate_storage
from ..limits import Limits
from ..operators import (
    BlockDiagonal,
    Dense,
    Guarded,
    Inverse,
    Kronecker,
    MappedDirectSum,
    Operator,
    Product,
    Pseudoinverse,
    Sum,
    Zero,
    block_diag,
    inv,
    kron,
    multi_dot,
    operators_in,
    pinv,
    same,
)
from ..operators.base import canonical_sum
from ..properties import Property, assume
from ..rules import Rule, Rules, core_rules, infer, network_rewrite
from ..rules.core import RewriteStep
from ..rules.facts import stack_facts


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
    size: int
    generators: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _Evidence:
    term: int
    premises: tuple[tuple[Structured, Property, _Evidence | None], ...] = ()


def _fields_key(node, key):
    return type(node), tuple(
        literal_key(value) if field.metadata.get("static") else key(value)
        for field in dataclass_fields(type(node))
        for value in (getattr(node, field.name),)
    )


def _reverse(steps):
    return tuple(step.reverse() for step in reversed(steps))


def _finite_weights(weights):
    if any(w == 0 for w in weights):
        return None  # Explicit signed zeros retain their evaluation semantics.
    try:
        return tuple((Fraction(w.real), Fraction(w.imag)) for w in weights)
    except (OverflowError, ValueError):
        return None


def _multiply_weight(left, right):
    ar, ai = left
    br, bi = right
    return ar * br - ai * bi, ar * bi + ai * br


def _checks_inverse_domain(operator):
    return any(isinstance(part, (Inverse, Pseudoinverse)) for part in operators_in(operator))


def _literal_weight(weight, types):
    real, imag = weight
    if any(abs(part) > float_info.max for part in weight):
        return None
    try:
        if complex in types:
            value = complex(real, imag)
        elif float in types:
            value = float(real)
        else:
            value = int(real)
    except OverflowError:
        return None
    if not any(weight) or _finite_weights((value,)) == (weight,):
        return value
    return None


def _coalesced_sum(op, weights):
    """Construct a simplified sum only if every resulting coefficient is representable."""
    combined = []

    def add(part, kinds, weight):
        if (
            type(part) is Sum
            and not part.properties
            and all(type(w) in (int, float, complex) for w in part.weights)
        ):
            inner = _finite_weights(part.weights)
            if inner is not None:
                scaled = tuple(
                    (nested, kinds | {type(literal)}, _multiply_weight(weight, exact))
                    for nested, literal, exact in zip(part.terms, part.weights, inner, strict=True)
                )
                if all(
                    _literal_weight(w, nested_kinds) is not None for _, nested_kinds, w in scaled
                ):
                    for nested, nested_kinds, inner_weight in scaled:
                        add(nested, nested_kinds, inner_weight)
                    return
                if len(part.terms) == 1 and type(part.terms[0]) is Product:
                    # Retain both literal weights while exposing the product to
                    # thin-update rules. The first factor carries the inner scale.
                    factor = part.terms[0]
                    left, *right = factor.factors
                    scaled_left = Sum(part.weights, (left,))
                    part = replace(factor, factors=(scaled_left, *right))
        real, imag = weight
        for i, (previous, previous_types, (r, j)) in enumerate(combined):
            if same(previous, part):
                combined[i] = previous, previous_types | kinds, (r + real, j + imag)
                break
        else:
            combined.append((part, kinds, weight))

    for part, literal, weight in zip(op.terms, op.weights, weights, strict=True):
        add(part, {type(literal)}, weight)
    if len(combined) == len(op.terms) and all(
        term is group[0] and weight == group[2]
        for term, weight, group in zip(op.terms, weights, combined, strict=True)
    ):
        return op
    parts, coefficients = [], []
    for part, types, weight in combined:
        if not any(weight):
            if _checks_inverse_domain(part):
                return op
            continue
        coefficient = _literal_weight(weight, types)
        if coefficient is None:
            return op
        parts.append(part)
        coefficients.append(coefficient)
    try:
        return canonical_sum(tuple(coefficients), tuple(parts), shape=op.shape, dtype=op.dtype)
    except OverflowError:
        return op


@network_rewrite(
    statement="Distribute finite scalar weights and collect like terms in a weighted sum.",
    proof="add_smul",
    where=lambda a: not any(part._stored_statuses for part in operators_in(a)),
)
def collect_literal_sum(a: Sum):
    if all(type(w) in (int, float, complex) for w in a.weights):
        weights = _finite_weights(a.weights)
        if weights is not None and (result := _coalesced_sum(a, weights)) is not a:
            yield assume(result, *a.properties) if a.properties else result


class OperatorEGraph:
    """Hash-consed constructor applications over e-classes, with concrete proof witnesses."""

    def __init__(self, rules: Rules = core_rules, *, backend: str | None = None):
        self.rules = rules
        self.backend = backend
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
        self._pending: OrderedDict[int, None] = OrderedDict()
        self._tried: set[tuple[int, Rule]] = set()
        self._structural: set[tuple[int, Rule]] = set()
        self._directed: set[tuple[int, Rule]] = set()
        self._remaining = Limits().search_budget
        self._running: Iterator | None = None
        self._lift_exhausted = False
        self.deferred_choices = False
        self._lifted: dict[int, dict[tuple[int, ...], bool]] = {}
        self._lift_versions: dict[int, tuple] = {}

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

        def key(value):
            if isinstance(value, Operator):
                children.append(self._intern(value))
                return Operator
            if isinstance(value, Structured):
                return _fields_key(value, key)
            if isinstance(value, (list, tuple)):
                return type(value), tuple(map(key, value))
            if isinstance(value, Mapping):
                return type(value), tuple((literal_key(k), key(v)) for k, v in value.items())
            if hasattr(value, "shape") and hasattr(value, "dtype"):
                return type(value), id(value)
            return literal_key(value)

        if isinstance(op, MappedDirectSum):
            # The template's arrays have a batch axis. Give each slice its own
            # stable structural input so it can participate in ordinary congruence.
            layout, arrays = separate_storage(op, backend=self.backend or backend_of().name)
            head = type(op), layout, tuple(map(id, arrays))
            children.append(self._intern(op.bind_block(tuple(map(self._slice, op.arrays())))))
        else:
            head = _fields_key(op, key)
        parts = tuple(children)
        exact = head, parts
        i = self._exact.get(exact)
        if i is None:
            generators = []
            if isinstance(op, TensorNetwork):
                children = iter(parts)
                for position, node in enumerate(op._generators):
                    if isinstance(node.value, Operator):
                        generators.append((position, next(children)))
                    elif (
                        len(node.value.shape) == 2
                        and getattr(node.value.dtype, "kind", None) != "b"
                    ):
                        # A plain matrix stored as a tensor has the same generator
                        # as a Dense wrapper around that exact storage.
                        generators.append((position, self._intern(Dense(node.value))))
            i = len(self._terms)
            props = infer(op, self.rules, memo=self._memo)
            literals = type(op) is Sum and all(type(w) in (int, float, complex) for w in op.weights)
            weights = _finite_weights(op.weights) if literals else None
            opaque = (
                bool(op._stored_statuses)
                or literals
                and weights is None
                or any(self._terms[j].opaque for j in parts)
            )
            size = 1 + sum(self._terms[j].size for j in parts)
            self._terms.append(
                _Term(op, head, parts, props, weights, opaque, size, tuple(generators))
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
        if isinstance(op, MappedDirectSum):
            key = type(op), op.num_blocks, op.shape, op.dtype, op.properties
            return (key, tuple(map(self.find, term.children))), term.children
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
        for j, node in enumerate(op._generators):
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
        weights = {}
        steps = []
        reads = {}
        active = {self.find(i)}
        zero = Fraction(0), Fraction(0)

        def expand(j, scale):
            term = self._terms[j]
            for weight, child in zip(term.weights, term.children, strict=True):
                visit(child, _multiply_weight(scale, weight))

        def visit(j, weight):
            if weight == zero:
                return
            root = self.find(j)
            reads[root] = None
            witness = self._sum_witness.get(root)
            if witness is not None and root not in active:
                if proof and j != witness:
                    steps.extend(self._paths(j, witness)[witness])
                active.add(root)
                expand(witness, weight)
                active.remove(root)
            elif root not in self._zeros:
                if proof and j != root:
                    steps.extend(self._paths(j, root)[root])
                wr, wi = weights.get(root, zero)
                weights[root] = wr + weight[0], wi + weight[1]
            elif proof and j != self._zeros[root]:
                zero_witness = self._zeros[root]
                steps.extend(self._paths(j, zero_witness)[zero_witness])

        term = self._terms[i]
        op = term.operator
        if term.weights is not None:
            expand(i, (Fraction(1), Fraction(0)))
        operands = tuple(
            sorted(
                (root, w)
                for root, w in weights.items()
                if w != zero or _checks_inverse_domain(self._terms[root].operator)
            )
        )
        return (op.shape, op.dtype, op.properties, operands), tuple(steps), tuple(reads)

    def add(self, op: Operator) -> int:
        if not isinstance(op, Operator):
            raise TypeError("OperatorEGraph.add expects an Operator")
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

    def _defer_step(self, step):
        if step.rule.kind != "rewrite":
            return False
        if step.rule.choices is not None:
            return True
        source = self._ids.get(step.source)
        result = self._ids.get(step.result)
        if source is None or result is None:
            return False
        if step.backwards:
            source, result = result, source
        return self._terms[result].size > self._terms[source].size

    def _join(self, a: int, b: int, steps: tuple[RewriteStep, ...]) -> None:
        left, right = sorted((self.find(a), self.find(b)))
        if left == right:
            return
        forward, reverse = (b, steps), (a, _reverse(steps))
        self._edges[a].append(forward)
        self._edges[b].append(reverse)
        if not any(self._defer_step(step) for step in steps):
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
        if term.weights is None and type(op) is not Zero:
            return

        # Keep failure statuses, nonfinite literals, and explicit zeros in their original form.
        if term.opaque:
            return
        root = self.find(i)
        definitions = self._zeros if type(op) is Zero else self._sum_witness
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
            if not operands and term.weights is not None:
                # Keep a concrete witness for reductions that match Zero directly.
                self._intern(Zero(op.shape, op.dtype))
            elif len(operands) == 1:
                ((child, weight),) = operands
                operand = self._terms[child].operator
                if (
                    weight == (1, 0)
                    and (op.shape, op.dtype) == (operand.shape, operand.dtype)
                    and self.find(i) != child
                ):
                    _, steps, _ = self._sum_form(i, proof=True)
                    collection = RewriteStep(collect_literal_sum, None, None, op, operand)
                    self._join(i, child, (*steps, collection))

    def _analyze(self, i):
        term = self._terms[i]
        if not term.children or not (
            isinstance(term.operator, Guarded) or self.rules.facts_for(type(term.operator))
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
            if isinstance(subject, Guarded):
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
        if self._terms[a].operator.shape != self._terms[b].operator.shape:
            raise ValueError("cannot equate operators with different matrix shapes")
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
        self, op: Operator, *, defer_choices: bool = False
    ) -> tuple[tuple[Operator, tuple[RewriteStep, ...]], ...]:
        """Enumerate representations from this expression, including lazy constructor lifts."""
        i = self._intern(op)
        self.rebuild()
        self._drain()
        while self.complete:
            size = len(self._terms), len(self._members)
            self._lift(i, set(), defer_choices)
            if (len(self._terms), len(self._members)) == size:
                break
        paths = self._paths(i, compact=defer_choices)
        return tuple((op if j == i else self._terms[j].operator, path) for j, path in paths.items())

    def properties(self, op: Operator) -> frozenset[Property]:
        return frozenset(self._evidence[self.add(op)])

    def handles(self, op: Operator, rule: Rule, *, defer_choices: bool = False) -> bool:
        """Whether saturation already explored this entire structural rewrite."""
        key = self._intern(op), rule
        return key in self._structural and not (defer_choices and key in self._directed)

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

    def _lift_members(self, i, defer_choices):
        members = self._members[self.find(i)]
        if not defer_choices or len(members) == 1:
            return members
        # A named choice or a directed expansion such as block elimination is
        # available at its own goal. In a parent use the compact forms first,
        # preserving shared subexpressions across repeated child solves.
        seen = {i: None}
        pending = [i]
        while pending:
            for j, _ in self._lift_edges[pending.pop()]:
                if j not in seen:
                    seen[j] = None
                    pending.append(j)
        if len(seen) < len(members):
            self.deferred_choices = True
        return seen

    def _lift(self, i, active, defer_choices):
        root = self.find(i)
        if any(root == self.find(k) for k in active) or not self.complete:
            return
        active.add(root)
        templates = {}
        for j in self._lift_members(i, defer_choices):
            templates.setdefault(self._node_keys[j], j)

        for j in templates.values():
            term = self._terms[j]
            if not term.children:
                continue
            op = term.operator
            if (
                j not in self._lifted
                and isinstance(op, Inverse)
                and isinstance(op.operand, Product)
                and all(int(m) == int(n) for m, n in (p.shape for p in op.operand.factors))
            ):
                # Link a raw inverse to the distributed inverse before lifting
                # its parents. Cancellation can otherwise keep reinstalling a
                # product whose recursive class appears only after distribution.
                if self._lift_one(j, term.children) is None:
                    break
                self._lifted[j] = {term.children: True}

            def choices(child):
                self._lift(child, active, defer_choices)
                child_root = self.find(child)
                ancestors = {self.find(k) for k in active}
                if child_root in ancestors:
                    return (child,)
                op = self._terms[child].operator
                representatives = {}
                for k in self._lift_members(child, defer_choices):
                    if k == child or self._terms[k].operator.dtype != op.dtype:
                        continue
                    if self._contains_class(k, ancestors | {child_root}):
                        continue
                    # Keep the first concrete witness even when it has the
                    # original enode. A later lift may obscure its inner form.
                    representatives.setdefault(self._node_keys[k], k)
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
                and self._rewrites.equivalences_for(type(term.operator))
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
        if isinstance(term.operator, MappedDirectSum):
            stack = self._construct_stack(term.operator, self._terms[children[0]].operator)
            return (stack, ()) if stack is not None else None
        candidates = tuple(self._terms[j].operator for j in children)
        replacements = iter(candidates)

        def fields(node):
            changes = {}
            for field in dataclass_fields(type(node)):
                if field.metadata.get("static"):
                    continue
                value = getattr(node, field.name)
                new = substitute(value)
                if new is not value:
                    changes[field.name] = new
            return replace(node, **changes) if changes else node

        def substitute(value):
            if isinstance(value, Operator):
                return next(replacements)
            if isinstance(value, Structured):
                return fields(value)
            if isinstance(value, (tuple, list, Mapping)):
                entries = tuple(value.values()) if isinstance(value, Mapping) else value
                updated = tuple(map(substitute, entries))
                if any(a is not b for a, b in zip(entries, updated, strict=True)):
                    parts = iter(updated)
                    return map_container(value, lambda _, item: next(parts))
            return value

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
                with Builder(tuple(placeholders.values())) as trial:
                    self._canonical_constructor(fields(symbolic), term, opaque=opaque)
                if trial.body or trial.holes:
                    return None
                replacements = iter(candidates)

            # Structured fields can require a particular representation.
            with Builder(inputs) as trace:
                raw = fields(term.operator)
                other = self._canonical_constructor(raw, term, opaque=opaque)
                same_type = (other.shape, other.dtype) == (term.operator.shape, term.operator.dtype)
        except (AttributeError, TypeError, Unsupported, ValueError):
            return None
        if (
            not trace.body
            and not trace.holes
            and same_type
            and all(id(a) in available for a in array_leaves(other))
        ):
            collection = ()
            if type(raw) is Sum and other is not raw and term.weights is not None:
                collection = (RewriteStep(collect_literal_sum, None, None, raw, other),)
            return other, collection
        return None

    @staticmethod
    def _canonical_constructor(op, term, *, opaque):
        if type(op) is Product:
            result = multi_dot(op.factors)
        elif type(op) is Kronecker:
            result = kron(*op.factors)
        elif type(op) is BlockDiagonal:
            result = block_diag(*op.blocks)
        elif type(op) is Sum and term.weights is not None and not opaque:
            result = _coalesced_sum(op, term.weights)
        elif type(op) is Inverse:
            result = inv(op.operand)
        elif type(op) is Pseudoinverse:
            result = pinv(op.operand, rtol=op.rtol, rank=op.rank)
        else:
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
        layout, storage = separate_storage(op, backend=self.backend or backend_of().name)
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

        trace = Builder(values, properties=lambda a: infer(a, self.rules, memo=self._memo))
        with trace:
            if rule.where and not rule.where(subject):
                return
            choices = iter(rule.choices(subject) if rule.choices else ((None, None),))
        end = object()
        index = 0
        while True:
            with trace:
                option = next(choices, end)
            if option is end:
                return
            label, choice = option
            if rule.choices:
                yield None
            try:
                args = {"choice": choice} if label else {}
                with trace:
                    applies = not rule.equivalent_when or rule.equivalent_when(subject, **args)
                    results = iter(rule.body(subject, **args)) if applies else ()
                if not applies:
                    yield None
                else:
                    while True:
                        with trace:
                            other = next(results, end)
                            if other is end:
                                break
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
                                            Operand(
                                                *separate_storage(
                                                    part, backend=self.backend or backend_of().name
                                                )
                                            ),
                                        )
                                except KeyError as exc:
                                    raise ValueError(
                                        f"{rule.name} introduced storage outside its operand"
                                    ) from exc
                                step = RewriteStep(rule, named, choice, op, result, index)
                        yield step
            except Unsupported:
                if label is None:
                    raise
            index += 1

    def _work(self):
        while self._pending:
            i, _ = self._pending.popitem(last=False)
            op = self._terms[i].operator
            inputs = None
            for rule in self._rewrites.equivalences_for(type(op)):
                needed = (rule.when,) if isinstance(rule.when, Property) else rule.when
                if (i, rule) in self._tried or not all(
                    prop in self._evidence[self.find(i)] for prop in needed
                ):
                    continue
                while self._remaining == 0:
                    yield
                self._tried.add((i, rule))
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
                        other = self.add(result.result)
                        if self._defer_step(result):
                            self._directed.add((i, rule))
                        self.union(i, other, result)
                    while self._remaining == 0:
                        yield
                    result = next(results, end)
                if structural:
                    self._structural.add((i, rule))

    def _drain(self):
        if self._rewrites is None:
            return
        if self._running is None:
            self._running = self._work()
        end = object()
        saturated = next(self._running, end) is end
        self.complete = saturated and not self._lift_exhausted
        if saturated:
            self._running = None

    def saturate(self, rules: Rules, limits: Limits) -> None:
        """Start or continue saturation, sharing the budget with subsequent lookups."""
        if self._rewrites != rules:
            self._running = None
            self._tried.clear()
            self._structural.clear()
            self._directed.clear()
            self._pending.update(dict.fromkeys(range(len(self._terms))))
            self._remaining = limits.search_budget
            self._budget = limits.search_budget
            self._rewrites = rules
            self._lift_exhausted = False
        elif self._budget != limits.search_budget:
            if limits.search_budget > self._budget:
                self._lift_exhausted = False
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
