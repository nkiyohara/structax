"""Typed congruence closure over linear maps and their query results."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
from numbers import Number

from ..algebra import Axis, Factor, OpenHypergraph, Signature, Space, Spider
from ..algebra.spokes import Spokes
from ..algebra.topology import boundary_order, connectivity
from ..fields import array_leaves
from ..operators import operators_in
from .properties import (
    ClassFacts,
    atom_facts,
    block_facts,
    function_facts,
    inverse_facts,
    merge,
    sum_facts,
)


@dataclass(frozen=True)
class AtomNode:
    signature: Signature
    kind: str
    key: Hashable
    meta: tuple = ()

    def __post_init__(self):
        attrs = self.meta.items() if isinstance(self.meta, Mapping) else self.meta
        object.__setattr__(self, "meta", tuple(sorted(attrs)))


@dataclass(frozen=True)
class _Ports:
    ports: tuple[int, ...]


@dataclass(frozen=True)
class HypergraphNode:
    """A contraction of child maps. Incidences use each child's stored axis order.

    topology_key contains (scalar coefficient, ordered factor ports, conjugation bits).
    Weighted wires carry (storage key, conjugation bit), or None.
    """

    signature: Signature
    topology_key: tuple
    child_eclasses: tuple[int, ...]
    wire_axes: tuple[Axis, ...]
    wire_weights: tuple
    cod_ports: tuple[int, ...]
    dom_ports: tuple[int, ...]

    @property
    def scalar(self):
        return self.topology_key[0]

    @property
    def ports(self):
        return self.topology_key[1]

    @property
    def conjugated(self):
        return self.topology_key[2]

    @cached_property
    def connectivity(self):
        return connectivity(self)

    @cached_property
    def factors(self):
        return tuple(map(_Ports, self.ports))

    @cached_property
    def wires(self):
        return tuple(map(Spider, self.wire_axes))

    @cached_property
    def permutation_axes(self):
        if not self.ports and self.scalar == 1 and not any(self.wire_weights):
            return boundary_order(self.cod_ports, self.dom_ports)
        return None

    @cached_property
    def spokes(self):
        if self.scalar == 1:
            layout = Spokes.match(self.ports, self.cod_ports, self.dom_ports)
            if layout and all(i == layout.center or not w for i, w in enumerate(self.wire_weights)):
                return layout
        return None

    def cut_sides(self):
        """Only bonds separating *all* row ports from *all* column ports bound matrix rank."""
        if len(self.connectivity.components) != 1 or not self.cod_ports or not self.dom_ports:
            return
        for bond in self.connectivity.bonds:
            for left, right in (bond.sides, bond.sides[::-1]):
                wires = {w for i in left for w in self.ports[i]}
                if wires.issuperset(self.cod_ports) and wires.isdisjoint(self.dom_ports):
                    yield bond, left, right
                    break

    def chain(self, signatures):
        """Recover an ordinary matrix chain, excluding traces, weights and copy tensors."""
        if self.scalar != 1 or any(self.wire_weights) or not self.ports:
            return ()
        degrees = Counter(self.cod_ports + self.dom_ports + sum(self.ports, ()))
        if any(n != 2 for n in degrees.values()):
            return ()
        end = self.cod_ports
        order = []
        for _ in self.ports:
            for i, (s, p) in enumerate(zip(signatures, self.ports, strict=True)):
                if i in order or p[: len(s.cod)] != end:
                    continue
                order.append(i)
                end = p[len(s.cod) :]
                break
            else:
                return ()
        return tuple(order) if end == self.dom_ports else ()


@dataclass(frozen=True)
class SumNode:
    signature: Signature
    terms: tuple[tuple[Number, int], ...]


@dataclass(frozen=True)
class DirectSumNode:
    signature: Signature
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class InverseNode:
    signature: Signature
    operand: int


@dataclass(frozen=True)
class FunctionNode:
    signature: Signature
    name: str
    operand: int
    params: tuple = ()


@dataclass(frozen=True)
class FactoredNode:
    """A structured value or reusable decomposition of its operand(s).

    basis(Q,A) and fft_diag(Q,A) denote Q A Q*, kron_parts denotes the ordered
    tensor product. lu(A), cholesky(A), schur(A) store reusable decompositions.
    woodbury(D,X,C,V) represents the inverse action z - X solve(C,V z), z=solve(D,y).
    """

    signature: Signature
    form: str
    parts: tuple[int, ...]


@dataclass(frozen=True)
class QueryNode:
    kind: str
    operands: tuple[int, ...]
    method: str | None = None
    parameter: int | None = None


ENode = (
    AtomNode
    | HypergraphNode
    | SumNode
    | DirectSumNode
    | InverseNode
    | FunctionNode
    | FactoredNode
    | QueryNode
)


def children(node):
    match node:
        case AtomNode():
            return ()
        case HypergraphNode():
            return node.child_eclasses
        case SumNode():
            return tuple(i for _, i in node.terms)
        case DirectSumNode():
            return node.blocks
        case InverseNode() | FunctionNode():
            return (node.operand,)
        case FactoredNode():
            return node.parts
        case QueryNode():
            return node.operands
    raise TypeError(node)


def _check_factorization(node, sigs):
    """Check matrix cuts for forms whose parts are themselves linear maps."""
    s = node.signature
    match node.form:
        case "with_status":
            valid = len(sigs) >= 2 and s == sigs[0] and all(sig == Signature() for sig in sigs[1:])
        case "reshape":
            valid = len(sigs) == 1 and (sigs[0].cod.size, sigs[0].dom.size) == (
                s.cod.size,
                s.dom.size,
            )
        case "scale":
            valid = sigs == [Signature(), s]
        case "real" | "imag":
            valid = sigs == [s]
        case "quadratic":
            valid = len(sigs) == 2 and sigs[0] == sigs[1] and s == Signature(dom=sigs[0].dom)
        case "sample_update":
            valid = len(sigs) in (3, 4) and (
                sigs[0].dom == sigs[0].cod == s.cod == sigs[1].cod == sigs[2].dom
                and sigs[1].dom == sigs[2].cod
            )
        case "lu" | "cholesky" | "qr" | "eigh" | "schur":
            valid = sigs == [s] and (node.form == "qr" or s.dom == s.cod)
        case "basis" | "fft_diag":
            valid = (
                len(sigs) == 2
                and s.dom == s.cod == sigs[0].cod
                and sigs[0].dom == sigs[1].cod == sigs[1].dom
            )
        case "kron_parts":
            valid = (
                Space(tuple(a for sg in sigs for a in sg.dom.axes)) == s.dom
                and Space(tuple(a for sg in sigs for a in sg.cod.axes)) == s.cod
            )
        case "product":
            valid = (
                bool(sigs)
                and sigs[0].cod == s.cod
                and sigs[-1].dom == s.dom
                and all(a.dom == b.cod for a, b in zip(sigs, sigs[1:]))
            )
        case "solve_columns":
            valid = len(sigs) == 2 and s == sigs[1] and s.cod == sigs[0].cod == sigs[0].dom
        case "capacitance":
            valid = (
                len(sigs) == 2
                and s.cod == s.dom == sigs[0].cod == sigs[1].dom
                and sigs[0].dom == sigs[1].cod
            )
        case "woodbury":
            valid = (
                len(sigs) == 4
                and sigs[0] == s
                and s.dom == s.cod == sigs[1].cod == sigs[3].dom
                and sigs[1].dom == sigs[2].dom == sigs[2].cod == sigs[3].cod
            )
        case _:
            return
    if not valid:
        raise ValueError(f"incompatible {node.form} factor signatures")


@dataclass
class EClass:
    id: int
    signature: Signature
    nodes: set[ENode]
    facts: ClassFacts = field(default_factory=ClassFacts)


@dataclass(frozen=True)
class _Slot:
    """A shape-only generator for algebra's incidence canonizer."""

    key: Hashable
    shape: tuple[int, ...]


class NodeLimit(Exception):
    """Saturation reached its hard allocation cap."""


class EGraph:
    """Hash-consed terms with typed unions and explicit batched congruence repair.

    Call rebuild after a batch of unions. Saturation and extraction rebuild on entry.
    """

    def __init__(self, *, storage_key=id):
        self.storage_key = storage_key
        self.classes: dict[int, EClass] = {}
        self._parent: list[int] = []
        self._intern: dict[ENode, int] = {}
        self.storage = {}
        self._slots = {}
        self._layouts = {}
        self.node_limit = None
        self.revision = 0

    def find(self, i):
        if not 0 <= i < len(self._parent):
            raise KeyError(i)
        while i != self._parent[i]:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def __getitem__(self, i):
        return self.classes[self.find(i)]

    @property
    def node_count(self):
        return len(self._intern)

    def _layout(self, node):
        """Canonize incidence independently of the original generators' colors.

        Slot identity breaks exact automorphism ties in the algebra canonizer.
        A union substitutes the representative's slot before relabeling.
        """
        if node in self._layouts:
            return self._layouts[node]

        def slot(key, shape):
            return self._slots.setdefault((key, shape), _Slot(key, shape))

        factors = []
        for i, p, conj in zip(node.child_eclasses, node.ports, node.conjugated, strict=True):
            sig = self[i].signature
            factors.append(Factor(slot(i, sig.cod.shape + sig.dom.shape), sig, p, conjugated=conj))
        wires = tuple(
            Spider(a) if w is None else Spider(a, slot(w[0], (a.size,)), w[1])
            for a, w in zip(node.wire_axes, node.wire_weights, strict=True)
        )
        h = OpenHypergraph(tuple(factors), wires, node.cod_ports, node.dom_ports, node.scalar)
        result = _network_node(h, tuple(f.value.key for f in h.factors), lambda w: w.key)
        self._layouts[node] = self._layouts[result] = result
        return result

    def _canonical(self, node, ids=None):
        if ids is None:
            ids = tuple(map(self.find, children(node)))
        match node:
            case SumNode():
                terms = defaultdict(int)
                for (weight, _), i in zip(node.terms, ids, strict=True):
                    terms[i] += weight
                return replace(node, terms=tuple((w, i) for i, w in sorted(terms.items()) if w))
            case HypergraphNode():
                return self._layout(replace(node, child_eclasses=ids))
            case InverseNode() | FunctionNode():
                return replace(node, operand=ids[0])
            case DirectSumNode():
                return replace(node, blocks=ids)
            case FactoredNode():
                return replace(node, parts=ids)
            case QueryNode():
                return replace(node, operands=ids)
        return node

    def _linear_forms(self):
        """Expand acyclic sum witnesses, treating recursive definitions as atoms."""
        result, pending, cyclic = {}, [], set()

        def expand(i):
            if i in result:
                return result[i]
            if i in pending:
                cyclic.update(pending[pending.index(i) :])
                return ((1, i),)
            sums = [s for s in self[i].nodes if isinstance(s, SumNode)]
            if not sums:
                result[i] = ((1, i),)
            else:
                pending.append(i)
                terms = defaultdict(int)
                for w, j in min(sums, key=repr).terms:
                    for v, k in expand(self.find(j)):
                        terms[k] += w * v
                pending.pop()
                result[i] = (
                    ((1, i),)
                    if i in cyclic
                    else tuple((w, j) for j, w in sorted(terms.items()) if w)
                )
            return result[i]

        return expand

    def _flatten(self, node, expand):
        return replace(
            node, terms=tuple((w * v, k) for w, i in node.terms for v, k in expand(self.find(i)))
        )

    def _signature(self, node):
        sigs = [self[i].signature for i in children(node)]
        match node:
            case AtomNode():
                s = node.signature
                facts = atom_facts(s, node.kind, node.meta)
                if (facts.hermitian or facts.symmetric or facts.identity) and s.cod != s.dom:
                    raise ValueError("self-adjoint or identity atom requires an endomorphism")
                if facts.unitary and s.cod.size != s.dom.size:
                    raise ValueError("unitary atom requires equal dimensions")
                if facts.isometry and s.cod.size < s.dom.size:
                    raise ValueError("an isometry needs at least as many rows as columns")
            case QueryNode(kind=k):
                if not sigs or (k not in ("apply", "solve", "sample") and len(sigs) != 1):
                    raise ValueError(f"invalid number of operands for {k}")
                op = sigs[0]
                if k in ("apply", "solve"):
                    if len(sigs) != 2 or sigs[1].cod != (op.dom if k == "apply" else op.cod):
                        raise ValueError(f"{k} requires a matching right-hand side")
                    if k == "solve" and op.dom != op.cod:
                        raise ValueError("solve requires an endomorphism")
                    return Signature(sigs[1].dom, op.cod if k == "apply" else op.dom)
                if k == "contract":
                    return op
                if k == "sample":
                    if len(sigs) > 2 or op.dom != op.cod:
                        raise ValueError("sample requires a square covariance and an optional key")
                    return Signature(
                        Space((Axis(node.parameter),)) if node.parameter is not None else Space(),
                        op.cod,
                    )
                if k == "offset_diagonal":
                    offset = node.parameter
                    length = min(op.cod.size - max(0, -offset), op.dom.size - max(0, offset))
                    return Signature(cod=Space((Axis(max(length, 0)),)))
                if op.dom != op.cod:
                    raise ValueError(f"{k} requires an endomorphism")
                if k in ("trace", "logdet"):
                    return Signature()
                if k == "slogdet":
                    return Signature(cod=Space((Axis(2),)))
                if k in ("eigvals", "diagonal"):
                    return Signature(cod=op.cod)
                raise ValueError(f"unknown query {k}")
            case SumNode():
                if any(not isinstance(w, Number) for w, _ in node.terms):
                    raise TypeError("sum coefficients must be numeric")
                if any(s != node.signature for s in sigs):
                    raise ValueError("sum signatures differ")
            case InverseNode() | FunctionNode():
                if sigs[0] != node.signature or sigs[0].dom != sigs[0].cod:
                    raise ValueError("matrix functions and inverses require an endomorphism")
            case FactoredNode():
                _check_factorization(node, sigs)
            case DirectSumNode():
                if (sum(s.cod.size for s in sigs), sum(s.dom.size for s in sigs)) != (
                    node.signature.cod.size,
                    node.signature.dom.size,
                ):
                    raise ValueError("direct sum dimensions differ")
            case HypergraphNode():
                if (
                    len(node.ports) != len(sigs)
                    or len(node.conjugated) != len(sigs)
                    or len(node.wire_weights) != len(node.wire_axes)
                ):
                    raise ValueError("incidence table arity mismatch")
                for sig, ports in zip(
                    (*sigs, node.signature),
                    (*node.ports, node.cod_ports + node.dom_ports),
                    strict=True,
                ):
                    if (
                        any(w < 0 or w >= len(node.wire_axes) for w in ports)
                        or tuple(node.wire_axes[w] for w in ports) != sig.axes
                    ):
                        raise ValueError("incidence type mismatch")
        return node.signature

    def add(self, node: ENode):
        signature = self._signature(node)
        # Hoist mandatory evidence before value canonicalization can remove a child.
        # This applies equally to directly constructed e-graph expressions and rewrites.
        inputs = []
        statuses = set()
        for i in children(node):
            wrapped = next(
                (
                    n
                    for n in self[i].nodes
                    if isinstance(n, FactoredNode) and n.form == "with_status"
                ),
                None,
            )
            inputs.append(i if wrapped is None else wrapped.parts[0])
            if wrapped is not None:
                statuses.update(wrapped.parts[1:])
        if isinstance(node, FactoredNode) and node.form == "with_status":
            root, *codes = inputs
            statuses.update(codes)
        elif statuses:
            root = self._add(self._canonical(node, tuple(inputs)), signature)
        else:
            return self._add(node, signature)
        return self._add(
            FactoredNode(signature, "with_status", (root, *sorted(statuses))), signature
        )

    def _add(self, node, signature):
        if isinstance(node, SumNode):
            node = self._flatten(node, self._linear_forms())
        node = self._canonical(node)
        if isinstance(node, SumNode) and len(node.terms) == 1 and node.terms[0][0] == 1:
            return node.terms[0][1]
        if node in self._intern:
            return self.find(self._intern[node])
        if self.node_limit is not None and self.node_count >= self.node_limit:
            raise NodeLimit
        i = len(self._parent)
        self._parent.append(i)
        self.classes[i] = EClass(i, signature, {node}, self._facts(node))
        self._intern[node] = i
        self.revision += 1
        return i

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        if a == b:
            return a
        if self[a].signature != self[b].signature:
            raise ValueError("cannot union unlike signatures")
        self[a].facts = merge(self[a].facts, self[b].facts)
        self[a].nodes.update(self[b].nodes)
        self._parent[b] = a
        del self.classes[b]
        self.revision += 1
        return a

    def rebuild(self):
        """Canonicalize child ids until collisions and upward proof propagation settle."""
        while True:
            table = {}
            collisions = []
            changed = False
            expand = self._linear_forms()
            for i in self.classes:
                expand(i)
            for i, cls in self.classes.items():
                cls.nodes = {
                    self._canonical(self._flatten(n, expand) if isinstance(n, SumNode) else n)
                    for n in cls.nodes
                }
                for n in cls.nodes:
                    if n in table:
                        collisions.append((i, table[n]))
                    table[n] = i
                    if isinstance(n, SumNode) and len(n.terms) == 1 and n.terms[0][0] == 1:
                        if self.find(n.terms[0][1]) != i:
                            collisions.append((i, n.terms[0][1]))
                    facts = merge(cls.facts, self._facts(n))
                    changed |= facts != cls.facts
                    cls.facts = facts
            self._intern = table
            for a, b in collisions:
                self.union(a, b)
            if not collisions and not changed:
                return

    def _facts(self, node):
        ids = children(node)
        fs = [self[i].facts for i in ids]
        match node:
            case AtomNode():
                return atom_facts(node.signature, node.kind, node.meta)
            case DirectSumNode():
                facts = block_facts(fs)
                if (
                    len(node.signature.cod) == len(node.signature.dom) == 1
                    and fs
                    and all(self[j].signature.cod == self[j].signature.dom for j in ids)
                ):
                    bands = [f.bandwidth for f in fs]
                    return replace(
                        facts,
                        bandwidth=tuple(map(max, zip(*bands))) if None not in bands else None,
                        diagonal_axes=frozenset({0})
                        if all(b == (0, 0) for b in bands)
                        else frozenset(),
                    )
                return facts
            case InverseNode():
                return inverse_facts(fs[0])
            case FunctionNode():
                return function_facts(node.name, fs[0])
            case SumNode():
                return sum_facts([(w, self[i].facts) for w, i in node.terms])
            case FactoredNode(form="kron_parts"):
                diagonal = set()
                offset = 0
                for i, f in zip(ids, fs, strict=True):
                    diagonal.update(offset + a for a in f.diagonal_axes)
                    offset += len(self[i].signature.cod)
                return replace(block_facts(fs, tensor=True), diagonal_axes=frozenset(diagonal))
            case FactoredNode(form="reshape"):
                # Flattened matrix properties survive a row-major change of coordinates.
                diagonal = fs[0].bandwidth == (0, 0) and node.signature.cod == node.signature.dom
                return replace(
                    fs[0],
                    diagonal_axes=frozenset(range(len(node.signature.cod)))
                    if diagonal
                    else frozenset(),
                    triangular_axis=None,
                )
            case FactoredNode(form="with_status"):
                return fs[0]
            case FactoredNode(form="checked_identity"):
                return ClassFacts(identity=True)
            case FactoredNode(form="product"):
                return _product_facts(fs)
            case FactoredNode(form="spider_normal"):
                return ClassFacts(positive_semidefinite=True)
            case FactoredNode(form="woodbury"):
                return ClassFacts(invertible=True)
            case FactoredNode(form="fourier_spectrum"):
                return atom_facts(node.signature, "diagonal", ())
            case FactoredNode(form="basis" | "fft_diag"):
                q, f = fs
                return ClassFacts(
                    hermitian=f.hermitian,
                    positive_semidefinite=f.positive_semidefinite,
                    positive_definite=q.unitary and f.positive_definite,
                    rank_bound=f.rank_bound,
                )
            case FactoredNode(form="cholesky" | "lu" | "schur" | "qr" | "eigh"):
                return fs[0]
            case HypergraphNode():
                return _network_facts(node, fs, [self[i].signature for i in ids])
        return ClassFacts()

    def bind(self, value):
        key = self.storage_key(value)
        self.storage[key] = value
        return key


def _network_facts(h, facts, signatures):
    if h.scalar == 0 or any(f.zero for f in facts):
        return ClassFacts(zero=True)
    diagonal = frozenset(i for i, (a, b) in enumerate(zip(h.cod_ports, h.dom_ports)) if a == b)
    identity = (
        not facts
        and not any(h.wire_weights)
        and h.scalar == 1
        and h.cod_ports == h.dom_ports
        and len(set(h.cod_ports)) == len(h.cod_ports)
    )
    ranks = [bond.space.size for bond, _, _ in h.cut_sides()]
    result = ClassFacts(
        diagonal_axes=diagonal,
        identity=identity,
        unitary=h.permutation_axes is not None,
        bandwidth=(0, 0)
        if diagonal and len(diagonal) == len(h.cod_ports) == len(h.dom_ports)
        else None,
        rank_bound=min(ranks, default=None),
    )
    chain = h.chain(signatures)
    if chain:
        return merge(result, facts[0] if len(chain) == 1 else _product_facts(facts))
    groups = h.connectivity.components
    if len(groups) > 1 and h.scalar == 1 and not any(h.wire_weights):
        parts = []
        for c in groups:
            rows = tuple(h.cod_ports[i] for i in c.rows)
            cols = tuple(h.dom_ports[i] for i in c.cols)
            if c.rows != c.cols:
                break
            if not c.factors and rows == cols and len(set(rows)) == len(rows):
                parts.append(ClassFacts(identity=True))
            elif len(c.factors) == 1:
                (j,) = c.factors
                if (
                    h.ports[j] != rows + cols
                    or len(signatures[j].cod) != len(rows)
                    or len(set(rows + cols)) != len(rows + cols)
                ):
                    break
                parts.append(facts[j])
            else:
                break
        else:
            return merge(result, block_facts(parts, tensor=True))
    return result


def _product_facts(facts):
    bands = [f.bandwidth for f in facts]
    return ClassFacts(
        diagonal_axes=frozenset.intersection(*(f.diagonal_axes for f in facts)),
        isometry=all(f.isometry for f in facts),
        unitary=all(f.unitary for f in facts),
        invertible=all(f.invertible for f in facts),
        zero=any(f.zero for f in facts),
        bandwidth=tuple(map(sum, zip(*bands))) if None not in bands else None,
        rank_bound=min((f.rank_bound for f in facts if f.rank_bound is not None), default=None),
    )


def add_leaf(graph, f):
    value = f.value
    kind = f.color[0][1].lower() if f.color[0][0] else "dense"
    attrs = dict.fromkeys(f.properties, True)
    sizes = [prod(a.shape) for a in array_leaves(value) if hasattr(a, "shape")]
    attrs["storage_entries"] = max(sizes, default=0)
    if kind == "selection" and value.interval is not None:
        attrs["interval"] = value.interval
        attrs["embedding"] = value.orientation in ("adjoint", "transpose")
    if kind == "banded":
        lo, hi = max(0, -min(value.offsets)), max(0, max(value.offsets))
        attrs["bandwidth"] = (hi, lo) if value.orientation in ("adjoint", "transpose") else (lo, hi)
    if kind == "triangular":
        lower = value.lower != (value.orientation in ("adjoint", "transpose"))
        attrs["triangular_axis"] = (0, "lower" if lower else "upper")
    return graph.add(AtomNode(f.signature, kind, graph.bind(value), tuple(sorted(attrs.items()))))


def _network_node(h, ids, weight_key):
    return HypergraphNode(
        h.signature,
        (
            1 if h.scalar == 0 and h._coefficients else h.scalar,
            tuple(f.ports for f in h._generators),
            tuple(f.conjugated for f in h._generators),
        ),
        ids,
        tuple(w.axis for w in h.wires),
        tuple(None if w.weight is None else (weight_key(w.weight), w.conjugated) for w in h.wires),
        h.cod_ports,
        h.dom_ports,
    )


def _with_status(graph, root, expression):
    codes = dict.fromkeys(
        graph.bind(code) for op in operators_in(expression) for code in op._stored_statuses
    )
    if not codes:
        return root
    dependencies = tuple(graph.add(AtomNode(Signature(), "status", key)) for key in codes)
    return graph.add(FactoredNode(graph[root].signature, "with_status", (root, *dependencies)))


def add_hypergraph(graph: EGraph, h: OpenHypergraph, *, lift=add_leaf):
    """Bind storage by identity. Equal shapes or colors never equate unrelated arrays."""
    root = add_network(
        graph, _network_node(h, tuple(lift(graph, f) for f in h._generators), graph.bind)
    )
    return _with_status(graph, root, h)


def add_network(graph, node):
    """Expose a boundary-aligned generator as the same value as its singleton network."""
    i = graph.add(node)
    if (
        len(node.ports) == 1
        and not node.conjugated[0]
        and node.chain([graph[node.child_eclasses[0]].signature])
        and graph[node.child_eclasses[0]].signature == node.signature
    ):
        return graph.union(i, node.child_eclasses[0])
    return i


def subnetwork(graph, h, indices, rows, cols, *, scalar=1, unweight=()):
    """Induce a typed subnetwork, exposing cut wires in the specified port order."""
    ports = tuple(h.ports[i] for i in indices)
    wires = tuple(dict.fromkeys(rows + cols + sum(ports, ())))
    labels = {w: i for i, w in enumerate(wires)}

    def relabel(p):
        return tuple(labels[w] for w in p)

    def space(p):
        return Space(tuple(h.wire_axes[w] for w in p))

    return add_network(
        graph,
        HypergraphNode(
            Signature(space(cols), space(rows)),
            (scalar, tuple(map(relabel, ports)), tuple(h.conjugated[i] for i in indices)),
            tuple(h.child_eclasses[i] for i in indices),
            tuple(h.wire_axes[w] for w in wires),
            tuple(None if w in unweight else h.wire_weights[w] for w in wires),
            relabel(rows),
            relabel(cols),
        ),
    )
