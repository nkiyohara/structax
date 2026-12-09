"""Typed congruence closure over linear maps and their query results."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto
from functools import cached_property
from math import prod
from numbers import Number

from .. import properties as props
from ..algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from ..algebra.star import StarIncidence
from ..algebra.topology import boundary_order, connectivity
from ..fields import array_leaves
from ..operators import operators_in
from .properties import (
    EClassFacts,
    block_facts,
    function_facts,
    inverse_facts,
    leaf_facts,
    merge_facts,
    sum_facts,
)


class LeafKind(StrEnum):
    IDENTITY = auto()
    ZERO = auto()
    DENSE = auto()
    DIAGONAL = auto()
    ORTHONORMAL = auto()
    TRIANGULAR = auto()
    BANDED = auto()
    CIRCULANT = auto()
    FOURIER = auto()
    FOURIER_ADJOINT = auto()
    KEY = auto()
    STATUS = auto()
    AXIS_ORDER = auto()
    SCALAR = auto()
    CIRCULANT_COLUMN = auto()
    SELECTION = auto()
    SEMISEPARABLETRIANGULAR = auto()
    OPERATOR = auto()


class Op(StrEnum):
    RESHAPE = auto()
    SCALE = auto()
    REAL = auto()
    IMAG = auto()
    PRODUCT = auto()
    KRONECKER = auto()
    PERMUTED_KRONECKER = auto()
    BASIS_CONGRUENCE = auto()
    FOURIER_DIAGONALIZATION = auto()
    FOURIER_SPECTRUM = auto()
    TUCKER = auto()
    CAPACITANCE = auto()
    WOODBURY = auto()
    SOLVE_COLUMNS = auto()
    QUADRATIC_FORM = auto()
    SAMPLE_UPDATE = auto()
    CHECKED_IDENTITY = auto()
    INVERSE_DIAGONAL = auto()
    EIGENVALUE_PRODUCTS = auto()
    KRONECKER_LOGDET = auto()
    KRONECKER_SLOGDET = auto()
    LOGDET_LEMMA = auto()
    SLOGDET_LEMMA = auto()
    WIRE_NORMAL = auto()
    WIRE_NORM = auto()
    WIRE_TRACE = auto()
    WIRE_VARIANCE = auto()
    WITH_STATUS = auto()


class Factorization(StrEnum):
    LU = auto()
    CHOLESKY = auto()
    QR = auto()
    EIGH = auto()
    SCHUR = auto()
    SYLVESTER_SCHUR = auto()
    SHIFTED_KRONECKER_SCHUR = auto()


class QueryKind(StrEnum):
    APPLY = auto()
    SOLVE = auto()
    CONTRACT = auto()
    SAMPLE = auto()
    SLOGDET = auto()
    LOGDET = auto()
    LOGABSDET = auto()
    TRACE = auto()
    DIAGONAL = auto()
    OFFSET_DIAGONAL = auto()
    DENSE_ENTRIES = auto()
    EIGENVALUES = auto()
    SINGULAR_VALUES = auto()
    FROBENIUS_NORM = auto()


@dataclass(frozen=True)
class LeafNode:
    signature: Signature
    kind: LeafKind
    key: Hashable
    meta: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "kind", LeafKind(self.kind))
        attrs = self.meta.items() if isinstance(self.meta, Mapping) else self.meta
        object.__setattr__(self, "meta", tuple(sorted(attrs)))


@dataclass(frozen=True)
class _Ports:
    ports: tuple[int, ...]


@dataclass(frozen=True)
class NetworkNode:
    """A contraction of child maps. Incidences use each child's stored axis order.

    Weighted wires carry (storage key, conjugation bit), or None.
    """

    signature: Signature
    coefficient: Number
    ports: tuple[tuple[int, ...], ...]
    conjugated: tuple[bool, ...]
    children: tuple[int, ...]
    wire_axes: tuple[Axis, ...]
    wire_weights: tuple
    output_ports: tuple[int, ...]
    input_ports: tuple[int, ...]

    @cached_property
    def connectivity(self):
        return connectivity(self)

    @cached_property
    def nodes(self):
        return tuple(map(_Ports, self.ports))

    @cached_property
    def wires(self):
        return tuple(map(Wire, self.wire_axes))

    @cached_property
    def as_axis_permutation(self):
        if not self.ports and self.coefficient == 1 and not any(self.wire_weights):
            return boundary_order(self.output_ports, self.input_ports)
        return None

    @cached_property
    def star_incidence(self):
        if self.coefficient == 1:
            layout = StarIncidence.match(self.ports, self.output_ports, self.input_ports)
            if layout and all(
                i == layout.rank_wire or not w for i, w in enumerate(self.wire_weights)
            ):
                return layout
        return None

    def cut_sides(self):
        """Only bonds separating *all* row ports from *all* column ports bound matrix rank."""
        if len(self.connectivity.components) != 1 or not self.output_ports or not self.input_ports:
            return
        for bond in self.connectivity.bonds:
            for left, right in (bond.sides, bond.sides[::-1]):
                wires = {w for i in left for w in self.ports[i]}
                if wires.issuperset(self.output_ports) and wires.isdisjoint(self.input_ports):
                    yield bond, left, right
                    break

    def chain(self, signatures):
        """Recover an ordinary matrix chain, excluding traces, weights and copy tensors."""
        if self.coefficient != 1 or any(self.wire_weights) or not self.ports:
            return ()
        degrees = Counter(self.output_ports + self.input_ports + sum(self.ports, ()))
        if any(n != 2 for n in degrees.values()):
            return ()
        end = self.output_ports
        order = []
        for _ in self.ports:
            for i, (s, p) in enumerate(zip(signatures, self.ports, strict=True)):
                if i in order or p[: len(s.outputs)] != end:
                    continue
                order.append(i)
                end = p[len(s.outputs) :]
                break
            else:
                return ()
        return tuple(order) if end == self.input_ports else ()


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
class OperationNode:
    signature: Signature
    op: Op
    parts: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "op", Op(self.op))


@dataclass(frozen=True)
class FactorizationNode:
    signature: Signature
    method: Factorization
    parts: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "method", Factorization(self.method))


@dataclass(frozen=True)
class QueryNode:
    kind: QueryKind
    operands: tuple[int, ...]
    method: str | None = None
    parameter: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", QueryKind(self.kind))


ENode = (
    LeafNode
    | NetworkNode
    | SumNode
    | DirectSumNode
    | InverseNode
    | FunctionNode
    | FactorizationNode
    | OperationNode
    | QueryNode
)


def children(node):
    match node:
        case LeafNode():
            return ()
        case NetworkNode():
            return node.children
        case SumNode():
            return tuple(i for _, i in node.terms)
        case DirectSumNode():
            return node.blocks
        case InverseNode() | FunctionNode():
            return (node.operand,)
        case OperationNode() | FactorizationNode():
            return node.parts
        case QueryNode():
            return node.operands
    raise TypeError(node)


def _check_factorization(node, sigs):
    """Check matrix cuts for forms whose parts are themselves linear maps."""
    s = node.signature
    match node.method if isinstance(node, FactorizationNode) else node.op:
        case "with_status":
            valid = len(sigs) >= 2 and s == sigs[0] and all(sig == Signature() for sig in sigs[1:])
        case "reshape":
            valid = len(sigs) == 1 and (sigs[0].outputs.size, sigs[0].inputs.size) == (
                s.outputs.size,
                s.inputs.size,
            )
        case "scale":
            valid = sigs == [Signature(), s]
        case "real" | "imag":
            valid = sigs == [s]
        case "quadratic_form":
            valid = len(sigs) == 2 and sigs[0] == sigs[1] and s == Signature(inputs=sigs[0].inputs)
        case "sample_update":
            valid = len(sigs) in (3, 4) and (
                sigs[0].inputs == sigs[0].outputs == s.outputs == sigs[1].outputs == sigs[2].inputs
                and sigs[1].inputs == sigs[2].outputs
            )
        case "lu" | "cholesky" | "qr" | "eigh" | "schur":
            valid = sigs == [s] and (node.method == "qr" or s.inputs == s.outputs)
        case "basis_congruence" | "fourier_diagonalization":
            valid = (
                len(sigs) == 2
                and s.inputs == s.outputs == sigs[0].outputs
                and sigs[0].inputs == sigs[1].outputs == sigs[1].inputs
            )
        case "kronecker":
            valid = (
                TensorSpace(tuple(a for sg in sigs for a in sg.inputs.axes)) == s.inputs
                and TensorSpace(tuple(a for sg in sigs for a in sg.outputs.axes)) == s.outputs
            )
        case "product":
            valid = (
                bool(sigs)
                and sigs[0].outputs == s.outputs
                and sigs[-1].inputs == s.inputs
                and all(a.inputs == b.outputs for a, b in zip(sigs, sigs[1:]))
            )
        case "solve_columns":
            valid = (
                len(sigs) == 2 and s == sigs[1] and s.outputs == sigs[0].outputs == sigs[0].inputs
            )
        case "capacitance":
            valid = (
                len(sigs) == 2
                and s.outputs == s.inputs == sigs[0].outputs == sigs[1].inputs
                and sigs[0].inputs == sigs[1].outputs
            )
        case "woodbury":
            valid = (
                len(sigs) == 4
                and sigs[0] == s
                and s.inputs == s.outputs == sigs[1].outputs == sigs[3].inputs
                and sigs[1].inputs == sigs[2].inputs == sigs[2].outputs == sigs[3].outputs
            )
        case _:
            return
    if not valid:
        raise ValueError(f"incompatible signatures for {node}")


@dataclass
class EClass:
    id: int
    signature: Signature
    nodes: set[ENode]
    facts: EClassFacts = field(default_factory=EClassFacts)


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
        self.promise_sources = {}
        self.provenance = {}
        self.rewrite_requirements = {}
        self.active_requirements = set()
        self.active_rewrite = None
        self._intern: dict[ENode, int] = {}
        self.storage = {}
        self._slots = {}
        self._layouts = {}
        self.node_limit = None
        self.revision = 0

    def has_property(self, i, prop):
        """Record the property witness used to justify an active network rewrite."""
        root = self.find(i)
        if prop not in self[root].facts.properties:
            return False
        if self.active_rewrite is not None:
            self.active_requirements.add((root, prop))
        return True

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

        result = self.incidence_node(self.incidence_network(node))
        self._layouts[node] = self._layouts[result] = result
        return result

    def incidence_node(self, network):
        return _network_node(network, tuple(n.value.key for n in network.nodes), lambda w: w.key)

    def incidence_network(self, node):
        """Use e-class IDs as shape-only storage to compare subnetworks."""

        def slot(key, shape):
            return self._slots.setdefault((key, shape), _Slot(key, shape))

        factors = []
        for i, p, conj in zip(node.children, node.ports, node.conjugated, strict=True):
            sig = self[i].signature
            factors.append(
                TensorNode(slot(i, sig.outputs.shape + sig.inputs.shape), sig, p, conjugated=conj)
            )
        wires = tuple(
            Wire(a) if w is None else Wire(a, slot(w[0], (a.size,)), w[1])
            for a, w in zip(node.wire_axes, node.wire_weights, strict=True)
        )
        return TensorNetwork(
            tuple(factors), wires, node.output_ports, node.input_ports, node.coefficient
        )

    def _canonical(self, node, ids=None):
        if ids is None:
            ids = tuple(map(self.find, children(node)))
        match node:
            case SumNode():
                terms = defaultdict(int)
                for (weight, _), i in zip(node.terms, ids, strict=True):
                    terms[i] += weight
                return replace(node, terms=tuple((w, i) for i, w in sorted(terms.items()) if w))
            case NetworkNode():
                return self._layout(replace(node, children=ids))
            case InverseNode() | FunctionNode():
                return replace(node, operand=ids[0])
            case DirectSumNode():
                return replace(node, blocks=ids)
            case OperationNode() | FactorizationNode():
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
            case LeafNode():
                s = node.signature
                facts = leaf_facts(s, node.kind, node.meta)
                if (facts.hermitian or facts.symmetric or facts.identity) and s.outputs != s.inputs:
                    raise ValueError("self-adjoint or identity atom requires an endomorphism")
                if facts.unitary and s.outputs.size != s.inputs.size:
                    raise ValueError("unitary atom requires equal dimensions")
                if facts.isometry and s.outputs.size < s.inputs.size:
                    raise ValueError("an isometry needs at least as many rows as columns")
            case QueryNode(kind=k):
                if not sigs or (k not in ("apply", "solve", "sample") and len(sigs) != 1):
                    raise ValueError(f"invalid number of operands for {k}")
                op = sigs[0]
                if k in ("apply", "solve"):
                    if len(sigs) != 2 or sigs[1].outputs != (
                        op.inputs if k == "apply" else op.outputs
                    ):
                        raise ValueError(f"{k} requires a matching right-hand side")
                    if k == "solve" and op.inputs != op.outputs:
                        raise ValueError("solve requires an endomorphism")
                    return Signature(
                        inputs=sigs[1].inputs, outputs=op.outputs if k == "apply" else op.inputs
                    )
                if k == "contract":
                    return op
                if k == "sample":
                    if len(sigs) > 2 or op.inputs != op.outputs:
                        raise ValueError("sample requires a square covariance and an optional key")
                    return Signature(
                        inputs=TensorSpace((Axis(node.parameter),))
                        if node.parameter is not None
                        else TensorSpace(),
                        outputs=op.outputs,
                    )
                if k == "offset_diagonal":
                    offset = node.parameter
                    length = min(op.outputs.size - max(0, -offset), op.inputs.size - max(0, offset))
                    return Signature(outputs=TensorSpace((Axis(max(length, 0)),)))
                if k == QueryKind.FROBENIUS_NORM:
                    return Signature()
                if op.inputs != op.outputs:
                    raise ValueError(f"{k} requires an endomorphism")
                if k in ("trace", "logdet"):
                    return Signature()
                if k == "slogdet":
                    return Signature(outputs=TensorSpace((Axis(2),)))
                if k in ("eigenvalues", "diagonal"):
                    return Signature(outputs=op.outputs)
                raise ValueError(f"unknown query {k}")
            case SumNode():
                if any(not isinstance(w, Number) for w, _ in node.terms):
                    raise TypeError("sum coefficients must be numeric")
                if any(s != node.signature for s in sigs):
                    raise ValueError("sum signatures differ")
            case InverseNode() | FunctionNode():
                if sigs[0] != node.signature or sigs[0].inputs != sigs[0].outputs:
                    raise ValueError("matrix functions and inverses require an endomorphism")
            case OperationNode() | FactorizationNode():
                _check_factorization(node, sigs)
            case DirectSumNode():
                if (sum(s.outputs.size for s in sigs), sum(s.inputs.size for s in sigs)) != (
                    node.signature.outputs.size,
                    node.signature.inputs.size,
                ):
                    raise ValueError("direct sum dimensions differ")
            case NetworkNode():
                if (
                    len(node.ports) != len(sigs)
                    or len(node.conjugated) != len(sigs)
                    or len(node.wire_weights) != len(node.wire_axes)
                ):
                    raise ValueError("incidence table arity mismatch")
                for sig, ports in zip(
                    (*sigs, node.signature),
                    (*node.ports, node.output_ports + node.input_ports),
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
                    if isinstance(n, OperationNode) and n.op == "with_status"
                ),
                None,
            )
            inputs.append(i if wrapped is None else wrapped.parts[0])
            if wrapped is not None:
                statuses.update(wrapped.parts[1:])
        if isinstance(node, OperationNode) and node.op == "with_status":
            root, *codes = inputs
            statuses.update(codes)
        elif statuses:
            root = self._add(self._canonical(node, tuple(inputs)), signature)
        else:
            return self._add(node, signature)
        return self._add(
            OperationNode(signature, Op.WITH_STATUS, (root, *sorted(statuses))), signature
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
        if self.active_rewrite is not None:
            self.provenance[node] = (*self.active_rewrite, node)
            self.rewrite_requirements[node] = frozenset(self.active_requirements)
        self.revision += 1
        return i

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        if a == b:
            return a
        if self[a].signature != self[b].signature:
            raise ValueError("cannot union unlike signatures")
        self[a].facts = merge_facts(self[a].facts, self[b].facts)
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
                nodes = set()
                for node in cls.nodes:
                    result = self._canonical(
                        self._flatten(node, expand) if isinstance(node, SumNode) else node
                    )
                    if node in self.provenance:
                        self.provenance.setdefault(result, self.provenance[node])
                        self.rewrite_requirements.setdefault(
                            result, self.rewrite_requirements[node]
                        )
                    nodes.add(result)
                cls.nodes = nodes
                for n in cls.nodes:
                    if n in table:
                        collisions.append((i, table[n]))
                    table[n] = i
                    if isinstance(n, SumNode) and len(n.terms) == 1 and n.terms[0][0] == 1:
                        if self.find(n.terms[0][1]) != i:
                            collisions.append((i, n.terms[0][1]))
                    facts = merge_facts(cls.facts, self._facts(n))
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
            case LeafNode():
                return leaf_facts(node.signature, node.kind, node.meta)
            case DirectSumNode():
                facts = block_facts(fs)
                if (
                    len(node.signature.outputs) == len(node.signature.inputs) == 1
                    and fs
                    and all(self[j].signature.outputs == self[j].signature.inputs for j in ids)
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
            case OperationNode(op="kronecker"):
                diagonal = set()
                offset = 0
                for i, f in zip(ids, fs, strict=True):
                    diagonal.update(offset + a for a in f.diagonal_axes)
                    offset += len(self[i].signature.outputs)
                return replace(block_facts(fs, tensor=True), diagonal_axes=frozenset(diagonal))
            case OperationNode(op="reshape"):
                # Flattened matrix properties survive a row-major change of coordinates.
                diagonal = (
                    fs[0].bandwidth == (0, 0) and node.signature.outputs == node.signature.inputs
                )
                return replace(
                    fs[0],
                    diagonal_axes=frozenset(range(len(node.signature.outputs)))
                    if diagonal
                    else frozenset(),
                    triangular_axis=None,
                )
            case OperationNode(op="with_status"):
                return fs[0]
            case OperationNode(op="checked_identity"):
                return EClassFacts(identity=True)
            case OperationNode(op="product"):
                return _product_facts(fs)
            case OperationNode(op="wire_normal"):
                return EClassFacts(properties=frozenset({props.positive_semidefinite}))
            case OperationNode(op="woodbury"):
                return EClassFacts(properties=frozenset({props.invertible}))
            case OperationNode(op="fourier_spectrum"):
                return leaf_facts(node.signature, "diagonal", ())
            case OperationNode(op="basis_congruence" | "fourier_diagonalization"):
                q, f = fs
                return EClassFacts(
                    properties=frozenset(
                        ({props.hermitian} if f.hermitian else set())
                        | ({props.positive_semidefinite} if f.positive_semidefinite else set())
                        | (
                            {props.positive_definite}
                            if q.unitary and f.positive_definite
                            else set()
                        )
                    ),
                    rank_bound=f.rank_bound,
                )
            case FactorizationNode(method="cholesky" | "lu" | "schur" | "qr" | "eigh"):
                return fs[0]
            case NetworkNode():
                return _network_facts(node, fs, [self[i].signature for i in ids])
        return EClassFacts()

    def bind(self, value):
        key = self.storage_key(value)
        self.storage[key] = value
        return key


def _network_facts(h, facts, signatures):
    if h.coefficient == 0 or any(f.zero for f in facts):
        return EClassFacts(zero=True)
    diagonal = frozenset(i for i, (a, b) in enumerate(zip(h.output_ports, h.input_ports)) if a == b)
    identity = (
        not facts
        and not any(h.wire_weights)
        and h.coefficient == 1
        and h.output_ports == h.input_ports
        and len(set(h.output_ports)) == len(h.output_ports)
    )
    ranks = [bond.space.size for bond, _, _ in h.cut_sides()]
    result = EClassFacts(
        properties=frozenset(({props.unitary} if h.as_axis_permutation is not None else set())),
        diagonal_axes=diagonal,
        identity=identity,
        bandwidth=(0, 0)
        if diagonal and len(diagonal) == len(h.output_ports) == len(h.input_ports)
        else None,
        rank_bound=min(ranks, default=None),
    )
    chain = h.chain(signatures)
    if chain:
        return merge_facts(result, facts[0] if len(chain) == 1 else _product_facts(facts))
    groups = h.connectivity.components
    if len(groups) > 1 and h.coefficient == 1 and not any(h.wire_weights):
        parts = []
        for c in groups:
            rows = tuple(h.output_ports[i] for i in c.output_ports)
            cols = tuple(h.input_ports[i] for i in c.input_ports)
            if c.output_ports != c.input_ports:
                break
            if not c.nodes and rows == cols and len(set(rows)) == len(rows):
                parts.append(EClassFacts(identity=True))
            elif len(c.nodes) == 1:
                (j,) = c.nodes
                if (
                    h.ports[j] != rows + cols
                    or len(signatures[j].outputs) != len(rows)
                    or len(set(rows + cols)) != len(rows + cols)
                ):
                    break
                parts.append(facts[j])
            else:
                break
        else:
            return merge_facts(result, block_facts(parts, tensor=True))
    return result


def _product_facts(facts):
    bands = [f.bandwidth for f in facts]
    return EClassFacts(
        properties=frozenset(
            ({props.isometry} if all(f.isometry for f in facts) else set())
            | ({props.unitary} if all(f.unitary for f in facts) else set())
            | ({props.invertible} if all(f.invertible for f in facts) else set())
        ),
        diagonal_axes=frozenset.intersection(*(f.diagonal_axes for f in facts)),
        zero=any(f.zero for f in facts),
        bandwidth=tuple(map(sum, zip(*bands))) if None not in bands else None,
        rank_bound=min((f.rank_bound for f in facts if f.rank_bound is not None), default=None),
    )


def add_leaf(graph, f):
    value = f.value
    kind = f.sort_key[0][1].lower() if f.sort_key[0][0] else "dense"
    kind = LeafKind.__members__.get(kind.upper(), LeafKind.OPERATOR)
    attrs = {"properties": f.known_properties}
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
    return graph.add(LeafNode(f.signature, kind, graph.bind(value), tuple(sorted(attrs.items()))))


def _network_node(h, ids, weight_key):
    return NetworkNode(
        h.signature,
        1 if h.coefficient == 0 and h._coefficients else h.coefficient,
        tuple(f.ports for f in h._generators),
        tuple(f.conjugated for f in h._generators),
        ids,
        tuple(w.axis for w in h.wires),
        tuple(None if w.weight is None else (weight_key(w.weight), w.conjugated) for w in h.wires),
        h.output_ports,
        h.input_ports,
    )


def _with_status(graph, root, expression):
    codes = dict.fromkeys(
        graph.bind(code) for op in operators_in(expression) for code in op._stored_statuses
    )
    if not codes:
        return root
    dependencies = tuple(graph.add(LeafNode(Signature(), LeafKind.STATUS, key)) for key in codes)
    return graph.add(OperationNode(graph[root].signature, Op.WITH_STATUS, (root, *dependencies)))


def add_network(graph: EGraph, network: TensorNetwork, *, lift=add_leaf):
    """Bind storage by identity. Equal shapes or colors never equate unrelated arrays."""
    root = add_network_node(
        graph,
        _network_node(network, tuple(lift(graph, f) for f in network._generators), graph.bind),
    )
    root = _with_status(graph, root, network)
    graph[root].facts = merge_facts(graph[root].facts, EClassFacts(properties=network.properties))
    return root


def add_network_node(graph, node):
    """Expose a boundary-aligned generator as the same value as its singleton network."""
    i = graph.add(node)
    if (
        len(node.ports) == 1
        and not node.conjugated[0]
        and node.chain([graph[node.children[0]].signature])
        and graph[node.children[0]].signature == node.signature
    ):
        return graph.union(i, node.children[0])
    return i


def subnetwork(graph, h, indices, output_ports, input_ports, *, coefficient=1, unweight=()):
    """Induce a typed subnetwork, exposing cut wires in the specified port order."""
    ports = tuple(h.ports[i] for i in indices)
    wires = tuple(dict.fromkeys(output_ports + input_ports + sum(ports, ())))
    labels = {w: i for i, w in enumerate(wires)}

    def relabel(p):
        return tuple(labels[w] for w in p)

    def space(p):
        return TensorSpace(tuple(h.wire_axes[w] for w in p))

    return add_network_node(
        graph,
        NetworkNode(
            Signature(inputs=space(input_ports), outputs=space(output_ports)),
            coefficient,
            tuple(map(relabel, ports)),
            tuple(h.conjugated[i] for i in indices),
            tuple(h.children[i] for i in indices),
            tuple(h.wire_axes[w] for w in wires),
            tuple(None if w in unweight else h.wire_weights[w] for w in wires),
            relabel(output_ports),
            relabel(input_ports),
        ),
    )
