"""Oriented rewrites. Rules introduce witnesses for a match and never distribute sums."""

from collections import defaultdict
from math import prod

from .. import properties as props
from ..algebra import Signature, TensorSpace
from ..egraph.graph import (
    Factorization,
    FactorizationNode,
    InverseNode,
    LeafKind,
    LeafNode,
    NetworkNode,
    Op,
    OperationNode,
    QueryKind,
    QueryNode,
    SumNode,
    add_network_node,
    subnetwork,
)
from ..operators import Operator, same
from .core import network_rewrite


def _forms(g, i, *forms):
    return sorted(
        (
            n
            for n in g[i].nodes
            if (isinstance(n, OperationNode) and n.op in forms)
            or (isinstance(n, FactorizationNode) and n.method in forms)
        ),
        key=repr,
    )


def _factor(g, sig, form, *parts):
    return g.add(
        FactorizationNode(sig, form, tuple(parts))
        if isinstance(form, Factorization)
        else OperationNode(sig, form, tuple(parts))
    )


def _equate(g, i, n):
    return g.union(i, g.add(n))


def _scaled(g, i, w):
    return g.add(SumNode(g[i].signature, ((w, i),)))


def _coefficient(g, w):
    return g.add(LeafNode(Signature(), LeafKind.SCALAR, w))


@network_rewrite(
    statement="The DFT basis diagonalizes a circulant matrix.",
    proof="Structax.Structured.circulant",
)
def circulant_diagonalization(g, i, node):
    if not isinstance(node, LeafNode) or node.kind != "circulant":
        return
    s = node.signature
    if s.inputs != s.outputs or len(s.inputs) != 1:
        return
    # Column storage is independent of the resulting matrix's equivalence class.
    column = g.add(
        LeafNode(
            Signature(outputs=s.outputs),
            LeafKind.CIRCULANT_COLUMN,
            node.key,
            (("storage_entries", s.outputs.size),),
        )
    )
    q = g.add(
        LeafNode(s, LeafKind.FOURIER_ADJOINT, s, (("properties", frozenset({props.unitary})),))
    )
    spectrum = _factor(g, s, Op.FOURIER_SPECTRUM, column)
    _equate(g, i, OperationNode(s, Op.FOURIER_DIAGONALIZATION, (q, spectrum)))


@network_rewrite(
    statement="Combine maps expressed in a common isometric basis.",
    proof="Structax.AlgebraExtra.shared_basis",
)
def shared_basis_congruence(g, i, node):
    if isinstance(node, SumNode):
        groups = defaultdict(list)
        for w, j in node.terms:
            seen = set()
            for form in _forms(g, j, Op.BASIS_CONGRUENCE, Op.FOURIER_DIAGONALIZATION):
                q, middle = form.parts
                if q not in seen and g.has_property(q, props.isometry):
                    groups[q].append((w, j, middle))
                    seen.add(q)
        for q, group in groups.items():
            if len(group) < 2:
                continue
            middle = g.add(SumNode(g[group[0][2]].signature, tuple((w, m) for w, _, m in group)))
            result = _factor(g, node.signature, Op.BASIS_CONGRUENCE, q, middle)
            skip = {j for _, j, _ in group}
            rest = tuple((w, j) for w, j in node.terms if j not in skip)
            g.union(i, g.add(SumNode(node.signature, (*rest, (1, result)))) if rest else result)
    if isinstance(node, InverseNode):
        for form in _forms(g, node.operand, Op.BASIS_CONGRUENCE, Op.FOURIER_DIAGONALIZATION):
            q, m = form.parts
            if g.has_property(q, props.unitary):
                inv = g.add(InverseNode(g[m].signature, m))
                _equate(g, i, OperationNode(node.signature, Op.BASIS_CONGRUENCE, (q, inv)))
    if not isinstance(node, NetworkNode):
        return
    h = node
    ids = h.children
    sigs = [g[j].signature for j in ids]
    # Peel a generator and its adjoint off the two ordered boundaries.
    if len(ids) >= 2:
        for left, (s, p) in enumerate(zip(sigs, h.ports, strict=True)):
            if (
                h.conjugated[left]
                or p[: len(s.outputs)] != h.output_ports
                or not g.has_property(ids[left], props.isometry)
            ):
                continue
            for r, t in enumerate(h.ports):
                if (
                    ids[r] != ids[left]
                    or not h.conjugated[r]
                    or t[: len(s.outputs)] != h.input_ports
                ):
                    continue
                remaining = tuple(k for k in range(len(ids)) if k not in (left, r))
                rows, cols = p[len(s.outputs) :], t[len(s.outputs) :]
                exterior = h.output_ports + h.input_ports
                interior = rows + cols + sum((h.ports[k] for k in remaining), ())
                if (
                    len(set(exterior)) != len(exterior)
                    or set(exterior).intersection(interior)
                    or any(h.wire_weights[w] is not None for w in exterior)
                ):
                    continue
                middle = subnetwork(g, h, remaining, rows, cols, coefficient=h.coefficient)
                _equate(g, i, OperationNode(h.signature, Op.BASIS_CONGRUENCE, (ids[left], middle)))
    order = h.chain(sigs)
    if len(order) < 2 or any(h.conjugated):
        return
    choices = [
        dict(f.parts for f in _forms(g, ids[k], Op.BASIS_CONGRUENCE, Op.FOURIER_DIAGONALIZATION))
        for k in order
    ]
    for q in sorted(set.intersection(*(set(t) for t in choices))):
        if not g.has_property(q, props.isometry):
            continue
        parts = tuple(t[q] for t in choices)
        s = g[parts[0]].signature
        middle = _factor(g, s, Op.PRODUCT, *parts)
        _equate(g, i, OperationNode(h.signature, Op.BASIS_CONGRUENCE, (q, middle)))


@network_rewrite(
    statement="Independent tensor components form a Kronecker product.",
    proof="Structax.Hypergraph.network_kronecker",
)
def kronecker_factorization(g, i, node):
    if isinstance(node, NetworkNode) and node.signature.inputs == node.signature.outputs:
        groups = sorted(node.connectivity.components, key=lambda c: c.output_ports)
        if len(groups) < 2 or any(
            not c.output_ports or c.output_ports != c.input_ports for c in groups
        ):
            return
        parts = tuple(
            subnetwork(
                g,
                node,
                c.nodes,
                tuple(node.output_ports[j] for j in c.output_ports),
                tuple(node.input_ports[j] for j in c.input_ports),
                coefficient=node.coefficient if k == 0 else 1,
            )
            for k, c in enumerate(groups)
        )
        order = sum((c.output_ports for c in groups), ())
        if order == tuple(range(len(order))):
            _equate(g, i, OperationNode(node.signature, Op.KRONECKER, parts))
        else:
            space = TensorSpace(tuple(node.signature.outputs[j] for j in order))
            k = _factor(g, Signature(inputs=space, outputs=space), Op.KRONECKER, *parts)
            permutation = g.add(LeafNode(Signature(), LeafKind.AXIS_ORDER, order))
            _equate(g, i, OperationNode(node.signature, Op.PERMUTED_KRONECKER, (k, permutation)))
    if isinstance(node, InverseNode):
        for form in _forms(g, node.operand, Op.KRONECKER):
            parts = tuple(g.add(InverseNode(g[j].signature, j)) for j in form.parts)
            _equate(g, i, OperationNode(node.signature, Op.KRONECKER, parts))
        for form in _forms(g, node.operand, Op.PERMUTED_KRONECKER):
            k, p = form.parts
            inv = g.add(InverseNode(g[k].signature, k))
            _equate(g, i, OperationNode(node.signature, Op.PERMUTED_KRONECKER, (inv, p)))
    if (
        not isinstance(node, QueryNode)
        or node.method
        or node.kind not in ("logdet", "slogdet", "eigenvalues")
    ):
        return
    (op,) = node.operands
    if (
        isinstance(node, QueryNode)
        and node.kind == "logdet"
        and not g.has_property(op, props.positive_definite)
    ):
        return
    for form in _forms(g, op, Op.PERMUTED_KRONECKER):
        g.union(i, g.add(QueryNode(node.kind, (form.parts[0],))))
    for form in _forms(g, op, Op.KRONECKER):
        if (
            node.kind == "eigenvalues"
            and g.has_property(op, props.hermitian)
            and not all(g.has_property(j, props.hermitian) for j in form.parts)
        ):
            continue
        dims = [g[j].signature.outputs.size for j in form.parts]
        powers = tuple(prod(dims[:k] + dims[k + 1 :]) for k in range(len(dims)))
        kind = node.kind
        if kind == "logdet" and not all(
            g.has_property(j, props.positive_definite) for j in form.parts
        ):
            # A positive product may have two negative-definite factors. Combine
            # signed determinants in that case, without taking invalid component logs.
            kind = "slogdet"
        results = tuple(g.add(QueryNode(kind, (j,))) for j in form.parts)
        if kind == "logdet":
            _equate(g, i, SumNode(Signature(), tuple(zip(powers, results, strict=True))))
        elif kind == "slogdet":
            # Combine signs by exponentiation and log magnitudes by a weighted sum.
            coeffs = tuple(_coefficient(g, p) for p in powers)
            _equate(
                g,
                i,
                OperationNode(
                    g[i].signature,
                    Op.KRONECKER_LOGDET if node.kind == "logdet" else Op.KRONECKER_SLOGDET,
                    results + coeffs,
                ),
            )
        else:
            _equate(g, i, OperationNode(g[i].signature, Op.EIGENVALUE_PRODUCTS, results))


def _solver(g, i):
    """A reusable representation that supports solves and determinants."""
    s = g[i].signature
    if s.outputs == s.inputs and (
        g[i].facts.diagonal_axes == frozenset(range(len(s.inputs)))
        or any(isinstance(n, LeafNode) and n.kind == "triangular" for n in g[i].nodes)
    ):
        return i
    return _factor(
        g,
        s,
        Factorization.CHOLESKY if g.has_property(i, props.positive_definite) else Factorization.LU,
        i,
    )


@network_rewrite(
    statement="Solve a low-rank update through its smaller capacitance matrix.",
    proof="Structax.Hypergraph.network_woodbury",
)
def woodbury_inverse(g, i, node):
    inverse = isinstance(node, InverseNode)
    if not inverse and not (
        isinstance(node, QueryNode)
        and node.method is None
        and node.kind in ("solve", "logdet", "slogdet", "sample")
    ):
        return
    op = node.operand if inverse else node.operands[0]
    if (
        isinstance(node, QueryNode)
        and node.kind == "logdet"
        and not g.has_property(op, props.positive_definite)
    ):
        return
    s = g[op].signature
    for expr in tuple(g[op].nodes):
        if not isinstance(expr, SumNode) or len(expr.terms) != 2:
            continue
        for (a, d), (b, m) in (expr.terms, expr.terms[::-1]):
            # A singular diagonal base can have a nonsingular update.
            if not g.has_property(d, props.invertible):
                continue
            for h in tuple(g[m].nodes):
                if not isinstance(h, NetworkNode):
                    continue
                for bond, left, r in h.cut_sides():
                    if bond.space.size >= s.inputs.size:
                        continue
                    # Assign each cut weight once, on the left side.
                    u = subnetwork(
                        g, h, left, h.output_ports, bond.wires, coefficient=h.coefficient
                    )
                    v = subnetwork(g, h, r, bond.wires, h.input_ports, unweight=bond.wires)
                    if not inverse and node.kind == "sample":
                        if (
                            g[d].facts.bandwidth == (0, 0)
                            and g.has_property(d, props.positive_definite)
                            and a == 1
                        ):
                            _equate(
                                g,
                                i,
                                OperationNode(
                                    g[i].signature,
                                    Op.SAMPLE_UPDATE,
                                    (d, _scaled(g, u, b), v, *node.operands[1:]),
                                ),
                            )
                        continue
                    base = _solver(g, _scaled(g, d, a))
                    u = _scaled(g, u, b)
                    x = _factor(g, g[u].signature, Op.SOLVE_COLUMNS, base, u)
                    small = Signature(inputs=bond.space, outputs=bond.space)
                    c = _factor(g, small, Op.CAPACITANCE, v, x)  # I + V X
                    lu = _factor(g, small, Factorization.LU, c)
                    if inverse or node.kind == "solve":
                        # y -> z - X solve(C, V z), where z = solve(D, y).
                        inv = _factor(g, s, Op.WOODBURY, base, x, lu, v)
                        if inverse:
                            g.union(i, inv)
                        else:
                            _equate(
                                g,
                                i,
                                QueryNode(QueryKind.APPLY, (inv, node.operands[1]), "factored"),
                            )
                    else:
                        terms = tuple(
                            g.add(QueryNode(QueryKind.SLOGDET, (j,), "factored"))
                            for j in (base, lu)
                        )
                        _equate(
                            g,
                            i,
                            OperationNode(
                                g[i].signature,
                                Op.LOGDET_LEMMA if node.kind == "logdet" else Op.SLOGDET_LEMMA,
                                terms,
                            ),
                        )


@network_rewrite(
    statement="Reduce a Kronecker sum in the Schur bases of its factors.",
    proof="Structax.Hypergraph.network_schur",
)
def sylvester_schur(g, i, node):
    if not isinstance(node, SumNode) or len(node.terms) < 2:
        return
    shift = sum(w for w, j in node.terms if g[j].facts.identity)
    terms = [(w, j) for w, j in node.terms if not g[j].facts.identity]
    if not terms:
        return
    choices = [
        {tuple(g[j].signature for j in f.parts): f for f in _forms(g, j, Op.KRONECKER)}
        for _, j in terms
    ]
    for axes in sorted(set.intersection(*(set(t) for t in choices)), key=repr):
        forms = tuple(t[axes] for t in choices)
        if len(forms) == 1 and shift:
            schurs = tuple(
                _factor(g, g[j].signature, Factorization.SCHUR, j) for j in forms[0].parts
            )
            _equate(
                g,
                i,
                FactorizationNode(
                    node.signature,
                    Factorization.SHIFTED_KRONECKER_SCHUR,
                    (_coefficient(g, shift), _coefficient(g, terms[0][0]), *schurs),
                ),
            )
        elif len(forms) > 1:
            groups = [[] for _ in axes]
            for (w, _), f in zip(terms, forms, strict=True):
                active = [k for k, j in enumerate(f.parts) if not g[j].facts.identity]
                if len(active) != 1:
                    break
                (k,) = active
                groups[k].append((w, f.parts[k]))
            else:
                schurs = tuple(
                    _factor(g, s, Factorization.SCHUR, g.add(SumNode(s, tuple(group))))
                    for s, group in zip(axes, groups, strict=True)
                )
                _equate(
                    g,
                    i,
                    FactorizationNode(
                        node.signature,
                        Factorization.SYLVESTER_SCHUR,
                        (_coefficient(g, shift), *schurs),
                    ),
                )


@network_rewrite(
    statement="Reuse a factorization across solves and determinant queries.",
    proof="Structax.Hypergraph.network_factored_queries",
)
def query_lowering(g, i, node):
    if not isinstance(node, QueryNode) or node.method:
        return
    op = node.operands[0]
    if node.kind == "logdet" and not g.has_property(op, props.positive_definite):
        return
    if node.kind == "diagonal":
        for inv in tuple(g[op].nodes):
            if isinstance(inv, InverseNode):
                solver = _solver(g, inv.operand)
                _equate(g, i, OperationNode(g[i].signature, Op.INVERSE_DIAGONAL, (solver,)))
    if node.kind in ("solve", "slogdet", "logdet"):
        solver = _solver(g, op)
        _equate(g, i, QueryNode(node.kind, (solver, *node.operands[1:]), "factored"))
        if node.kind == "solve":
            inv = g.add(InverseNode(g[op].signature, op))
            if _forms(
                g, inv, Op.BASIS_CONGRUENCE, Op.KRONECKER, Op.PERMUTED_KRONECKER, Op.WOODBURY
            ):
                _equate(g, i, QueryNode(QueryKind.APPLY, (inv, node.operands[1]), "factored"))


@network_rewrite(
    statement="Apply a tensor product in the smaller coordinates of the Tucker core.",
    proof="Structax.Hypergraph.network_tucker",
)
def tucker_action(g, i, node):
    """Push each Kronecker mode into the corresponding Tucker factor matrix."""
    if not isinstance(node, QueryNode) or node.method or node.kind not in ("apply", "solve"):
        return
    op, rhs = node.operands
    for kron in _forms(g, op, Op.KRONECKER):
        axes = kron.parts
        if any(len(g[a].signature.outputs) != 1 or len(g[a].signature.inputs) != 1 for a in axes):
            continue
        for h in tuple(g[rhs].nodes):
            if not isinstance(h, NetworkNode) or h.input_ports or h.coefficient != 1:
                continue
            if len(h.ports) != len(axes) + 1 or len(h.output_ports) != len(axes):
                continue
            if any(h.conjugated) or any(h.wire_weights):
                continue
            modes = []
            inner = []
            for w in h.output_ports:
                matches = [j for j, p in enumerate(h.ports) if w in p]
                if len(matches) != 1:
                    break
                (j,) = matches
                p = h.ports[j]
                if len(p) != 2 or p.count(w) != 1:
                    break
                modes.append(j)
                inner.append(next(x for x in p if x != w))
            else:
                rest = set(range(len(h.ports))) - set(modes)
                if (
                    len(rest) != 1
                    or len(set(inner)) != len(inner)
                    or set(inner) & set(h.output_ports)
                ):
                    continue
                (core,) = rest
                if sorted(inner) != sorted(h.ports[core]):
                    continue
                c = subnetwork(g, h, (core,), tuple(inner), ())
                factors = []
                for a, j, w, r in zip(axes, modes, h.output_ports, inner, strict=True):
                    u = subnetwork(g, h, (j,), (w,), (r,))
                    factors.append(g.add(QueryNode(node.kind, (a, u))))
                _equate(g, i, OperationNode(g[i].signature, Op.TUCKER, (c, *factors)))


@network_rewrite(
    statement="Cancel inverse factors while retaining their validity checks.",
    proof="Structax.Hypergraph.network_inverse_cancellation",
)
def inverse_product_cancellation(g, i, node):
    """Cancel inverse pairs and selection embeddings, retaining their validity checks."""
    if not isinstance(node, OperationNode) or node.op != "product" or len(node.parts) != 2:
        return
    a, b = node.parts
    # Adjoint contiguous selections with the same interval compose to identity.
    # Keep both children in the witness so execution checks each index array.
    picks, embeddings = (
        {
            dict(n.meta)["interval"]
            for n in g[part].nodes
            if isinstance(n, LeafNode)
            and n.kind == "selection"
            and dict(n.meta).get("embedding") is embedding
        }
        for part, embedding in ((a, False), (b, True))
    )
    if picks & embeddings:
        _equate(g, i, OperationNode(node.signature, Op.CHECKED_IDENTITY, (a, b)))
        return
    if a == b and g.has_property(a, props.hermitian) and g.has_property(a, props.unitary):
        _equate(g, i, OperationNode(node.signature, Op.CHECKED_IDENTITY, (a, b)))
        return
    for op, inverse in ((a, b), (b, a)):
        if (
            g.has_property(op, props.invertible)
            and InverseNode(g[op].signature, op) in g[inverse].nodes
        ):
            _equate(g, i, OperationNode(node.signature, Op.CHECKED_IDENTITY, (a, b)))
            return


@network_rewrite(
    statement="A wire connecting matching boundaries represents a diagonal map.",
    proof="Structax.Hypergraph.network_diagonal_wire",
)
def diagonal_wire_fusion(g, i, node):
    if (
        not isinstance(node, NetworkNode)
        or node.ports
        or len(node.wire_axes) != 1
        or node.output_ports != (0,)
        or node.input_ports != (0,)
    ):
        return
    (weight,) = node.wire_weights
    leaf = g.add(
        LeafNode(
            node.signature,
            LeafKind.DIAGONAL if weight else LeafKind.IDENTITY,
            ("wire", node.wire_axes[0], weight),
        )
    )
    g.union(i, _scaled(g, leaf, node.coefficient))


def _representations(g, i, kind):
    """See through row-major matrix flattenings introduced at operator boundaries."""
    seen, stack = set(), [i]
    while stack:
        j = g.find(stack.pop())
        if j in seen:
            continue
        seen.add(j)
        for n in sorted(g[j].nodes, key=repr):
            if isinstance(n, kind):
                yield j, n
            if isinstance(n, OperationNode) and n.op is Op.RESHAPE:
                stack.append(n.parts[0])


def _variance(g, i, basis, node, weight, modes=()):
    incidence = node.star_incidence
    if not incidence or (incidence.row_labels is not None and incidence.column_labels is not None):
        return
    if modes and (
        incidence.row_labels is not None
        or tuple(g[j].signature.outputs.size for j in modes) != node.signature.inputs.shape
    ):
        return
    if weight is None:
        rows = node.signature.outputs
        weight = g.add(LeafNode(Signature(outputs=rows, inputs=rows), LeafKind.IDENTITY, rows))
    _equate(g, i, OperationNode(g[i].signature, Op.WIRE_VARIANCE, (basis, weight, *modes)))


def _product_variance(g, i, parts, modes=()):
    if len(parts) >= 4 and not modes:
        for _, first in _representations(g, parts[0], OperationNode):
            for _, last in _representations(g, parts[-1], OperationNode):
                if (
                    first.op == last.op == Op.KRONECKER
                    and len(first.parts) == len(last.parts)
                    and all(
                        _adjoints(g, a, b) for a, b in zip(first.parts, last.parts, strict=True)
                    )
                ):
                    _product_variance(g, i, parts[1:-1], last.parts)
    if len(parts) not in (2, 3):
        return
    weight = parts[1] if len(parts) == 3 else None
    if weight is not None and g[weight].facts.bandwidth != (0, 0):
        return
    for basis, network in _representations(g, parts[-1], NetworkNode):
        if network.star_incidence and _adjoints(g, parts[0], basis):
            _variance(g, i, basis, network, weight, modes)


def _adjoints(g, left, right):
    for _, b in _representations(g, right, NetworkNode):
        if any(
            g.incidence_node(g.incidence_network(b).H) == a
            for _, a in _representations(g, left, NetworkNode)
        ):
            return True
    for _, b in _representations(g, right, LeafNode):
        for _, a in _representations(g, left, LeafNode):
            av, bv = g.storage.get(a.key), g.storage.get(b.key)
            if isinstance(bv, Operator) and isinstance(av, Operator) and same(av, bv.H):
                return True
    return False


@network_rewrite(
    statement="Contract a star and its adjoint in rank coordinates.",
    proof="Structax.Hypergraph.network_wire_gram",
)
def wire_gram(g, i, node):
    if (
        isinstance(node, NetworkNode)
        and len(node.ports) >= 2
        and node.signature.inputs == node.signature.outputs
    ):
        basis = g.incidence_network(node).gram_factor()
        if basis is not None:
            j = add_network_node(g, g.incidence_node(basis))
            _equate(g, i, OperationNode(node.signature, Op.WIRE_NORMAL, (j,)))
    if not isinstance(node, QueryNode):
        return
    if node.kind is QueryKind.FROBENIUS_NORM:
        for j, network in _representations(g, node.operands[0], NetworkNode):
            if network.star_incidence:
                _equate(g, i, OperationNode(Signature(), Op.WIRE_NORM, (j,)))
    elif node.kind is QueryKind.TRACE:
        for _, form in _representations(g, node.operands[0], OperationNode):
            if form.op is Op.WIRE_NORMAL:
                _equate(g, i, OperationNode(Signature(), Op.WIRE_TRACE, form.parts))


@network_rewrite(
    statement="Compute a weighted Gram diagonal from the squared star factors.",
    proof="Structax.Hypergraph.network_wire_variance",
)
def wire_variance(g, i, node):
    if not isinstance(node, QueryNode) or node.kind is not QueryKind.DIAGONAL:
        return
    for _, form in _representations(g, node.operands[0], OperationNode):
        if form.op is Op.WIRE_NORMAL:
            (basis,) = form.parts
            for j, network in _representations(g, basis, NetworkNode):
                _variance(g, i, j, network, None)
        elif form.op is Op.PRODUCT:
            _product_variance(g, i, form.parts)


rules = (
    wire_gram,
    wire_variance,
    inverse_product_cancellation,
    diagonal_wire_fusion,
    circulant_diagonalization,
    shared_basis_congruence,
    kronecker_factorization,
    woodbury_inverse,
    sylvester_schur,
    tucker_action,
    query_lowering,
)
