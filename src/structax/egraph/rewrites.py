"""Oriented rewrites. Rules introduce witnesses for a match and never distribute sums."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

from ..algebra import Signature, Space
from .graph import (
    AtomNode,
    FactoredNode,
    HypergraphNode,
    InverseNode,
    NodeLimit,
    QueryNode,
    SumNode,
    subnetwork,
)


def _forms(g, i, *forms):
    return sorted(
        (n for n in g[i].nodes if isinstance(n, FactoredNode) and n.form in forms), key=repr
    )


def _factor(g, sig, form, *parts):
    return g.add(FactoredNode(sig, form, tuple(parts)))


def _equate(g, i, n):
    return g.union(i, g.add(n))


def _scaled(g, i, w):
    return g.add(SumNode(g[i].signature, ((w, i),)))


def _coefficient(g, w):
    return g.add(AtomNode(Signature(), "scalar", w))


def circulant(g, i, node):
    if not isinstance(node, AtomNode) or node.kind != "circulant":
        return
    s = node.signature
    if s.dom != s.cod or len(s.dom) != 1:
        return
    # Column storage is independent of the resulting matrix's equivalence class.
    column = g.add(
        AtomNode(
            Signature(cod=s.cod), "circulant_column", node.key, (("storage_entries", s.cod.size),)
        )
    )
    q = g.add(AtomNode(s, "fourier_adjoint", s, (("unitary", True),)))
    spectrum = _factor(g, s, "fourier_spectrum", column)
    _equate(g, i, FactoredNode(s, "fft_diag", (q, spectrum)))


def shared_basis(g, i, node):
    if isinstance(node, SumNode):
        groups = defaultdict(list)
        for w, j in node.terms:
            seen = set()
            for form in _forms(g, j, "basis", "fft_diag"):
                q, middle = form.parts
                if q not in seen and g[q].facts.isometry:
                    groups[q].append((w, j, middle))
                    seen.add(q)
        for q, group in groups.items():
            if len(group) < 2:
                continue
            middle = g.add(SumNode(g[group[0][2]].signature, tuple((w, m) for w, _, m in group)))
            result = _factor(g, node.signature, "basis", q, middle)
            skip = {j for _, j, _ in group}
            rest = tuple((w, j) for w, j in node.terms if j not in skip)
            g.union(i, g.add(SumNode(node.signature, (*rest, (1, result)))) if rest else result)
    if isinstance(node, InverseNode):
        for form in _forms(g, node.operand, "basis", "fft_diag"):
            q, m = form.parts
            if g[q].facts.unitary:
                inv = g.add(InverseNode(g[m].signature, m))
                _equate(g, i, FactoredNode(node.signature, "basis", (q, inv)))
    if not isinstance(node, HypergraphNode):
        return
    h = node
    ids = h.child_eclasses
    sigs = [g[j].signature for j in ids]
    # Peel a generator and its adjoint off the two ordered boundaries.
    if len(ids) >= 2:
        for left, (s, p) in enumerate(zip(sigs, h.ports, strict=True)):
            if (
                h.conjugated[left]
                or p[: len(s.cod)] != h.cod_ports
                or not g[ids[left]].facts.isometry
            ):
                continue
            for r, t in enumerate(h.ports):
                if ids[r] != ids[left] or not h.conjugated[r] or t[: len(s.cod)] != h.dom_ports:
                    continue
                remaining = tuple(k for k in range(len(ids)) if k not in (left, r))
                rows, cols = p[len(s.cod) :], t[len(s.cod) :]
                exterior = h.cod_ports + h.dom_ports
                interior = rows + cols + sum((h.ports[k] for k in remaining), ())
                if (
                    len(set(exterior)) != len(exterior)
                    or set(exterior).intersection(interior)
                    or any(h.wire_weights[w] is not None for w in exterior)
                ):
                    continue
                middle = subnetwork(g, h, remaining, rows, cols, scalar=h.scalar)
                _equate(g, i, FactoredNode(h.signature, "basis", (ids[left], middle)))
    order = h.chain(sigs)
    if len(order) < 2 or any(h.conjugated):
        return
    choices = [dict(f.parts for f in _forms(g, ids[k], "basis", "fft_diag")) for k in order]
    for q in sorted(set.intersection(*(set(t) for t in choices))):
        if not g[q].facts.isometry:
            continue
        parts = tuple(t[q] for t in choices)
        s = g[parts[0]].signature
        middle = _factor(g, s, "product", *parts)
        _equate(g, i, FactoredNode(h.signature, "basis", (q, middle)))


def kronecker(g, i, node):
    if isinstance(node, HypergraphNode) and node.signature.dom == node.signature.cod:
        groups = sorted(node.connectivity.components, key=lambda c: c.rows)
        if len(groups) < 2 or any(not c.rows or c.rows != c.cols for c in groups):
            return
        parts = tuple(
            subnetwork(
                g,
                node,
                c.factors,
                tuple(node.cod_ports[j] for j in c.rows),
                tuple(node.dom_ports[j] for j in c.cols),
                scalar=node.scalar if k == 0 else 1,
            )
            for k, c in enumerate(groups)
        )
        order = sum((c.rows for c in groups), ())
        if order == tuple(range(len(order))):
            _equate(g, i, FactoredNode(node.signature, "kron_parts", parts))
        else:
            space = Space(tuple(node.signature.cod[j] for j in order))
            k = _factor(g, Signature(space, space), "kron_parts", *parts)
            permutation = g.add(AtomNode(Signature(), "axis_order", order))
            _equate(g, i, FactoredNode(node.signature, "permuted_kron", (k, permutation)))
    if isinstance(node, InverseNode):
        for form in _forms(g, node.operand, "kron_parts"):
            parts = tuple(g.add(InverseNode(g[j].signature, j)) for j in form.parts)
            _equate(g, i, FactoredNode(node.signature, "kron_parts", parts))
        for form in _forms(g, node.operand, "permuted_kron"):
            k, p = form.parts
            inv = g.add(InverseNode(g[k].signature, k))
            _equate(g, i, FactoredNode(node.signature, "permuted_kron", (inv, p)))
    if (
        not isinstance(node, QueryNode)
        or node.method
        or node.kind not in ("logdet", "slogdet", "eigvals")
    ):
        return
    (op,) = node.operands
    if isinstance(node, QueryNode) and node.kind == "logdet" and not g[op].facts.positive_definite:
        return
    for form in _forms(g, op, "permuted_kron"):
        g.union(i, g.add(QueryNode(node.kind, (form.parts[0],))))
    for form in _forms(g, op, "kron_parts"):
        if (
            node.kind == "eigvals"
            and g[op].facts.hermitian
            and not all(g[j].facts.hermitian for j in form.parts)
        ):
            continue
        dims = [g[j].signature.cod.size for j in form.parts]
        powers = tuple(prod(dims[:k] + dims[k + 1 :]) for k in range(len(dims)))
        kind = node.kind
        if kind == "logdet" and not all(g[j].facts.positive_definite for j in form.parts):
            # A positive product may have two negative-definite factors. Combine
            # signed determinants in that case, without taking invalid component logs.
            kind = "slogdet"
        results = tuple(g.add(QueryNode(kind, (j,))) for j in form.parts)
        if kind == "logdet":
            _equate(g, i, SumNode(Signature(), tuple(zip(powers, results, strict=True))))
        elif kind == "slogdet":
            # Combine signs by exponentiation and log magnitudes by a weighted sum.
            coeffs = tuple(_coefficient(g, p) for p in powers)
            _equate(g, i, FactoredNode(g[i].signature, "kron_" + node.kind, results + coeffs))
        else:
            _equate(g, i, FactoredNode(g[i].signature, "eigenvalue_products", results))


def _solver(g, i):
    """A reusable representation that supports solves and determinants."""
    s = g[i].signature
    if s.cod == s.dom and (
        g[i].facts.diagonal_axes == frozenset(range(len(s.dom)))
        or any(isinstance(n, AtomNode) and n.kind == "triangular" for n in g[i].nodes)
    ):
        return i
    return _factor(g, s, "cholesky" if g[i].facts.positive_definite else "lu", i)


def woodbury(g, i, node):
    inverse = isinstance(node, InverseNode)
    if not inverse and not (
        isinstance(node, QueryNode)
        and node.method is None
        and node.kind in ("solve", "logdet", "slogdet", "sample")
    ):
        return
    op = node.operand if inverse else node.operands[0]
    if isinstance(node, QueryNode) and node.kind == "logdet" and not g[op].facts.positive_definite:
        return
    s = g[op].signature
    for expr in tuple(g[op].nodes):
        if not isinstance(expr, SumNode) or len(expr.terms) != 2:
            continue
        for (a, d), (b, m) in (expr.terms, expr.terms[::-1]):
            # A singular diagonal base can have a nonsingular update.
            if not g[d].facts.invertible:
                continue
            for h in tuple(g[m].nodes):
                if not isinstance(h, HypergraphNode):
                    continue
                for bond, left, r in h.cut_sides():
                    if bond.space.size >= s.dom.size:
                        continue
                    # Assign each cut weight once, on the left side.
                    u = subnetwork(g, h, left, h.cod_ports, bond.wires, scalar=h.scalar)
                    v = subnetwork(g, h, r, bond.wires, h.dom_ports, unweight=bond.wires)
                    if not inverse and node.kind == "sample":
                        if (
                            g[d].facts.bandwidth == (0, 0)
                            and g[d].facts.positive_definite
                            and a == 1
                        ):
                            _equate(
                                g,
                                i,
                                FactoredNode(
                                    g[i].signature,
                                    "sample_update",
                                    (d, _scaled(g, u, b), v, *node.operands[1:]),
                                ),
                            )
                        continue
                    base = _solver(g, _scaled(g, d, a))
                    u = _scaled(g, u, b)
                    x = _factor(g, g[u].signature, "solve_columns", base, u)
                    small = Signature(bond.space, bond.space)
                    c = _factor(g, small, "capacitance", v, x)  # I + V X
                    lu = _factor(g, small, "lu", c)
                    if inverse or node.kind == "solve":
                        # y -> z - X solve(C, V z), where z = solve(D, y).
                        inv = _factor(g, s, "woodbury", base, x, lu, v)
                        if inverse:
                            g.union(i, inv)
                        else:
                            _equate(g, i, QueryNode("apply", (inv, node.operands[1]), "factored"))
                    else:
                        terms = tuple(
                            g.add(QueryNode("slogdet", (j,), "factored")) for j in (base, lu)
                        )
                        _equate(g, i, FactoredNode(g[i].signature, node.kind + "_lemma", terms))


def sylvester(g, i, node):
    if not isinstance(node, SumNode) or len(node.terms) < 2:
        return
    shift = sum(w for w, j in node.terms if g[j].facts.identity)
    terms = [(w, j) for w, j in node.terms if not g[j].facts.identity]
    if not terms:
        return
    choices = [
        {tuple(g[j].signature for j in f.parts): f for f in _forms(g, j, "kron_parts")}
        for _, j in terms
    ]
    for axes in sorted(set.intersection(*(set(t) for t in choices)), key=repr):
        forms = tuple(t[axes] for t in choices)
        if len(forms) == 1 and shift:
            schurs = tuple(_factor(g, g[j].signature, "schur", j) for j in forms[0].parts)
            _equate(
                g,
                i,
                FactoredNode(
                    node.signature,
                    "shifted_kron_schur",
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
                    _factor(g, s, "schur", g.add(SumNode(s, tuple(group))))
                    for s, group in zip(axes, groups, strict=True)
                )
                _equate(
                    g,
                    i,
                    FactoredNode(
                        node.signature, "sylvester_schur", (_coefficient(g, shift), *schurs)
                    ),
                )


def queries(g, i, node):
    if not isinstance(node, QueryNode) or node.method:
        return
    op = node.operands[0]
    if node.kind == "logdet" and not g[op].facts.positive_definite:
        return
    if node.kind == "diagonal":
        for inv in tuple(g[op].nodes):
            if isinstance(inv, InverseNode):
                solver = _solver(g, inv.operand)
                _equate(g, i, FactoredNode(g[i].signature, "inverse_diagonal", (solver,)))
    if node.kind in ("solve", "slogdet", "logdet"):
        solver = _solver(g, op)
        _equate(g, i, QueryNode(node.kind, (solver, *node.operands[1:]), "factored"))
        if node.kind == "solve":
            inv = g.add(InverseNode(g[op].signature, op))
            if _forms(g, inv, "basis", "kron_parts", "permuted_kron", "woodbury"):
                _equate(g, i, QueryNode("apply", (inv, node.operands[1]), "factored"))


def tucker(g, i, node):
    """Push each Kronecker mode into the corresponding Tucker factor matrix."""
    if not isinstance(node, QueryNode) or node.method or node.kind not in ("apply", "solve"):
        return
    op, rhs = node.operands
    for kron in _forms(g, op, "kron_parts"):
        axes = kron.parts
        if any(len(g[a].signature.cod) != 1 or len(g[a].signature.dom) != 1 for a in axes):
            continue
        for h in tuple(g[rhs].nodes):
            if not isinstance(h, HypergraphNode) or h.dom_ports or h.scalar != 1:
                continue
            if len(h.ports) != len(axes) + 1 or len(h.cod_ports) != len(axes):
                continue
            if any(h.conjugated) or any(h.wire_weights):
                continue
            modes = []
            inner = []
            for w in h.cod_ports:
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
                if len(rest) != 1 or len(set(inner)) != len(inner) or set(inner) & set(h.cod_ports):
                    continue
                (core,) = rest
                if sorted(inner) != sorted(h.ports[core]):
                    continue
                c = subnetwork(g, h, (core,), tuple(inner), ())
                factors = []
                for a, j, w, r in zip(axes, modes, h.cod_ports, inner, strict=True):
                    u = subnetwork(g, h, (j,), (w,), (r,))
                    factors.append(g.add(QueryNode(node.kind, (a, u))))
                _equate(g, i, FactoredNode(g[i].signature, "tucker", (c, *factors)))


def inverse_product(g, i, node):
    """Cancel inverse pairs and selection embeddings, retaining their validity checks."""
    if not isinstance(node, FactoredNode) or node.form != "product" or len(node.parts) != 2:
        return
    a, b = node.parts
    # Adjoint contiguous selections with the same interval compose to identity.
    # Keep both children in the witness so execution checks each index array.
    picks, embeddings = (
        {
            dict(n.meta)["interval"]
            for n in g[part].nodes
            if isinstance(n, AtomNode)
            and n.kind == "selection"
            and dict(n.meta).get("embedding") is embedding
        }
        for part, embedding in ((a, False), (b, True))
    )
    if picks & embeddings:
        _equate(g, i, FactoredNode(node.signature, "checked_identity", (a, b)))
        return
    if a == b and g[a].facts.hermitian and g[a].facts.unitary:
        _equate(g, i, FactoredNode(node.signature, "checked_identity", (a, b)))
        return
    for op, inverse in ((a, b), (b, a)):
        if g[op].facts.invertible and InverseNode(g[op].signature, op) in g[inverse].nodes:
            _equate(g, i, FactoredNode(node.signature, "checked_identity", (a, b)))
            return


def diagonal_wire(g, i, node):
    if (
        not isinstance(node, HypergraphNode)
        or node.ports
        or len(node.wire_axes) != 1
        or node.cod_ports != (0,)
        or node.dom_ports != (0,)
    ):
        return
    (weight,) = node.wire_weights
    leaf = g.add(
        AtomNode(
            node.signature,
            "diagonal" if weight else "identity",
            ("spider", node.wire_axes[0], weight),
        )
    )
    g.union(i, _scaled(g, leaf, node.scalar))


DEFAULT_RULES = (
    inverse_product,
    diagonal_wire,
    circulant,
    shared_basis,
    kronecker,
    woodbury,
    sylvester,
    tucker,
    queries,
)


@dataclass(frozen=True)
class Saturation:
    iterations: int
    reason: str


def saturate(egraph, rules=DEFAULT_RULES, *, max_iters=16, max_nodes=2000):
    if min(max_nodes, max_iters) < 0:
        raise ValueError("negative saturation limit")
    egraph.rebuild()
    previous = egraph.node_limit
    egraph.node_limit = max_nodes if previous is None else min(previous, max_nodes)
    try:
        for count in range(1, max_iters + 1):
            revision = egraph.revision
            snapshot = [
                (i, n) for i, c in egraph.classes.items() for n in sorted(c.nodes, key=repr)
            ]
            try:
                for i, n in snapshot:
                    for rule in rules:
                        rule(egraph, egraph.find(i), n)
            except NodeLimit:
                egraph.rebuild()
                return Saturation(count, "max_nodes")
            egraph.rebuild()
            if revision == egraph.revision:
                return Saturation(count, "fixed_point")
        return Saturation(max_iters, "max_iters")
    finally:
        egraph.node_limit = previous
