"""Lower public linear maps and queries into one typed relational DAG."""

from ..algebra import Axis, Factor, OpenHypergraph, Signature, Space
from ..algebra.einsum import tensor_signature
from ..errors import Unsupported
from ..operators import (
    Applied,
    BlockDiagonal,
    Component,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Product,
    Sum,
    same,
)
from ..properties import implied
from ..queries import (
    Apply,
    Diag,
    Eigvals,
    LogAbsDet,
    LogDet,
    Matrix,
    Norm,
    Quad,
    Sample,
    SLogDet,
    Trace,
    action_shape,
)
from .graph import (
    AtomNode,
    DirectSumNode,
    FactoredNode,
    FunctionNode,
    InverseNode,
    QueryNode,
    SumNode,
    _with_status,
    add_hypergraph,
    add_leaf,
)
from .properties import atom_facts


def space(shape):
    return Space(tuple(Axis(n) for n in shape))


def matrix_signature(op):
    m, n = op.shape
    return Signature(space((n,)), space((m,)))


def reshape(graph, node, signature):
    before = graph[node].signature
    if before == signature:
        return node
    if (before.cod.size, before.dom.size) != (signature.cod.size, signature.dom.size):
        raise ValueError(f"Incompatible matrix cuts {before} and {signature}")
    return graph.add(FactoredNode(signature, "reshape", (node,)))


def _factor(graph, factor):
    if isinstance(
        factor.value,
        (
            OpenHypergraph,
            Factored,
            Sum,
            Product,
            Inverse,
            Applied,
            Kronecker,
            Component,
            BlockDiagonal,
        ),
    ) or (isinstance(factor.value, Operator) and factor.value.explicit_inverse() is not None):
        return reshape(graph, operator_node(graph, factor.value), factor.signature)
    return add_leaf(graph, factor)


def operator_node(graph, op):
    """Keep visible contractions, sums, inverses and products available for rewriting."""
    sig = matrix_signature(op)
    if isinstance(op, Factored):
        node = _with_status(graph, operator_node(graph, op.original), op)
    elif isinstance(op, OpenHypergraph):
        node = add_hypergraph(graph, op, lift=_factor)
        if (basis := op.gram_operand()) is not None:
            normal = graph.add(
                FactoredNode(op.signature, "spider_normal", (operator_node(graph, basis),))
            )
            node = graph.union(node, normal)
    elif (inverse := op.explicit_inverse()) is not None:
        source = operator_node(graph, inverse)
        node = graph.add(InverseNode(sig, source))
        graph.union(node, add_leaf(graph, Factor(op, sig, (0, 1))))
    elif isinstance(op, Inverse):
        child = operator_node(graph, op.operand)
        before = graph[child].signature
        if before.dom != before.cod:
            child = reshape(graph, child, sig)
        node = reshape(graph, graph.add(InverseNode(graph[child].signature, child)), before.T)
    elif isinstance(op, Applied):
        child = operator_node(graph, op.operand)
        before = graph[child].signature
        if before.dom != before.cod:
            child = reshape(graph, child, sig)
        node = graph.add(
            FunctionNode(graph[child].signature, op.function.name, child, (op.function.exponent,))
        )
        node = reshape(graph, node, before)
    elif isinstance(op, Sum):
        parts = [operator_node(graph, term) for term in op.terms]
        sig = tensor_signature(op)
        terms = []
        for w, j in zip(op.weights, parts, strict=True):
            j = reshape(graph, j, sig)
            if hasattr(w, "shape"):
                weight = graph.add(AtomNode(Signature(), "dense", graph.bind(w)))
                j = graph.add(FactoredNode(sig, "scale", (weight, j)))
                w = 1
            terms.append((w, j))
        node = graph.add(SumNode(sig, tuple(terms)))
    elif isinstance(op, (Product, Kronecker)):
        parts = tuple(operator_node(graph, f) for f in op.factors)
        if isinstance(op, Product):
            parts = tuple(
                reshape(graph, j, matrix_signature(f))
                for j, f in zip(parts, op.factors, strict=True)
            )
            node = graph.add(FactoredNode(sig, "product", parts))
        else:
            dom, cod = (
                Space(tuple(a for j in parts for a in getattr(graph[j].signature, side).axes))
                for side in ("dom", "cod")
            )
            node = graph.add(FactoredNode(Signature(dom, cod), "kron_parts", parts))
    elif isinstance(op, BlockDiagonal):
        node = graph.add(DirectSumNode(sig, tuple(operator_node(graph, b) for b in op.blocks)))
    elif isinstance(op, Component):
        child = operator_node(graph, op.operand)
        node = graph.add(
            FactoredNode(graph[child].signature, "imag" if op.imaginary else "real", (child,))
        )
    else:
        node = add_leaf(graph, Factor(op, sig, (0, 1)))
    if op.properties:
        facts = atom_facts(
            graph[node].signature, "", {p.name: True for p in implied(op.properties)}
        )
        graph[node].facts = graph[node].facts.merge(facts)
    return node


def query_node(graph, query):
    return _with_status(graph, _query_node(graph, query), query)


def _query_node(graph, query):
    if isinstance(query, Operator):
        return graph.add(QueryNode("contract", (operator_node(graph, query),)))
    op = query.operator
    if query.method is not None:
        raise Unsupported(f"Relational lowering for method {query.method} is unavailable")
    if type(query) in (Apply, Quad):
        solve = isinstance(op, Inverse)
        a = operator_node(graph, op.operand if solve else op)
        if solve and graph[a].signature.dom != graph[a].signature.cod:
            a = reshape(graph, a, matrix_signature(op.operand))
        cod = graph[a].signature.cod if solve else graph[a].signature.dom
        b = query.vector
        # Vectors have flattened coordinates at the Operator boundary.
        _, columns = action_shape(op, b)
        sig = Signature(space(columns), cod)
        if isinstance(b, OpenHypergraph):
            split = len(b.signature.axes) - len(columns)
            state = b.repartition(range(split), range(split, len(b.signature.axes)))
            rhs = reshape(graph, operator_node(graph, state), sig)
        elif isinstance(b, Operator):
            rhs = reshape(graph, operator_node(graph, b), sig)
        else:
            flat = Signature(sig.dom, space(b.shape[: len(b.shape) - len(columns)]))
            rhs = reshape(graph, graph.add(AtomNode(flat, "dense", graph.bind(b))), sig)
        action = graph.add(QueryNode("solve" if solve else "apply", (a, rhs)))
        if isinstance(query, Quad):
            return graph.add(FactoredNode(Signature(dom=sig.dom), "quadratic", (rhs, action)))
        return action
    if isinstance(op, OpenHypergraph):
        if isinstance(query, Norm) and query.ord == "fro" and op.spokes:
            return graph.add(FactoredNode(Signature(), "spider_norm", (operator_node(graph, op),)))
        if isinstance(query, (Trace, Diag)) and (basis := op.gram_operand()) is not None:
            if isinstance(query, Trace):
                return graph.add(
                    FactoredNode(Signature(), "spider_trace", (operator_node(graph, basis),))
                )
            if not query.offset and (basis.spokes.rows is None or basis.spokes.cols is None):
                return _variance(graph, basis, Identity(basis.shape[0]), ())
    if isinstance(query, Diag) and not query.offset and isinstance(op, Product):
        parts = op.factors
        transform = ()
        if len(parts) >= 4 and isinstance(parts[-1], Kronecker) and same(parts[0], parts[-1].H):
            transform = parts[-1].factors
            parts = parts[1:-1]
        if (
            len(parts) in (2, 3)
            and isinstance(basis := parts[-1], OpenHypergraph)
            and basis.spokes
            and same(parts[0], basis.H)
            and (len(parts) == 2 or isinstance(parts[1], (Identity, Diagonal)))
            and (basis.spokes.rows is None or basis.spokes.cols is None)
            and (
                not transform
                or (
                    basis.spokes.rows is None
                    and tuple(q.shape[0] for q in transform) == basis.dom.shape
                )
            )
        ):
            return _variance(
                graph, basis, parts[1] if len(parts) == 3 else Identity(basis.shape[0]), transform
            )
    a = operator_node(graph, op)
    if (
        isinstance(query, (SLogDet, LogAbsDet, LogDet, Trace, Diag, Eigvals, Sample))
        and graph[a].signature.cod != graph[a].signature.dom
    ):
        a = reshape(graph, a, matrix_signature(op))
    if isinstance(query, Sample):
        key = graph.add(AtomNode(Signature(), "key", graph.bind(query.key)))
        return graph.add(QueryNode("sample", (a, key), parameter=query.count))
    kinds = {
        Matrix: "contract",
        Trace: "trace",
        Diag: "diagonal",
        Eigvals: "eigvals",
        LogDet: "logdet",
        SLogDet: "slogdet",
        LogAbsDet: "slogdet",
    }
    if type(query) not in kinds:
        raise Unsupported(f"Relational lowering for {type(query).__name__} is unavailable")
    if isinstance(query, Diag) and (query.offset or op.shape[0] != op.shape[1]):
        # An offset indexes the flattened matrix coordinates.
        return graph.add(
            QueryNode(
                "offset_diagonal",
                (reshape(graph, a, matrix_signature(op)),),
                parameter=query.offset,
            )
        )
    return graph.add(QueryNode(kinds[type(query)], (a,)))


def _variance(graph, basis, weights, transform):
    space_out = Space(tuple(Axis(q.shape[1]) for q in transform)) if transform else basis.dom
    parts = tuple(operator_node(graph, op) for op in (basis, weights, *transform))
    return graph.add(FactoredNode(Signature(cod=space_out), "spider_variance", parts))
