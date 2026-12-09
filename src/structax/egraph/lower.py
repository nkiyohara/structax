"""Lower public linear maps and queries into one typed network DAG."""

from ..algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace
from ..algebra.einsum_ops import tensor_signature
from ..errors import Unsupported
from ..operators import (
    Applied,
    BlockDiagonal,
    Factored,
    Guarded,
    ImagPart,
    Inverse,
    Kronecker,
    Operator,
    Product,
    RealPart,
    Sum,
)
from ..operators.expressions import is_real
from ..properties import hermitian, symmetric
from ..queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Eigenvalues,
    LogAbsDet,
    LogDet,
    Norm,
    QuadraticForm,
    Sample,
    SLogDet,
    Trace,
    action_shape,
)
from .graph import (
    DirectSumNode,
    FunctionNode,
    InverseNode,
    LeafKind,
    LeafNode,
    Op,
    OperationNode,
    QueryKind,
    QueryNode,
    SumNode,
    _with_status,
    add_leaf,
    add_network,
)
from .properties import EClassFacts, merge_facts


def flat_space(shape):
    return TensorSpace(tuple(Axis(n) for n in shape))


def matrix_signature(op):
    m, n = op.shape
    return Signature(inputs=flat_space((n,)), outputs=flat_space((m,)))


def reshape(graph, node, signature):
    before = graph[node].signature
    if before == signature:
        return node
    if (before.outputs.size, before.inputs.size) != (signature.outputs.size, signature.inputs.size):
        raise ValueError(f"Incompatible matrix cuts {before} and {signature}")
    return graph.add(OperationNode(signature, Op.RESHAPE, (node,)))


def _factor(graph, factor):
    if isinstance(
        factor.value,
        (
            TensorNetwork,
            Factored,
            Guarded,
            Sum,
            Product,
            Inverse,
            Applied,
            Kronecker,
            RealPart,
            ImagPart,
            BlockDiagonal,
        ),
    ) or (isinstance(factor.value, Operator) and factor.value.known_inverse() is not None):
        node = reshape(graph, lower_operator(graph, factor.value), factor.signature)
        graph[node].facts = merge_facts(
            graph[node].facts, EClassFacts(properties=factor.known_properties)
        )
        return node
    node = add_leaf(graph, factor)
    if isinstance(factor.value, Operator) and factor.value.properties:
        graph.promise_sources[id(factor.value)] = node
    return node


def lower_operator(graph, op):
    """Keep visible contractions, sums, inverses and products available for rewriting."""
    sig = matrix_signature(op)
    if isinstance(op, (Factored, Guarded)):
        node = _with_status(graph, lower_operator(graph, op.operator), op)
    elif isinstance(op, TensorNetwork):
        node = add_network(graph, op, lift=_factor)
    elif (inverse := op.known_inverse()) is not None:
        source = lower_operator(graph, inverse)
        node = graph.add(InverseNode(sig, source))
        graph.union(node, add_leaf(graph, TensorNode(op, sig, (0, 1))))
    elif isinstance(op, Inverse):
        child = lower_operator(graph, op.operand)
        before = graph[child].signature
        if before.inputs != before.outputs:
            child = reshape(graph, child, sig)
        node = reshape(graph, graph.add(InverseNode(graph[child].signature, child)), before.T)
    elif isinstance(op, Applied):
        child = lower_operator(graph, op.operand)
        before = graph[child].signature
        if before.inputs != before.outputs:
            child = reshape(graph, child, sig)
        node = graph.add(
            FunctionNode(graph[child].signature, op.function.name, child, (op.function.exponent,))
        )
        node = reshape(graph, node, before)
    elif isinstance(op, Sum):
        parts = [lower_operator(graph, term) for term in op.terms]
        sig = tensor_signature(op)
        terms = []
        for w, j in zip(op.weights, parts, strict=True):
            j = reshape(graph, j, sig)
            if hasattr(w, "shape"):
                weight = graph.add(LeafNode(Signature(), LeafKind.DENSE, graph.bind(w)))
                j = graph.add(OperationNode(sig, Op.SCALE, (weight, j)))
                w = 1
            terms.append((w, j))
        node = graph.add(SumNode(sig, tuple(terms)))
    elif isinstance(op, (Product, Kronecker)):
        parts = tuple(lower_operator(graph, f) for f in op.factors)
        if isinstance(op, Product):
            parts = tuple(
                reshape(graph, j, matrix_signature(f))
                for j, f in zip(parts, op.factors, strict=True)
            )
            node = graph.add(OperationNode(sig, Op.PRODUCT, parts))
        else:
            inputs, outputs = (
                TensorSpace(tuple(a for j in parts for a in getattr(graph[j].signature, side).axes))
                for side in ("inputs", "outputs")
            )
            node = graph.add(
                OperationNode(Signature(inputs=inputs, outputs=outputs), Op.KRONECKER, parts)
            )
    elif isinstance(op, BlockDiagonal):
        node = graph.add(DirectSumNode(sig, tuple(lower_operator(graph, b) for b in op.blocks)))
    elif isinstance(op, (RealPart, ImagPart)):
        child = lower_operator(graph, op.operand)
        node = graph.add(
            OperationNode(graph[child].signature, Op.IMAG if op.imaginary else Op.REAL, (child,))
        )
    else:
        node = add_leaf(graph, TensorNode(op, sig, (0, 1)))
    if op.properties:
        graph.promise_sources[id(op)] = node
        graph[node].facts = merge_facts(graph[node].facts, EClassFacts(properties=op.properties))
    facts = graph[node].facts
    if is_real(op.dtype) and (facts.symmetric or facts.hermitian):
        graph[node].facts = merge_facts(
            facts, EClassFacts(properties=frozenset({symmetric, hermitian}))
        )
    return node


def lower_query(graph, query):
    return _with_status(graph, _query_node(graph, query), query)


def _query_node(graph, query):
    if isinstance(query, Operator):
        return graph.add(QueryNode(QueryKind.CONTRACT, (lower_operator(graph, query),)))
    op = query.operator
    if query.method is not None:
        raise Unsupported(f"Network lowering for method {query.method} is unavailable")
    if type(query) in (Apply, QuadraticForm):
        solve = isinstance(op, Inverse)
        a = lower_operator(graph, op.operand if solve else op)
        if solve and graph[a].signature.inputs != graph[a].signature.outputs:
            a = reshape(graph, a, matrix_signature(op.operand))
        outputs = graph[a].signature.outputs if solve else graph[a].signature.inputs
        b = query.vector
        # Vectors have flattened coordinates at the Operator boundary.
        _, columns = action_shape(op, b)
        sig = Signature(inputs=flat_space(columns), outputs=outputs)
        if isinstance(b, TensorNetwork):
            split = len(b.signature.axes) - len(columns)
            state = b._recut(range(split), range(split, len(b.signature.axes)))
            rhs = reshape(graph, lower_operator(graph, state), sig)
        elif isinstance(b, Operator):
            rhs = reshape(graph, lower_operator(graph, b), sig)
        else:
            flat = Signature(
                inputs=sig.inputs, outputs=flat_space(b.shape[: len(b.shape) - len(columns)])
            )
            rhs = reshape(graph, graph.add(LeafNode(flat, LeafKind.DENSE, graph.bind(b))), sig)
        action = graph.add(QueryNode(QueryKind.SOLVE if solve else QueryKind.APPLY, (a, rhs)))
        if isinstance(query, QuadraticForm):
            return graph.add(
                OperationNode(Signature(inputs=sig.inputs), Op.QUADRATIC_FORM, (rhs, action))
            )
        return action
    if (
        isinstance(query, Norm)
        and query.ord == "fro"
        and isinstance(op, TensorNetwork)
        and op.star_incidence()
    ):
        return graph.add(QueryNode(QueryKind.FROBENIUS_NORM, (lower_operator(graph, op),)))
    a = lower_operator(graph, op)
    if (
        isinstance(query, (SLogDet, LogAbsDet, LogDet, Trace, DiagonalEntries, Eigenvalues, Sample))
        and graph[a].signature.outputs != graph[a].signature.inputs
    ):
        a = reshape(graph, a, matrix_signature(op))
    if isinstance(query, Sample):
        key = graph.add(LeafNode(Signature(), LeafKind.KEY, graph.bind(query.key)))
        return graph.add(QueryNode(QueryKind.SAMPLE, (a, key), parameter=query.num_samples))
    kinds = {
        DenseEntries: "contract",
        Trace: "trace",
        DiagonalEntries: "diagonal",
        Eigenvalues: "eigenvalues",
        LogDet: "logdet",
        SLogDet: "slogdet",
        LogAbsDet: "slogdet",
    }
    if type(query) not in kinds:
        raise Unsupported(f"Network lowering for {type(query).__name__} is unavailable")
    if isinstance(query, DiagonalEntries) and (query.offset or op.shape[0] != op.shape[1]):
        # An offset indexes the flattened matrix coordinates.
        return graph.add(
            QueryNode(
                QueryKind.OFFSET_DIAGONAL,
                (reshape(graph, a, matrix_signature(op)),),
                parameter=query.offset,
            )
        )
    return graph.add(QueryNode(kinds[type(query)], (a,)))
