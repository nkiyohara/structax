"""Analytical derivatives of tensor contractions and matrix queries on their wires."""

from ... import kernels
from ...algebra import Axis, Signature, TensorNetwork, TensorSpace, Wire
from ...algebra.autodiff import pair_networks
from ...calculus import tangents
from ...calculus.derivatives import (
    apply_pullback,
    dense_entries_pullback,
    diagonal_pullback,
    has_nested_action,
    nested_trace_pullback,
    quadratic_form_pullback,
    trace_pullback,
)
from ...calculus.derivatives import pair as _pair
from ...calculus.network import (
    diagonal_environment,
    generator_directions,
    network_directions,
    network_entries,
    network_entries_pairing,
    network_entries_tangent,
    network_rhs,
    operator_scalar,
    sum_directions,
)
from ...calculus.norms import norm_pullback, norm_tangent
from ...ir import ask, guard, require
from ...operators import diag, selection
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Norm,
    QuadraticForm,
    TensorEntries,
    Trace,
    action_shape,
)
from ...rules.core import Pullback, Rule, pullback, tangent


def _wire_query(query):
    return isinstance(query.operator, TensorNetwork) and query.method is None


@pullback(TensorEntries, where=_wire_query, proof="Structax.Hypergraph.hole_vjp_trace_identity")
def contract_pullback(query, value, cotangent, *, original):
    """Pair each varied generator or wire weight with its fixed contraction environment."""
    return Pullback({}, network_entries_pairing(original.operator, cotangent, fixed=query.operator))


@pullback(
    DenseEntries,
    where=_wire_query,
    specializes=dense_entries_pullback,
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
)
def network_dense_entries_pullback(query, value, cotangent, *, original):
    """Read the flattened matrix cotangent in the tensor's original boundary coordinates."""
    return contract_pullback.body(query, value, cotangent, original=original)


def _diagonal_seed(operator, values, offset=0):
    m, n = operator.shape
    if not offset and operator.outputs == operator.inputs:
        ports = tuple(range(len(operator.outputs)))
        if not ports:
            return TensorNetwork.from_array(values.reshape(()))
        weights = TensorNetwork.from_array(
            values.reshape(operator.outputs.shape), signature=Signature(outputs=operator.outputs)
        )
        return TensorNetwork(weights.nodes, weights.wires, ports, ports)
    row, col = max(0, -offset), max(0, offset)
    length = int(values.shape[0])
    weights = diag(values)
    if row or length != m:
        weights = selection(slice(row, row + length), m).H @ weights
    if col or length != n:
        weights = weights @ selection(slice(col, col + length), n)
    return TensorNetwork.from_array(weights, signature=operator.signature)


@pullback(
    Trace,
    where=lambda q: _wire_query(q) and not has_nested_action(q.operator),
    specializes=trace_pullback,
    proof="Structax.Derivatives.trace",
)
def network_trace_pullback(query, value, cotangent, *, original):
    """Close corresponding row and column coordinates against the scalar trace seed."""
    operator = original.operator
    if operator.outputs == operator.inputs:
        ports = tuple(range(len(operator.outputs)))
        seed = TensorNetwork(
            TensorNetwork.from_array(cotangent).nodes,
            tuple(Wire(axis) for axis in operator.outputs),
            ports,
            ports,
        )
    else:
        seed = _diagonal_seed(operator, kernels.broadcast_to(cotangent, shape=operator.shape[:1]))
    return Pullback({}, operator_scalar(operator, seed, fixed=query.operator))


@pullback(
    Trace,
    where=lambda q: _wire_query(q) and has_nested_action(q.operator),
    specializes=nested_trace_pullback,
    proof="Structax.Derivatives.trace",
)
def network_nested_trace_pullback(query, value, cotangent, *, original):
    """Pair the diagonal trace seed with each generator's composed variation."""
    return network_trace_pullback.body(query, value, cotangent, original=original)


@pullback(
    DiagonalEntries,
    where=_wire_query,
    specializes=diagonal_pullback,
    proof="Structax.Protocols.entries_pairing",
)
def network_diagonal_pullback(query, value, cotangent, *, original):
    """Seed the tensor's flattened diagonal support at the requested offset."""
    if not int(cotangent.shape[0]):
        return Pullback({}, lambda _: kernels.constant(value=0, dtype="real"))
    operator = original.operator
    return Pullback(
        {},
        operator_scalar(
            operator, _diagonal_seed(operator, cotangent, query.offset), fixed=query.operator
        ),
    )


def _rhs_columns(query):
    _, columns = action_shape(query.operator, query.vector)
    return TensorSpace(tuple(Axis(int(size)) for size in columns))


@pullback(
    Apply,
    where=_wire_query,
    specializes=apply_pullback,
    proof="Structax.Derivatives.apply_pullback",
)
def network_apply_pullback(query, value, cotangent, *, original):
    """Join the output cotangent and conjugated right-hand side over the RHS columns."""
    operator, vector = original.operator, query.vector
    adjoint = ask(Apply(operator=operator.H, vector=cotangent), per_column=True).reshape(
        vector.shape
    )
    if not has_nested_action(operator):

        def pairing(varied):
            image = ask(Apply(operator=varied, vector=vector), per_column=True)
            return _pair(cotangent, image.reshape(cotangent.shape))

        return Pullback({"vector": adjoint}, pairing)

    columns = _rhs_columns(original)
    left = network_rhs(cotangent, operator.outputs, columns)
    right = network_rhs(vector, operator.inputs, columns)
    seed = left.compose(right.H)
    return Pullback({"vector": adjoint}, operator_scalar(operator, seed, fixed=query.operator))


@pullback(
    QuadraticForm,
    where=_wire_query,
    specializes=quadratic_form_pullback,
    proof="Structax.Derivatives.quad",
)
def network_quadratic_form_pullback(query, value, cotangent, *, original):
    """Seed each column with a weighted outer product and pull back both RHS occurrences."""
    operator, vector = original.operator, query.vector
    columns = _rhs_columns(original)
    col = network_rhs(vector, operator.inputs, columns)
    weighted = network_rhs(
        vector.reshape(operator.outputs.shape + columns.shape) * cotangent,
        operator.outputs,
        columns,
    )
    seed = weighted.compose(col.H)
    image = ask(Apply(operator=operator, vector=vector), per_column=True).reshape(vector.shape)
    row_vector = vector.reshape((operator.outputs.size, *columns.shape))
    adjoint = ask(Apply(operator=operator.H, vector=row_vector), per_column=True).reshape(
        vector.shape
    )
    gradient = kernels.conj(cotangent) * image + cotangent * adjoint
    return Pullback({"vector": gradient}, operator_scalar(operator, seed, fixed=query.operator))


@pullback(
    Norm,
    where=lambda q: _wire_query(q) and q.ord == "fro",
    specializes=norm_pullback,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def network_frobenius_pullback(query, value, cotangent, *, original):
    """Use the fixed network, scaled by its Frobenius norm, as the contraction seed."""
    operator = original.operator
    valid = require(value > 0)
    scale = cotangent / kernels.where(value > 0, value, 1)
    scalar = operator_scalar(operator, operator * scale, fixed=query.operator)
    return Pullback({}, lambda variable: guard(scalar(variable), valid))


@tangent(
    TensorEntries,
    where=_wire_query,
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
    reference="ContinuousMultilinearMap.hasFDerivAt and ContinuousMultilinearMap.linearDeriv_apply",
)
def network_contract_tangent(query, value, d, *, original):
    """Insert each direction in its generator or weight slot and sum by multilinearity."""
    return network_entries_tangent(original.operator, value, d)


@tangent(
    DenseEntries,
    where=_wire_query,
    specializes=tangents.dense_entries_tangent,
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
)
def network_dense_entries_tangent(query, value, d, *, original):
    """Read the directional contractions at the flattened matrix cut."""
    return network_entries_tangent(original.operator, value, d)


def _diagonal_direction(operator, row, col, length, *, main):
    if not main or operator.outputs != operator.inputs:
        indices = TensorSpace((Axis(int(length)),))
        lhs = TensorNetwork.from_array(
            selection(slice(int(row), int(row + length)), int(operator.shape[0])),
            signature=Signature(inputs=operator.outputs, outputs=indices),
        )
        rhs = TensorNetwork.from_array(
            selection(slice(int(col), int(col + length)), int(operator.shape[1])),
            signature=Signature(inputs=operator.inputs, outputs=indices),
        )
        operator = lhs.compose(operator).compose(rhs.H)
    return diagonal_environment(operator)


@tangent(
    Trace,
    where=lambda q: _wire_query(q) and not has_nested_action(q.operator),
    specializes=tangents.trace_tangent,
    proof="Structax.Derivatives.trace",
)
def network_trace_tangent(query, value, d, *, original):
    """Close the matching row and column coordinates of each directional contraction."""
    return sum_directions(
        (
            network_entries(
                _diagonal_direction(term, 0, 0, term.shape[0], main=True).sum(),
            )
            for term in network_directions(original.operator, d)
        ),
        value,
    )


@tangent(
    Trace,
    where=lambda q: _wire_query(q) and has_nested_action(q.operator),
    specializes=tangents.nested_trace_tangent,
    proof="Structax.Derivatives.nested_trace",
)
def network_nested_trace_tangent(query, value, d, *, original):
    """Trace the composed variation of a network with nonlinear generators."""
    return network_trace_tangent.body(query, value, d, original=original)


@tangent(
    DiagonalEntries,
    where=_wire_query,
    specializes=tangents.diagonal_tangent,
    proof="Structax.Derivatives.diag",
)
def network_diagonal_tangent(query, value, d, *, original):
    """Retain the open diagonal coordinates of each directional contraction."""
    row, col, length = original.span()
    if not int(length):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    return sum_directions(
        (
            kernels.reshape(
                network_entries(
                    _diagonal_direction(term, row, col, length, main=original.offset == 0),
                ),
                shape=value.shape,
            )
            for term in network_directions(original.operator, d)
        ),
        value,
    )


@tangent(
    Apply,
    where=_wire_query,
    specializes=tangents.apply_tangent,
    proof="Structax.Derivatives.apply",
)
def network_apply_tangent(query, value, d, *, original):
    """Compose the changed operator or right-hand side with the other primal operand."""
    a, b = original.operator, original.vector
    if not has_nested_action(a):
        return d(lambda q: ask(q, per_column=True).reshape(value.shape))

    columns = _rhs_columns(original)
    rhs = network_rhs(b, a.inputs, columns)

    def terms():
        for term in network_directions(a, d):
            yield term.compose(rhs)
        for db in generator_directions(b, d):
            yield a.compose(network_rhs(db, a.inputs, columns))

    return sum_directions((network_entries(term).reshape(value.shape) for term in terms()), value)


@tangent(
    QuadraticForm,
    where=_wire_query,
    specializes=tangents.quadratic_form_tangent,
    proof="Structax.Derivatives.quad",
)
def network_quadratic_form_tangent(query, value, d, *, original):
    """Vary the operator and both copies of the right-hand side in bᴴ A b."""
    a, b = original.operator, original.vector
    columns = _rhs_columns(original)
    lhs = network_rhs(b, a.outputs, columns)
    rhs = network_rhs(b, a.inputs, columns)

    def terms():
        for term in network_directions(a, d):
            yield lhs.H.compose(term).compose(rhs)
        for db in generator_directions(b, d):
            yield network_rhs(db, a.outputs, columns).H.compose(a).compose(rhs)
            yield lhs.H.compose(a).compose(network_rhs(db, a.inputs, columns))

    return sum_directions(
        (
            kernels.reshape(
                network_entries(_diagonal_direction(term, 0, 0, columns.size, main=True)),
                shape=value.shape,
            )
            for term in terms()
        ),
        value,
    )


@tangent(
    Norm,
    where=lambda q: _wire_query(q) and q.ord == "fro",
    specializes=norm_tangent,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def network_norm_tangent(query, value, d, *, original):
    """Pair the directional contraction with the normalized operator over its wires."""
    a = original.operator
    valid = require(value > 0)
    normalized = a * (1 / kernels.where(value > 0, value, 1))
    return guard(
        sum_directions(
            (
                kernels.real(network_entries(pair_networks(normalized, term)))
                for term in network_directions(a, d)
            ),
            value,
        ),
        valid,
    )


rules: tuple[Rule, ...] = (
    contract_pullback,
    network_dense_entries_pullback,
    network_trace_pullback,
    network_nested_trace_pullback,
    network_diagonal_pullback,
    network_apply_pullback,
    network_quadratic_form_pullback,
    network_frobenius_pullback,
    network_contract_tangent,
    network_dense_entries_tangent,
    network_trace_tangent,
    network_nested_trace_tangent,
    network_diagonal_tangent,
    network_apply_tangent,
    network_quadratic_form_tangent,
    network_norm_tangent,
)
