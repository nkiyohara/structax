"""Analytical derivatives of tensor contractions and matrix queries on their wires."""

from dataclasses import replace
from functools import reduce
from operator import add

from .. import kernels
from ..algebra import Axis, Signature, TensorNetwork, TensorSpace, Wire
from ..algebra.autodiff import (
    inline_generators,
    insert_direction,
    network_slots,
    occurrence_environment,
    pair_networks,
    slot_storage,
)
from ..backends import canonical_dtype
from ..fields import array_leaves, map_leaves, map_nodes
from ..ir import ask, guard, require
from ..operators import (
    Banded,
    Circulant,
    Dense,
    Diagonal,
    Factored,
    Guarded,
    Kronecker,
    Operator,
    Orthonormal,
    Product,
    Sparse,
    Sum,
    Toeplitz,
    Triangular,
    diag,
    selection,
)
from ..operators.positive_scalars import PositiveScalar
from ..planner.internal_queries import RightHandSideEntries
from ..queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Norm,
    QuadraticForm,
    TensorEntries,
    Trace,
    action_shape,
    entry_dtype,
)
from ..rules.core import Pullback, Rule, derivative, tangent
from . import tangents
from .derivatives import (
    _pair,
    apply_pullback,
    dense_entries_pullback,
    diagonal_pullback,
    has_nested_action,
    nested_trace_pullback,
    operator_variation,
    quadratic_form_pullback,
    trace_pullback,
)
from .norms import norm_pullback, norm_tangent


def _wire_query(query):
    return isinstance(query.operator, TensorNetwork) and query.method is None


def inline_products(network, *, dense_only=False):
    """Expose matrix-product bonds so storage columns enter a contraction directly."""
    products = {
        i: _product_network(node.value, node.signature)
        for i, node in enumerate(network.nodes)
        if isinstance(node.value, Product)
        and (not dense_only or all(isinstance(f, Dense) for f in node.value.factors))
    }
    return inline_generators(network, products)


def _entries(network, query=TensorEntries):
    return ask(query(operator=inline_products(network)))


def _diagonal_environment(network):
    return TensorNetwork(
        network.nodes,
        network.wires,
        network.output_ports,
        (),
        network.coefficient,
        tuple(zip(network.output_ports, network.input_ports, strict=True)),
        _coefficients=network._coefficients,
    )


def _action_pairing(environment, fixed, varied):
    """Pair a composed operator variation with the environment one column at a time."""
    n = varied.shape[1]
    if not int(n):
        return kernels.constant(value=0, dtype="real")

    def column(i):
        basis = kernels.one_hot(i, n=n, dtype=entry_dtype(varied))
        rhs = _rhs(basis, environment.inputs, TensorSpace())
        weight = _entries(environment.compose(rhs)).reshape((varied.shape[0],))
        return _pair(weight, operator_variation(fixed, varied, basis))

    return kernels.sum(kernels.map(column, kernels.arange(n=n), count=n, column_loop=True))


def _product_network(value, signature):
    # Expose the product's internal bonds to the contraction planner. In
    # particular, a low-rank generator needs only its two thin factors.
    factors = value.factors
    spaces = (
        signature.outputs,
        *(TensorSpace((Axis(int(part.shape[1])),)) for part in factors[:-1]),
        signature.inputs,
    )
    return reduce(
        TensorNetwork.compose,
        (
            TensorNetwork.from_array(part, Signature(outputs=out, inputs=inp))
            for part, out, inp in zip(factors, spaces[:-1], spaces[1:], strict=True)
        ),
    )


def _pair_occurrence(environment, fixed, value):
    # The primal query supplies the status mask. A status code is fixed
    # metadata for the numerical variation of its operator.
    while isinstance(value, Guarded):
        value = value.operator
    while isinstance(fixed, (Factored, Guarded)):
        fixed = fixed.operator
    if isinstance(value, TensorNetwork) and isinstance(fixed, TensorNetwork):
        seed = (
            environment
            if environment.signature == fixed.signature
            else TensorNetwork.from_array(environment, fixed.signature)
        )
        return _operator_scalar(fixed, seed)(value)
    elif isinstance(value, Dense):
        value = value.oriented(value.matrix).reshape(environment.tensor_shape)
    elif isinstance(value, Diagonal) and environment.inputs == environment.outputs:
        values = value.values
        if value.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        environment = _diagonal_environment(environment)
        value = values.reshape(environment.tensor_shape)
    elif isinstance(value, Operator):
        if has_nested_action(value):
            return _action_pairing(environment, fixed, value)
        # Leave the structured generator in the pairing so the contraction
        # planner can use its action and compact representation.
        varied = TensorNetwork.from_array(value, environment.signature)
        return kernels.real(_entries(pair_networks(environment, varied)))
    return _pair(_entries(environment), value)


def _operator_scalar(network, seed, *, fixed=None):
    slots = {
        key: slot
        for key, slot in network_slots(network).items()
        if any(
            getattr(canonical_dtype(v), "kind", None) in ("f", "c")
            for v in array_leaves(slot_storage(slot))
        )
    }
    structured = any(isinstance(node.value, Operator) for node in network.nodes)
    fixed_slots = slots if fixed is None else network_slots(fixed)
    # For a scalar contraction, insert the variation before contracting with
    # the seed so that the planner can close the wires without forming a tensor.
    environments = {
        key: occurrence_environment(network, seed, key, slot)
        for key, slot in slots.items()
        if (not structured and network.signature.axes)
        or isinstance(slot_storage(slot), Diagonal)
        or has_nested_action(slot_storage(slot))
    }

    def scalar(variable):
        varied = network_slots(variable)
        terms = []
        for key, slot in slots.items():
            change = slot_storage(varied[key])
            if key in environments:
                term = _pair_occurrence(environments[key], slot_storage(fixed_slots[key]), change)
            else:
                # Keep any structured factors in their primal action direction.
                term = kernels.real(
                    _entries(pair_networks(seed, insert_direction(network, key, change)))
                )
            terms.append(term)
        # Each occurrence contributes once. The planner ties any repeated input
        # slots when it differentiates these linear pairings.
        return sum(terms[1:], terms[0]) if terms else kernels.constant(value=0, dtype="real")

    return scalar


def _entry_seed(operator, cotangent):
    return TensorNetwork.from_array(cotangent.reshape(operator.tensor_shape), operator.signature)


def _mask_matrix_factor(value, active, axis):
    """Mask a row or column at the outer factor that carries that coordinate."""
    if isinstance(value, Product):
        factors = list(value.factors)
        index = 0 if axis == 0 else -1
        masked = _mask_matrix_factor(factors[index], active, axis)
        if masked is not None:
            factors[index] = masked
            return replace(value, factors=tuple(factors), properties=frozenset())
    elif isinstance(value, Diagonal):
        return replace(value, values=kernels.where(active, value.values, 0), properties=frozenset())
    elif isinstance(value, Dense):
        mask = active[:, None] if axis == 0 else active
        matrix = kernels.where(mask, value.oriented(value.matrix), 0)
        return replace(value, matrix=value.oriented(matrix), properties=frozenset())
    return None


def mask_rhs_columns(network, active, *, axis=-1, read_operators=False):
    """Zero inactive RHS storage before it enters a contraction or a hole environment."""
    if not isinstance(network, TensorNetwork) or active is None or not active.ndim:
        return network
    if network.properties:
        network = replace(network, properties=frozenset())
    column = (network.output_ports + network.input_ports)[axis]
    updates = {}
    wire = network.wires[column]
    if wire.weight is not None:
        updates[id(wire)] = replace(wire, weight=kernels.where(active, wire.weight, 0))
    for node in network.nodes:
        if column not in node.ports:
            continue
        value = node.value
        shape = tuple(ax.size for ax in node.signature.axes)
        # Repeated ports select the diagonal. Masking one occurrence suffices.
        axis = node.ports.index(column)
        if isinstance(value, TensorNetwork) and value.tensor_shape == shape:
            masked = mask_rhs_columns(value, active, axis=axis, read_operators=read_operators)
        else:
            axes = tuple(active.shape[0] if i == axis else 1 for i in range(len(shape)))
            mask = active.reshape(axes)
            if isinstance(value, Operator):
                cut = len(node.signature.outputs)
                side = slice(0, cut) if axis < cut else slice(cut, len(shape))
                flat = kernels.broadcast_to(active.reshape(axes[side]), shape=shape[side])
                masked = _mask_matrix_factor(value, flat.reshape((-1,)), int(axis >= cut))
                if masked is None:
                    if not read_operators:
                        continue
                    masked = kernels.where(
                        mask, ask(RightHandSideEntries(operator=value)).reshape(shape), 0
                    )
            else:
                masked = kernels.where(mask, value, 0)
        updates[id(node)] = replace(node, value=masked, properties=frozenset())
    # Preserve occurrence numbering for the derivative's corresponding varied inputs.
    return map_nodes(network, lambda node: updates.get(id(node), node)) if updates else network


def network_entries_pairing(operator, cotangent, *, fixed=None):
    """Pair a tensor's storage variation with an entrywise cotangent."""
    return _operator_scalar(operator, _entry_seed(operator, cotangent), fixed=fixed)


@derivative(TensorEntries, where=_wire_query, proof="Structax.Hypergraph.hole_vjp_trace_identity")
def contract_pullback(query, value, cotangent, *, original):
    """Pair each varied generator or wire weight with its fixed contraction environment."""
    return Pullback({}, network_entries_pairing(original.operator, cotangent, fixed=query.operator))


@derivative(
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
            values.reshape(operator.outputs.shape), Signature(outputs=operator.outputs)
        )
        return TensorNetwork(weights.nodes, weights.wires, ports, ports)
    row, col = max(0, -offset), max(0, offset)
    length = int(values.shape[0])
    weights = diag(values)
    if row or length != m:
        weights = selection(slice(row, row + length), m).H @ weights
    if col or length != n:
        weights = weights @ selection(slice(col, col + length), n)
    return TensorNetwork.from_array(weights, operator.signature)


@derivative(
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
    return Pullback({}, _operator_scalar(operator, seed, fixed=query.operator))


@derivative(
    Trace,
    where=lambda q: _wire_query(q) and has_nested_action(q.operator),
    specializes=nested_trace_pullback,
    proof="Structax.Derivatives.trace",
)
def network_nested_trace_pullback(query, value, cotangent, *, original):
    """Pair the diagonal trace seed with each generator's composed variation."""
    return network_trace_pullback.body(query, value, cotangent, original=original)


@derivative(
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
        _operator_scalar(
            operator, _diagonal_seed(operator, cotangent, query.offset), fixed=query.operator
        ),
    )


def _rhs(vector, space, columns):
    signature = Signature(inputs=columns, outputs=space)
    if isinstance(vector, TensorNetwork):
        cut = len(vector.signature.axes) - len(columns)
        state = vector._recut(range(cut), range(cut, len(vector.signature.axes)))
        if state.signature == signature:
            return state
        return TensorNetwork.from_array(state, signature)
    if isinstance(vector, Operator):
        return TensorNetwork.from_array(vector, signature)
    return TensorNetwork.from_array(vector.reshape(space.shape + columns.shape), signature)


def _rhs_columns(query):
    _, columns = action_shape(query.operator, query.vector)
    return TensorSpace(tuple(Axis(int(size)) for size in columns))


@derivative(
    Apply,
    where=_wire_query,
    specializes=apply_pullback,
    proof="Structax.Derivatives.apply",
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
    left = _rhs(cotangent, operator.outputs, columns)
    right = _rhs(vector, operator.inputs, columns)
    seed = left.compose(right.H)
    return Pullback({"vector": adjoint}, _operator_scalar(operator, seed, fixed=query.operator))


@derivative(
    QuadraticForm,
    where=_wire_query,
    specializes=quadratic_form_pullback,
    proof="Structax.Derivatives.quad",
)
def network_quadratic_form_pullback(query, value, cotangent, *, original):
    """Seed each column with a weighted outer product and pull back both RHS occurrences."""
    operator, vector = original.operator, query.vector
    columns = _rhs_columns(original)
    col = _rhs(vector, operator.inputs, columns)
    weighted = _rhs(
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
    return Pullback({"vector": gradient}, _operator_scalar(operator, seed, fixed=query.operator))


@derivative(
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
    scalar = _operator_scalar(operator, operator * scale, fixed=query.operator)
    return Pullback({}, lambda variable: guard(scalar(variable), valid))


def _network_directions(network, d):
    """Replace each occurrence once. Repeated storage shares its input direction."""
    for key, slot in network_slots(network).items():
        for direction in _generator_directions(slot_storage(slot), d):
            yield insert_direction(network, key, direction)


def _direction_ofslot_storage(operator, d):
    """Substitute directions, keeping integer coordinates and other exact fields."""

    def vary(_, value):
        direction = d.direction(value)
        if direction is not None:
            return direction
        if getattr(value.dtype, "kind", None) in ("f", "c"):
            return kernels.zeros(value.shape, dtype=value.dtype, like=value)
        return value

    return replace(map_leaves(operator, vary), properties=frozenset())


def _generator_directions(value, d):
    if not isinstance(value, Operator):
        direction = d.direction(value)
        if direction is not None:
            yield direction
        return

    if not any(d.direction(x) is not None for x in array_leaves(value)):
        return

    match value:
        case TensorNetwork():
            yield from _network_directions(value, d)
        case Factored():
            yield from _generator_directions(value.operator, d)
        case Guarded():
            for direction in _generator_directions(value.operator, d):
                yield replace(value, operator=direction, properties=frozenset())
        case Orthonormal():
            yield Dense(d.direction(value.matrix), orientation=value.orientation)
        case Triangular():
            triangle = _direction_ofslot_storage(value, d)
            if value.unit:
                # The stored diagonal was ignored, and the implicit unit is constant.
                triangle = replace(triangle, matrix=triangle._triangle(), unit=False)
            yield triangle
        case Dense() | Diagonal() | Banded() | Circulant() | Toeplitz() | Sparse():
            yield _direction_ofslot_storage(value, d)
        case Product() | Kronecker():
            for i, part in enumerate(value.factors):
                for direction in _generator_directions(part, d):
                    factors = (*value.factors[:i], direction, *value.factors[i + 1 :])
                    yield replace(value, factors=factors, properties=frozenset())
        case Sum():
            for weight, term in zip(value.weights, value.terms, strict=True):
                stored = weight.value if isinstance(weight, PositiveScalar) else weight
                dw = d.direction(stored)
                if dw is not None:
                    yield Sum((dw,), (term,))
                for direction in _generator_directions(term, d):
                    yield Sum((weight,), (direction,))
        case _:
            yield from _generator_column_directions(value, d)


def _generator_column_directions(generator, d):
    """Insert local action tangents one column at a time using rank-one factors."""

    fixed = d.fixed(generator)

    def apply_column(query):
        return operator_variation(fixed, query.operator, query.vector)

    m, n = generator.shape
    if not int(m):
        return
    dtype = entry_dtype(generator)
    for i in range(int(n)):
        index = kernels.constant(value=i, dtype="index")
        column = kernels.one_hot(index, n=n, dtype=dtype)
        delta = d(apply_column, at=Apply(operator=generator, vector=column))
        change = Dense(kernels.reshape(delta, shape=(m, 1)))
        yield change @ selection(slice(i, i + 1), int(n))


def _sum_directions(terms, value):
    terms = iter(terms)
    first = next(terms, None)
    if first is None:
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    return reduce(add, terms, first)


def network_entries_tangent(operator, value, d, *, rhs=False):
    """Read the sum of the occurrence tangents in the requested entry coordinates."""
    return _sum_directions(
        (
            kernels.reshape(
                _entries(term, RightHandSideEntries if rhs else TensorEntries), shape=value.shape
            )
            for term in _network_directions(operator, d)
        ),
        value,
    )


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
            Signature(inputs=operator.outputs, outputs=indices),
        )
        rhs = TensorNetwork.from_array(
            selection(slice(int(col), int(col + length)), int(operator.shape[1])),
            Signature(inputs=operator.inputs, outputs=indices),
        )
        operator = lhs.compose(operator).compose(rhs.H)
    return _diagonal_environment(operator)


@tangent(
    Trace,
    where=lambda q: _wire_query(q) and not has_nested_action(q.operator),
    specializes=tangents.trace_tangent,
    proof="Structax.Derivatives.trace",
)
def network_trace_tangent(query, value, d, *, original):
    """Close the matching row and column coordinates of each directional contraction."""
    return _sum_directions(
        (
            _entries(
                _diagonal_direction(term, 0, 0, term.shape[0], main=True).sum(),
            )
            for term in _network_directions(original.operator, d)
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
    return _sum_directions(
        (
            kernels.reshape(
                _entries(
                    _diagonal_direction(term, row, col, length, main=original.offset == 0),
                ),
                shape=value.shape,
            )
            for term in _network_directions(original.operator, d)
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
    rhs = _rhs(b, a.inputs, columns)

    def terms():
        for term in _network_directions(a, d):
            yield term.compose(rhs)
        for db in _generator_directions(b, d):
            yield a.compose(_rhs(db, a.inputs, columns))

    return _sum_directions((_entries(term).reshape(value.shape) for term in terms()), value)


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
    lhs = _rhs(b, a.outputs, columns)
    rhs = _rhs(b, a.inputs, columns)

    def terms():
        for term in _network_directions(a, d):
            yield lhs.H.compose(term).compose(rhs)
        for db in _generator_directions(b, d):
            yield _rhs(db, a.outputs, columns).H.compose(a).compose(rhs)
            yield lhs.H.compose(a).compose(_rhs(db, a.inputs, columns))

    return _sum_directions(
        (
            kernels.reshape(
                _entries(_diagonal_direction(term, 0, 0, columns.size, main=True)),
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
        _sum_directions(
            (
                kernels.real(_entries(pair_networks(normalized, term)))
                for term in _network_directions(a, d)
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
