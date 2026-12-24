"""Pairings and directions for tensor contractions."""

from dataclasses import replace
from functools import reduce
from operator import add

from .. import kernels
from ..algebra import Axis, Signature, TensorNetwork, TensorSpace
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
from ..ir import ask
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
    selection,
)
from ..operators.positive_scalars import PositiveScalar
from ..planner.internal_queries import RightHandSideEntries
from ..queries import (
    Apply,
    TensorEntries,
    entry_dtype,
)
from .derivatives import (
    has_nested_action,
    operator_variation,
)
from .derivatives import pair as _pair


def inline_products(network, *, dense_only=False):
    """Expose matrix-product bonds so storage columns enter a contraction directly."""
    products = {
        i: _product_network(node.value, node.signature)
        for i, node in enumerate(network.nodes)
        if isinstance(node.value, Product)
        and (not dense_only or all(isinstance(f, Dense) for f in node.value.factors))
    }
    return inline_generators(network, products)


def network_entries(network, query=TensorEntries):
    return ask(query(operator=inline_products(network)))


def diagonal_environment(network):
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
        rhs = network_rhs(basis, environment.inputs, TensorSpace())
        weight = network_entries(environment.compose(rhs)).reshape((varied.shape[0],))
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
            TensorNetwork.from_array(part, signature=Signature(outputs=out, inputs=inp))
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
            else TensorNetwork.from_array(environment, signature=fixed.signature)
        )
        return operator_scalar(fixed, seed)(value)
    elif isinstance(value, Dense):
        value = value.in_orientation(value.matrix).reshape(environment.tensor_shape)
    elif isinstance(value, Diagonal) and environment.inputs == environment.outputs:
        values = value.values
        if value.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        environment = diagonal_environment(environment)
        value = values.reshape(environment.tensor_shape)
    elif isinstance(value, Operator):
        if has_nested_action(value):
            return _action_pairing(environment, fixed, value)
        # Leave the structured generator in the pairing so the contraction
        # planner can use its action and compact representation.
        varied = TensorNetwork.from_array(value, signature=environment.signature)
        return kernels.real(network_entries(pair_networks(environment, varied)))
    return _pair(network_entries(environment), value)


def operator_scalar(network, seed, *, fixed=None):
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
                    network_entries(pair_networks(seed, insert_direction(network, key, change)))
                )
            terms.append(term)
        # Each occurrence contributes once. The planner ties any repeated input
        # slots when it differentiates these linear pairings.
        return sum(terms[1:], terms[0]) if terms else kernels.constant(value=0, dtype="real")

    return scalar


def _entry_seed(operator, cotangent):
    return TensorNetwork.from_array(
        cotangent.reshape(operator.tensor_shape), signature=operator.signature
    )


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
        matrix = kernels.where(mask, value.in_orientation(value.matrix), 0)
        return replace(value, matrix=value.in_orientation(matrix), properties=frozenset())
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
    return operator_scalar(operator, _entry_seed(operator, cotangent), fixed=fixed)


def network_rhs(vector, space, columns):
    signature = Signature(inputs=columns, outputs=space)
    if isinstance(vector, TensorNetwork):
        cut = len(vector.signature.axes) - len(columns)
        state = vector._recut(range(cut), range(cut, len(vector.signature.axes)))
        if state.signature == signature:
            return state
        return TensorNetwork.from_array(state, signature=signature)
    if isinstance(vector, Operator):
        return TensorNetwork.from_array(vector, signature=signature)
    return TensorNetwork.from_array(
        vector.reshape(space.shape + columns.shape), signature=signature
    )


def network_directions(network, d):
    """Replace each occurrence once. Repeated storage shares its input direction."""
    for key, slot in network_slots(network).items():
        for direction in generator_directions(slot_storage(slot), d):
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


def generator_directions(value, d):
    if not isinstance(value, Operator):
        direction = d.direction(value)
        if direction is not None:
            yield direction
        return

    if not any(d.direction(x) is not None for x in array_leaves(value)):
        return

    match value:
        case TensorNetwork():
            yield from network_directions(value, d)
        case Factored():
            yield from generator_directions(value.operator, d)
        case Guarded():
            for direction in generator_directions(value.operator, d):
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
                for direction in generator_directions(part, d):
                    factors = (*value.factors[:i], direction, *value.factors[i + 1 :])
                    yield replace(value, factors=factors, properties=frozenset())
        case Sum():
            for weight, term in zip(value.weights, value.terms, strict=True):
                stored = weight.value if isinstance(weight, PositiveScalar) else weight
                dw = d.direction(stored)
                if dw is not None:
                    yield Sum((dw,), (term,))
                for direction in generator_directions(term, d):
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


def sum_directions(terms, value):
    terms = iter(terms)
    first = next(terms, None)
    if first is None:
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    return reduce(add, terms, first)


def network_entries_tangent(operator, value, d, *, rhs=False):
    """Read the sum of the occurrence tangents in the requested entry coordinates."""
    return sum_directions(
        (
            kernels.reshape(
                network_entries(term, RightHandSideEntries if rhs else TensorEntries),
                shape=value.shape,
            )
            for term in network_directions(operator, d)
        ),
        value,
    )
