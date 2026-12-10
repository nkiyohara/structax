"""Apply independent operator modes to tensor right-hand sides."""

from dataclasses import replace

from .. import kernels
from ..algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from ..egraph.contraction import emit_contraction, wire_contraction_paths
from ..errors import Unsupported
from ..ir import ask
from ..operators import Dense, Inverse, Kronecker, Operator, inv
from ..planner.internal_queries import RHSValues
from ..queries import Apply, action_dtype, action_shape, apply
from .core import Pullback, derivative, reduction
from .derivatives import _pair
from .forwarding import as_original
from .tensor_network_ad import network_apply_pullback
from .tensor_network_rewrites import _factor_at_cut, disconnected_kronecker


def _rhs_contraction_choices(a):
    for i, tree in enumerate(wire_contraction_paths(a, allow_output=True) or (None,), 1):
        yield (f"contraction path {i}", a), tree


@reduction(
    RHSValues, choices=_rhs_contraction_choices, proof="Structax.Hypergraph.monoidal_interchange"
)
def tensor_rhs_values(a: TensorNetwork, choice):
    """Contract RHS entries while bounding the intermediates by the formation limit."""
    return emit_contraction(a, choice, allow_output=True)


def _mode_operator(a):
    inverse = isinstance(a, Inverse)
    source = a.operand if inverse else a
    if isinstance(source, TensorNetwork):
        source = next(disconnected_kronecker.body(source), None)
    if isinstance(source, Kronecker):
        if not inverse:
            return source
        if all(p.shape[0] == p.shape[1] for p in source.factors):
            return inv(source)
    raise Unsupported("Tucker absorption requires independent Kronecker modes")


def _rhs_modes(rhs, sizes):
    boundary = rhs.output_ports + rhs.input_ports
    outer, columns = boundary[: len(sizes)], boundary[len(sizes) :]
    if (
        len(columns) > 1
        or tuple(rhs.wires[w].axis.size for w in outer) != sizes
        or len(rhs.nodes) != len(outer) + 1
        or len(set(boundary)) != len(boundary)
        or rhs._coefficients
        or any(w.weight is not None for w in rhs.wires)
    ):
        raise Unsupported("RHS needs one Tucker basis per operator mode")

    modes = []
    for wire in outer:
        owners = [node for node in rhs.nodes if wire in node.ports]
        if len(owners) != 1 or len(owners[0].ports) != 2:
            raise Unsupported("the physical Tucker modes must have independent bases")
        (node,) = owners
        bond = node.ports[1 - node.ports.index(wire)]
        modes.append((node, wire, bond))

    inner = tuple(bond for _, _, bond in modes)
    bases = {id(node) for node, _, _ in modes}
    core = tuple(node for node in rhs.nodes if id(node) not in bases)
    if (
        len(core) != 1
        or len(set(inner + boundary)) != len(inner + boundary)
        or sorted(core[0].ports) != sorted(inner + columns)
    ):
        raise Unsupported("the Tucker bases must connect directly to distinct core modes")
    return core[0], modes


@reduction(
    Apply,
    where=lambda query: isinstance(query.vector, TensorNetwork),
    structured_rhs=True,
    proof="Structax.Hypergraph.network_tucker",
)
def apply_tucker_rhs(query: Apply):
    """Absorb each Kronecker mode into its Tucker basis before contracting the core."""
    return _tucker_action(query)


def _tucker_action(query, *, active_columns=None):
    a, rhs = query.operator, query.vector
    modes = _mode_operator(a).factors
    core, bases = _rhs_modes(rhs, tuple(part.shape[1] for part in modes))
    if active_columns is not None:
        value = core.value
        if isinstance(value, Dense):
            value = value.oriented(value.matrix).reshape(
                tuple(ax.size for ax in core.signature.axes)
            )
        if not isinstance(value, Operator):
            column = (rhs.output_ports + rhs.input_ports)[-1]
            shape = tuple(active_columns.shape[0] if w == column else 1 for w in core.ports)
            masked = kernels.where(active_columns.reshape(shape), value, 0)
            core = replace(core, value=masked, properties=frozenset())
    wires = list(rhs.wires)
    nodes = [core]
    for part, (node, outer, inner) in zip(modes, bases, strict=True):
        basis = _factor_at_cut(rhs, (node,), (outer,), (inner,))
        image = ask(apply(part, basis))
        if wires[outer].axis.size != part.shape[0]:
            wires[outer] = Wire(Axis(part.shape[0]))
        signature = Signature(
            outputs=TensorSpace((wires[outer].axis,)), inputs=TensorSpace((wires[inner].axis,))
        )
        nodes.append(TensorNode(image, signature, (outer, inner)))
    transformed = replace(rhs, nodes=tuple(nodes), wires=tuple(wires), properties=frozenset())
    result = ask(RHSValues(transformed))
    rows, columns = action_shape(a, rhs)
    return as_original(result.reshape(rows + columns), action_dtype(a, rhs))


@derivative(
    Apply,
    where=lambda query: query.operator.shape[0] != query.operator.shape[1],
    producers=(apply_tucker_rhs,),
    specializes=network_apply_pullback,
    structured_rhs=True,
    proof="Structax.Derivatives.apply_pullback",
)
def tucker_rhs_pullback(query, value, cotangent, *, original):
    """Pair each varied operand with the seed after absorbing the local mode actions."""
    rows, columns = action_shape(original.operator, original.vector)
    active = None
    if columns:
        # A zero seed must also suppress NaNs in the corresponding stored core column.
        active = ~kernels.all(kernels.eq(cotangent, 0), axis=tuple(range(len(rows))))

    def pair(operator, vector):
        action = _tucker_action(
            replace(original, operator=operator, vector=vector), active_columns=active
        )
        return _pair(cotangent, action)

    return Pullback(
        {"vector": lambda vector: pair(original.operator, vector)},
        lambda operator: pair(operator, original.vector),
    )


rules = (apply_tucker_rhs, tensor_rhs_values, tucker_rhs_pullback)
