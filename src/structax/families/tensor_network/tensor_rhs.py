"""Apply independent operator modes to tensor right-hand sides."""

from dataclasses import replace

from ... import kernels
from ...algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from ...calculus.derivatives import pair as _pair
from ...calculus.network import inline_products, mask_rhs_columns
from ...egraph.contraction import emit_contraction, wire_contraction_paths
from ...errors import Unsupported
from ...ir import ask
from ...operators import Kronecker
from ...planner.internal_queries import RightHandSideEntries
from ...queries import Apply, action_dtype, action_shape, apply
from ...rules import forms as factored_forms
from ...rules.core import Pullback, derivative, reduction
from ...rules.forwarding import as_original
from .tensor_network_ad import network_apply_pullback
from .tensor_network_rewrites import _factor_at_cut


def _rhs_contraction_choices(a):
    network = inline_products(a, dense_only=True)
    for i, tree in enumerate(wire_contraction_paths(network, allow_output=True) or (None,), 1):
        yield (f"contraction path {i}", a), tree


@reduction(
    RightHandSideEntries,
    choices=_rhs_contraction_choices,
    proof="Structax.Hypergraph.monoidal_interchange",
)
def tensor_rhs_values(a: TensorNetwork, choice):
    """TensorEntries RHS entries while bounding the intermediates by the formation limit."""
    return emit_contraction(inline_products(a, dense_only=True), choice, allow_output=True)


_kronecker_modes = factored_forms.FactoredForm(
    "independent Kronecker modes",
    lambda a: a.factors if isinstance(a, Kronecker) else None,
    part_names=("mode",),
)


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
    forms=lambda a: (factored_forms.FormRequest(a, _kronecker_modes),),
    structured_rhs=True,
    proof="Structax.Hypergraph.network_tucker",
)
def apply_tucker_rhs(query: Apply, forms):
    """Absorb each Kronecker mode into its Tucker basis before contracting the core."""
    a, rhs = query.operator, query.vector
    modes = forms[0].factors
    core, bases = _rhs_modes(rhs, tuple(part.shape[1] for part in modes))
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
    result = ask(RightHandSideEntries(operator=transformed))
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
        vector = mask_rhs_columns(vector, active, read_operators=True)
        action = ask(replace(original, operator=operator, vector=vector), per_column=True)
        return _pair(cotangent, action)

    return Pullback(
        {"vector": lambda vector: pair(original.operator, vector)},
        lambda operator: pair(operator, original.vector),
    )


rules = (apply_tucker_rhs, tensor_rhs_values, tucker_rhs_pullback)
