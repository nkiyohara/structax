"""Eliminate tensor-network wires inside ordinary query plans."""

from dataclasses import replace
from functools import reduce
from math import frexp, prod
from numbers import Integral
from operator import mul
from typing import Any

from ... import checks
from ... import kernels as k
from ...algebra import Axis, Signature, TensorNetwork, TensorSpace
from ...algebra.evaluate import permute_action
from ...algebra.network import TensorSlice
from ...algebra.star import apply_gram, apply_star, gram_matrix
from ...calculus.derivatives import pair as _pair
from ...calculus.lowrank import rowwise_gram_entries, rowwise_layout
from ...calculus.network import inline_products
from ...calculus.network_facts import single_node
from ...calculus.protocols import index_divmod as _divmod
from ...egraph.contraction import (
    emit_contraction,
    lower_contraction,
    wire_contraction_paths,
    wire_einsum,
)
from ...errors import Unsupported
from ...ir import Value, ask, guard, hold, require, verify_promise
from ...ir.trace import current
from ...operators import Array, Dense, Operator, Product, identity, operators_in
from ...planner.internal_queries import ResidualAction
from ...properties import positive_semidefinite
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Norm,
    QuadraticForm,
    Sample,
    TensorEntries,
    Trace,
    action_dtype,
    action_shape,
    apply,
    dense_entries,
    diagonal,
    entry_dtype,
    norm,
    real_dtype,
    trace,
    working_precision,
)
from ...rules import forms
from ...rules.core import Pullback, Rule, derivative, factorization, reduction, tangent
from ...rules.forwarding import as_original
from ..tensor_train.tensor_trains import trace_tensor_train_hadamard
from .axis_permutation import rules as permutation_rules
from .tensor_network_ad import (
    network_diagonal_pullback,
    network_diagonal_tangent,
    network_frobenius_pullback,
    network_norm_tangent,
    network_trace_pullback,
    network_trace_tangent,
)


@factorization(forms.dense, proof="Structax.AxisPerm.select_entries")
def stored_tensor_slice(a: TensorSlice) -> Operator:
    """Read the matrix at one fixed coordinate for a factorization of that slice."""
    return Dense(a.slice_matrix(), orientation=a.orientation, properties=a.properties)


def _contract_choices(a):
    network = inline_products(a, dense_only=True)
    paths = wire_contraction_paths(network)
    for i, tree in enumerate(paths or (None,), 1):
        yield (f"contraction path {i}", a), tree


@reduction(
    TensorEntries, choices=_contract_choices, proof="Structax.Hypergraph.monoidal_interchange"
)
def contract_network(a: TensorNetwork, choice) -> Array:
    """Eliminate internal indices pairwise and restore the ordered boundary ports."""
    return emit_contraction(inline_products(a, dense_only=True), choice)


@reduction(DenseEntries, proof="Structax.TensorCut.row_major_reshape")
def dense_entries_from_network(a: TensorNetwork) -> Array:
    """Read the contracted tensor in its flattened matrix coordinates."""
    return ask(TensorEntries(operator=a)).reshape(a.shape)


def _wire_operator(a):
    for transpose in (False, True):
        node = single_node(a, transpose=transpose)
        if node is not None and isinstance(node.value, Operator):
            if transpose:
                return node.value.H if node.conjugated else node.value.T
            return node.value.conj() if node.conjugated else node.value
    return None


def _wire_mode_action(part, tensor, axis):
    grid = k.moveaxis(tensor, source=axis, destination=0)
    columns = grid.reshape((grid.shape[0], prod(grid.shape[1:])))
    image = ask(apply(part, columns)).reshape((part.shape[0], *grid.shape[1:]))
    return k.moveaxis(image, source=0, destination=axis)


def _wire_tucker_action(a, modes, x):
    core, rows, cols = modes
    order = tuple(i for i, _ in rows + cols)
    value = k.conj(core.value) if core.conjugated else core.value
    if order != tuple(range(len(order))):
        value = k.moveaxis(value, source=order, destination=tuple(range(len(order))))
    inner_rows = tuple(core.value.shape[i] for i, _ in rows)
    inner_cols = tuple(core.value.shape[i] for i, _ in cols)
    matrix = value.reshape((prod(inner_rows), prod(inner_cols)))

    # Contract the column bases before the core, and expand the row bases after it.
    grid = x.reshape((*a.inputs.shape, x.shape[1]))
    for axis, (_, factor) in enumerate(cols):
        if factor is not None:
            grid = _wire_mode_action(factor.T, grid, axis)
    image = k.matmul(matrix, grid.reshape((matrix.shape[1], x.shape[1])))
    grid = image.reshape((*inner_rows, x.shape[1]))
    for axis, (_, factor) in enumerate(rows):
        if factor is not None:
            grid = _wire_mode_action(factor, grid, axis)
    return grid.reshape((a.outputs.size, x.shape[1]))


def _wire_star_normal(basis, x):
    factors = basis._star_factors(basis.star_incidence(), x.dtype)
    rows, cols, weights, rank = factors
    limit = current().dense_entry_limit
    if rows and limit is not None and rank**2 > limit:
        image = apply_star(*factors, basis.shape, x)
        dual_rows = None if cols is None else tuple(k.conj(f) for f in cols)
        dual_cols = tuple(k.conj(f) for f in rows)
        weights = None if weights is None else k.conj(weights)
        return apply_star(dual_rows, dual_cols, weights, rank, basis.shape[::-1], image)
    return apply_gram(*factors, basis.shape)(x)


def _rowwise_star_action(rows, cols, weights, rank, x):
    """Contract the mode factors and RHS together without storing their rowwise product."""
    modes = cols if rows is None else rows
    expand = rows is None
    mode_ports = tuple(range(1, len(modes) + 1))
    batch = (len(modes) + 1,)
    if expand:
        x = x.reshape(tuple(m.shape[0] for m in modes) + x.shape[1:])
        inputs, outputs = mode_ports, (0,)
    else:
        inputs, outputs = (0,), mode_ports
    values = (*modes, x)
    ports = tuple((w, 0) for w in mode_ports) + (inputs + batch,)
    if weights is not None:
        values += (weights,)
        ports += ((0,),)
    image = wire_einsum(values, ports, outputs + batch)
    return image.reshape((rank if expand else prod(m.shape[0] for m in modes), x.shape[-1]))


def _rowwise_gram(a):
    if isinstance(a, TensorNetwork):
        basis = a.gram_factor()
        if basis is not None and rowwise_layout(basis) is not None:
            return basis, identity(basis.shape[0], dtype=basis.dtype)
        return None
    parts = forms.congruent_product(a)
    if parts is not None:
        left, middle = parts
        if rowwise_layout(left.H) is not None and forms.diagonal_expression(middle):
            return left.H, middle
    return None


@reduction(
    DiagonalEntries,
    where=lambda a: _rowwise_gram(a) is not None,
    proof="Structax.Hypergraph.network_wire_variance",
)
def diagonal_rowwise_gram(a: TensorNetwork | Product, offset: int) -> Array:
    """Contract the diagonal Gram query over weighted squared mode entries."""
    if offset:
        raise Unsupported("rowwise Gram variance supplies the main diagonal")
    basis, middle = _rowwise_gram(a)
    values = rowwise_gram_entries(basis, middle, entry_dtype(a), diagonal_only=True)
    statuses = tuple(dict.fromkeys(code for op in operators_in(a) for code in op.stored_statuses))
    return guard(values, *statuses) if statuses else values


@derivative(
    DiagonalEntries,
    producers=(diagonal_rowwise_gram,),
    specializes=network_diagonal_pullback,
    proof="Structax.Protocols.entries_pairing",
)
def rowwise_gram_diagonal_pullback(query, value, cotangent):
    """Pair the cotangent with the weighted mode contraction before differentiating."""
    return Pullback(
        {},
        lambda a: k.real(k.sum(k.conj(cotangent) * diagonal_rowwise_gram.body(a, query.offset))),
    )


@tangent(
    DiagonalEntries,
    producers=(diagonal_rowwise_gram,),
    specializes=network_diagonal_tangent,
    proof="Structax.Derivatives.diag",
)
def rowwise_gram_diagonal_tangent(query, value, d):
    """Differentiate the weighted mode contraction without forming its basis matrix."""
    return d(lambda q: diagonal_rowwise_gram.body(q.operator, q.offset))


@derivative(
    Trace,
    producers=(trace_tensor_train_hadamard,),
    specializes=network_trace_pullback,
    proof="Structax.Derivatives.trace_curve",
)
def hadamard_train_trace_pullback(query, value, cotangent):
    """Differentiate the contraction over the cores, without opening either train."""
    return Pullback({}, lambda a: k.real(k.conj(cotangent) * trace_tensor_train_hadamard.body(a)))


@tangent(
    Trace,
    producers=(trace_tensor_train_hadamard,),
    specializes=network_trace_tangent,
    proof="Structax.Derivatives.trace_curve",
)
def hadamard_train_trace_tangent(query, value, d):
    """Carry the core directions along the bonds with the environments."""
    return d(lambda q: trace_tensor_train_hadamard.body(q.operator))


def _spider_map(a):
    return a.as_axis_permutation() is not None or a.star_incidence() is not None


def _spider_action(a, rhs):
    x = rhs if rhs.ndim == 2 else rhs[:, None]
    if (order := a.as_axis_permutation()) is not None:
        return permute_action(x, a.inputs.shape, order)
    rows, cols, weights, rank = a._star_factors(a.star_incidence(), x.dtype)
    if (rows is None and len(cols) > 1) or (cols is None and len(rows) > 1):
        return _rowwise_star_action(rows, cols, weights, rank, x)
    return apply_star(rows, cols, weights, rank, a.shape, x)


def _factored_action(a, rhs):
    if (part := _wire_operator(a)) is not None:
        return ask(apply(part, rhs), per_column=True)
    x = rhs if rhs.ndim == 2 else rhs[:, None]
    if (basis := a.gram_factor()) is not None:
        return _wire_star_normal(basis, x)
    if (tucker := a.tucker_modes) is not None:
        return _wire_tucker_action(a, tucker, x)
    if (basis := a._tucker_gram_factor()) is not None:
        image = _wire_tucker_action(basis, basis.tucker_modes, x)
        adjoint = basis.H
        return _wire_tucker_action(adjoint, adjoint.tucker_modes, image)
    raise Unsupported("the network has no recognized factored action")


def _action_choices(a, *, query):
    _, columns = action_shape(a, query.vector)
    rhs = Value((a.inputs.size, *columns), query.vector.dtype)
    for i, tree in enumerate(wire_contraction_paths(a, rhs) or (None,), 1):
        yield (f"contraction path {i}", a), tree


@reduction(
    (Apply, ResidualAction),
    choices=_action_choices,
    proof="Structax.Hypergraph.monoidal_interchange",
)
def apply_wire_contraction(a: TensorNetwork, vector: Array, choice) -> Array:
    """Apply the ordered wire contraction with the RHS attached to its input ports."""
    rows, columns = action_shape(a, vector)
    rhs = vector.reshape((a.inputs.size, *columns))
    return emit_contraction(a, choice, vector=rhs).reshape(rows + columns)


def _wire_action(a, vector, action):
    """Run a flat-column action and restore tensor coordinates, dtype and guards."""
    rows, columns = action_shape(a, vector)
    dtype = current().dtype(action_dtype(a, vector))
    rhs = vector.reshape((a.inputs.size, *columns))
    if rhs.dtype != dtype:
        rhs = k.astype(rhs, dtype=dtype)

    value = action(a, rhs)
    if value.dtype != dtype:
        value = k.astype(value, dtype=dtype)
    value = k.reshape(value, shape=rows + columns)
    statuses = tuple(
        dict.fromkeys(s for op in operators_in((a, vector)) for s in op.stored_statuses)
    )
    return guard(value, *statuses) if statuses else value


@reduction(
    (Apply, ResidualAction),
    where=_spider_map,
    batchable=True,
    proof="Structax.TensorOps.spider_action",
)
def apply_wire_map(a: TensorNetwork, vector: Array) -> Array:
    """Apply a permutation or single-spider map directly to RHS columns."""
    return _wire_action(a, vector, _spider_action)


@reduction(
    (Apply, ResidualAction),
    where=lambda a: not _spider_map(a),
    proof="Structax.Hypergraph.monoidal_interchange",
)
def apply_structured_wires(a: TensorNetwork, vector: Array) -> Array:
    """Apply a wrapped generator, a Gram map or a Tucker unfolding in its factor spaces."""
    return _wire_action(a, vector, _factored_action)


@reduction(
    QuadraticForm,
    batchable=True,
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
)
def quadratic_wire_contraction(a: TensorNetwork, vector: Array) -> Array:
    """Contract each RHS with its image under the wire map, reusing the application."""
    _, columns = action_shape(a, vector)
    product = ask(apply(a, vector), per_column=True)
    hold("product", product)
    shape = (a.inputs.size, *columns) if columns else (a.inputs.size, 1)
    rhs = k.reshape(vector, shape=shape)
    image = k.reshape(product, shape=shape)
    if rhs.dtype != image.dtype:
        rhs = k.astype(rhs, dtype=image.dtype)
    value = k.einsum(k.conj(rhs), image, subscripts="ij,ij->j")
    return k.reshape(value, shape=columns)


def _star_gram(a):
    basis = a.gram_factor()
    if basis is not None and (layout := basis.star_incidence()) is not None:
        return basis, layout
    return None


@reduction(Trace, where=lambda a: _star_gram(a) is None, proof="Structax.Hypergraph.spider_trace")
def trace_tensor_network(a: TensorNetwork) -> Any:
    """Trace identifies each row wire with its matching column wire and sums the joined wires."""
    if a.outputs != a.inputs:
        return as_original(k.sum(ask(diagonal(a))), entry_dtype(a))
    closed = a.trace()
    if (source := closed._traced_generator) is not None:
        value = ask(trace(source[0]))
    else:
        value = lower_contraction(closed)
    return as_original(value, entry_dtype(a))


def _slice_tensor_diagonal(a, row, col, count):
    """Translate a flat diagonal to equal coordinates by slicing its incident tensors."""
    r, c = a.output_ports[0], a.input_ports[0]
    spans = {r: slice(row, row + count), c: slice(col, col + count)}
    axis = Axis(count)
    wires = list(a.wires)
    for w, span in spans.items():
        wire = wires[w]
        weight = wire.weight if wire.weight is None else wire.weight[span]
        wires[w] = replace(wire, axis=axis, weight=weight)
    nodes = []
    for node in a.nodes:
        if spans.keys().isdisjoint(node.ports):
            nodes.append(node)
            continue
        index = tuple(spans.get(w, slice(None)) for w in node.ports)
        signature = Signature(
            outputs=TensorSpace(tuple(wires[w].axis for w in node.output_ports)),
            inputs=TensorSpace(tuple(wires[w].axis for w in node.input_ports)),
        )
        nodes.append(replace(node, value=node.value[index], signature=signature, properties=()))
    return replace(
        a,
        nodes=tuple(nodes),
        wires=tuple(wires),
        input_ports=(),
        joins=((r, c),),
        properties=frozenset(),
    )


def _indexed_diagonal(a, row, col, count):
    """Pin both boundaries to the C-order coordinates of each requested entry."""
    positions = k.arange(n=count)
    coordinates = {}
    matches = None
    for ports, start, bound in (
        (a.output_ports, row, a.outputs.size),
        (a.input_ports, col, a.inputs.size),
    ):
        remaining = positions + start
        for w in reversed(ports):
            size = a.wires[w].axis.size
            remaining, digit = _divmod(remaining, size, bound)
            bound //= size
            if w in coordinates:
                equal = k.eq(coordinates[w], digit)
                matches = equal if matches is None else matches & equal
            else:
                coordinates[w] = digit

    dtype = entry_dtype(a)
    if a.nodes:

        def entry(*indices):
            wires = list(a.wires)
            for w, index in zip(coordinates, indices, strict=True):
                wire = wires[w]
                weight = k.one_hot(index, n=wire.axis.size, dtype=dtype)
                if wire.weight is not None:
                    weight = weight * wire.entries()
                wires[w] = replace(wire, weight=weight, conjugated=False)
            closed = replace(
                a, wires=tuple(wires), output_ports=(), input_ports=(), properties=frozenset()
            )
            return lower_contraction(closed)

        value = k.map(entry, tuple(coordinates.values()), count=count)
    else:
        # With only equality wires, an entry is a product of its selected weights.
        value = k.ones((count,), dtype=dtype) * a.coefficient
        for w, index in coordinates.items():
            if a.wires[w].weight is not None:
                value = value * k.gather(a.wires[w].entries(), index)
    return value if matches is None else k.where(matches, value, k.zeros((), dtype=dtype))


@reduction(DiagonalEntries, proof="Structax.Hypergraph.copy_special")
def diagonal_tensor_network(a: TensorNetwork, offset: int) -> Any:
    """Read equal row and column coordinates, or select pairs along an offset diagonal."""
    row, col, count = diagonal(a, offset).span()
    dtype = entry_dtype(a)
    if not count or a.coefficient == 0 or (offset and a.output_ports == a.input_ports):
        return guard(k.zeros((count,), dtype=dtype), *a.stored_statuses)
    if (leaf := _wire_operator(a)) is not None:
        values = ask(diagonal(leaf, offset))
    elif not offset and a.outputs == a.inputs:
        graph = replace(
            a,
            input_ports=(),
            joins=tuple(zip(a.output_ports, a.input_ports, strict=True)),
            properties=frozenset(),
        )
        values = k.reshape(lower_contraction(graph), shape=(count,))
    elif len(a.output_ports) == len(a.input_ports) == 1 and all(
        not isinstance(node.value, Operator) for node in a.nodes
    ):
        values = lower_contraction(_slice_tensor_diagonal(a, row, col, count))
    else:
        values = _indexed_diagonal(a, row, col, count)
    return as_original(values, dtype)


def _scale_norm_tensor(value, dtype):
    tensor = k.astype(value, dtype=dtype)
    magnitude = k.component_abs(tensor)
    largest = k.max(magnitude) if prod(tensor.shape) else k.sum(magnitude)
    _, exponent = k.frexp(largest)
    return k.ldexp(tensor, -exponent), exponent, k.eq(largest, 0)


def _norm_coefficient(coefficient):
    # A disconnected wire contributes its size to the static coefficient.
    # Split a large integer before converting its mantissa to floating point.
    if isinstance(coefficient, Integral):
        coefficient = abs(int(coefficient))
        shift = max(0, coefficient.bit_length() - 1)
        return coefficient / (1 << shift), shift
    return frexp(abs(coefficient))


def _star_squared_norm(a, layout):
    """Scaled squared norm and its exponent from the mode Gram matrices."""
    dtype = working_precision(a)
    rows, cols, weights, rank = a._star_factors(layout, dtype)
    factors = (rows or ()) + (cols or ())
    if not rank or 0 in a.shape:
        return k.zeros((), dtype=real_dtype(a), like=factors[0]), 0, ()
    # Each summand can distribute its scale differently over the factors.
    # Accumulate its binary exponent before aligning the signed rank sum.
    units = []
    powers = 0
    active = True
    for f in factors:
        largest = k.max(k.component_abs(f), axis=0)
        _, shift = k.frexp(largest)
        units.append(k.ldexp(f, -shift))
        powers = powers + shift
        active = (largest > 0) & active
    factors = tuple(units)
    if weights is None:
        weights = k.ones((rank,), dtype=dtype)
    else:
        largest = k.component_abs(weights)
        _, shift = k.frexp(largest)
        weights = k.ldexp(weights, -shift)
        powers = powers + shift
        active = (largest > 0) & active
    exponent = k.max(k.where(active, powers, -k.max(-powers)))
    weights = k.ldexp(k.where(active, weights, 0), k.where(active, powers - exponent, 0))
    if rows is None or cols is None:
        squared = reduce(mul, (k.sum(k.real(f.conj() * f), axis=0) for f in factors))
        squared = k.sum(squared * k.real(weights.conj() * weights))
        return squared, exponent, (require((squared > 0) | k.all(~active)),)
    if len(factors) == 1:
        columns = factors[0] * weights
        entries = k.sum(columns, axis=1)
        squared = k.sum(k.real(entries.conj() * entries))
        magnitude = k.max(k.sum(k.abs(columns), axis=1))
        resolved = (
            k.max(k.abs(entries)) > checks.cancellation_tolerance(rank, entries.dtype) * magnitude
        )
    else:
        gram = gram_matrix(factors)
        gram = weights.conj()[:, None] * gram * weights
        squared = k.real(k.sum(gram))
        magnitude = k.sum(k.abs(gram))
        terms = rank**2 + sum(f.shape[0] for f in factors)
        resolved = squared > checks.cancellation_tolerance(terms, gram.dtype) * magnitude
    return squared, exponent, (require(k.isfinite(magnitude) & (k.all(~active) | resolved)),)


@reduction(
    Norm,
    where=lambda a: a.star_incidence() is not None,
    proof="Structax.Hypergraph.network_wire_gram",
)
def norm_star_wires(a: TensorNetwork, ord: str | int) -> Array:
    """Compute the Frobenius norm in rank coordinates without forming the tensor."""
    if ord != "fro":
        raise Unsupported("mode Gram matrices compute the Frobenius norm")
    squared, exponent, statuses = _star_squared_norm(a, a.star_incidence())
    value = as_original(k.ldexp(k.sqrt(k.maximum(squared, 0)), exponent), real_dtype(a))
    return guard(value, *statuses, require(k.eq(squared, 0) | (value > 0)))


@reduction(
    Trace, where=lambda a: _star_gram(a) is not None, proof="Structax.Hypergraph.network_wire_gram"
)
def trace_star_gram(a: TensorNetwork) -> Array:
    """Evaluate the trace of a star's normal map in the same coordinates as its norm."""
    basis, layout = _star_gram(a)
    squared, exponent, statuses = _star_squared_norm(basis, layout)
    value = k.ldexp(squared, 2 * exponent)
    return guard(as_original(value, entry_dtype(a)), *statuses)


@derivative(
    Norm,
    producers=(norm_star_wires,),
    specializes=network_frobenius_pullback,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def norm_star_pullback(query, value, cotangent):
    """Differentiate the rank-space norm on its positive, resolved stratum."""
    valid = require(value > 0)
    return Pullback(
        {}, lambda a: guard(_pair(cotangent, norm_star_wires.body(a, query.ord)), valid)
    )


@tangent(
    Norm,
    producers=(norm_star_wires,),
    specializes=network_norm_tangent,
    proof="Structax.SelectionLowRank.frobenius_differential",
)
def norm_star_tangent(query, value, d):
    """Differentiate the same rank-space contraction in the forward direction."""
    valid = require(value > 0)
    return guard(d(lambda q: norm_star_wires.body(q.operator, q.ord)), valid)


def _whole_tensor_norm_leaf(a):
    if len(a.nodes) != 1 or a._coefficients or any(w.weight is not None for w in a.wires):
        return None
    (node,) = a.nodes
    if not isinstance(node.value, Operator) or len(set(node.ports)) != len(node.ports):
        return None
    cuts = (node.output_ports, node.input_ports), (node.input_ports, node.output_ports)
    return node.value if (a.output_ports, a.input_ports) in cuts else None


@reduction(Norm, proof="Structax.Hypergraph.tensor_adjoint")
def norm_tensor_network(a: TensorNetwork, ord: str | int) -> Any:
    """Join a network and its conjugate at every free coordinate to sum squared magnitudes."""
    if ord != "fro":
        raise Unsupported("wire contraction computes the Frobenius norm")
    if a.coefficient == 0 or 0 in a.shape:
        return guard(k.zeros((), dtype=real_dtype(a)), *a.stored_statuses)
    dtype = working_precision(a)
    magnitude, exponent = _norm_coefficient(a.coefficient)
    if (leaf := _whole_tensor_norm_leaf(a)) is not None:
        length = ask(norm(leaf))
        fraction, shift = k.frexp(length)
        value = as_original(k.ldexp(fraction * magnitude, exponent + shift), real_dtype(a))
        return guard(value, require(k.eq(length, 0) | (value > 0)))
    nodes = []
    zero_factors = []
    for node in a.nodes:
        value = node.value
        if isinstance(value, Operator):
            value = k.reshape(
                ask(dense_entries(value)), shape=tuple(ax.size for ax in node.signature.axes)
            )
        tensor, shift, zero = _scale_norm_tensor(value, dtype)
        zero_factors.append(zero)
        nodes.append(replace(node, value=tensor, properties=frozenset()))
        exponent = exponent + shift
    wires = list(a.wires)
    for i, wire in enumerate(wires):
        if wire.weight is not None:
            tensor, shift, zero = _scale_norm_tensor(wire.weight, dtype)
            zero_factors.append(zero)
            wires[i] = replace(wire, weight=tensor)
            exponent = exponent + shift
    unit = replace(a, nodes=tuple(nodes), wires=tuple(wires), coefficient=1, properties=frozenset())
    paired = unit.multiply(unit.conj())
    squared = k.real(lower_contraction(replace(paired, output_ports=(), input_ports=())))
    root = k.sqrt(k.maximum(squared, 0))
    result = as_original(k.ldexp(root * magnitude, exponent), real_dtype(a))
    resolved = result > 0
    for zero in zero_factors:
        resolved = resolved | zero
    return guard(result, require((squared >= 0) & resolved))


def _tensor_gram_basis(a):
    if a._coefficients:
        return None
    return a.gram_factor() or a._tucker_gram_factor()


def _tensor_sample_shape(a, num_samples):
    return Sample(operator=a, num_samples=num_samples).output_spec(frozenset())[0]


def _apply_tensor_sample(a, basis, draws, num_samples):
    if isinstance(basis, TensorNetwork) and len(basis.inputs) > 1:
        draws = k.reshape(draws, shape=(*basis.inputs.shape, *draws.shape[1:]))
    value = ask(apply(basis, draws), per_column=num_samples is not None)
    return as_original(
        k.reshape(value, shape=_tensor_sample_shape(a, num_samples)), working_precision(a)
    )


@reduction(
    Sample,
    where=lambda a: _tensor_gram_basis(a) is not None,
    proof="Structax.Algebra.mul_conjTranspose_posSemidef",
)
def sample_tensor_gram(a: TensorNetwork, key: Any, num_samples: int | None) -> Any:
    """Apply a Gram factor to standard normal draws in its latent coordinates."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    root = _tensor_gram_basis(a).H
    columns = () if num_samples is None else (num_samples,)
    draws = k.normal(key, shape=(root.shape[1], *columns), dtype=working_precision(a))
    return guard(_apply_tensor_sample(a, root, draws, num_samples), *a.stored_statuses)


@reduction(
    Sample,
    where=lambda a: a.output_ports == a.input_ports or a.coefficient == 0,
    proof="Structax.Hypergraph.weighted_spider_fuse",
)
def sample_tensor_diagonal(a: TensorNetwork, key: Any, num_samples: int | None) -> Any:
    """Draw independent coordinates from the nonnegative variances on repeated boundary wires."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    shape = _tensor_sample_shape(a, num_samples)
    dtype = working_precision(a)
    if a.coefficient == 0:
        return guard(k.zeros(shape, dtype=dtype), *a.stored_statuses)
    values = ask(diagonal(a))
    variances = k.real(values)
    valid = verify_promise(
        positive_semidefinite,
        a,
        k.all((variances >= 0) & k.eq(k.imag(values), 0) & k.isfinite(variances)),
    )
    positive = variances > 0
    roots = k.where(positive, k.sqrt(k.where(positive, variances, 1)), 0)
    draws = k.normal(key, shape=shape, dtype=dtype)
    scaled = draws * (roots if num_samples is None else roots[:, None])
    return guard(as_original(scaled, dtype), valid, *a.stored_statuses)


rules: tuple[Rule, ...] = (
    stored_tensor_slice,
    contract_network,
    dense_entries_from_network,
    *permutation_rules,
    apply_wire_contraction,
    apply_wire_map,
    apply_structured_wires,
    quadratic_wire_contraction,
    trace_tensor_network,
    diagonal_tensor_network,
    diagonal_rowwise_gram,
    rowwise_gram_diagonal_pullback,
    rowwise_gram_diagonal_tangent,
    hadamard_train_trace_pullback,
    hadamard_train_trace_tangent,
    norm_star_wires,
    trace_star_gram,
    norm_star_pullback,
    norm_star_tangent,
    norm_tensor_network,
    sample_tensor_gram,
    sample_tensor_diagonal,
)
