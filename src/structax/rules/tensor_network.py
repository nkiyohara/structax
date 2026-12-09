"""Eliminate tensor-network wires inside ordinary query plans."""

from dataclasses import replace
from math import frexp, prod
from numbers import Integral
from typing import Any

from .. import checks
from .. import kernels as k
from ..algebra import Axis, Signature, TensorNetwork, TensorSpace
from ..algebra.evaluate import permute_action
from ..algebra.star import apply_gram, apply_star
from ..egraph.contraction import emit_contraction, lower_contraction, wire_contraction_paths
from ..errors import Unsupported
from ..ir import ask, guard, hold, require, verify_promise
from ..ir.trace import current
from ..operators import Array, Operator, operators_in
from ..properties import positive_semidefinite
from ..queries import (
    Apply,
    Contract,
    DenseEntries,
    DiagonalEntries,
    Norm,
    QuadraticForm,
    Sample,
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
from ._network_facts import single_node
from .core import Rule, reduction
from .forwarding import as_original
from .protocols import _divmod


def _contract_choices(a):
    paths = wire_contraction_paths(a)
    for i, tree in enumerate(paths or (None,), 1):
        yield (f"contraction path {i}", a), tree


@reduction(Contract, choices=_contract_choices, proof="Structax.Hypergraph.monoidal_interchange")
def contract_network(a: TensorNetwork, choice) -> Array:
    """Eliminate internal indices pairwise and restore the ordered boundary ports."""
    return emit_contraction(a, choice)


@reduction(
    Contract,
    where=lambda a: not isinstance(a, TensorNetwork),
    proof="Structax.Algebra.matrix_cut_invariant",
)
def contract_operator(a: Operator) -> Array:
    """Reshape the matrix entries to the operator's tensor coordinates."""
    return ask(dense_entries(a)).reshape(a.tensor_shape)


@reduction(DenseEntries, proof="Structax.Algebra.matrix_cut_invariant")
def matrix_from_network(a: TensorNetwork) -> Array:
    """Read the contracted tensor in its flattened matrix coordinates."""
    return ask(Contract(operator=a)).reshape(a.shape)


def _wire_rhs(a, vector, columns):
    if isinstance(vector, TensorNetwork):
        vector = ask(Contract(vector))
    elif isinstance(vector, Operator):
        vector = ask(dense_entries(vector))
    return k.reshape(vector, shape=(a.inputs.size, *columns))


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
    factors = basis.star_factors(basis.star_incidence(), x.dtype)
    rows, cols, weights, rank = factors
    limit = current().dense_entry_limit
    if rows and limit is not None and rank**2 > limit:
        image = apply_star(*factors, basis.shape, x)
        dual_rows = None if cols is None else tuple(k.conj(f) for f in cols)
        dual_cols = tuple(k.conj(f) for f in rows)
        weights = None if weights is None else k.conj(weights)
        return apply_star(dual_rows, dual_cols, weights, rank, basis.shape[::-1], image)
    return apply_gram(*factors, basis.shape)(x)


def _apply_wire_fast(a, x):
    """Apply a recognized wire pattern to flat RHS columns."""
    if (order := a.as_axis_permutation()) is not None:
        return permute_action(x, a.inputs.shape, order)
    if (star := a.star_incidence()) is not None:
        return apply_star(*a.star_factors(star, x.dtype), a.shape, x)
    if (basis := a.gram_factor()) is not None:
        return _wire_star_normal(basis, x)
    if (tucker := a.tucker_modes) is not None:
        return _wire_tucker_action(a, tucker, x)
    if (basis := a.tucker_gram_factor()) is not None:
        image = _wire_tucker_action(basis, basis.tucker_modes, x)
        adjoint = basis.H
        return _wire_tucker_action(adjoint, adjoint.tucker_modes, image)
    return None


@reduction(Apply, proof="Structax.Hypergraph.monoidal_interchange")
def apply_wire_contraction(a: TensorNetwork, vector: Array) -> Array:
    """Apply the ordered wire contraction with the RHS attached to its input ports."""
    rows, columns = action_shape(a, vector)
    rhs = _wire_rhs(a, vector, columns)
    return lower_contraction(a, rhs).reshape(rows + columns)


@reduction(Apply, proof="Structax.Hypergraph.monoidal_interchange")
def apply_structured_wires(a: TensorNetwork, vector: Array) -> Array:
    """Apply generators, permutations, stars and Tucker unfoldings in their factor spaces."""
    rows, columns = action_shape(a, vector)
    dtype = current().dtype(action_dtype(a, vector))
    rhs = _wire_rhs(a, vector, columns)
    if rhs.dtype != dtype:
        rhs = k.astype(rhs, dtype=dtype)

    if (part := _wire_operator(a)) is not None:
        value = ask(apply(part, rhs), columns=True)
    else:
        value = _apply_wire_fast(a, rhs if columns else rhs[:, None])
        if value is None:
            raise Unsupported("the network has no recognized factored action")
    if value.dtype != dtype:
        value = k.astype(value, dtype=dtype)
    value = k.reshape(value, shape=rows + columns)
    statuses = tuple(
        dict.fromkeys(s for op in operators_in((a, vector)) for s in op._stored_statuses)
    )
    return guard(value, *statuses) if statuses else value


@reduction(
    QuadraticForm,
    batchable=True,
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
)
def quadratic_wire_contraction(a: TensorNetwork, vector: Array) -> Array:
    """Contract each RHS with its image under the wire map, reusing the application."""
    _, columns = action_shape(a, vector)
    rhs = _wire_rhs(a, vector, columns)
    product = ask(apply(a, vector), columns=True)
    hold("product", product)
    shape = (a.inputs.size, *columns) if columns else (a.inputs.size, 1)
    rhs = k.reshape(rhs, shape=shape)
    image = k.reshape(product, shape=shape)
    if rhs.dtype != image.dtype:
        rhs = k.astype(rhs, dtype=image.dtype)
    value = k.einsum(k.conj(rhs), image, subscripts="ij,ij->j")
    return k.reshape(value, shape=columns)


@reduction(Trace, proof="Structax.Hypergraph.spider_trace")
def trace_tensor_network(a: TensorNetwork) -> Any:
    """Trace identifies each row wire with its matching column wire and sums the joined wires."""
    if a.outputs != a.inputs:
        return as_original(k.sum(ask(diagonal(a))), entry_dtype(a))
    closed = a.trace()
    if (source := closed.traced_generator) is not None:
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
        return guard(k.zeros((count,), dtype=dtype), *a._stored_statuses)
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
    return k.ldexp(tensor, -exponent), exponent


def _norm_coefficient(coefficient):
    # A disconnected wire contributes its size to the static coefficient.
    # Split a large integer before converting its mantissa to floating point.
    if isinstance(coefficient, Integral):
        coefficient = abs(int(coefficient))
        shift = max(0, coefficient.bit_length() - 1)
        return coefficient / (1 << shift), shift
    return frexp(abs(coefficient))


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
        return guard(k.zeros((), dtype=real_dtype(a)), *a._stored_statuses)
    dtype = working_precision(a)
    magnitude, exponent = _norm_coefficient(a.coefficient)
    if (leaf := _whole_tensor_norm_leaf(a)) is not None:
        length = ask(norm(leaf))
        fraction, shift = k.frexp(length)
        return as_original(k.ldexp(fraction * magnitude, exponent + shift), real_dtype(a))
    nodes = []
    for node in a.nodes:
        value = node.value
        if isinstance(value, Operator):
            value = k.reshape(
                ask(dense_entries(value)), shape=tuple(ax.size for ax in node.signature.axes)
            )
        tensor, shift = _scale_norm_tensor(value, dtype)
        nodes.append(replace(node, value=tensor, properties=frozenset()))
        exponent = exponent + shift
    wires = list(a.wires)
    for i, wire in enumerate(wires):
        if wire.weight is not None:
            tensor, shift = _scale_norm_tensor(wire.weight, dtype)
            wires[i] = replace(wire, weight=tensor)
            exponent = exponent + shift
    unit = replace(a, nodes=tuple(nodes), wires=tuple(wires), coefficient=1, properties=frozenset())
    paired = unit.multiply(unit.conj())
    squared = k.real(lower_contraction(replace(paired, output_ports=(), input_ports=())))
    root = k.sqrt(k.maximum(squared, 0))
    result = k.ldexp(root * magnitude, exponent)
    return guard(as_original(result, real_dtype(a)), require(squared >= 0))


@reduction(
    Norm,
    where=lambda a: any(isinstance(f.value, Operator) for f in a.nodes),
    proof="Structax.Hypergraph.hole_vjp_trace_identity",
)
def norm_network_by_actions(a: TensorNetwork, ord: str | int) -> Array:
    """Sum column energies of the Gram contraction when its generators only expose actions."""
    if ord != "fro":
        raise Unsupported("column energies give the Frobenius norm")
    if 0 in a.shape:
        return k.zeros((), dtype=real_dtype(a))
    source = a if a.inputs.size <= a.outputs.size else a.H
    n = source.inputs.size

    def length(j):
        basis = k.one_hot(j, n=n, dtype=working_precision(a))
        return checks.column_norm(ask(apply(source, basis)))

    lengths = k.map(length, k.arange(n=n), count=n, column_loop=True)
    return checks.column_norm(lengths)


def _tensor_gram_basis(a):
    if a._coefficients:
        return None
    return a.gram_factor() or a.tucker_gram_factor()


def _tensor_sample_shape(a, num_samples):
    return Sample(operator=a, num_samples=num_samples).output_spec(frozenset())[0]


def _apply_tensor_sample(a, basis, draws, num_samples):
    if isinstance(basis, TensorNetwork) and len(basis.inputs) > 1:
        draws = k.reshape(draws, shape=(*basis.inputs.shape, *draws.shape[1:]))
    value = ask(apply(basis, draws), columns=num_samples is not None)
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
    return guard(_apply_tensor_sample(a, root, draws, num_samples), *a._stored_statuses)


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
        return guard(k.zeros(shape, dtype=dtype), *a._stored_statuses)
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
    return guard(as_original(scaled, dtype), valid, *a._stored_statuses)


rules: tuple[Rule, ...] = (
    contract_network,
    contract_operator,
    matrix_from_network,
    apply_wire_contraction,
    apply_structured_wires,
    quadratic_wire_contraction,
    trace_tensor_network,
    diagonal_tensor_network,
    norm_tensor_network,
    norm_network_by_actions,
    sample_tensor_gram,
    sample_tensor_diagonal,
)
