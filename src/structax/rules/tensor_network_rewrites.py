"""Storage-preserving matrix representations of typed tensor contractions."""

from collections import Counter
from dataclasses import replace
from functools import reduce
from math import prod

from ..algebra import TensorNetwork, Wire
from ..algebra.builders import axis_permutation
from ..algebra.network import TensorSlice
from ..algebra.topology import boundary_order, components
from ..operators import (
    Dense,
    Diagonal,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Product,
    Sum,
    diag,
    identity,
    inv,
    kron,
    multi_dot,
    same,
)
from ..operators.guarded import guard_operator
from ..operators.helpers import promote_dtypes
from ..properties import assume, isometry
from .core import Rule, network_rewrite
from .shapes import adjoint_pair


def _tensor_rewrite(*, proof, reference=None):
    """Register a matrix-cut equality on a tensor network."""

    def declare(match):
        def body(a: TensorNetwork):
            # Matrix representations use arithmetic dtypes.
            if a.dtype != bool:
                yield from match(a)

        rule = network_rewrite(statement=match.__doc__, proof=proof)(match)
        return replace(rule, body=body, reference=reference)

    return declare


@network_rewrite(
    statement=(
        "The inverse of a Kronecker product of square maps is the Kronecker product "
        "of their inverses."
    ),
    proof="Structax.Hypergraph.network_kronecker",
)
def inverse_kronecker(a: Inverse):
    source = a.operand
    if isinstance(source, Kronecker) and all(m == n for m, n in (p.shape for p in source.factors)):
        yield assume(inv(source), *a.properties)


def _matrix_at_cut(node, rows, cols):
    """Read a generator as a matrix when the cut agrees with its stored axes."""
    if len(set(node.ports)) != len(node.ports):
        return None
    value = node.value
    if isinstance(value, Operator):
        matrix = value
        row_ports, col_ports = node.output_ports, node.input_ports
    elif len(node.ports) == 2:
        matrix = Dense(value)
        row_ports, col_ports = node.ports[:1], node.ports[1:]
    else:
        return None
    if (rows, cols) == (row_ports, col_ports):
        transpose = False
    elif (cols, rows) == (row_ports, col_ports):
        transpose = True
    else:
        return None
    if node.properties and (row_ports, col_ports) == (node.output_ports, node.input_ports):
        matrix = assume(matrix, *node.properties)
    if not transpose and not node.conjugated:
        return matrix
    # Leaf orientation is metadata. A composite's adjoint can conjugate dynamic
    # weights or perform other calculations, which belong to a directed rule.
    if not isinstance(matrix, Leaf):
        return None
    if transpose:
        return matrix._transform(node.conjugated)
    return matrix.conj()


def _factor_at_cut(a, nodes, rows, cols, *, unweight=()):
    """Induce one factor, retaining wire weights except those assigned to its peer."""
    wires = tuple(dict.fromkeys((*rows, *cols, *(w for f in nodes for w in f.ports))))
    if len(nodes) == 1 and all(w in unweight or a.wires[w].weight is None for w in wires):
        matrix = _matrix_at_cut(nodes[0], rows, cols)
        if matrix is not None:
            return matrix
    labels = {w: i for i, w in enumerate(wires)}
    return TensorNetwork(
        tuple(f.rewire(labels) for f in nodes),
        tuple(Wire(a.wires[w].axis) if w in unweight else a.wires[w] for w in wires),
        tuple(labels[w] for w in rows),
        tuple(labels[w] for w in cols),
    )


def _scale_at_cut(a, matrix):
    """Retain the scalar coefficient and its contribution to the network dtype."""
    if a.coefficient == 1 and a.dtype == matrix.dtype:
        return matrix
    # NumPy scalars are static in a network. A Sum would bind them as new array
    # inputs; use a literal weight and carry explicit precision in an identity.
    coefficient = a.coefficient.item() if hasattr(a.coefficient, "item") else a.coefficient
    scaled = Sum((coefficient,), (matrix,))
    if scaled.dtype != a.dtype:
        return Product((identity(matrix.shape[0], dtype=a.dtype), scaled))
    return scaled


@_tensor_rewrite(proof="Structax.Protocols.entries_stored")
def single_tensor_generator(a: TensorNetwork):
    """An isolated generator at its matrix cut represents its stored map times the coefficient."""
    if len(a.nodes) != 1 or a._coefficients or any(w.weight is not None for w in a.wires):
        return
    matrix = _matrix_at_cut(a.nodes[0], a.output_ports, a.input_ports)
    if matrix is not None:
        yield _scale_at_cut(a, matrix)


@_tensor_rewrite(proof="Structax.Protocols.entries_product")
def tensor_matrix_chain(a: TensorNetwork):
    """Consecutive matrix generators contract by ordinary matrix multiplication."""
    if len(a.nodes) < 2 or not a.output_ports or not a.input_ports or a._coefficients:
        return
    if any(w.weight is not None for w in a.wires):
        return
    degree = Counter((*a.output_ports, *a.input_ports, *(w for f in a.nodes for w in f.ports)))
    if any(n != 2 for n in degree.values()):
        return

    ends = {}
    for f in a.nodes:
        if isinstance(f.value, Operator):
            left, right = f.output_ports, f.input_ports
        elif len(f.ports) == 2:
            left, right = f.ports[:1], f.ports[1:]
        else:
            return
        if not left or not right:
            return
        ends.setdefault(left, []).append((f, right))
        ends.setdefault(right, []).append((f, left))

    boundary = a.output_ports
    used = set()
    parts = []
    while len(used) < len(a.nodes):
        links = [(f, end) for f, end in ends.get(boundary, ()) if f not in used]
        if len(links) != 1:
            return
        f, end = links[0]
        matrix = _matrix_at_cut(f, boundary, end)
        if matrix is None:
            return
        used.add(f)
        parts.append(matrix)
        boundary = end
    if boundary == a.input_ports:
        yield _scale_at_cut(a, Product(tuple(parts)))


@_tensor_rewrite(proof="Structax.AxisPerm.select_kronecker")
def disconnected_kronecker(a: TensorNetwork):
    """A disconnected network equals the Kronecker product of its components in boundary order."""
    # A cancelled premise no longer has a subject in the incidence table.
    if (
        any(f.cancellations for f in a._coefficients)
        or a.coefficient == 0
        or a.as_axis_permutation() is not None
    ):
        return
    # Retain storage and status from erased generators in their scalar components.
    nodes = a._generators
    groups = components(nodes, len(a.wires), a.output_ports, a.input_ports)
    if len(groups) < 2:
        return

    groups = sorted(groups, key=lambda group: group.output_ports)
    parts = tuple(
        _factor_at_cut(
            a,
            tuple(nodes[i] for i in group.nodes),
            tuple(a.output_ports[j] for j in group.output_ports),
            tuple(a.input_ports[j] for j in group.input_ports),
        )
        for group in groups
    )
    row_order = tuple(j for group in groups for j in group.output_ports)
    col_order = tuple(j for group in groups for j in group.input_ports)
    permute_rows = row_order != tuple(range(len(row_order)))
    permute_cols = col_order != tuple(range(len(col_order)))
    if not (permute_rows or permute_cols):
        yield _scale_at_cut(a, kron(*parts))
        return
    # Keep both boundary permutations exposed, including for a scaled congruence.
    if a.coefficient != 1 or a.dtype != promote_dtypes(*(part.dtype for part in parts)):
        parts = (_scale_at_cut(a, parts[0]), *parts[1:])
    factors = []
    if permute_rows:
        factors.append(axis_permutation(a.outputs.shape, row_order).H)
    factors.append(kron(*parts))
    if permute_cols:
        factors.append(axis_permutation(a.inputs.shape, col_order))
    yield multi_dot(factors)


def _separating_bonds(a):
    """Orient narrow bonds with all output ports on the left and all inputs on the right."""
    layout = a.connected_components()
    if len(layout.components) != 1 or not a.output_ports or not a.input_ports:
        return
    rows, cols = set(a.output_ports), set(a.input_ports)
    bound = min(a.shape)
    for bond in layout.bonds:
        if bond.space.size >= bound:
            continue
        for left, right in (bond.sides, bond.sides[::-1]):
            if rows.issubset(w for i in left for w in a.nodes[i].ports) and cols.issubset(
                w for i in right for w in a.nodes[i].ports
            ):
                yield bond.wires, left, right
                break


def _cut_product(a, factors, *, scale_at):
    if a.coefficient == 1 and a.dtype == promote_dtypes(*(part.dtype for part in factors)):
        return Product(factors)
    scaled = _scale_at_cut(a, factors[scale_at])
    return Product((*factors[:scale_at], scaled, *factors[scale_at + 1 :]))


def _cut_adjoints(left, right):
    return (
        isinstance(left, (Leaf, TensorNetwork))
        and type(left) is type(right)
        and adjoint_pair(left, right)
    )


@_tensor_rewrite(
    proof="Structax.Protocols.entries_product",
    reference="Structax.Hypergraph.batch_sum_low_rank_eq_compound_bond",
)
def expose_batch_sum(a: TensorNetwork):
    """A sum of batched matrix products contracts one compound batch and rank coordinate."""
    if (
        a._coefficients
        or len(a.nodes) != 2
        or len(a.output_ports) != 1
        or len(a.input_ports) != 1
        or len(a.wires) != 4
        or any(w.weight is not None for w in a.wires)
    ):
        return
    row, col = (*a.output_ports, *a.input_ports)
    for left, right in (a.nodes, a.nodes[::-1]):
        bond = tuple(w for w in left.ports if w != row)
        if (
            len(left.ports) == len(right.ports) == 3
            and len(set(bond)) == 2
            and col not in bond
            and row in left.ports
            and set(right.ports) == {col, *bond}
            and prod(a.wires[w].axis.size for w in bond) <= min(a.shape)
        ):
            u = _factor_at_cut(a, (left,), a.output_ports, bond)
            v = _factor_at_cut(a, (right,), bond, a.input_ports)
            yield _scale_at_cut(a, Product((u, u.H if _cut_adjoints(u, v) else v)))
            return


@_tensor_rewrite(proof="Structax.Protocols.entries_kronecker")
def expose_kronecker_sum(a: TensorNetwork):
    """Sum the Kronecker products of two matrix slices over a small shared wire."""
    if (
        a._coefficients
        or len(a.nodes) != 2
        or len(a.output_ports) != 2
        or len(a.input_ports) != 2
        or any(w.weight is not None for w in a.wires)
    ):
        return
    boundary = set(a.output_ports + a.input_ports)
    if len(boundary) != 4:
        return
    nodes = a.nodes if a.output_ports[0] in a.nodes[0].ports else a.nodes[::-1]
    bonds, slices = [], []
    for node, row, col in zip(nodes, a.output_ports, a.input_ports, strict=True):
        internal = set(node.ports) - boundary
        if (
            isinstance(node.value, Operator)
            or node.properties
            or len(node.ports) != 3
            or len(internal) != 1
            or row not in node.ports
            or col not in node.ports
        ):
            return
        (bond,) = internal
        part = TensorSlice(node.value, node.ports.index(bond), 0)
        if node.ports.index(row) > node.ports.index(col):
            part = part._transform(node.conjugated)
        elif node.conjugated:
            part = part.conj()
        bonds.append(bond)
        slices.append(part)

    sizes = tuple(a.wires[bond].axis.size for bond in bonds)
    # Broadcasting leaves the singleton leg private to its own generator.
    if bonds[0] != bonds[1] and 1 not in sizes:
        return
    extent = sizes[0] if sizes[1] == 1 else sizes[1]
    if not 1 <= extent <= 4:
        return
    terms = tuple(
        kron(
            *(
                replace(part, index=i) if size != 1 else part
                for part, size in zip(slices, sizes, strict=True)
            )
        )
        for i in range(extent)
    )
    coefficient = a.coefficient.item() if hasattr(a.coefficient, "item") else a.coefficient
    result = Sum((coefficient,) * extent, terms)
    if result.dtype != a.dtype:
        result = Product((identity(a.shape[0], dtype=a.dtype), result))
    yield result


def _cut_wire_center(a, wires, weighted):
    if not weighted:
        return identity(prod(a.wires[w].axis.size for w in wires), dtype=a.dtype)
    if len(wires) == 1:
        wire = a.wires[wires[0]]
        center = diag(wire.weight)
        return center.H if wire.conjugated else center
    return _factor_at_cut(a, (), wires, wires)


@_tensor_rewrite(proof="Structax.Protocols.entries_product")
def separating_bond_product(a: TensorNetwork):
    """Sum over narrow separating coordinates by multiplying the induced maps."""
    # Deleted generators can carry residual checks and evidence for earlier cancellations.
    if a._coefficients or len(a.nodes) < 2:
        return
    cuts = []
    for wires, left_side, right_side in _separating_bonds(a):
        left_nodes = tuple(a.nodes[i] for i in left_side)
        left = _factor_at_cut(a, left_nodes, a.output_ports, wires, unweight=wires)
        right = _factor_at_cut(
            a, tuple(a.nodes[i] for i in right_side), wires, a.input_ports, unweight=wires
        )
        cuts.append((wires, frozenset(left_side), frozenset(right_side), left, right))
        weighted = any(a.wires[w].weight is not None for w in wires)
        if _cut_adjoints(left, right):
            if weighted or a.coefficient != 1 or a.dtype != promote_dtypes(left.dtype, right.dtype):
                center = _cut_wire_center(a, wires, weighted)
                yield _cut_product(a, (left, center, left.H), scale_at=1)
            else:
                yield Product((left, left.H))
        else:
            if weighted:
                left = _factor_at_cut(a, left_nodes, a.output_ports, wires)
            yield _cut_product(a, (left, right), scale_at=0)

    # Two cuts may enclose a center. Keep it visible whenever the untouched
    # outside maps are structural adjoints. The center owns both cut weights.
    indices = frozenset(range(len(a.nodes)))
    for rows, left_side, _, left, _ in cuts:
        for cols, _, right_side, _, right in cuts:
            middle = indices - left_side - right_side
            if middle and left_side.isdisjoint(right_side) and _cut_adjoints(left, right):
                center = _factor_at_cut(a, tuple(a.nodes[i] for i in sorted(middle)), rows, cols)
                yield _cut_product(a, (left, center, left.H), scale_at=1)


def _wire_diagonal(a, ports):
    parts = []
    for port in ports:
        wire = a.wires[port]
        if wire.weight is None:
            part = identity(wire.axis.size)
        else:
            part = Diagonal(wire.weight)
            if wire.conjugated:
                part = part.conj()
        parts.append(part)
    return kron(*parts) if parts else identity(1, dtype=a.dtype)


@_tensor_rewrite(proof="Structax.Protocols.entries_product")
def peel_boundary_weights(a: TensorNetwork):
    """Expose weights on independent boundary wires as diagonal matrix factors."""
    boundary = a.output_ports + a.input_ports
    if (
        a._coefficients
        or not a.nodes
        or not a.output_ports
        or not a.input_ports
        or len(set(boundary)) != len(boundary)
    ):
        return
    rows = any(a.wires[w].weight is not None for w in a.output_ports)
    cols = any(a.wires[w].weight is not None for w in a.input_ports)
    if rows or cols:
        middle = _factor_at_cut(a, a.nodes, a.output_ports, a.input_ports, unweight=boundary)
        left = (_wire_diagonal(a, a.output_ports),) if rows else ()
        right = (_wire_diagonal(a, a.input_ports),) if cols else ()
        yield _cut_product(a, (*left, middle, *right), scale_at=len(left))


@_tensor_rewrite(proof="Structax.Protocols.entries_product")
def peel_boundary_isometry(a: TensorNetwork):
    """Expose matching isometric generators at the boundaries of a congruence."""
    outer = a.output_ports + a.input_ports
    exterior = set(outer)
    if (
        a._coefficients
        or not a.output_ports
        or not a.input_ports
        or len(exterior) != len(outer)
        or any(a.wires[w].weight is not None for w in exterior)
    ):
        return
    left = [node for node in a.nodes if node.output_ports == a.output_ports]
    right = [node for node in a.nodes if node.output_ports == a.input_ports]
    if len(left) != 1 or len(right) != 1:
        return
    (left,), (right,) = left, right
    if (
        left.signature != right.signature
        or left.conjugated == right.conjugated
        or not same(left.value, right.value)
        or isometry not in left.known_properties | right.known_properties
        or any(
            exterior.intersection(node.input_ports)
            or len(set(node.input_ports)) != len(node.input_ports)
            for node in (left, right)
        )
    ):
        return
    middle = tuple(node for node in a.nodes if node is not left and node is not right)
    if any(exterior.intersection(node.ports) for node in middle):
        return
    q = _factor_at_cut(a, (left,), left.output_ports, left.input_ports, unweight=left.input_ports)
    qh = _factor_at_cut(
        a, (right,), right.input_ports, right.output_ports, unweight=right.input_ports
    )
    core = _factor_at_cut(a, middle, left.input_ports, right.input_ports)
    yield _scale_at_cut(a, Product((q, core, qh)))


@_tensor_rewrite(proof="Structax.Hypergraph.weighted_spider_fuse")
def expose_diagonal_wires(a: TensorNetwork):
    """Matched equality wires give a diagonal map in boundary order."""
    if (
        not a._coefficients
        and a.output_ports == a.input_ports
        and len(set(a.output_ports)) == len(a.output_ports)
        and all(
            len(f.ports) == 1
            and f.ports[0] in a.output_ports
            and not isinstance(f.value, Operator)
            and not f.properties
            for f in a.nodes
        )
    ):
        weights = {port: [] for port in a.output_ports}
        for node in a.nodes:
            diagonal = Diagonal(node.value)
            weights[node.ports[0]].append(diagonal.conj() if node.conjugated else diagonal)
        diagonal = tuple(
            multi_dot((_wire_diagonal(a, (port,)), *weights[port])) for port in a.output_ports
        )
        result = kron(*diagonal) if diagonal else identity(1, dtype=a.dtype)
        yield _scale_at_cut(a, result)


@_tensor_rewrite(proof="Structax.AxisPerm.select_diagonal_sides")
def expose_permutation_wires(a: TensorNetwork):
    """Separate the weights and coefficient of a bijective axis permutation."""
    if a.nodes or a._coefficients or a.input_ports == a.output_ports:
        return
    order = boundary_order(a.output_ports, a.input_ports)
    if order is None:
        return
    weighted = any(w.weight is not None for w in a.wires)
    perm = axis_permutation(a.inputs.shape, order)
    if same(a, perm):
        return
    result = Product((_wire_diagonal(a, a.output_ports), perm)) if weighted else perm
    yield _scale_at_cut(a, result)


def _star_sides(a, layout):
    rank = (layout.rank_wire,)
    left = tuple(a.nodes[i] for i, _ in layout.row_labels)
    right = tuple(a.nodes[i] for i, _ in layout.column_labels)
    u = _factor_at_cut(a, left, a.output_ports, rank, unweight=rank)
    vt = _factor_at_cut(a, right, rank, a.input_ports, unweight=rank)
    weights = (_wire_diagonal(a, rank),) if a.wires[rank[0]].weight is not None else ()
    return u, weights, vt


@_tensor_rewrite(proof="Structax.TensorOps.cp_unfold")
def expose_star_factors(a: TensorNetwork):
    """Split a CP unfolding into its two star factors and rank weights."""
    if a._coefficients or a.coefficient == 0:
        return
    unscaled = replace(a, coefficient=1) if a.coefficient != 1 else a
    vectors = [
        node
        for node in unscaled.nodes
        if len(node.ports) == 1 and not isinstance(node.value, Operator) and not node.properties
    ]
    if len(vectors) == 1:
        (vector,) = vectors
        (rank,) = vector.ports
        wire = unscaled.wires[rank]
        if wire.weight is None and rank not in (*unscaled.output_ports, *unscaled.input_ports):
            unscaled = replace(
                unscaled,
                nodes=tuple(node for node in unscaled.nodes if node is not vector),
                wires=(
                    *unscaled.wires[:rank],
                    Wire(wire.axis, vector.value, vector.conjugated),
                    *unscaled.wires[rank + 1 :],
                ),
            )
    layout = unscaled.star_incidence()
    if layout is None or layout.row_labels is None or layout.column_labels is None:
        return
    u, weights, vt = _star_sides(unscaled, layout)
    yield _scale_at_cut(a, Product((u, *weights, vt)))


@_tensor_rewrite(proof="Structax.Closure.hadamard_lowrank")
def expose_rowwise_factors(a: TensorNetwork):
    """A rowwise tensor product is a Kronecker product followed by equality of the rows."""
    if a._coefficients or a.coefficient == 0:
        return
    # Put the shared wire on the row boundary for a rowwise product and its transpose.
    transposed = len(a.output_ports) > 1 and len(a.input_ports) == 1
    rows = a.T if transposed else a
    unscaled = replace(rows, coefficient=1) if rows.coefficient != 1 else rows
    layout = unscaled.star_incidence()
    if layout is None or layout.row_labels is not None or len(layout.column_labels) < 2:
        return
    bond = layout.rank_wire
    modes = tuple(
        _factor_at_cut(rows, (rows.nodes[i],), (bond,), (port,), unweight=(bond,))
        for (i, _), port in zip(layout.column_labels, rows.input_ports, strict=True)
    )
    merge = TensorNetwork.from_wire(rows.wires[bond].axis, inputs=len(modes))
    weights = (_wire_diagonal(rows, (bond,)),) if rows.wires[bond].weight is not None else ()
    result = Product((*weights, merge, kron(*modes)))
    yield _scale_at_cut(a, result.T if transposed else result)


@_tensor_rewrite(proof="Structax.TensorOps.cp_gram")
def expose_star_gram(a: TensorNetwork):
    """Contract the row modes of a CP Gram in the shared rank space."""
    # A scalar normal map is already a squared norm. Expanding its signed
    # rank products can lose the entire result through cancellation.
    if a.shape == (1, 1) or a._coefficients or a.coefficient == 0:
        return
    unscaled = replace(a, coefficient=1) if a.coefficient != 1 else a
    factor = unscaled.gram_factor()
    if factor is None:
        return
    layout = factor.star_incidence()
    mode_grams = layout.row_labels is not None and len(layout.row_labels) > 1
    if layout.row_labels is None or layout.column_labels is None:
        # For a tall one-sided basis, emit the smaller mode Grams directly.
        # Expanding both full bases also expands their rowwise Kronecker views.
        if not mode_grams or factor.shape[0] <= factor.shape[1]:
            yield _scale_at_cut(a, Product((factor.H, factor)))
        outer = ()
        rank = (layout.rank_wire,)
        weights = (
            (_wire_diagonal(factor, rank),) if factor.wires[rank[0]].weight is not None else ()
        )
    else:
        u, weights, vt = _star_sides(factor, layout)
        outer = (vt,)
        middle = Product((u.H, u))
        yield _scale_at_cut(a, Product((vt.H, *(w.H for w in weights), middle, *weights, vt)))

    if mode_grams:
        # Each summed output mode contributes its own small Gram. Multiplying
        # their entries shares the two free rank coordinates, without tracing
        # a matmul, a transpose, or an entrywise kernel during saturation.
        rank = (layout.rank_wire,)
        grams = []
        for (i, _), port in zip(layout.row_labels, factor.output_ports, strict=True):
            mode = _matrix_at_cut(factor.nodes[i], (port,), rank)
            grams.append(TensorNetwork.from_array(Product((mode._transform(True), mode))))
        core = reduce(TensorNetwork.multiply, grams)
        right = (*weights, *outer)
        result = Product((*(op.H for op in reversed(right)), core, *right)) if right else core
        yield _scale_at_cut(a, result)


@_tensor_rewrite(proof="Structax.Closure.mul_mulVec")
def expose_wire_gram(a: TensorNetwork):
    """Expose the matching matrix and its adjoint at a summed wire cut."""
    if a._coefficients or a.inputs != a.outputs or len(a.nodes) != 2 or a.coefficient == 0:
        return
    boundary = a.output_ports + a.input_ports
    exterior = set(boundary)
    if len(exterior) != len(boundary):
        return
    for right, left in (a.nodes, a.nodes[::-1]):
        if (
            right.conjugated == left.conjugated
            or right.signature != left.signature
            or not same(right.value, left.value)
            or not set(a.input_ports) <= set(right.ports)
        ):
            continue
        shared = tuple(dict.fromkeys(w for w in right.ports if w not in exterior))
        if not shared or any(a.wires[w].weight is not None for w in shared):
            continue
        mirror = dict(zip(a.input_ports, a.output_ports, strict=True))
        mirror.update((w, w) for w in shared)
        if tuple(mirror.get(w) for w in right.ports) != left.ports:
            continue
        if any(not same(a.wires[w].conj(), a.wires[v]) for w, v in mirror.items()):
            continue
        # A composite's adjoint may perform arithmetic. Keep both orientations
        # as incidence views in that case.
        factor = _factor_at_cut(a, (right,), shared, a.input_ports)
        adjoint = _factor_at_cut(a, (left,), a.output_ports, shared)
        yield _scale_at_cut(a, Product((adjoint, factor)))
        return


def _storage_only_tucker(a):
    # The topology recognizer conjugates stored factors while reading mode metadata.
    return all(
        not f.conjugated or isinstance(f.value, Leaf) or not isinstance(f.value, Operator)
        for f in a.nodes
    )


@_tensor_rewrite(proof="Structax.TensorOps.tucker_mode_product")
def expose_tucker_modes(a: TensorNetwork):
    """Separate a Tucker unfolding into the mode bases and its recut core."""
    if a._coefficients or a.coefficient == 0 or not _storage_only_tucker(a):
        return
    unscaled = replace(a, coefficient=1) if a.coefficient != 1 else a
    layout = unscaled.tucker_modes
    if layout is None or len(a.nodes) < 2:
        return
    core, rows, cols = layout
    owners = {f.output_ports[0]: f for f in a.nodes if f is not core}

    def modes(outer_ports, layout, *, transpose):
        parts, inner_ports = [], []
        for outer, (axis, value) in zip(outer_ports, layout, strict=True):
            inner = core.ports[axis]
            inner_ports.append(inner)
            if value is None:
                parts.append(identity(a.wires[inner].axis.size))
            else:
                cut = ((inner,), (outer,)) if transpose else ((outer,), (inner,))
                parts.append(_factor_at_cut(a, (owners[outer],), *cut))
        return (kron(*parts) if parts else identity(1)), tuple(inner_ports)

    left, inner_rows = modes(a.output_ports, rows, transpose=False)
    right, inner_cols = modes(a.input_ports, cols, transpose=True)
    middle = _factor_at_cut(a, (core,), inner_rows, inner_cols)
    yield _scale_at_cut(a, Product((left, middle, right)))


@_tensor_rewrite(proof="Structax.TensorOps.tucker_isometric_gram")
def expose_tucker_gram(a: TensorNetwork):
    """Read the reduced Tucker Gram after its contracted isometric modes cancel."""
    if not _storage_only_tucker(a) or (factor := a.tucker_gram_factor()) is None:
        return
    result = Product((factor.H, factor))
    # The cancellation can remove the widest scalar type and checked generators.
    if result.dtype != a.dtype:
        result = Product((identity(a.shape[0], dtype=a.dtype), result))
    for status in a._stored_statuses:
        result = guard_operator(result, status)
    yield result


rules: tuple[Rule, ...] = (
    single_tensor_generator,
    disconnected_kronecker,
    inverse_kronecker,
    expose_batch_sum,
    expose_kronecker_sum,
    separating_bond_product,
    peel_boundary_weights,
    peel_boundary_isometry,
    expose_diagonal_wires,
    expose_permutation_wires,
    expose_star_gram,
    expose_star_factors,
    expose_rowwise_factors,
    expose_wire_gram,
    expose_tucker_modes,
    expose_tucker_gram,
    tensor_matrix_chain,
)
