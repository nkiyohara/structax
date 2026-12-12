"""Typed contractions. Free ports are ordered codomain first, then domain."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field, replace
from math import prod
from numbers import Number
from typing import ClassVar

import numpy as np

from .. import kernels
from ..backends import backend_of, canonical_dtype, register_kinds, working_dtype
from ..errors import Unsupported
from ..fields import array_leaves, static
from ..operators import Dense, ImagPart, Leaf, NormBounds, Operator, same
from ..operators.base import as_tensor_network
from ..operators.capabilities import has_specialized_apply
from ..operators.helpers import Array, promote_dtypes, transposed_properties, weight_dtype
from .canonical import canonicalize, sum_space
from .evaluate import evaluate_dense, permute_action
from .nodes import TensorNode, Wire, _Coefficient, operator_entries
from .norms import network_norm_bound
from .space import Axis, Signature, TensorSpace, normalize_axis_positions, reshape_axes
from .star import StarIncidence, apply_gram, apply_star, star_norm_bound
from .topology import boundary_order, connectivity


@dataclass(frozen=True, eq=False, repr=False)
class TensorSlice(Leaf):
    """A matrix obtained by fixing one coordinate of a stored rank-three tensor."""

    _serializable: ClassVar[bool] = True

    tensor: Array
    axis: int = static()
    index: int = static()

    def __post_init__(self):
        if len(self.tensor.shape) != 3 or not 0 <= self.axis < 3:
            raise ValueError("a tensor slice needs a rank-three tensor and a valid axis")
        if not 0 <= self.index < self.tensor.shape[self.axis]:
            raise ValueError("tensor slice index is outside its axis")

    @property
    def shape(self):
        return self._size(tuple(n for i, n in enumerate(self.tensor.shape) if i != self.axis))

    @property
    def dtype(self):
        return canonical_dtype(self.tensor)

    def stored_matrix(self):
        index = tuple(self.index if i == self.axis else slice(None) for i in range(3))
        return self.tensor[index]

    def matvec(self, x):
        return kernels.matmul(self.oriented(self.stored_matrix()), x)

    def norm_bound(self):
        return Dense(self.stored_matrix()).norm_bound()


register_kinds(TensorSlice)


@dataclass(frozen=True, eq=False, repr=False)
class TensorNetwork(Operator):
    """A canonical contraction with ordered boundary ports and storage-backed generators."""

    _preserve_sharing: ClassVar[bool] = True

    nodes: tuple[TensorNode, ...]
    wires: tuple[Wire, ...]
    output_ports: tuple[int, ...] = static()
    input_ports: tuple[int, ...] = static()
    coefficient: Number = static(default=1)
    joins: InitVar[tuple[tuple[int, int], ...]] = ()

    _coefficients: tuple[_Coefficient, ...] = field(default=(), kw_only=True, repr=False)

    def _display_shape(self):
        outputs, inputs = self.outputs.shape, self.inputs.shape
        return f"({', '.join(map(str, outputs))}) ← ({', '.join(map(str, inputs))})"

    @property
    def _stored_statuses(self):
        return tuple(code for f in self._coefficients for code in f._statuses)

    @property
    def _generators(self):
        # compat(v0.4) Legacy spelling used by external tensor readers.
        return self.generators

    @property
    def generators(self):
        return tuple(self.nodes) + tuple(self._coefficients)

    def __post_init__(self, joins):
        if not isinstance(self.coefficient, Number):
            raise TypeError("a static graph coefficient must be a number")
        blocks = canonicalize(
            tuple(self.generators),
            tuple(self.wires),
            tuple(self.output_ports),
            tuple(self.input_ports),
            tuple(joins),
            self.coefficient,
        )
        for name, value in zip(
            ("nodes", "wires", "output_ports", "input_ports", "coefficient"), blocks, strict=True
        ):
            if name == "nodes":
                object.__setattr__(
                    self, "_coefficients", tuple(f for f in value if isinstance(f, _Coefficient))
                )
                value = tuple(f for f in value if not isinstance(f, _Coefficient))
            object.__setattr__(self, name, value)

    @classmethod
    def from_array(cls, value, signature=None, *, properties=()):
        """An array defaults to a tensor state; an operator retains its matrix cut."""
        if signature is None:
            space = TensorSpace(tuple(Axis(n) for n in value.shape))
            rows = 1 if isinstance(value, Operator) else len(space)
            signature = Signature(inputs=space[rows:], outputs=space[:rows])
        wires = tuple(Wire(a) for a in signature.axes)
        f = TensorNode(value, signature, tuple(range(len(wires))), frozenset(properties))
        return cls((f,), wires, f.output_ports, f.input_ports)

    @property
    def outputs(self):
        return TensorSpace(tuple(self.wires[w].axis for w in self.output_ports))

    @property
    def inputs(self):
        return TensorSpace(tuple(self.wires[w].axis for w in self.input_ports))

    @property
    def signature(self):
        return Signature(inputs=self.inputs, outputs=self.outputs)

    @property
    def structural_key(self):
        return (
            self.coefficient,
            tuple(w.sort_key for w in self.wires),
            tuple((f.sort_key, f.ports) for f in self.nodes),
            self.output_ports,
            self.input_ports,
        )

    def compose(self, other):
        if self.inputs != other.outputs:
            raise ValueError("composition needs matching typed spaces")
        nodes, wires, rows, cols = self._union(other)
        return TensorNetwork(
            nodes,
            wires,
            self.output_ports,
            cols,
            self.coefficient * other.coefficient,
            tuple(zip(self.input_ports, rows, strict=True)),
        )

    def __matmul__(self, other):
        if isinstance(other, TensorNetwork):
            return self.compose(other)
        return super().__matmul__(other)

    def __add__(self, other):
        if isinstance(other, TensorNetwork):
            sum_space((self.outputs, other.outputs))
            sum_space((self.inputs, other.inputs))
        return super().__add__(other)

    @property
    def shape(self):
        """Matrix dimensions with each side of the cut flattened in C order."""
        return self.outputs.size, self.inputs.size

    @property
    def tensor_shape(self):
        return self.outputs.shape + self.inputs.shape

    @property
    def dtype(self):
        return promote_dtypes(
            *(
                f.value.dtype if isinstance(f.value, Operator) else canonical_dtype(f.value)
                for f in self.generators
            ),
            *(canonical_dtype(w.weight) for w in self.wires if w.weight is not None),
            weight_dtype(self.coefficient),
        )

    def __mul__(self, coefficient):
        if isinstance(coefficient, Operator):
            if not self.signature.axes:
                return self.tensor_product(as_tensor_network(coefficient))
            if isinstance(coefficient, TensorNetwork) and not coefficient.signature.axes:
                return self.tensor_product(coefficient)
            return NotImplemented
        if type(coefficient) in (int, float, complex):
            return replace(self, coefficient=self.coefficient * coefficient, properties=frozenset())
        if getattr(coefficient, "shape", None) == () and hasattr(coefficient, "dtype"):
            return self.tensor_product(TensorNetwork.from_array(coefficient))
        return super().__mul__(coefficient)

    def as_axis_permutation(self):
        if not self.nodes and self.coefficient == 1 and all(w.weight is None for w in self.wires):
            return boundary_order(self.output_ports, self.input_ports)
        return None

    def known_inverse(self):
        return self.H if self.as_axis_permutation() is not None else None

    def with_wire_weight(self):
        """Move a unique internal rank vector to its wire without evaluating it."""
        unscaled = self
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
        return unscaled

    def _star_incidence(self):
        # compat(v0.4)
        return self.star_incidence()

    def star_incidence(self):
        if (
            self.coefficient != 1
            or self._coefficients
            or any(
                isinstance(f.value, Operator)
                and (
                    not isinstance(f.value, Dense)
                    or len(f.output_ports) != 1
                    or len(f.input_ports) != 1
                )
                for f in self.nodes
            )
        ):
            return None
        layout = StarIncidence.match(
            tuple(f.ports for f in self.nodes), self.output_ports, self.input_ports
        )
        if layout and all(
            i == layout.rank_wire or w.weight is None for i, w in enumerate(self.wires)
        ):
            return layout
        return None

    def _gram_factor(self):
        # compat(v0.4)
        return self.gram_factor()

    def gram_factor(self):
        """Recover a single-wire A when the network is AᴴA, up to summed-wire order."""
        if (
            self.coefficient != 1
            or self._coefficients
            or not self.nodes
            or len(self.nodes) % 2
            or self.inputs != self.outputs
            or any(len(f.ports) != 2 for f in self.nodes)
        ):
            return None
        for conjugated in (False, True):
            right = tuple(f for f in self.nodes if f.conjugated == conjugated)
            left = tuple(f for f in self.nodes if f.conjugated != conjugated)
            if len(right) != len(left):
                return None
            labels = tuple(dict.fromkeys(w for f in right for w in f.ports))
            other = {w for f in left for w in f.ports}
            if not set(self.input_ports) <= set(labels) or set(self.output_ports).intersection(
                labels
            ):
                continue
            shared = tuple(w for w in labels if w in other)
            if any(self.wires[w].weight is not None for w in shared):
                continue
            remap = {w: i for i, w in enumerate(labels)}
            a = TensorNetwork(
                tuple(f.rewire(remap) for f in right),
                tuple(self.wires[w] for w in labels),
                tuple(remap[w] for w in shared),
                tuple(remap[w] for w in self.input_ports),
            )
            if not a._star_incidence():
                continue
            # Match mirrored wires by their boundary positions. Summed mode wires
            # match themselves, and at most one private center remains on each side.
            mirror = dict(zip(self.input_ports, self.output_ports, strict=True))
            mirror.update((w, w) for w in shared)
            inner = set(labels) - mirror.keys()
            dual = other - set(mirror.values())
            if len(inner) != len(dual) or len(inner) > 1:
                continue
            mirror.update(zip(inner, dual, strict=True))
            if any(not same(self.wires[w].conj(), self.wires[v]) for w, v in mirror.items()):
                continue
            mates = {f.ports: f for f in left}
            if all(
                (mate := mates.get(tuple(mirror[w] for w in f.ports))) is not None
                and f.signature == mate.signature
                and f.properties == mate.properties
                and same(f.value, mate.value)
                for f in right
            ):
                return a
        return None

    def _star_factors(self, incidence, dtype):
        def entries(f):
            if isinstance(f.value, Dense):
                value = f.value.oriented(kernels.astype(f.value.matrix, dtype=dtype))
            else:
                value = kernels.astype(f.value, dtype=dtype)
            return kernels.conj(value) if f.conjugated else value

        rows, cols = incidence.side_matrices(tuple(map(entries, self.nodes)))
        wire = self.wires[incidence.rank_wire]
        weight = wire.weight
        if weight is not None:
            weight = kernels.astype(weight, dtype=dtype)
            if wire.conjugated:
                weight = kernels.conj(weight)
        return rows, cols, weight, wire.axis.size

    def matvec(self, x):
        if parts := self._entrywise_operands:
            if not all(isinstance(part, Dense) for part in parts):
                raise Unsupported(
                    "An entrywise product of structured operators needs a planned action"
                )
            left, right = parts
            return kernels.matmul(left.oriented(left.matrix) * right.oriented(right.matrix), x)
        if self.as_axis_permutation() is not None:
            dtype = promote_dtypes(self.dtype, canonical_dtype(x))
            return permute_action(
                kernels.astype(x, dtype=dtype), self.inputs.shape, self.as_axis_permutation()
            )
        if layout := self._star_incidence():
            dtype = promote_dtypes(self.dtype, canonical_dtype(x))
            return apply_star(
                *self._star_factors(layout, dtype), self.shape, kernels.astype(x, dtype=dtype)
            )

        if (a := self._gram_factor()) is not None:
            dtype = promote_dtypes(a.dtype, canonical_dtype(x))
            return apply_gram(*a._star_factors(a._star_incidence(), dtype), a.shape)(
                kernels.astype(x, dtype=dtype)
            )
        columns = TensorSpace(tuple(Axis(n) for n in x.shape[1:]))
        rhs = TensorNetwork.from_array(
            x.reshape((*self.inputs.shape, *columns.shape)),
            Signature(inputs=columns, outputs=self.inputs),
        )
        return evaluate_dense(self.compose(rhs)).reshape((self.outputs.size, *columns.shape))

    def _union(self, other):
        offset = len(self.wires)
        labels = range(offset, offset + len(other.wires))
        return (
            self.nodes
            + tuple(f.rewire(labels) for f in other.nodes)
            + self._coefficients
            + other._coefficients,
            self.wires + other.wires,
            tuple(labels[w] for w in other.output_ports),
            tuple(labels[w] for w in other.input_ports),
        )

    def tensor_product(self, other):
        nodes, wires, rows, cols = self._union(other)
        return TensorNetwork(
            nodes,
            wires,
            self.output_ports + rows,
            self.input_ports + cols,
            self.coefficient * other.coefficient,
        )

    def _recut(self, out_axes, in_axes):
        out_axes, in_axes = tuple(out_axes), tuple(in_axes)
        (self.outputs * self.inputs).split(out_axes, in_axes)
        ports = self.output_ports + self.input_ports
        return replace(
            self,
            output_ports=tuple(ports[i] for i in out_axes),
            input_ports=tuple(ports[i] for i in in_axes),
            properties=frozenset(),
        )

    def reshape(self, shape):
        """Group or split consecutive axes. Keep the matrix cut when it survives."""
        axes = reshape_axes(self.signature.axes, shape)
        if axes == self.signature.axes:
            return self
        space = TensorSpace(axes)
        cuts = [
            i
            for i in range(len(space) + 1)
            if space[:i].size == self.outputs.size and space[i:].size == self.inputs.size
        ]
        if self.input_ports and cuts:
            cut = min(cuts, key=lambda i: abs(i - len(self.outputs)))
            operand = self
        else:
            cut = len(space)
            operand = self._recut(range(len(self.signature.axes)), ()) if self.input_ports else self
        sig = Signature(inputs=space[cut:], outputs=space[:cut])
        return TensorNetwork.from_array(operand, sig)

    def transpose(self, axes=None):
        if axes is None:
            return replace(
                self,
                output_ports=self.input_ports,
                input_ports=self.output_ports,
                properties=transposed_properties(self.properties),
            )
        axes = normalize_axis_positions(axes, len(self.signature.axes))
        cut = len(self.output_ports)
        return self._recut(axes[:cut], axes[cut:])

    @property
    def imag(self):
        # Retain the tensor cut even when every entry is real.
        return ImagPart(self)

    def _transform(self, adjoint):
        return self.H if adjoint else self.T

    def adjoint(self):
        return TensorNetwork(
            tuple(replace(f, conjugated=not f.conjugated) for f in self.generators),
            tuple(w.conj() for w in self.wires),
            self.input_ports,
            self.output_ports,
            self.coefficient.conjugate(),
            properties=transposed_properties(self.properties),
        )

    T = property(transpose)
    H = property(adjoint)

    def _reduction(self, axis):
        ports = self.output_ports + self.input_ports
        positions = normalize_axis_positions(axis, len(ports))
        if len(set(positions)) != len(positions):
            raise ValueError("reduction requires distinct axis positions")
        if (
            positions
            and len(positions) == len(ports)
            and type(self.coefficient) is int
            and self.coefficient == 1
            and not self._coefficients
            and len(self.nodes) == 1
            and all(w.weight is None for w in self.wires)
        ):
            (node,) = self.nodes
            if (
                isinstance(node.value, TensorNetwork)
                and len(set(node.ports)) == len(node.ports) == len(self.wires)
                and len(set(ports)) == len(ports) == len(self.wires)
            ):
                # A full reduction commutes with the reshape at this generator.
                reduced, size = node.value._reduction(None)
                return (reduced.conj() if node.conjugated else reduced), size
        rows, cols = (
            tuple(w for i, w in enumerate(side, start) if i not in positions)
            for side, start in ((self.output_ports, 0), (self.input_ports, len(self.output_ports)))
        )
        if not self.input_ports and len(rows) == 2 and positions:
            rows, cols = rows[:1], rows[1:]
        size = prod(self.wires[ports[i]].axis.size for i in positions)
        return replace(self, output_ports=rows, input_ports=cols, properties=frozenset()), size

    def _accumulation_dtype(self):
        """Backend accumulator dtype for sums and prefix sums."""
        dtype = self.dtype
        if getattr(dtype, "kind", None) in ("i", "u", "b"):
            backend = backend_of(*array_leaves(self))
            dtype = np.dtype("uint64" if dtype.kind == "u" and backend.name != "torch" else "int64")
            if backend.name == "jax":
                dtype = canonical_dtype(np.empty((), dtype=dtype))
        return dtype

    def sum(self, axis=None):
        dtype = self._accumulation_dtype()
        operand = self if dtype == self.dtype else self.astype(dtype)
        return operand._reduction(axis)[0]

    def mean(self, axis=None):
        operand = self
        if getattr(self.dtype, "kind", None) in ("i", "u", "b"):
            dtype = (
                "float64"
                if backend_of(*array_leaves(self)).name == "numpy" or self.dtype.itemsize >= 8
                else "float32"
            )
            operand = self.astype(dtype)
        graph, size = operand._reduction(axis)
        return graph * (1 / size if size else float("nan"))

    def diagonal(self, row=0, col=0):
        """Identify a row and column axis, keeping the common axis in the codomain."""
        j = range(len(self.input_ports))[col]
        return replace(
            self,
            input_ports=self.input_ports[:j] + self.input_ports[j + 1 :],
            joins=((self.output_ports[row], self.input_ports[j]),),
        )

    def partial_trace(self, axes):
        """Trace paired row and column axes at the given positions."""
        axes = tuple(axes)
        if len(set(axes)) != len(axes) or any(
            i < 0 or i >= min(len(self.inputs), len(self.outputs)) for i in axes
        ):
            raise ValueError("partial trace needs distinct paired axis positions")
        return replace(
            self,
            output_ports=tuple(w for i, w in enumerate(self.output_ports) if i not in axes),
            input_ports=tuple(w for i, w in enumerate(self.input_ports) if i not in axes),
            joins=tuple((self.output_ports[i], self.input_ports[i]) for i in axes),
        )

    def trace(self):
        if self.outputs != self.inputs:
            if self.outputs.size != self.inputs.size:
                raise ValueError("trace requires a square matrix")
            if self.as_axis_permutation() is not None:
                n = self.inputs.size
                indices = (
                    np.arange(n)
                    .reshape(self.inputs.shape)
                    .transpose(self.as_axis_permutation())
                    .ravel()
                )
                return TensorNetwork(
                    (),
                    (),
                    (),
                    (),
                    int(np.count_nonzero(indices == np.arange(n))),
                    _coefficients=self._coefficients,
                )
            return self.reshape(self.shape).trace()
        return self.partial_trace(range(len(self.outputs)))

    @property
    def _entrywise_operands(self):
        """The two matrix generators when both share the full matrix boundary."""
        boundary = self.output_ports + self.input_ports
        if (
            self.coefficient != 1
            or len(self.nodes) != 2
            or len(set(boundary)) != len(boundary)
            or self._coefficients
            or any(w.weight is not None for w in self.wires)
        ):
            return ()
        parts = []
        for node in self.nodes:
            if isinstance(node.value, Operator):
                value = node.value
                rows, cols = node.output_ports, node.input_ports
            elif len(node.ports) == 2:
                value = Dense(node.value)
                rows, cols = node.ports[:1], node.ports[1:]
            else:
                return ()
            if (rows, cols) == (self.input_ports, self.output_ports):
                value = value.T
            elif (rows, cols) != (self.output_ports, self.input_ports):
                return ()
            parts.append(value.conj() if node.conjugated else value)
        return tuple(parts)

    @property
    def _traced_generator(self):
        """Identify paired summation axes on a single stored square operator."""
        if (
            self.coefficient != 1
            or len(self.nodes) != 1
            or self._coefficients
            or any(w.weight is not None for w in self.wires)
        ):
            return None
        node = self.nodes[0]
        if not isinstance(node.value, Operator) or node.signature.inputs != node.signature.outputs:
            return None
        rows, cols = node.output_ports, node.input_ports
        axes = tuple(i for i, (r, c) in enumerate(zip(rows, cols, strict=True)) if r == c)
        if not axes or len(set(rows + cols)) != len(rows + cols) - len(axes):
            return None
        rows = tuple(r for i, r in enumerate(rows) if i not in axes)
        cols = tuple(c for i, c in enumerate(cols) if i not in axes)
        value = node.value.conj() if node.conjugated else node.value
        if (rows, cols) == (self.output_ports, self.input_ports):
            return value, node.signature.outputs.shape, axes
        if (cols, rows) == (self.output_ports, self.input_ports):
            return value.T, node.signature.outputs.shape, axes
        return None

    @property
    def _tucker_modes(self):
        # compat(v0.4)
        return self.tucker_modes

    @property
    def tucker_modes(self):
        """Locate a stored core whose modes connect independently to boundary bases."""
        if (
            self.coefficient != 1
            or any(w.weight is not None for w in self.wires)
            or self._coefficients
        ):
            return None
        arrays = [node for node in self.nodes if not isinstance(node.value, Operator)]
        if len(arrays) != 1:
            return None
        (core,) = arrays
        if len(set(core.ports)) != len(core.ports):
            return None
        boundary = self.output_ports + self.input_ports
        if len(core.ports) != len(boundary) or len(set(boundary)) != len(boundary):
            return None
        modes = {w: (i, None) for i, w in enumerate(core.ports)}
        for node in self.nodes:
            if node is core:
                continue
            if len(node.ports) != 2 or len(node.output_ports) != 1:
                return None
            free, inner = node.ports
            if inner not in modes or free in modes or free not in boundary:
                return None
            index, previous = modes.pop(inner)
            if previous is not None:
                return None
            modes[free] = (index, node.value.conj() if node.conjugated else node.value)
        if set(boundary) != modes.keys():
            return None
        return (
            core,
            tuple(modes[w] for w in self.output_ports),
            tuple(modes[w] for w in self.input_ports),
        )

    def _tucker_gram_factor(self):
        """Recover the reduced Tucker map after its isometric row bases cancel."""
        if (
            self.outputs != self.inputs
            or self.coefficient != 1
            or any(w.weight is not None for w in self.wires)
        ):
            return None
        cores = [n for n in self.nodes if not isinstance(n.value, Operator)]
        if (
            len(cores) != 2
            or cores[0].conjugated == cores[1].conjugated
            or not same(cores[0].value, cores[1].value)
        ):
            return None
        for core, dual in (cores, cores[::-1]):
            shared = tuple(w for w in core.ports if w in dual.ports)
            parts = (
                core,
                *(
                    n
                    for n in self.nodes
                    if isinstance(n.value, Operator) and set(n.ports).intersection(self.input_ports)
                ),
            )
            labels = tuple(dict.fromkeys(w for n in parts for w in n.ports))
            if not set(self.input_ports).issubset(labels):
                continue
            remap = {w: i for i, w in enumerate(labels)}
            basis = TensorNetwork(
                tuple(n.rewire(remap) for n in parts),
                tuple(self.wires[w] for w in labels),
                tuple(remap[w] for w in shared),
                tuple(remap[w] for w in self.input_ports),
            )
            if basis._tucker_modes and same(
                basis.H.compose(basis), replace(self, _coefficients=())
            ):
                return basis
        return None

    def multiply(self, other):
        if self.signature != other.signature:
            raise ValueError("Hadamard nodes need matching signatures")
        nodes, wires, rows, cols = self._union(other)
        return TensorNetwork(
            nodes,
            wires,
            self.output_ports,
            self.input_ports,
            self.coefficient * other.coefficient,
            tuple(zip(self.output_ports + self.input_ports, rows + cols, strict=True)),
        )

    def rowwise_kron(self, other):
        if self.outputs != other.outputs:
            raise ValueError("rowwise products need matching codomains")
        nodes, wires, rows, cols = self._union(other)
        return TensorNetwork(
            nodes,
            wires,
            self.output_ports,
            self.input_ports + cols,
            self.coefficient * other.coefficient,
            tuple(zip(self.output_ports, rows, strict=True)),
        )

    def expose_as_input(self, axis=0):
        """Expose a codomain batch index as the leading domain index as well."""
        return replace(self, input_ports=(self.output_ports[axis],) + self.input_ports)

    def connected_components(self):
        return connectivity(self)

    def norm_bounds(self):
        # A bijective recut of one stored tensor preserves every entry.
        boundary = self.output_ports + self.input_ports
        if (
            len(self.nodes) == 1
            and not self._coefficients
            and len(set(boundary)) == len(boundary) == len(self.wires)
            and sorted(self.nodes[0].ports) == sorted(boundary)
            and all(w.weight is None for w in self.wires)
            and not isinstance(self.nodes[0].value, Operator)
        ):
            data = self.nodes[0].value
            lower = (
                abs(self.coefficient) * kernels.max(kernels.abs(data))
                if all(map(int, data.shape))
                else 0
            )
            return NormBounds(lower, self.norm_bound())
        if self.shape[0] == self.shape[1] and len(self.nodes) in (2, 3):
            network = self.with_wire_weight()
            layout = network.star_incidence()
            if (
                layout
                and len(layout.row_labels or ()) == 1
                and len(layout.column_labels or ()) == 1
                and network.wires[layout.rank_wire].axis.size
            ):
                # |tr(U diag(w) Vᵀ)| <= rank * ||U diag(w) Vᵀ||₂, also
                # for complex or indefinite weights. No dense product is formed.
                rows, cols, weights, rank = network._star_factors(layout, working_dtype(self.dtype))
                diagonal = kernels.sum(rows[0] * cols[0], axis=0)
                trace = kernels.sum(diagonal if weights is None else diagonal * weights)
                return NormBounds(kernels.abs(trace) / rank, self.norm_bound())
        return super().norm_bounds()

    def norm_bound(self):
        if parts := self._entrywise_operands:
            bounds = tuple(part.norm_bound() for part in parts)
            return None if any(bound is None for bound in bounds) else prod(bounds)
        if layout := self._star_incidence():
            return star_norm_bound(*self._star_factors(layout, working_dtype(self.dtype)))
        return network_norm_bound(self)

    @classmethod
    def from_wire(cls, axis, *, outputs=1, inputs=1, weight=None):
        """The weighted equality tensor on any number of incident ports."""
        if outputs < 0 or inputs < 0:
            raise ValueError("wire arities must be nonnegative")
        return cls((), (Wire(axis, weight),), (0,) * outputs, (0,) * inputs)

    @classmethod
    def from_diagonal(cls, weight, axis=None):
        return cls.from_wire(Axis(weight.shape[0]) if axis is None else axis, weight=weight)


operator_entries.register(TensorNetwork, evaluate_dense)


@operator_entries.register(Dense)
def _dense_entries(value):
    return value.oriented(value.matrix)


@has_specialized_apply.register
def _contraction_action(network: TensorNetwork) -> bool:
    """A network matvec is an evaluator. Its symbolic route uses contraction paths."""
    return True
