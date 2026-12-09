"""Typed contractions. Free ports are ordered codomain first, then domain."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field, replace
from math import prod
from numbers import Number
from operator import index
from typing import ClassVar

import numpy as np

from .. import kernels
from ..backends import backend_of, canonical_dtype, working_dtype
from ..fields import array_leaves, static
from ..operators import Component, Operator, same
from ..operators.base import tensor_view
from ..operators.helpers import promote_dtypes, weight_dtype
from .canonical import canonicalize
from .evaluate import evaluate_dense, permute_action
from .generators import Factor, Spider, _Coefficient, operator_entries
from .norms import norm_bound
from .space import Axis, Signature, Space, reshape_axes
from .spokes import Spokes, normal_action, star_action, star_bound
from .topology import boundary_order, connectivity


def axis_positions(axes, rank):
    if axes is None:
        return tuple(range(rank))
    try:
        items = (index(axes),)
    except TypeError:
        items = axes
    try:
        return tuple(range(rank)[index(i)] for i in items)
    except (TypeError, IndexError) as e:
        raise ValueError(f"expected axis positions within rank {rank}, got {axes!r}") from e


@dataclass(frozen=True, eq=False)
class OpenHypergraph(Operator):
    """A canonical contraction with ordered boundary ports and storage-backed generators."""

    _preserve_sharing: ClassVar[bool] = True

    factors: tuple[Factor, ...]
    wires: tuple[Spider, ...]
    cod_ports: tuple[int, ...] = static()
    dom_ports: tuple[int, ...] = static()
    scalar: Number = static(default=1)
    joins: InitVar[tuple[tuple[int, int], ...]] = ()

    _coefficients: tuple[_Coefficient, ...] = field(default=(), kw_only=True, repr=False)

    @property
    def _stored_statuses(self):
        return tuple(code for f in self._coefficients for code in f._statuses)

    @property
    def _generators(self):
        return tuple(self.factors) + tuple(self._coefficients)

    def __post_init__(self, joins):
        if not isinstance(self.scalar, Number):
            raise TypeError("a static graph coefficient must be a number")
        blocks = canonicalize(
            tuple(self._generators),
            tuple(self.wires),
            tuple(self.cod_ports),
            tuple(self.dom_ports),
            tuple(joins),
            self.scalar,
        )
        for name, value in zip(
            ("factors", "wires", "cod_ports", "dom_ports", "scalar"), blocks, strict=True
        ):
            if name == "factors":
                object.__setattr__(
                    self, "_coefficients", tuple(f for f in value if isinstance(f, _Coefficient))
                )
                value = tuple(f for f in value if not isinstance(f, _Coefficient))
            object.__setattr__(self, name, value)

    @classmethod
    def atom(cls, value, signature=None, *, properties=()):
        """An array defaults to a tensor state; an operator retains its matrix cut."""
        if signature is None:
            space = Space(tuple(Axis(n) for n in value.shape))
            rows = 1 if isinstance(value, Operator) else len(space)
            signature = Signature(space[rows:], space[:rows])
        wires = tuple(Spider(a) for a in signature.axes)
        f = Factor(value, signature, tuple(range(len(wires))), frozenset(properties))
        return cls((f,), wires, f.cod_ports, f.dom_ports)

    @property
    def cod(self):
        return Space(tuple(self.wires[w].axis for w in self.cod_ports))

    @property
    def dom(self):
        return Space(tuple(self.wires[w].axis for w in self.dom_ports))

    @property
    def signature(self):
        return Signature(self.dom, self.cod)

    @property
    def structural_key(self):
        return (
            self.scalar,
            tuple(w.color for w in self.wires),
            tuple((f.color, f.ports) for f in self.factors),
            self.cod_ports,
            self.dom_ports,
        )

    def compose(self, other):
        if self.dom != other.cod:
            raise ValueError("composition needs matching typed spaces")
        factors, wires, rows, cols = self._union(other)
        return OpenHypergraph(
            factors,
            wires,
            self.cod_ports,
            cols,
            self.scalar * other.scalar,
            tuple(zip(self.dom_ports, rows, strict=True)),
        )

    def __matmul__(self, other):
        if isinstance(other, OpenHypergraph):
            return self.compose(other)
        return super().__matmul__(other)

    @property
    def shape(self):
        """Matrix dimensions with each side of the cut flattened in C order."""
        return self.cod.size, self.dom.size

    @property
    def dtype(self):
        return promote_dtypes(
            *(
                f.value.dtype if isinstance(f.value, Operator) else canonical_dtype(f.value)
                for f in self._generators
            ),
            *(canonical_dtype(w.weight) for w in self.wires if w.weight is not None),
            weight_dtype(self.scalar),
        )

    def __mul__(self, scalar):
        if isinstance(scalar, Operator):
            if not self.signature.axes:
                return self.tensor(tensor_view(scalar))
            if isinstance(scalar, OpenHypergraph) and not scalar.signature.axes:
                return self.tensor(scalar)
            return NotImplemented
        if type(scalar) in (int, float, complex):
            return replace(self, scalar=self.scalar * scalar, properties=frozenset())
        if getattr(scalar, "shape", None) == () and hasattr(scalar, "dtype"):
            return self.tensor(OpenHypergraph.atom(scalar))
        return super().__mul__(scalar)

    @property
    def permutation_axes(self):
        if not self.factors and self.scalar == 1 and all(w.weight is None for w in self.wires):
            return boundary_order(self.cod_ports, self.dom_ports)
        return None

    def explicit_inverse(self):
        return self.H if self.permutation_axes is not None else None

    @property
    def spokes(self):
        if self.scalar != 1 or any(isinstance(f.value, Operator) for f in self.factors):
            return None
        layout = Spokes.match(tuple(f.ports for f in self.factors), self.cod_ports, self.dom_ports)
        if layout and all(i == layout.center or w.weight is None for i, w in enumerate(self.wires)):
            return layout
        return None

    def gram_operand(self):
        """Recover a single-spider A when the network is AᴴA, up to summed-wire order."""
        if (
            self.scalar != 1
            or not self.factors
            or len(self.factors) % 2
            or self.dom != self.cod
            or any(len(f.ports) != 2 for f in self.factors)
        ):
            return None
        for conjugated in (False, True):
            right = tuple(f for f in self.factors if f.conjugated == conjugated)
            left = tuple(f for f in self.factors if f.conjugated != conjugated)
            if len(right) != len(left):
                return None
            labels = tuple(dict.fromkeys(w for f in right for w in f.ports))
            other = {w for f in left for w in f.ports}
            if not set(self.dom_ports) <= set(labels) or set(self.cod_ports).intersection(labels):
                continue
            shared = tuple(w for w in labels if w in other)
            if any(self.wires[w].weight is not None for w in shared):
                continue
            remap = {w: i for i, w in enumerate(labels)}
            a = OpenHypergraph(
                tuple(f.rewire(remap) for f in right),
                tuple(self.wires[w] for w in labels),
                tuple(remap[w] for w in shared),
                tuple(remap[w] for w in self.dom_ports),
            )
            if not a.spokes:
                continue
            # Match mirrored wires by their boundary positions. Summed mode wires
            # match themselves, and at most one private center remains on each side.
            mirror = dict(zip(self.dom_ports, self.cod_ports, strict=True))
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
                and same(f.value, mate.value)
                for f in right
            ):
                return a
        return None

    def spoke_entries(self, layout, dtype):
        entries = [kernels.astype(f.value, dtype=dtype) for f in self.factors]
        rows, cols = layout.matrices(
            [
                kernels.conj(v) if f.conjugated else v
                for f, v in zip(self.factors, entries, strict=True)
            ]
        )
        wire = self.wires[layout.center]
        weight = wire.weight
        if weight is not None:
            weight = kernels.astype(weight, dtype=dtype)
            if wire.conjugated:
                weight = kernels.conj(weight)
        return rows, cols, weight, wire.axis.size

    def matvec(self, x):
        if self.permutation_axes is not None:
            dtype = promote_dtypes(self.dtype, canonical_dtype(x))
            return permute_action(
                kernels.astype(x, dtype=dtype), self.dom.shape, self.permutation_axes
            )
        if layout := self.spokes:
            dtype = promote_dtypes(self.dtype, canonical_dtype(x))
            return star_action(
                *self.spoke_entries(layout, dtype), self.shape, kernels.astype(x, dtype=dtype)
            )

        if (a := self.gram_operand()) is not None:
            dtype = promote_dtypes(a.dtype, canonical_dtype(x))
            return normal_action(*a.spoke_entries(a.spokes, dtype), a.shape)(
                kernels.astype(x, dtype=dtype)
            )
        columns = Space(tuple(Axis(n) for n in x.shape[1:]))
        rhs = OpenHypergraph.atom(
            x.reshape((*self.dom.shape, *columns.shape)), Signature(columns, self.dom)
        )
        return evaluate_dense(self.compose(rhs)).reshape((self.cod.size, *columns.shape))

    def _union(self, other):
        offset = len(self.wires)
        labels = range(offset, offset + len(other.wires))
        return (
            self.factors
            + tuple(f.rewire(labels) for f in other.factors)
            + self._coefficients
            + other._coefficients,
            self.wires + other.wires,
            tuple(labels[w] for w in other.cod_ports),
            tuple(labels[w] for w in other.dom_ports),
        )

    def tensor(self, other):
        factors, wires, rows, cols = self._union(other)
        return OpenHypergraph(
            factors, wires, self.cod_ports + rows, self.dom_ports + cols, self.scalar * other.scalar
        )

    def repartition(self, rows, cols):
        rows, cols = tuple(rows), tuple(cols)
        (self.cod * self.dom).split_cut(rows, cols)
        ports = self.cod_ports + self.dom_ports
        return replace(
            self,
            cod_ports=tuple(ports[i] for i in rows),
            dom_ports=tuple(ports[i] for i in cols),
            properties=frozenset(),
        )

    def reshape(self, shape):
        """Group or split consecutive axes. Keep the matrix cut when it survives."""
        axes = reshape_axes(self.signature.axes, shape)
        if axes == self.signature.axes:
            return self
        space = Space(axes)
        cuts = [
            i
            for i in range(len(space) + 1)
            if space[:i].size == self.cod.size and space[i:].size == self.dom.size
        ]
        if self.dom_ports and cuts:
            cut = min(cuts, key=lambda i: abs(i - len(self.cod)))
            operand = self
        else:
            cut = len(space)
            operand = (
                self.repartition(range(len(self.signature.axes)), ()) if self.dom_ports else self
            )
        sig = Signature(space[cut:], space[:cut])
        return OpenHypergraph.atom(operand, sig)

    def transpose(self, axes=None):
        if axes is None:
            return replace(self, cod_ports=self.dom_ports, dom_ports=self.cod_ports)
        axes = axis_positions(axes, len(self.signature.axes))
        cut = len(self.cod_ports)
        return self.repartition(axes[:cut], axes[cut:])

    @property
    def imag(self):
        # Retain the tensor cut even when every entry is real.
        return Component(self, True)

    def _transform(self, adjoint):
        return self.H if adjoint else self.T

    def adjoint(self):
        return OpenHypergraph(
            tuple(replace(f, conjugated=not f.conjugated) for f in self._generators),
            tuple(w.conj() for w in self.wires),
            self.dom_ports,
            self.cod_ports,
            self.scalar.conjugate(),
        )

    T = property(transpose)
    H = property(adjoint)

    def _reduction(self, axis):
        ports = self.cod_ports + self.dom_ports
        positions = axis_positions(axis, len(ports))
        if len(set(positions)) != len(positions):
            raise ValueError("reduction requires distinct axis positions")
        rows, cols = (
            tuple(w for i, w in enumerate(side, start) if i not in positions)
            for side, start in ((self.cod_ports, 0), (self.dom_ports, len(self.cod_ports)))
        )
        if not self.dom_ports and len(rows) == 2 and positions:
            rows, cols = rows[:1], rows[1:]
        size = prod(self.wires[ports[i]].axis.size for i in positions)
        return replace(self, cod_ports=rows, dom_ports=cols, properties=frozenset()), size

    def accumulation_dtype(self):
        """Backend accumulator dtype for sums and prefix sums."""
        dtype = self.dtype
        if getattr(dtype, "kind", None) in ("i", "u", "b"):
            backend = backend_of(*array_leaves(self))
            dtype = np.dtype("uint64" if dtype.kind == "u" and backend.name != "torch" else "int64")
            if backend.name == "jax":
                dtype = canonical_dtype(np.empty((), dtype=dtype))
        return dtype

    def sum(self, axis=None):
        dtype = self.accumulation_dtype()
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

    def axis_sum(self, axis):
        """Sum out a free index at its position in the codomain-first boundary."""
        ports = self.cod_ports + self.dom_ports
        i = range(len(ports))[axis]
        rows = tuple(w for j, w in enumerate(self.cod_ports) if j != i)
        cols = tuple(w for j, w in enumerate(self.dom_ports, len(self.cod_ports)) if j != i)
        return replace(self, cod_ports=rows, dom_ports=cols)

    def diagonal(self, row=0, col=0):
        """Identify a row and column axis, keeping the common axis in the codomain."""
        j = range(len(self.dom_ports))[col]
        return replace(
            self,
            dom_ports=self.dom_ports[:j] + self.dom_ports[j + 1 :],
            joins=((self.cod_ports[row], self.dom_ports[j]),),
        )

    def partial_trace(self, axes):
        """Trace paired row and column axes at the given positions."""
        axes = tuple(axes)
        if len(set(axes)) != len(axes) or any(
            i < 0 or i >= min(len(self.dom), len(self.cod)) for i in axes
        ):
            raise ValueError("partial trace needs distinct paired axis positions")
        return replace(
            self,
            cod_ports=tuple(w for i, w in enumerate(self.cod_ports) if i not in axes),
            dom_ports=tuple(w for i, w in enumerate(self.dom_ports) if i not in axes),
            joins=tuple((self.cod_ports[i], self.dom_ports[i]) for i in axes),
        )

    def trace(self):
        if self.cod != self.dom:
            if self.cod.size != self.dom.size:
                raise ValueError("trace requires a square matrix")
            if self.permutation_axes is not None:
                n = self.dom.size
                indices = (
                    np.arange(n).reshape(self.dom.shape).transpose(self.permutation_axes).ravel()
                )
                return OpenHypergraph(
                    (),
                    (),
                    (),
                    (),
                    int(np.count_nonzero(indices == np.arange(n))),
                    _coefficients=self._coefficients,
                )
            return self.reshape(self.shape).trace()
        return self.partial_trace(range(len(self.cod)))

    def hadamard(self, other):
        if self.signature != other.signature:
            raise ValueError("Hadamard factors need matching signatures")
        factors, wires, rows, cols = self._union(other)
        return OpenHypergraph(
            factors,
            wires,
            self.cod_ports,
            self.dom_ports,
            self.scalar * other.scalar,
            tuple(zip(self.cod_ports + self.dom_ports, rows + cols, strict=True)),
        )

    def rowwise_kron(self, other):
        if self.cod != other.cod:
            raise ValueError("rowwise products need matching codomains")
        factors, wires, rows, cols = self._union(other)
        return OpenHypergraph(
            factors,
            wires,
            self.cod_ports,
            self.dom_ports + cols,
            self.scalar * other.scalar,
            tuple(zip(self.cod_ports, rows, strict=True)),
        )

    def batch_diagonal(self, axis=0):
        """Expose a codomain batch index as the leading domain index as well."""
        return replace(self, dom_ports=(self.cod_ports[axis],) + self.dom_ports)

    def connected_components(self):
        return connectivity(self)

    def norm_bound(self):
        if layout := self.spokes:
            return star_bound(*self.spoke_entries(layout, working_dtype(self.dtype)))
        return norm_bound(self)


def spider(axis, outputs=1, inputs=1, weight=None):
    """The weighted equality tensor on any number of incident ports."""
    if outputs < 0 or inputs < 0:
        raise ValueError("spider arities must be nonnegative")
    return OpenHypergraph((), (Spider(axis, weight),), (0,) * outputs, (0,) * inputs)


def diag(weight, axis=None):
    return spider(Axis(len(weight)) if axis is None else axis, weight=weight)


operator_entries.register(OpenHypergraph, evaluate_dense)
