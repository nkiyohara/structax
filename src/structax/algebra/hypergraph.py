"""Typed contractions. Free ports are ordered codomain first, then domain."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, replace
from operator import index
from typing import ClassVar

from ..fields import Structured, static
from ..operators import Operator
from .canonical import canonicalize
from .generators import Factor, Spider
from .norms import norm_bound
from .space import Axis, Signature, Space
from .topology import connectivity


@dataclass(frozen=True, eq=False)
class OpenHypergraph(Structured):
    """A canonical contraction with ordered boundary ports and storage-backed generators."""

    _preserve_sharing: ClassVar[bool] = True

    factors: tuple[Factor, ...]
    wires: tuple[Spider, ...]
    cod_ports: tuple[int, ...] = static()
    dom_ports: tuple[int, ...] = static()
    scalar: int = static(default=1)
    joins: InitVar[tuple[tuple[int, int], ...]] = ()

    def __post_init__(self, joins):
        blocks = canonicalize(
            tuple(self.factors),
            tuple(self.wires),
            tuple(self.cod_ports),
            tuple(self.dom_ports),
            tuple(joins),
            index(self.scalar),
        )
        for name, value in zip(
            ("factors", "wires", "cod_ports", "dom_ports", "scalar"), blocks, strict=True
        ):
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

    __matmul__ = compose

    def _union(self, other):
        offset = len(self.wires)
        labels = range(offset, offset + len(other.wires))
        return (
            self.factors + tuple(f.rewire(labels) for f in other.factors),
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
            self, cod_ports=tuple(ports[i] for i in rows), dom_ports=tuple(ports[i] for i in cols)
        )

    def transpose(self):
        return replace(self, cod_ports=self.dom_ports, dom_ports=self.cod_ports)

    def adjoint(self):
        return OpenHypergraph(
            tuple(replace(f, conjugated=not f.conjugated) for f in self.factors),
            tuple(w.conj() for w in self.wires),
            self.dom_ports,
            self.cod_ports,
            self.scalar,
        )

    T = property(transpose)
    H = property(adjoint)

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
            raise ValueError("trace requires an endomorphism")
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
        return norm_bound(self)


def spider(axis, outputs=1, inputs=1, weight=None):
    """The weighted equality tensor on any number of incident ports."""
    if outputs < 0 or inputs < 0:
        raise ValueError("spider arities must be nonnegative")
    return OpenHypergraph((), (Spider(axis, weight),), (0,) * outputs, (0,) * inputs)


def diag(weight, axis=None):
    return spider(Axis(len(weight)) if axis is None else axis, weight=weight)
