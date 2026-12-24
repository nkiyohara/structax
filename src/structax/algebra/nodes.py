"""Incidence and storage for a single tensor generator or Frobenius wire."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, singledispatch
from typing import Any

from .. import kernels
from ..fields import PyTreeNode, array_leaves, static
from ..operators import Identity, Operator
from ..properties import Property, hermitian, implied, isometric, unitary
from .space import Axis, Signature


def _operator_symbol(value: Operator) -> tuple[str, str, str]:
    kind = type(value)
    return kind.__module__, kind.__qualname__, getattr(value, "orientation", "")


@singledispatch
def operator_entries(x):
    """Form a generator for the dense reference evaluator on its storage device."""
    source = next(iter(array_leaves(x)), None)
    n = x.shape[1]
    indices = kernels.arange(source, n=n)
    return x.matvec(kernels.one_hot(indices, n=n, dtype=x.dtype or "real"))


@dataclass(frozen=True, eq=False)
class Wire(PyTreeNode):
    axis: Axis = static()
    weight: Any = None
    conjugated: bool = static(default=False)

    def __post_init__(self):
        if self.weight is not None and tuple(self.weight.shape) != (self.axis.size,):
            raise ValueError("a wire weight needs one entry per axis coordinate")
        if self.weight is None and self.conjugated:
            raise ValueError("only a weighted wire can carry conjugation")

    @property
    def sort_key(self):
        return self.axis.key, self.weight is not None, self.conjugated

    def entries(self):
        return self.weight.conj() if self.conjugated else self.weight

    def conj(self):
        return self if self.weight is None else replace(self, conjugated=not self.conjugated)


@dataclass(frozen=True, eq=False)
class TensorNode(PyTreeNode):
    """Ports follow the stored generator's codomain axes, then its domain axes.

    Transposition exchanges the graph's boundaries. Adjoint additionally toggles
    conjugation on the stored generator, so both views share the array storage.
    Properties declared on the node are separate from those of its stored value.
    """

    value: Any
    signature: Signature = static()
    ports: tuple[int, ...] = static()
    properties: frozenset[Property] = static(default=frozenset())
    conjugated: bool = static(default=False)

    def __post_init__(self):
        axes = self.signature.axes
        if isinstance(self.value, Operator):
            if self.value.shape != (self.signature.outputs.size, self.signature.inputs.size):
                raise ValueError("operator generator shape disagrees with its matrix cut")
        elif tuple(self.value.shape) != tuple(a.size for a in axes):
            raise ValueError("generator shape and ports must agree with its signature")
        if len(self.ports) != len(axes):
            raise ValueError("generator shape and ports must agree with its signature")
        object.__setattr__(self, "ports", tuple(self.ports))
        declared = frozenset(self.properties)
        if not all(isinstance(p, Property) for p in declared):
            raise TypeError("tensor node properties must be Property objects")
        object.__setattr__(self, "properties", declared)
        props = self.known_properties
        if (
            hermitian in props or isinstance(self.value, Identity)
        ) and self.signature.outputs != self.signature.inputs:
            raise ValueError("identity and Hermitian generators require an endomorphism")
        if unitary in props and self.signature.outputs.size != self.signature.inputs.size:
            raise ValueError("unitary needs equally sized spaces")
        if isometric in props and self.signature.outputs.size < self.signature.inputs.size:
            raise ValueError("an isometric map needs at least as many rows as columns")

    @property
    def dtype(self):
        """The scalar type of the stored generator is unchanged by orientation."""
        return self.value.dtype

    @property
    def promises(self):
        return self.properties

    @cached_property
    def known_properties(self):
        """Properties available during incidence canonicalization."""
        props = set(self.properties)
        if isinstance(self.value, Operator):
            props.update(self.value.properties)
        if isinstance(self.value, Operator) and self.value.basis_matrix is not None:
            m, n = self.value.shape
            if m >= n:
                props.add(isometric)
            if m == n:
                props.add(unitary)
        return implied(props)

    @property
    def output_ports(self):
        return self.ports[: len(self.signature.outputs)]

    @property
    def input_ports(self):
        return self.ports[len(self.signature.outputs) :]

    @property
    def sort_key(self):
        symbol = (
            _operator_symbol(self.value) if isinstance(self.value, Operator) else ("", "tensor", "")
        )
        return (
            symbol,
            tuple(a.key for a in self.signature.axes),
            len(self.signature.outputs),
            tuple(sorted(p.name for p in self.known_properties)),
            self.conjugated,
        )

    def rewire(self, labels):
        ports = tuple(labels[i] for i in self.ports)
        return self if ports == self.ports else replace(self, ports=ports)

    def entries(self):
        x = self.value
        if isinstance(x, Operator):
            x = operator_entries(x).reshape(
                self.signature.outputs.shape + self.signature.inputs.shape
            )
        return x.conj() if self.conjugated else x


@dataclass(frozen=True, eq=False)
class _Coefficient(TensorNode):
    """A scalar unit or zero retaining the field and device of an erased generator."""

    _statuses: tuple = ()
    # Operators whose stored indices still decide the status of an answer.
    _checked: tuple = ()
    cancellations: tuple = static(default=())


CHECKPOINT_RECORDS = (TensorNode, Wire, _Coefficient)
