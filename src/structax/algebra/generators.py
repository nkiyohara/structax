"""Incidence and storage for a single tensor generator or Frobenius wire."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import singledispatch
from typing import Any

from .. import kernels
from ..fields import Structured, array_leaves, static
from ..operators import Identity, Operator, Orthonormal, Zero
from ..properties import implied
from .space import Axis, Signature


@singledispatch
def operator_entries(x):
    """Form a generator for the dense reference evaluator on its storage device."""
    source = next(iter(array_leaves(x)), None)
    n = x.shape[1]
    indices = kernels.arange(source, n=n)
    return x.matvec(kernels.one_hot(indices, n=n, dtype=x.dtype or "real"))


@dataclass(frozen=True, eq=False)
class Spider(Structured):
    axis: Axis = static()
    weight: Any = None
    conjugated: bool = static(default=False)

    def __post_init__(self):
        if self.weight is not None and tuple(self.weight.shape) != (self.axis.size,):
            raise ValueError("a spider weight needs one entry per axis coordinate")
        if self.weight is None and self.conjugated:
            raise ValueError("only a weighted wire can carry conjugation")

    @property
    def color(self):
        return self.axis.key, self.weight is not None, self.conjugated

    def entries(self):
        return self.weight.conj() if self.conjugated else self.weight

    def conj(self):
        return self if self.weight is None else replace(self, conjugated=not self.conjugated)


@dataclass(frozen=True, eq=False)
class Factor(Structured):
    """Ports follow the stored generator's codomain axes, then its domain axes.

    Transposition exchanges the graph's boundaries. Adjoint additionally toggles
    conjugation on the stored generator, so both views share the array storage.
    """

    value: Any
    signature: Signature = static()
    ports: tuple[int, ...] = static()
    properties: frozenset[str] = static(default=frozenset())
    conjugated: bool = static(default=False)

    def __post_init__(self):
        axes = self.signature.axes
        if isinstance(self.value, Operator):
            if self.value.shape != (self.signature.cod.size, self.signature.dom.size):
                raise ValueError("operator generator shape disagrees with its matrix cut")
        elif tuple(self.value.shape) != tuple(a.size for a in axes):
            raise ValueError("generator shape and ports must agree with its signature")
        if len(self.ports) != len(axes):
            raise ValueError("generator shape and ports must agree with its signature")
        object.__setattr__(self, "ports", tuple(self.ports))
        props = {getattr(p, "name", p) for p in self.properties}
        if isinstance(self.value, Operator):
            props.update(p.name for p in implied(self.value.properties))
            if isinstance(self.value, Identity):
                props.add("identity")
            if isinstance(self.value, Zero):
                props.add("zero")
            if isinstance(self.value, Orthonormal):
                m, n = self.value.shape
                if m >= n:
                    props.add("isometry")
                if m == n:
                    props.add("unitary")
        if "positive_definite" in props:
            props.add("hermitian")
        if (
            props.intersection(("identity", "hermitian"))
            and self.signature.cod != self.signature.dom
        ):
            raise ValueError("identity and Hermitian generators require an endomorphism")
        if "unitary" in props:
            if self.signature.cod.size != self.signature.dom.size:
                raise ValueError("unitary needs equally sized spaces")
            props.add("isometry")
        if "isometry" in props and self.signature.cod.size < self.signature.dom.size:
            raise ValueError("an isometry needs at least as many rows as columns")
        object.__setattr__(self, "properties", frozenset(props))

    @property
    def cod_ports(self):
        return self.ports[: len(self.signature.cod)]

    @property
    def dom_ports(self):
        return self.ports[len(self.signature.cod) :]

    @property
    def color(self):
        kind = type(self.value)
        symbol = (
            (kind.__module__, kind.__qualname__, getattr(self.value, "orientation", ""))
            if isinstance(self.value, Operator)
            else ("", "tensor", "")
        )
        return (
            symbol,
            tuple(a.key for a in self.signature.axes),
            len(self.signature.cod),
            tuple(sorted(self.properties)),
            self.conjugated,
        )

    def rewire(self, labels):
        ports = tuple(labels[i] for i in self.ports)
        return self if ports == self.ports else replace(self, ports=ports)

    def entries(self):
        x = self.value
        if isinstance(x, Operator):
            x = operator_entries(x).reshape(self.signature.cod.shape + self.signature.dom.shape)
        return x.conj() if self.conjugated else x


@dataclass(frozen=True, eq=False)
class _Coefficient(Factor):
    """A scalar unit or zero retaining the field and device of an erased generator."""

    _statuses: tuple = ()
