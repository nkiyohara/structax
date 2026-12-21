"""Displacement operators and their direct numerical actions."""

from dataclasses import dataclass
from math import prod
from typing import ClassVar

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype, register_kinds, working_dtype
from ...ir import guard, require
from ...ir.trace import Value
from ...operators import (
    Array,
    Leaf,
    NormBounds,
    Operator,
)
from ...operators.capabilities import is_directly_solvable
from ...operators.expressions import column_norm_product
from ...operators.helpers import array_input
from ...properties import Property, assume

_TRANSPOSED = ("transpose", "adjoint")
_CONJUGATED = ("conjugate", "adjoint")


def _dtype(*arrays):
    dtype = working_dtype(*(canonical_dtype(x) for x in arrays))
    return np.dtype(np.float32) if dtype == np.dtype(np.float16) else dtype


@dataclass(frozen=True, repr=False, eq=False)
class CauchyLike(Leaf):
    """The entries (U Vᴴ)ᵢⱼ / (ωᵢ − λⱼ) for disjoint row and column nodes."""

    _serializable: ClassVar[bool] = True

    omega: Array
    lam: Array
    u: Array
    v: Array

    @property
    def shape(self):
        return self._size((self.omega.shape[0], self.lam.shape[0]))

    @property
    def dtype(self):
        return _dtype(self.omega, self.lam, self.u, self.v)

    def _generators(self):
        omega, lam, u, v = (
            k.astype(x, dtype=self.dtype) for x in (self.omega, self.lam, self.u, self.v)
        )
        # Use bilinear generators internally, with the conjugation absorbed in V.
        v = k.conj(v)
        if self.orientation in _TRANSPOSED:
            omega, lam, u, v = lam, omega, -v, u
        if self.orientation in _CONJUGATED:
            omega, lam, u, v = (k.conj(x) for x in (omega, lam, u, v))
        return omega, lam, u, v

    def matvec(self, x):
        m, n = map(int, self.shape)
        dtype = working_dtype(self.dtype, canonical_dtype(x))
        if not m or not n or 0 in x.shape[1:]:
            return k.zeros((m, *x.shape[1:]), dtype=dtype, like=x)
        omega, lam, u, v = self._generators()

        def apply_row(i):
            node, generator = k.gather(omega, i), k.gather(u, i)
            denominator = node - lam
            separated = k.ne(denominator, 0)
            row = k.matmul(v, generator) / k.where(separated, denominator, 1)
            return k.matmul(row, x), k.all(separated)

        values, separated = k.map(apply_row, k.arange(omega, n=m), count=m)
        return _guard_separation(values, k.all(separated))

    def norm_bounds(self):
        # A single stored-generator entry is a directional lower bound.
        if not all(map(int, self.shape)):
            return NormBounds(0, 0)
        omega, lam, u, v = self._generators()
        gap = omega[0] - lam[0]
        entry = k.sum(u[0] * v[0]) / k.where(k.ne(gap, 0), gap, 1)
        lower = k.where(k.ne(gap, 0), k.abs(entry), 0)
        return NormBounds(lower, self.norm_bound())

    def norm_bound(self):
        return self._generator_bound(paired=False)

    def _generator_bound(self, *, paired):
        m, n = map(int, self.shape)
        omega, lam, u, v = self._generators()
        if not m or not n:
            return k.sum(k.abs(omega[:0]))

        # ||C||₂ ≤ ||C||F ≤ ||U||F ||V||F / minᵢⱼ |ωᵢ − λⱼ|.
        def nearest_to_row(i):
            return -k.max(-k.abs(k.gather(omega, i) - lam))

        nearest = k.map(nearest_to_row, k.arange(omega, n=m), count=m)
        separation = -k.max(-nearest)
        divisor = k.where(separation > 0, separation, 1)
        if paired:
            # Sum the bounds of the rank-one terms. Separate Frobenius norms
            # mix unrelated generators and lose the common scale of a Toeplitz input.
            bound = k.sum(column_norm_product((u, v), divisor=divisor))
        else:
            generators = (k.reshape(x, shape=(prod(x.shape),)) for x in (u, v))
            bound = column_norm_product(generators, divisor=divisor)
        valid = (separation > 0) & k.isfinite(separation) & k.isfinite(bound)
        return k.where(valid, bound, float("inf"))


def cauchy_like(omega, lam, u, v, *properties: Property) -> CauchyLike:
    """Build a matrix from its row nodes, column nodes and displacement generators.

    The node vectors must be disjoint. The generators have one row per corresponding
    node and the same number of columns.
    """
    omega, lam = array_input(omega, 1), array_input(lam, 1)
    u, v = array_input(u, 2), array_input(v, 2)
    if u.shape[0] != omega.shape[0] or v.shape[0] != lam.shape[0] or u.shape[1] != v.shape[1]:
        raise ValueError("Cauchy-like generators need one row per node and matching ranks")
    return assume(CauchyLike(omega, lam, u, v), *properties)


def loewner(mu: Array, lam: Array, w: Array, v: Array, *properties: Property) -> Operator:
    """The rank-two displacement matrix (w[i] - v[j]) / (mu[i] - lam[j])."""
    mu, lam, w, v = (array_input(x, 1) for x in (mu, lam, w, v))
    if mu.shape != w.shape or lam.shape != v.shape:
        raise ValueError("Loewner values need one entry per corresponding node")
    left = k.concatenate((w[:, None], k.ones((w.shape[0], 1), dtype=w.dtype, like=w)), axis=1)
    right = k.concatenate(
        (k.ones((v.shape[0], 1), dtype=v.dtype, like=v), -k.conj(v[:, None])), axis=1
    )
    return cauchy_like(mu, lam, left, right, *properties)


def _guard_separation(values, separated):
    return (
        guard(values, require(separated))
        if isinstance(values, Value)
        else k.where(separated, values, float("nan"))
    )


@dataclass(frozen=True, repr=False, eq=False)
class GKOFactor(Leaf):
    """Pivoted LU stored as the source and the generator rows at each pivot."""

    _serializable: ClassVar[bool] = True

    source: CauchyLike
    permutation: Array
    left_pivots: Array
    right_pivots: Array
    pivots: Array

    @property
    def shape(self):
        return self.source.shape

    @property
    def dtype(self):
        return canonical_dtype(self.pivots)

    def matvec(self, x):
        return self.in_orientation(self.source).matvec(x)

    def norm_bound(self):
        return self.source._generator_bound(paired=True)


@is_directly_solvable.register
def _gko_factor_solve(op: GKOFactor) -> bool:
    return True


register_kinds()
