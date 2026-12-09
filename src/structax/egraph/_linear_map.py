"""Executable linear maps and common numerical operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from math import prod

import numpy as np
from array_api_compat import array_namespace

from .. import checks
from .. import kernels as k
from ..algebra import Signature
from ..algebra.star import star_matrix
from ..backends import canonical_dtype, working_dtype
from ..result import Status


def _status(ok, otherwise=Status.UNRESOLVED):
    return k.astype(~ok, dtype=np.int32) * int(otherwise)


def _h(a):
    return a.conj().T


def _magnitude(a):
    return k.max(k.abs(a)) if prod(a.shape) else k.zeros((), dtype="real", like=a)


def _det_pivots(d):
    mag = k.abs(d)
    safe = k.where(mag > 0, mag, 1)
    log = k.sum(k.log(safe))
    return k.prod(d / safe), k.where(k.all((mag > 0) & k.isfinite(d)), log, float("nan"))


def _stack(items, axis=0):
    return array_namespace(items[0]).stack(tuple(items), axis=axis)


def _inexact(a):
    return k.astype(a, dtype=working_dtype(canonical_dtype(a)))


@dataclass
class ExecutableLinearMap:
    """Flat matrix actions internally, typed tensor coordinates at the public boundary."""

    sig: Signature
    like: object
    action: Callable
    solve: Callable | None = None
    determinant: Callable | None = None
    adjoint: Callable | None = None
    diagonal: object = None
    stored: object = None
    star_incidence: tuple | None = None
    status: object = 0
    # Keep the forward action when saturation rewrites a solve as an inverse apply.
    forward: Callable | None = None
    rhs: ExecutableLinearMap | None = None
    norm_bound: Callable | None = None
    # A Tucker solve retains each original mode equation for a root residual.
    equation: tuple | None = None
    verify_root: Callable | None = None
    fourier_basis: bool = False
    real_fourier: bool = False
    hermitian: bool = False
    cholesky: object = None
    schur: tuple | None = None
    error: object = None
    iterations: object = None
    per_column: bool = False
    permutation: tuple | None = None

    @cached_property
    def matrix(self):
        if self.stored is not None:
            return self.stored
        if self.diagonal is not None:
            return array_namespace(self.diagonal).diag(self.diagonal)
        if self.star_incidence is not None:
            rows, cols, weights, rank, _ = self.star_incidence
            return star_matrix(rows, cols, weights, rank)
        n = self.sig.inputs.size
        if not n:
            return k.zeros(
                (self.sig.outputs.size, 0), dtype=canonical_dtype(self.like), like=self.like
            )
        grid = k.arange(self.like, n=n)
        # Form only the requested output, including for wide, thin maps.
        return k.concatenate(
            tuple(
                self.action(k.astype(grid == i, dtype=canonical_dtype(self.like))[:, None])
                for i in range(n)
            ),
            axis=1,
        )

    def apply_h(self, x):
        if self.adjoint:
            return self.adjoint(x)
        if self.diagonal is not None:
            return self.diagonal.conj()[:, None] * x
        if self.stored is not None:
            return k.matmul(_h(self.stored), x)
        # A user-supplied isometry can itself be an unformed network.
        # Project onto individual columns without allocating its matrix.
        n = self.sig.inputs.size
        if not n:
            return k.zeros((0, x.shape[1]), dtype=canonical_dtype(x), like=x)
        grid = k.arange(self.like, n=n)
        rows = []
        for j in range(n):
            column = self.action(k.astype(grid == j, dtype=canonical_dtype(self.like))[:, None])
            rows.append(k.matmul(_h(column), x))
        return k.concatenate(tuple(rows), axis=0)

    @property
    def tensor(self):
        return self.matrix.reshape(self.sig.outputs.shape + self.sig.inputs.shape)


def _matrix_bound(a):
    return checks.column_norm(_inexact(a).reshape((-1,)))


def _dense(sig, a):
    m = a.reshape((sig.outputs.size, sig.inputs.size))
    return ExecutableLinearMap(
        sig,
        a,
        lambda x: k.matmul(m, x),
        stored=m,
        norm_bound=lambda: _matrix_bound(m),
    )


def _diag(sig, d):
    return ExecutableLinearMap(
        sig,
        d,
        lambda x: d[:, None] * x,
        lambda x: x / k.where((d != 0) & k.isfinite(d), _inexact(d), float("nan"))[:, None],
        lambda: _det_pivots(d),
        diagonal=d,
        status=_status(k.all(k.isfinite(d))),
        norm_bound=lambda: _magnitude(d),
    )


def _axis_action(action, a, axis, output):
    x = k.moveaxis(a, source=axis, destination=0)
    cols = prod(x.shape[1:])
    y = action(x.reshape((x.shape[0], cols))).reshape((output, *x.shape[1:]))
    return k.moveaxis(y, source=0, destination=axis)


def _modes(parts, x, operation="action"):
    sizes = [p.sig.inputs.size for p in parts]
    tensor = x.reshape((*sizes, x.shape[1]))
    for axis, part in enumerate(parts):
        tensor = _axis_action(getattr(part, operation), tensor, axis, part.sig.outputs.size)
    return tensor.reshape((prod(p.sig.outputs.size for p in parts), x.shape[1]))


def _verify(v, image, rhs, norm=None):
    v.error = checks.backward_error(image, v.matrix, rhs, norm)
    v.status = k.maximum(
        v.status, _status(v.error <= checks.tolerance(v.sig.outputs.size, v.matrix.dtype))
    )
    v.per_column = True
