"""Reusable AD-safe and scale-safe numerical building blocks.

Provides shared primitives for:
- ``weighted_norm_sq``: scale-safe weighted squared norm, ``C^inf``-smooth at ``w = 0``;
- ``guarded_branch``: double-``where`` input clamping by construction for AD-safe branching;
- ``sanitize_for_recover`` and ``Gate``: coupled status checks and intermediate masking so
  failed lanes cannot leak ``0 * inf = NaN`` through ``stx.recover`` or ``vmap``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends import native_backend_of, scaled_mul3
from ..result import Status
from . import array as _array_kernels
from .declare import SymbolicValue


def _ops(ops: Any) -> Any:
    return _array_kernels if ops is None else ops


def _stop_gradient(x: Any) -> Any:
    if isinstance(x, (SymbolicValue, int, float, complex, bool)):
        return x
    return native_backend_of(x).stop_gradient(x)


def _normalize_safe(safe: Any, count: int) -> tuple[Any, ...]:
    if safe is None:
        return (None,) * count
    if isinstance(safe, tuple) and len(safe) == count:
        return safe
    if count == 1:
        return (safe,)
    raise ValueError(f"expected {count} safe clamp values, got {safe!r}")


def weighted_norm_sq(
    u: Any,
    w: Any,
    *,
    axis: int | tuple[int, ...] | None = None,
    ops: Any = None,
) -> Any:
    """Return ``sum(real((conj(u) * w) * u))``, scale-safe and ``C^inf``-smooth at ``w = 0``.

    Keeps ``w`` linear rather than taking ``sqrt(w)`` so first and higher derivatives at
    ``w = 0`` remain exact on JAX and PyTorch. On eager backend arrays, delegates the triple
    product to ``scaled_mul3`` so opposing extreme scales in ``u`` and ``w`` cannot overflow
    or underflow in forward or reverse mode.
    """
    k = _ops(ops)
    if ops is None and not isinstance(u, SymbolicValue) and not isinstance(w, SymbolicValue):
        terms = k.real(scaled_mul3(k.conj(u), w, u))
    else:
        terms = k.real((k.conj(u) * w) * u)
    return k.sum(terms) if axis is None else k.sum(terms, axis=axis)


def guarded_branch(
    cond: Any,
    fn_true: Any,
    fn_false: Any,
    *args: Any,
    safe_true: Any = None,
    safe_false: Any = None,
    ops: Any = None,
) -> Any:
    """Evaluate ``where(cond, fn_true(*args), fn_false(*args))`` with double-``where`` clamping.

    Clamps inactive inputs to ``safe_true`` / ``safe_false`` before invoking the corresponding
    branch so poles (e.g. ``sqrt(0)``, ``1/0``, ``log(0)``) on masked lanes cannot leak
    ``0 * inf = NaN`` into reverse-mode AD. Either branch may also be a plain constant or array.
    """
    k = _ops(ops)
    count = len(args)
    if callable(fn_true):
        true_clamps = _normalize_safe(safe_true, count)
        true_args = tuple(
            arg if clamp is None else k.where(cond, arg, clamp)
            for arg, clamp in zip(args, true_clamps, strict=True)
        )
        true_val = fn_true(*true_args)
    else:
        true_val = fn_true

    if callable(fn_false):
        false_clamps = _normalize_safe(safe_false, count)
        false_args = tuple(
            arg if clamp is None else k.where(cond, clamp, arg)
            for arg, clamp in zip(args, false_clamps, strict=True)
        )
        false_val = fn_false(*false_args)
    else:
        false_val = fn_false

    if isinstance(true_val, tuple) and isinstance(false_val, tuple):
        if len(true_val) != len(false_val):
            raise ValueError("guarded_branch branches returned tuples of different lengths")
        return tuple(k.where(cond, tv, fv) for tv, fv in zip(true_val, false_val, strict=True))
    return k.where(cond, true_val, false_val)


def sanitize_for_recover(x: Any, ok: Any, *, fallback: Any = 0, ops: Any = None) -> Any:
    """Replace masked-lane entries of ``x`` with ``fallback`` before downstream ops.

    Prevents nonfinite intermediates on failed lanes from producing ``0 * inf = NaN``
    cotangents when outer ``stx.recover`` or ``vmap`` discards those lanes.
    """
    return _ops(ops).where(ok, x, fallback)


@dataclass(frozen=True)
class Gate:
    """Immutable status accumulator coupling numerical checks with AD-safe masking.

    Carries a scalar ``int32`` status and provides check-and-mask helpers so each
    numerical check automatically updates status and masks intermediates for recovery.
    """

    status: Any
    ops: Any = None

    @classmethod
    def start(cls, status: Any = None, *, like: Any = None, ops: Any = None) -> Gate:
        """Initialize a gate from an existing status or a fresh ``Status.OK`` scalar."""
        k = _ops(ops)
        if status is None:
            if like is None:
                raise ValueError("pass either status or like to Gate.start")
            code = k.zeros((), dtype=np.int32, like=like)
        else:
            code = k.astype(status, dtype=np.int32)
        return cls(status=code, ops=ops)

    @property
    def ok(self) -> Any:
        return self.status == int(Status.OK)

    def merge(self, other_status: Any) -> Gate:
        """Accumulate another status code while preserving ``int32`` status dtype."""
        k = _ops(self.ops)
        return Gate(k.astype(k.maximum(self.status, other_status), dtype=np.int32), self.ops)

    def require(self, condition: Any, *, failure: Status = Status.UNRESOLVED) -> Gate:
        """Record ``failure`` unless scalar boolean ``condition`` holds."""
        k = _ops(self.ops)
        return self.merge(k.where(condition, 0, int(failure)))

    def require_finite(self, *values: Any, failure: Status = Status.UNRESOLVED) -> Gate:
        """Record ``failure`` if any entry in ``values`` is nonfinite."""
        k = _ops(self.ops)
        gate = self
        for value in values:
            gate = gate.require(k.all(k.isfinite(value)), failure=failure)
        return gate

    def sanitize(self, x: Any, *, fallback: Any = 0) -> Any:
        """Mask ``x`` to ``fallback`` whenever this gate has recorded a failure."""
        return sanitize_for_recover(x, self.ok, fallback=fallback, ops=self.ops)

    def check_finite(
        self, x: Any, *, fallback: Any = 0, failure: Status = Status.UNRESOLVED
    ) -> tuple[Any, Gate]:
        """Check finiteness of ``x`` (detached) and return ``(sanitized_x, new_gate)``."""
        k = _ops(self.ops)
        detached = _stop_gradient(x)
        gate = self.require(k.all(k.isfinite(detached)), failure=failure)
        return gate.sanitize(x, fallback=fallback), gate

    def check(
        self, x: Any, condition: Any, *, fallback: Any = 0, failure: Status = Status.UNRESOLVED
    ) -> tuple[Any, Gate]:
        """Record ``condition`` and return ``(sanitized_x, new_gate)``."""
        gate = self.require(condition, failure=failure)
        return gate.sanitize(x, fallback=fallback), gate


__all__ = [
    "Gate",
    "guarded_branch",
    "sanitize_for_recover",
    "weighted_norm_sq",
]
