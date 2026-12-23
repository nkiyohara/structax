"""Linear maps defined by derivatives of callable actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import MethodType
from typing import Literal

import numpy as np

from .. import kernels
from ..backends import array_dtype, backend_of, canonical_dtype, explicit_output_spec
from ..errors import Unsupported
from ..properties import assume, hermitian
from .base import Operator
from .helpers import (
    Array,
    array_input,
    promote_dtypes,
    static_size,
)
from .leaves import Linear


def _real_action(action, vector, seed_dtype, entry_dtype):
    def apply_seed(seed):
        return action(kernels.astype(seed, dtype=seed_dtype))

    if array_dtype(vector).kind == "c":
        result = apply_seed(vector.real) + 1j * apply_seed(vector.imag)
    else:
        result = apply_seed(vector)
    return kernels.astype(result, dtype=promote_dtypes(entry_dtype, canonical_dtype(vector)))


@dataclass(frozen=True)
class _DerivativeAction:
    function: Callable = field(compare=False)
    kind: Literal["jvp", "vjp", "hessian"]
    output_dtype: np.dtype
    function_key: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        function = self.function
        key = (id(function),)
        if isinstance(function, MethodType):
            key = (id(function.__self__), id(function.__func__))
        object.__setattr__(self, "function_key", key)

    @property
    def _structax_builder(self):
        return "hessian" if self.kind == "hessian" else "jacobian"

    @property
    def _display_name(self):
        name = getattr(self.function, "__name__", type(self.function).__name__)
        return f"{self._structax_builder}({name})"

    def __call__(self, vector, x, *params):
        backend = backend_of(x)
        x_dtype = canonical_dtype(x)

        def evaluate(point):
            return self.function(point, *params)

        if self.kind == "hessian":

            def gradient(point):
                return backend.vjp(evaluate, point, 1)

            return _real_action(lambda v: backend.jvp(gradient, x, v), vector, x_dtype, x_dtype)

        entry_dtype = promote_dtypes(x_dtype, self.output_dtype)
        if self.kind == "jvp":
            return _real_action(lambda v: backend.jvp(evaluate, x, v), vector, x_dtype, entry_dtype)
        return _real_action(
            lambda v: backend.vjp(evaluate, x, v), vector, self.output_dtype, entry_dtype
        )


def _differential(f, x, params, *, scalar):
    name = "hessian" if scalar else "jacobian"
    x = array_input(x, 1, entries=False)
    x_dtype = canonical_dtype(x)
    if x_dtype == "key" or x_dtype.kind != "f":
        raise Unsupported(f"{name} needs a real floating input vector, got {x.dtype}")
    shape, dtype = explicit_output_spec(name, f, x, *params)
    if len(shape) != (0 if scalar else 1):
        expected = "scalar" if scalar else "vector"
        raise ValueError(f"{name} needs a function with a {expected} output, got shape {shape}")
    dtype = canonical_dtype(dtype)
    if dtype == "key" or dtype.kind != "f":
        raise Unsupported(f"{name} needs a real floating output, got {dtype}")
    inputs = (x, *params)
    n = static_size(x.shape[0], f"{name} dimension")
    if scalar:
        action = _DerivativeAction(f, "hessian", dtype)
        return assume(Linear(inputs, action, (n, n), x_dtype, action), hermitian)
    return Linear(
        inputs,
        _DerivativeAction(f, "jvp", dtype),
        (static_size(shape[0], f"{name} dimension"), n),
        promote_dtypes(x_dtype, dtype),
        _DerivativeAction(f, "vjp", dtype),
    )


def jacobian(f: Callable[..., Array], x: Array, *params: Array) -> Operator:
    """The Jacobian of `f` at `x`, as a map known by its action: v ↦ ∂f(x; params) v by
    the backend's forward mode, and its adjoint by reverse mode. `x` and every output of
    `f` are vectors; `params` are further arrays `f(x, *params)` depends on, so that a
    gradient reaches them. Building it and applying it form nothing of size m × n; an
    exact query forms it only within `Limits.max_dense_entries`, as for any map known by its action.
    The same `f` gives the same plan for new values of `x` and `params`. A real model
    applied to a wider or complex vector works in the model's precision.

    Raises `ValueError`, here or when an answer is computed, if `f` depends on a
    closed-over PyTorch tensor whose gradient is being recorded. Pass it in `params`, or
    freeze it with `stx.stop_gradient`."""
    return _differential(f, x, params, scalar=False)


def hessian(f: Callable[..., Array], x: Array, *params: Array) -> Operator:
    """The Hessian of a real scalar `f` at a real vector `x`, as a map known by its
    action, the Hessian-vector product, and promised Hermitian. `params` and closed-over
    tensors are as for `jacobian`."""
    return _differential(f, x, params, scalar=True)
