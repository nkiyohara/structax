"""Execution policy for domain functions and bound domain methods."""

import sys
from functools import update_wrapper
from inspect import Parameter, signature
from typing import Any, Literal, get_args, get_origin

import numpy as np
from array_api_compat import array_namespace

from .backends import canonical_dtype, native_backend_of
from .operators import dense, identity, kron, kron_sum
from .result import Result, Status, values


def validate_errors(errors):
    if errors not in ("nan", "raise"):
        raise ValueError('errors must be "nan" or "raise"')


class DomainFunction:
    """Expose a checked computation as both a value call and a results call."""

    def __init__(self, function):
        self._classmethod = isinstance(function, classmethod)
        function = function.__func__ if self._classmethod else function
        update_wrapper(self, function)
        self._instance = None
        self._unbound_method = False
        self._checked_signature = signature(function, eval_str=True)
        self._takes_errors = "errors" in self._checked_signature.parameters
        self._set_signature()

    def _set_signature(self):
        sig = self._checked_signature
        checked_type = sig.return_annotation
        raw_type = get_args(checked_type)[0] if get_origin(checked_type) is Result else Any
        parameters = list(sig.parameters.values())
        if not self._takes_errors:
            insertion = len(parameters)
            if parameters and parameters[-1].kind == Parameter.VAR_KEYWORD:
                insertion -= 1
            policy = Literal["nan", "raise"]
            parameters.insert(
                insertion,
                Parameter(
                    "errors",
                    Parameter.KEYWORD_ONLY,
                    default=None if self._unbound_method else "nan",
                    annotation=policy | None if self._unbound_method else policy,
                ),
            )
        self.__signature__ = sig.replace(parameters=parameters, return_annotation=raw_type)
        self.__annotations__ = {
            p.name: p.annotation for p in parameters if p.annotation is not Parameter.empty
        } | {"return": raw_type}

    @property
    def results(self):
        """The original status-bearing function, bound to the same receiver."""
        return self.__wrapped__

    def __set_name__(self, owner, name):
        self._unbound_method = not self._classmethod
        self._set_signature()
        parameters = list(self.__signature__.parameters.values())
        self._bound_signature = self.__signature__.replace(parameters=parameters[1:])

    def __get__(self, instance, owner=None):
        if instance is None and not self._classmethod:
            return self
        bound = object.__new__(type(self))
        bound.__dict__.update(self.__dict__)
        bound.__wrapped__ = self.results.__get__(owner if self._classmethod else instance, owner)
        bound.__signature__ = self._bound_signature
        bound._instance = None if self._classmethod else instance
        bound._unbound_method = False
        return bound

    def __call__(self, /, *args, **kwargs):
        if "torch._dynamo" in sys.modules:
            # Domain code plans queries, iterates to tolerances that depend on the
            # data and checks statuses, none of which Dynamo can trace. Once a
            # compiler is in use it may trace this call, or run it and trace what
            # it calls. Either way the computation runs as ordinary Python: Dynamo
            # breaks its graph around it, and the queries inside run their plans.
            from .backends.torch import outside_compiler

            return outside_compiler(self._evaluate, args, kwargs)
        return self._evaluate(*args, **kwargs)

    def _evaluate(self, /, *args, **kwargs):
        receiver = self._instance
        if self._unbound_method:
            receiver = args[0] if args else kwargs.get("self")
        if self._takes_errors:
            errors = kwargs.get("errors", "nan")
        else:
            errors = kwargs.pop("errors", None if receiver is not None else "nan")
        if receiver is not None and errors is None:
            errors = receiver.errors
        validate_errors(errors)
        return values(self.results(*args, **kwargs), errors=errors)

    def __repr__(self):
        return f"<domain function {self.__module__}.{self.__qualname__}>"


def domain_function(function):
    """Decorate a function that returns a status-bearing answer."""
    return DomainFunction(function)


def adjoint(x):
    return x.conj().swapaxes(-1, -2)


def stop_gradient(x):
    return native_backend_of(x).stop_gradient(x)


def eye_like(n, like):
    return array_namespace(like).eye(
        n, dtype=like.dtype, device=native_backend_of(like).device_of(like)
    )


def default_rtol(dtype, scale=1):
    return 64 * scale * np.finfo(canonical_dtype(dtype)).eps


def entry_scale(x, *, axis=None, keepdims=False):
    """Largest absolute real or imaginary component, before any norm or squaring."""
    xp = array_namespace(x)
    if canonical_dtype(x).kind == "c":
        magnitude = xp.maximum(xp.abs(xp.real(x)), xp.abs(xp.imag(x)))
    else:
        magnitude = xp.abs(x)
    return xp.max(magnitude, axis=axis, keepdims=keepdims)


def pd_status(matrix, *, positive=True):
    """Check Hermiticity and a PD (or PSD) promise on the last two axes."""
    a = stop_gradient(matrix)
    xp = array_namespace(a)
    finite = xp.all(xp.isfinite(a), axis=(-2, -1))
    safe = xp.where(finite[..., None, None], a, eye_like(a.shape[-1], a))
    scale = entry_scale(safe, axis=(-2, -1), keepdims=True)
    safe = safe / xp.where(scale > 0, scale, 1)
    tol = default_rtol(safe.dtype, a.shape[-1])
    hermitian = xp.max(xp.abs(safe - adjoint(safe)), axis=(-2, -1)) <= tol
    least = xp.min(xp.linalg.eigvalsh(safe), axis=-1)
    valid = least > 0 if positive else least >= -tol
    status = xp.where(hermitian & valid, 0, int(Status.VIOLATED))
    if positive:
        status = xp.where(hermitian & valid & (least <= tol), int(Status.UNRESOLVED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED))


def equation_operator(closed, discrete):
    """Row-major Lyapunov or Stein tangent equation on matrix coordinates."""
    axis = dense(closed)
    if discrete:
        return identity(closed.shape[0] ** 2, dtype=canonical_dtype(closed)) - kron(axis.H, axis.T)
    return kron_sum(axis.H, axis.T)


def stability_status(closed, discrete, margin):
    """Certify separation of the spectrum from the stability boundary."""
    xp = array_namespace(closed)
    finite = xp.all(xp.isfinite(closed))
    values = xp.linalg.eigvals(xp.where(finite, closed, xp.zeros_like(closed)))
    gap = 1 - xp.max(xp.abs(values)) if discrete else -xp.max(xp.real(values))
    norm = xp.linalg.vector_norm(closed)
    scale = xp.where(norm > 1, norm, 1)
    threshold = margin + default_rtol(closed.dtype, closed.shape[0]) * scale
    status = xp.where(gap > threshold, 0, int(Status.UNRESOLVED))
    status = xp.where(gap < -threshold, int(Status.VIOLATED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED)), xp.where(finite, gap, float("nan"))
