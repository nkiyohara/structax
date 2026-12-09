"""Execution policy for domain functions and bound domain methods."""

from functools import update_wrapper
from inspect import Parameter, signature
from typing import Literal

import numpy as np
from array_api_compat import array_namespace, is_jax_array, is_torch_array

from .backends import canonical_dtype
from .operators import dense, identity, kron, kron_sum
from .result import Status, values


class DomainFunction:
    """Expose a checked computation as both a value call and a results call."""

    def __init__(self, function, *, instance=None):
        self._classmethod = isinstance(function, classmethod)
        function = function.__func__ if self._classmethod else function
        update_wrapper(self, function)
        self._instance = instance
        self._unbound_method = False
        sig = signature(function)
        self._takes_errors = "errors" in sig.parameters
        if instance is None and not self._takes_errors:
            parameters = list(sig.parameters.values())
            insertion = len(parameters)
            if parameters and parameters[-1].kind == Parameter.VAR_KEYWORD:
                insertion -= 1
            parameters.insert(
                insertion,
                Parameter(
                    "errors",
                    Parameter.KEYWORD_ONLY,
                    default="nan",
                    annotation=Literal["nan", "raise"],
                ),
            )
            sig = sig.replace(parameters=parameters)
        self.__signature__ = sig

    @property
    def results(self):
        """The original status-bearing function, bound to the same receiver."""
        return self.__wrapped__

    def __set_name__(self, owner, name):
        if not self._classmethod:
            self._unbound_method = True
            self.__signature__ = signature(self.results)

    def __get__(self, instance, owner=None):
        if self._classmethod:
            return type(self)(self.results.__get__(owner, owner))
        if instance is None:
            return self
        return type(self)(self.results.__get__(instance, owner), instance=instance)

    def __call__(self, /, *args, **kwargs):
        receiver = self._instance
        if self._unbound_method:
            receiver = args[0] if args else kwargs.get("self")
        if receiver is not None:
            errors = receiver.errors
        else:
            errors = (
                kwargs.get("errors", "nan") if self._takes_errors else kwargs.pop("errors", "nan")
            )
        return values(self.results(*args, **kwargs), errors=errors)


def domain_function(function):
    """Decorate a function that returns a status-bearing answer."""
    return DomainFunction(function)


def adjoint(x):
    return x.conj().swapaxes(-1, -2)


def stop_gradient(x):
    if is_torch_array(x):
        return x.detach()
    if is_jax_array(x):
        from jax import lax

        return lax.stop_gradient(x)
    return x


def eye_like(n, like):
    return array_namespace(like).eye(n, dtype=like.dtype, device=getattr(like, "device", None))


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
