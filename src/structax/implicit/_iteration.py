"""Iteration state, stopping criteria and linear solve policies."""

from dataclasses import replace
from math import isfinite
from operator import index
from typing import Any, NamedTuple

from array_api_compat import array_namespace

from ..errors import PlanningError
from ..limits import Limits
from ..methods import Method
from ..result import Status


def _derivative_method(method, derivative_method, derivative_rtol):
    selected = method if derivative_method is None else derivative_method
    if isinstance(selected, str):
        if selected != "direct":
            raise ValueError('derivative_method must be a linear method, "direct", or None')
        selected = None
    if selected is not None and not isinstance(selected, Method):
        raise TypeError("derivative_method must be a Method, direct, or None")
    if derivative_rtol is not None:
        if not isfinite(derivative_rtol) or derivative_rtol < 0:
            raise ValueError("derivative_rtol must be finite and nonnegative")
        if selected is None or not hasattr(selected, "rtol"):
            raise ValueError("derivative_rtol requires an iterative method or derivative_method")
        selected = replace(selected, rtol=derivative_rtol)
    return selected


def _default_limits(n, coefficient, method, limits):
    """Budget only the implicit solver's unconfigured default dense derivative."""
    if coefficient is None and method is None and limits is None:
        if n > 256:
            raise PlanningError(
                "implicit Newton solve",
                "default derivative",
                (f"{n} coordinates exceed the default dense cap of 256",),
                (
                    "supply a structured jacobian= or hessian=",
                    "select inner_method=stx.GMRES() (or stx.MINRES() for a Hermitian Hessian)",
                    "set limits=stx.Limits(max_dense_entries=n*n) to allow a larger dense solve",
                ),
            )
        return Limits(max_dense_entries=n * n)
    return Limits() if limits is None else limits


def _norm(vector):
    """A scaled Euclidean residual norm."""
    xp = array_namespace(vector)
    magnitudes = xp.abs(vector)
    if 0 in vector.shape:
        return xp.sum(magnitudes)
    scale = xp.max(magnitudes)
    normalized = vector / xp.where(scale == 0, 1, scale)
    return scale * xp.linalg.vector_norm(normalized)


class _Point(NamedTuple):
    x: Any
    residual: Any
    norm: Any
    status: Any

    def checked_status(self, xp):
        finite = xp.all(xp.isfinite(self.x)) & xp.isfinite(self.norm)
        code = xp.where(finite, int(Status.OK), int(Status.UNRESOLVED))
        return xp.astype(xp.where(self.status == int(Status.OK), code, self.status), xp.int32)


def _iteration_result(xp, point, status, iterations, atol):
    status = xp.where(
        (status == int(Status.OK)) & (point.norm > atol), int(Status.NOT_CONVERGED), status
    )
    return point.x, xp.astype(status, xp.int32), iterations, point.norm


def _validate_iteration(atol, max_iterations):
    max_iterations = index(max_iterations)
    if not isfinite(atol) or atol < 0 or max_iterations < 0:
        raise ValueError(
            "atol must be finite and nonnegative, and max_iterations must be nonnegative"
        )
    return max_iterations
