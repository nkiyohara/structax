"""Checked continuous-to-discrete transitions and process covariance."""

from typing import Any

from array_api_compat import array_namespace

from .._domain import guard_derivatives
from ..api.domain_functions import domain_function
from ..backends import array_dtype, native_backend_of
from ..families.lti_state_space import algorithms
from ..families.lti_state_space.algorithms import van_loan_step as checked_van_loan_step
from ..fields import array_leaves, map_leaves
from ..operators import Operator
from ..result import Diagnostics, Result, Status


def _step(function, transition, b, dt, *, per_column=False):
    operator, value = function(transition, b, dt)
    xp = array_namespace(value)
    # With no input columns, retain a scalar status for the transition itself.
    columns = per_column and value.ndim == 2 and value.shape[1] > 0
    valid = xp.all(xp.isfinite(value), axis=0 if columns else None)
    shared = True if columns else valid
    for leaf in array_leaves(operator):
        shared = shared & xp.all(xp.isfinite(leaf))
    valid = valid & shared
    status = xp.astype(xp.where(valid, 0, int(Status.UNRESOLVED)), xp.int32)

    # Preserve native higher derivatives on healthy eager steps. A traced or
    # failed step needs a guard that checks the cotangent of each bad column.
    backend = native_backend_of(value)
    guard = per_column and (
        not backend.is_concrete(valid)
        or (backend.is_differentiated(value) and not bool(xp.all(valid)))
    )
    if guard:
        sources = tuple(a for a in array_leaves((transition, b, dt)) if array_dtype(a).kind in "fc")

    def mask(x, ok):
        if guard:
            return guard_derivatives(xp.where(ok, x, float("nan")), ok, sources)
        unit = xp.full_like(ok, 1, dtype=x.dtype)
        return x * xp.where(ok, unit, float("nan"))

    masked = map_leaves(operator, lambda _, x: mask(x, shared)), mask(value, valid)
    axes = ("column",) if columns else ()
    return Result(
        masked, status, Diagnostics(origin=function.__name__), _masked=True, status_axes=axes
    )


@domain_function
def bilinear_step(transition: Operator, b: Any, dt: Any) -> Result[tuple[Operator, Any]]:
    """Discretize by the Tustin transform, preserving the shape of (n,) or (n, p) inputs.

    Each matrix input column has its own status. A failed transition invalidates
    every column. For a vector or zero columns, the step has a scalar status.
    """
    return _step(algorithms.bilinear_step, transition, b, dt, per_column=True)


@domain_function
def zoh_step(transition: Operator, b: Any, dt: Any) -> Result[tuple[Operator, Any]]:
    """Discretize under zero-order hold, checking both the transition and input."""
    return _step(algorithms.zoh_step, transition, b, dt)


van_loan_step = domain_function(checked_van_loan_step)


def _discretize(drift, diffusion, intervals, *, verify_residuals=True):
    step = van_loan_step.results(drift, diffusion, intervals, verify_residuals=verify_residuals)
    xp = array_namespace(drift)
    backend = native_backend_of(drift)
    if isinstance(step, Result):
        codes = backend.asarray(step.status, like=drift, dtype=xp.int32)
        if 0 not in codes.shape:
            return step.value, xp.max(codes)
        step = step.value
    return step, backend.asarray(int(Status.OK), like=drift, dtype=xp.int32)
