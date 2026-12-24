"""Checked continuous-to-discrete transitions and process covariance."""

from typing import Any

from array_api_compat import array_namespace

from ..api.domain_functions import domain_function
from ..backends import native_backend_of
from ..families.lti_state_space import algorithms
from ..families.lti_state_space.algorithms import van_loan_step as checked_van_loan_step
from ..fields import array_leaves, map_leaves
from ..operators import Operator
from ..result import Diagnostics, Result, Status


def _step(function, transition, b, dt):
    operator, value = function(transition, b, dt)
    xp = array_namespace(value)
    valid = xp.all(xp.isfinite(value))
    for leaf in array_leaves(operator):
        valid = valid & xp.all(xp.isfinite(leaf))
    status = xp.astype(xp.where(valid, 0, int(Status.UNRESOLVED)), xp.int32)

    # Selecting a constant NaN would send zero cotangents through failed steps.
    def mask(_, x):
        unit = xp.full_like(valid, 1, dtype=x.dtype)
        return x * xp.where(valid, unit, float("nan"))

    masked = map_leaves((operator, value), mask)
    return Result(masked, status, Diagnostics(origin=function.__name__), _masked=True)


@domain_function
def bilinear_step(transition: Operator, b: Any, dt: Any) -> Result[tuple[Operator, Any]]:
    """Discretize by the Tustin transform, checking both the transition and input."""
    return _step(algorithms.bilinear_step, transition, b, dt)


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
