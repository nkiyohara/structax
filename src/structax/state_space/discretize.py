"""Checked continuous-to-discrete transitions and process covariance."""

from array_api_compat import array_namespace

from ..api.domain_functions import domain_function
from ..backends import native_backend_of
from ..families.lti_state_space.algorithms import van_loan_step as checked_van_loan_step
from ..result import Result, Status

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
