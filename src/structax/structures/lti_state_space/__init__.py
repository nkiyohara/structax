"""Causal linear time-invariant state-space maps."""

from . import rules as rules
from .algorithms import bilinear_step, van_loan_step, zoh_step
from .operators import LTIStateSpace, lti_ssm
from .rules import (
    apply_lti_scan,
    diagonal_lti,
    logabsdet_lti,
    lti_diagonal_to_toeplitz,
    lti_dplr_to_toeplitz,
    lti_impulse_to_toeplitz,
    query_lti_toeplitz,
    slogdet_lti,
    solve_lti_parallel,
    solve_lti_scan,
    trace_lti,
)

__all__ = [
    "LTIStateSpace",
    "lti_ssm",
    "bilinear_step",
    "zoh_step",
    "van_loan_step",
    "apply_lti_scan",
    "diagonal_lti",
    "trace_lti",
    "solve_lti_scan",
    "solve_lti_parallel",
    "lti_diagonal_to_toeplitz",
    "lti_dplr_to_toeplitz",
    "lti_impulse_to_toeplitz",
    "query_lti_toeplitz",
    "slogdet_lti",
    "logabsdet_lti",
]
