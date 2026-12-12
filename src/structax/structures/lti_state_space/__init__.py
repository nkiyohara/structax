"""Causal linear time-invariant state-space maps."""

from typing import TYPE_CHECKING

from .algorithms import bilinear_step as bilinear_step
from .algorithms import zoh_step as zoh_step
from .operators import LTIStateSpace
from .operators import lti_state_space as lti_state_space

if TYPE_CHECKING:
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


def __dir__():
    return sorted(set(globals()).union(__all__, {"rules"}))


def __getattr__(name):
    """Load reduction definitions only when requested."""
    if name == "rules" or name in __all__:
        from importlib import import_module

        module = import_module(".rules", __name__)
        return module if name == "rules" else getattr(module, name)
    raise AttributeError(name)
