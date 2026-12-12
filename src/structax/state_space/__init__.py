"""Linear Gaussian trajectories, built above the structured linear algebra API.

`LinearGaussianStateSpace` describes a discrete or continuous-discrete linear Gaussian
state-space model. Its methods filter (`filter`, returning `FilteringState`),
smooth (`smooth`, returning `SmoothingState`), condition on two endpoints
(`bridge`, returning `BridgeState`), evaluate the exact marginal log likelihood,
and sample. Each is a planned structured computation with linear work in the
number of time steps.

A transition at index t maps x[t] to x[t+1]. Observation matrices map x[t]
to y[t]. A boolean mask uses True for observed coordinates. Missing coordinates
are marginalized, including when the observation noise has correlations.
"""

from ..families.lti_state_space.algorithms import bilinear_step, zoh_step
from ..families.lti_state_space.operators import lti_state_space
from ..families.semiseparable.operators import (
    block_causal_state_space,
    causal_state_space,
    compact_wy_transitions,
    diagonal_low_rank_transitions,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
    state_response,
)
from .bridging import BridgeState
from .discretize import van_loan_step
from .filtering import FilteringState
from .model import LinearGaussianStateSpace
from .smoothing import SmoothingState

__all__ = [
    "LinearGaussianStateSpace",
    "FilteringState",
    "SmoothingState",
    "BridgeState",
    "lti_state_space",
    "causal_state_space",
    "block_causal_state_space",
    "semiseparable",
    "semiseparable_triangular",
    "diagonal_low_rank_transitions",
    "compact_wy_transitions",
    "householder_transitions",
    "state_response",
    "bilinear_step",
    "zoh_step",
    "van_loan_step",
]
