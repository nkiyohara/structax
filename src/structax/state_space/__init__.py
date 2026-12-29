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

from ..families.semiseparable.operators import state_response
from .bridging import BridgeState
from .discretize import bilinear_step, van_loan_step, zoh_step
from .filtering import FilteringState
from .model import LinearGaussianStateSpace
from .online import OnlineFilter
from .smoothing import SmoothingState

__all__ = [
    "LinearGaussianStateSpace",
    "OnlineFilter",
    "FilteringState",
    "SmoothingState",
    "BridgeState",
    "state_response",
    "bilinear_step",
    "zoh_step",
    "van_loan_step",
]
