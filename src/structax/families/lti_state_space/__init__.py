"""Lti state space provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import rules
from .algorithms import KERNELS as algorithms_kernels
from .algorithms import bilinear_step as bilinear_step
from .algorithms import zoh_step as zoh_step
from .operators import KERNELS as operators_kernels
from .operators import LTIStateSpace as LTIStateSpace
from .operators import lti_state_space as lti_state_space

RULES = rules.rules
KERNELS = Kernels.compose(operators_kernels, algorithms_kernels)
CODECS = Codecs(builtin=(LTIStateSpace,), plan_types=())
