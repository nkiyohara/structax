"""Lti state space provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.lti_state_space import LTIStateSpace as LTIStateSpace
from ...structures.lti_state_space import bilinear_step as bilinear_step
from ...structures.lti_state_space import lti_state_space as lti_state_space
from ...structures.lti_state_space import zoh_step as zoh_step
from ...structures.lti_state_space.algorithms import KERNELS as algorithms_kernels
from ...structures.lti_state_space.operators import KERNELS as operators_kernels
from ...structures.lti_state_space.rules import rules

RULES = rules
KERNELS = Kernels.compose(operators_kernels, algorithms_kernels)
CODECS = Codecs(builtin=(LTIStateSpace,), plan_types=())
