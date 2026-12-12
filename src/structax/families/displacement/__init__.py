"""Displacement provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import rules
from .algorithms import KERNELS as algorithms_kernels
from .algorithms import toeplitz_to_cauchy_like as toeplitz_to_cauchy_like
from .operators import CauchyLike as CauchyLike
from .operators import GKOFactor as GKOFactor
from .operators import cauchy_like as cauchy_like
from .operators import loewner as loewner

RULES = rules.rules
KERNELS = Kernels.compose(algorithms_kernels)
CODECS = Codecs(
    builtin=(
        CauchyLike,
        GKOFactor,
    ),
    plan_types=(),
)
