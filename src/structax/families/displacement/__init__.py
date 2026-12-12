"""Displacement provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.displacement import CauchyLike as CauchyLike
from ...structures.displacement import GKOFactor as GKOFactor
from ...structures.displacement import cauchy_like as cauchy_like
from ...structures.displacement import loewner as loewner
from ...structures.displacement import toeplitz_to_cauchy_like as toeplitz_to_cauchy_like
from ...structures.displacement.algorithms import KERNELS as algorithms_kernels
from ...structures.displacement.rules import rules

RULES = rules
KERNELS = Kernels.compose(algorithms_kernels)
CODECS = Codecs(
    builtin=(
        CauchyLike,
        GKOFactor,
    ),
    plan_types=(),
)
