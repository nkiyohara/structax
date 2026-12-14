"""Semiseparable provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import rules
from .mimo import KERNELS as mimo_kernels
from .operators import BlockSemiseparable as BlockSemiseparable
from .operators import Semiseparable as Semiseparable
from .operators import SemiseparableQR as SemiseparableQR
from .operators import SemiseparableTriangular as SemiseparableTriangular
from .operators import StateResponse as StateResponse
from .operators import block_causal_state_space as block_causal_state_space
from .operators import causal_state_space as causal_state_space
from .operators import compact_wy_transitions as compact_wy_transitions
from .operators import diagonal_low_rank_transitions as diagonal_low_rank_transitions
from .operators import householder_transitions as householder_transitions
from .operators import semiseparable as semiseparable
from .operators import semiseparable_triangular as semiseparable_triangular
from .operators import state_response as state_response

RULES = rules.rules
KERNELS = Kernels.compose(mimo_kernels)
CODECS = Codecs(
    builtin=(
        Semiseparable,
        SemiseparableQR,
        SemiseparableTriangular,
        BlockSemiseparable,
    ),
    plan_types=(StateResponse,),
)
