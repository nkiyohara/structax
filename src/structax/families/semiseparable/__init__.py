"""Semiseparable provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures._semiseparable import BlockSemiseparable as BlockSemiseparable
from ...structures._semiseparable import Semiseparable as Semiseparable
from ...structures._semiseparable import SemiseparableQR as SemiseparableQR
from ...structures._semiseparable import SemiseparableTriangular as SemiseparableTriangular
from ...structures._semiseparable import StateResponse as StateResponse
from ...structures._semiseparable import block_causal_state_space as block_causal_state_space
from ...structures._semiseparable import causal_state_space as causal_state_space
from ...structures._semiseparable import semiseparable as semiseparable
from ...structures._semiseparable import semiseparable_triangular as semiseparable_triangular
from ...structures._semiseparable.mimo import KERNELS as mimo_kernels
from ...structures._semiseparable.rules import rules

RULES = rules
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
