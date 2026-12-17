"""Block provider."""

from ...kernels import Kernels
from ...operators import Block as Block
from ...operators import BlockDiagonal as BlockDiagonal
from ...operators import MappedDirectSum as MappedDirectSum
from ...operators import block as block
from ...operators import block_diag as block_diag
from ...operators import mapped_direct_sum as mapped_direct_sum
from ...rules.codecs import Codecs
from . import algebra, bordered, roots, square_constraints

RULES = roots.RULES + algebra.RULES + square_constraints.RULES + bordered.RULES
KERNELS = Kernels()
CODECS = Codecs(
    builtin=(
        Block,
        BlockDiagonal,
        MappedDirectSum,
    ),
    plan_types=(),
)
