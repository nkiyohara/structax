"""Block banded provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import rules
from .operators import BandedQ as BandedQ
from .operators import BlockBanded as BlockBanded
from .operators import BlockBidiagonal as BlockBidiagonal
from .operators import InverseBlocks as InverseBlocks
from .operators import block_banded as block_banded
from .operators import block_bidiagonal as block_bidiagonal
from .operators import block_tridiagonal as block_tridiagonal
from .operators import bordered_block_banded as bordered_block_banded
from .operators import inverse_blocks as inverse_blocks
from .operators import periodic_block_tridiagonal as periodic_block_tridiagonal

RULES = rules.rules
KERNELS = Kernels()
CODECS = Codecs(
    builtin=(
        BlockBanded,
        BlockBidiagonal,
        BandedQ,
    ),
    plan_types=(InverseBlocks,),
)
