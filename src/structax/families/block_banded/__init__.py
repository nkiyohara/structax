"""Block banded provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.block_bands import BandedQ as BandedQ
from ...structures.block_bands import BlockBanded as BlockBanded
from ...structures.block_bands import BlockBidiagonal as BlockBidiagonal
from ...structures.block_bands import InverseBlocks as InverseBlocks
from ...structures.block_bands import block_banded as block_banded
from ...structures.block_bands import block_bidiagonal as block_bidiagonal
from ...structures.block_bands import block_tridiagonal as block_tridiagonal
from ...structures.block_bands.rules import rules

RULES = rules
KERNELS = Kernels()
CODECS = Codecs(
    builtin=(
        BlockBanded,
        BlockBidiagonal,
        BandedQ,
    ),
    plan_types=(InverseBlocks,),
)
