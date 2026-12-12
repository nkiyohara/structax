"""Toeplitz provider."""

from ...kernels import Kernels
from ...operators import Toeplitz as Toeplitz
from ...operators import ToeplitzLevinson as ToeplitzLevinson
from ...operators import hankel as hankel
from ...operators import toeplitz as toeplitz
from ...operators import tridiagonal_toeplitz as tridiagonal_toeplitz
from ...rules.codecs import Codecs
from ...structures.toeplitz import BCCB as BCCB
from ...structures.toeplitz import BTTB as BTTB
from ...structures.toeplitz import BlockCirculant as BlockCirculant
from ...structures.toeplitz import BlockToeplitz as BlockToeplitz
from ...structures.toeplitz import bccb as bccb
from ...structures.toeplitz import block_circulant as block_circulant
from ...structures.toeplitz import block_toeplitz as block_toeplitz
from ...structures.toeplitz import bttb as bttb
from ...structures.toeplitz.algorithms import KERNELS as algorithms_kernels
from ...structures.toeplitz.convolution import KERNELS as convolution_kernels
from ...structures.toeplitz.rules import rules
from . import algebra, direct

RULES = algebra.RULES + direct.RULES + rules
KERNELS = Kernels.compose(convolution_kernels, algorithms_kernels)
CODECS = Codecs(
    builtin=(
        BCCB,
        BTTB,
        BlockCirculant,
        BlockToeplitz,
        Toeplitz,
        ToeplitzLevinson,
    ),
    plan_types=(),
)
