"""Toeplitz provider."""

from ...kernels import Kernels
from ...operators import Toeplitz as Toeplitz
from ...operators import ToeplitzLevinson as ToeplitzLevinson
from ...operators import hankel as hankel
from ...operators import toeplitz as toeplitz
from ...operators import tridiagonal_toeplitz as tridiagonal_toeplitz
from ...rules.codecs import Codecs
from . import algebra, direct, rules
from .algorithms import KERNELS as algorithms_kernels
from .algorithms import grid_circulant_preconditioner as grid_circulant_preconditioner
from .convolution import KERNELS as convolution_kernels
from .frequency import KERNELS as frequency_kernels
from .frequency import BlockCirculantRoot as BlockCirculantRoot
from .operators import BCCB as BCCB
from .operators import BTTB as BTTB
from .operators import BlockCirculant as BlockCirculant
from .operators import BlockToeplitz as BlockToeplitz
from .operators import SummedBlockCirculant as SummedBlockCirculant
from .operators import bccb as bccb
from .operators import block_circulant as block_circulant
from .operators import block_toeplitz as block_toeplitz
from .operators import bttb as bttb

RULES = algebra.RULES + direct.RULES + rules.rules
KERNELS = Kernels.compose(convolution_kernels, algorithms_kernels, frequency_kernels)
CODECS = Codecs(
    builtin=(
        BCCB,
        BTTB,
        BlockCirculant,
        BlockCirculantRoot,
        BlockToeplitz,
        SummedBlockCirculant,
        Toeplitz,
        ToeplitzLevinson,
    ),
    plan_types=(),
)
