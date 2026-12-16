"""Hierarchical provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import rules
from .algorithms import KERNELS as algorithms_kernels
from .operators import CHECKPOINT_RECORDS
from .operators import HODLR as HODLR
from .operators import HSS as HSS
from .operators import HSSULV as HSSULV
from .operators import HODLRFactor as HODLRFactor
from .operators import HODLRWoodbury as HODLRWoodbury
from .operators import HSSRoot as HSSRoot
from .operators import hodlr as hodlr
from .operators import hodlr_compress as hodlr_compress
from .operators import hss as hss
from .operators import hss_compress as hss_compress

RULES = rules.rules
KERNELS = Kernels.compose(algorithms_kernels)
CODECS = Codecs(
    builtin=(
        HODLR,
        HSS,
        HODLRFactor,
        HODLRWoodbury,
        HSSRoot,
        HSSULV,
        *CHECKPOINT_RECORDS,
    ),
    plan_types=(),
)
