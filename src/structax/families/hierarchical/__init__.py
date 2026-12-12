"""Hierarchical provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.hierarchical import HODLR as HODLR
from ...structures.hierarchical import HSS as HSS
from ...structures.hierarchical import HSSULV as HSSULV
from ...structures.hierarchical import HODLRFactor as HODLRFactor
from ...structures.hierarchical import HSSRoot as HSSRoot
from ...structures.hierarchical import hodlr as hodlr
from ...structures.hierarchical import hodlr_compress as hodlr_compress
from ...structures.hierarchical import hss as hss
from ...structures.hierarchical import hss_compress as hss_compress
from ...structures.hierarchical.algorithms import KERNELS as algorithms_kernels
from ...structures.hierarchical.operators import CHECKPOINT_RECORDS
from ...structures.hierarchical.rules import rules

RULES = rules
KERNELS = Kernels.compose(algorithms_kernels)
CODECS = Codecs(
    builtin=(
        HODLR,
        HSS,
        HODLRFactor,
        HSSRoot,
        HSSULV,
        *CHECKPOINT_RECORDS,
    ),
    plan_types=(),
)
