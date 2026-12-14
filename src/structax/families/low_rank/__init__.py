"""Low rank provider."""

from ...kernels import Kernels
from ...operators import low_rank as low_rank
from ...rules.codecs import Codecs
from . import algebra, lowrank, lowrank_complement

RULES = algebra.RULES + lowrank.rules + lowrank_complement.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(), plan_types=())
