"""Low rank provider."""

from ...generic import lowrank, lowrank_complement
from ...kernels import Kernels
from ...operators import low_rank as low_rank
from ...rules.codecs import Codecs
from . import algebra

RULES = algebra.RULES + lowrank.rules + lowrank_complement.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(), plan_types=())
