"""Kronecker provider."""

from ...generic import kron_block, kronecker_exponential
from ...kernels import Kernels
from ...operators import Kronecker as Kronecker
from ...operators import kron as kron
from ...operators import kron_sum as kron_sum
from ...rules.codecs import Codecs
from . import roots

RULES = roots.RULES + kron_block.rules + kronecker_exponential.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(Kronecker,), plan_types=())
