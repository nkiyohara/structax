"""Kronecker provider."""

from ...kernels import Kernels
from ...operators import Kronecker as Kronecker
from ...operators import kron as kron
from ...operators import kron_sum as kron_sum
from ...rules.codecs import Codecs
from . import kron_block, roots

RULES = roots.RULES + kron_block.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(Kronecker,), plan_types=())
