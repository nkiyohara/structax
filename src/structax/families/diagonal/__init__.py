"""Diagonal provider."""

from ...kernels import Kernels
from ...operators import Diagonal as Diagonal
from ...operators import diag as diag
from ...rules.codecs import Codecs
from . import roots

RULES = roots.RULES
KERNELS = Kernels()
CODECS = Codecs(builtin=(Diagonal,), plan_types=())
