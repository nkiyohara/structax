"""Selection provider."""

from ...kernels import Kernels
from ...operators import Selection as Selection
from ...operators import selection as selection
from ...rules.codecs import Codecs
from . import algebra, laws

RULES = algebra.RULES + laws.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(Selection,), plan_types=())
