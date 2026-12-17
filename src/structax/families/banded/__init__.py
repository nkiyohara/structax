"""Banded provider."""

from ...kernels import Kernels
from ...operators import Banded as Banded
from ...operators import BandedLU as BandedLU
from ...operators import ReflectiveTridiagonal as ReflectiveTridiagonal
from ...operators import banded as banded
from ...operators import reflective_tridiagonal as reflective_tridiagonal
from ...rules.codecs import Codecs
from . import algebra, direct, laws
from .substitution import KERNELS as substitution_kernels

RULES = algebra.RULES + direct.RULES + laws.rules
KERNELS = Kernels.compose(substitution_kernels)
CODECS = Codecs(
    builtin=(
        Banded,
        BandedLU,
        ReflectiveTridiagonal,
    ),
    plan_types=(),
)
