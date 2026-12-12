"""Fourier provider."""

from ...generic import periodic_circulant
from ...kernels import Kernels
from ...operators import DCT as DCT
from ...operators import DFT as DFT
from ...operators import DST as DST
from ...operators import Circulant as Circulant
from ...operators import circulant as circulant
from ...operators import dct as dct
from ...operators import dft as dft
from ...operators import dst as dst
from ...rules.codecs import Codecs
from . import algebra

RULES = algebra.RULES + periodic_circulant.rules
KERNELS = Kernels()
CODECS = Codecs(
    builtin=(
        DFT,
        DCT,
        DST,
        Circulant,
    ),
    plan_types=(),
)
