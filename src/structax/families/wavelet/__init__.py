"""Wavelet provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from .operators import Wavelet as Wavelet
from .operators import wavelet as wavelet

RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(Wavelet,), plan_types=())
