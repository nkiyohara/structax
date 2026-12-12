"""Wavelet provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.wavelet import Wavelet as Wavelet
from ...structures.wavelet import wavelet as wavelet

RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(Wavelet,), plan_types=())
