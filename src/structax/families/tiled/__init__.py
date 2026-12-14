"""Tiled provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import boundary, tiled
from .boundary import BoundaryConvolution
from .tiled import TiledKernel as TiledKernel
from .tiled import convolution as convolution
from .tiled import tiled_kernel as tiled_kernel

RULES = tiled.rules + boundary.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(BoundaryConvolution,), plan_types=())
