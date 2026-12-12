"""Tiled provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures import boundary, tiled
from ...structures.boundary import BoundaryConvolution
from ...structures.tiled import TiledKernel as TiledKernel
from ...structures.tiled import convolution as convolution
from ...structures.tiled import tiled_kernel as tiled_kernel

RULES = tiled.rules + boundary.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(BoundaryConvolution,), plan_types=())
