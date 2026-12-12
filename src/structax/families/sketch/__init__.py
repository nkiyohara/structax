"""Fixed-seed sparse sketches."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from .operators import SparseSketch as SparseSketch
from .operators import sparse_sketch as sparse_sketch

RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(SparseSketch,))
