"""Fixed-seed sparse sketches."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures.sketch import SparseSketch as SparseSketch
from ...structures.sketch import sparse_sketch as sparse_sketch

RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(SparseSketch,))
