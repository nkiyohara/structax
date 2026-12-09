"""Toeplitz inverse statistics, sampling, and multilevel block convolution.

Integration: install ``register_toeplitz(backend, dtype_of)`` from
``structax.backends.toeplitz`` when initializing each backend, then extend the
planner's rule collection with ``default_rules.extend(*rules.rules)``. Builders and
``CirculantEmbedding`` may be re-exported by the public API. The independent Lean
module is ``Structax.BlockToeplitz``.

General diagonal additions retain a Sum: a nonconstant diagonal is not circulant.
BlockToeplitz and BTTB use the existing explicit CG/MINRES/GMRES methods and the
existing dense fallback subject to Limits; no implicit approximate solve is used.
"""

from ...methods import CirculantEmbedding as CirculantEmbedding
from . import rules as rules
from .algorithms import bccb_preconditioner as bccb_preconditioner
from .operators import (
    BCCB,
    BTTB,
    BlockCirculant,
    BlockToeplitz,
)
from .operators import bccb as bccb
from .operators import block_circulant as block_circulant
from .operators import block_toeplitz as block_toeplitz
from .operators import bttb as bttb

__all__ = ["BCCB", "BTTB", "BlockCirculant", "BlockToeplitz"]
