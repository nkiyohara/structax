"""Toeplitz inverse statistics, sampling, and multilevel block convolution.

Concrete Toeplitz instructions live alongside the operators and planning rules.
The associated Lean proofs are in ``Structax.BlockToeplitz``.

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
