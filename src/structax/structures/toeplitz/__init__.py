"""Toeplitz inverse statistics, sampling, and multilevel block convolution.

Integration: install ``register_toeplitz(backend, dtype_of)`` from
``structax.backends.toeplitz`` when initializing each backend, then extend the
planner's rule collection with ``default_rules.extend(*rules)``. Builders and
``CirculantEmbedding`` may be re-exported by the public API. The independent Lean
module is ``Structax.BlockToeplitz``.

General diagonal additions retain a Sum: a nonconstant diagonal is not circulant.
BlockToeplitz and BTTB use the existing explicit CG/MINRES/GMRES methods and the
existing dense fallback subject to Limits; no implicit approximate solve is used.
"""

from ...methods import CirculantEmbedding
from .algorithms import bccb_preconditioner
from .operators import (
    BCCB,
    BTTB,
    BlockCirculant,
    BlockToeplitz,
    bccb,
    block_circulant,
    block_toeplitz,
    bttb,
)
from .rules import rules

__all__ = [
    "BCCB",
    "BTTB",
    "BlockCirculant",
    "BlockToeplitz",
    "CirculantEmbedding",
    "bccb",
    "bttb",
    "block_circulant",
    "block_toeplitz",
    "bccb_preconditioner",
    "rules",
]
