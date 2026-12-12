"""Exact binary hierarchical matrices and their structured direct factors."""

from .operators import (
    HODLR,
    HSS,
    HSSULV,
    HODLRFactor,
    HSSRoot,
)
from .operators import hodlr as hodlr
from .operators import hodlr_compress as hodlr_compress
from .operators import hss as hss
from .operators import hss_compress as hss_compress

__all__ = ["HODLR", "HSS", "HODLRFactor", "HSSULV", "HSSRoot"]


from . import rules as rules
