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


def __dir__():
    return sorted(set(globals()).union(__all__, {"rules"}))


def __getattr__(name):
    """Load reduction definitions only when requested."""
    if name == "rules" or name in __all__:
        from importlib import import_module

        module = import_module(".rules", __name__)
        return module if name == "rules" else getattr(module, name)
    raise AttributeError(name)
