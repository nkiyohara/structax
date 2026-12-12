"""Displacement generators for Cauchy-like and Toeplitz matrices."""

from typing import TYPE_CHECKING

from .algorithms import toeplitz_to_cauchy_like as toeplitz_to_cauchy_like
from .operators import CauchyLike, GKOFactor
from .operators import cauchy_like as cauchy_like
from .operators import loewner as loewner

if TYPE_CHECKING:
    from .rules import (
        diagonal_cauchy_like,
        gko_lu,
        heinig_toeplitz,
        slogdet_fourier,
        slogdet_gko,
        solve_gko,
        superfast_toeplitz,
        trace_cauchy_like,
    )

__all__ = [
    "CauchyLike",
    "GKOFactor",
    "diagonal_cauchy_like",
    "trace_cauchy_like",
    "heinig_toeplitz",
    "slogdet_fourier",
    "superfast_toeplitz",
    "gko_lu",
    "solve_gko",
    "slogdet_gko",
]


def __dir__():
    return sorted(set(globals()).union(__all__, {"rules"}))


def __getattr__(name):
    """Load reduction definitions only when requested."""
    if name == "rules" or name in __all__:
        from importlib import import_module

        module = import_module(".rules", __name__)
        return module if name == "rules" else getattr(module, name)
    raise AttributeError(name)
