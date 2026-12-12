"""Displacement generators for Cauchy-like and Toeplitz matrices."""

from .algorithms import toeplitz_to_cauchy_like as toeplitz_to_cauchy_like
from .operators import CauchyLike, GKOFactor
from .operators import cauchy_like as cauchy_like
from .operators import loewner as loewner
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


from . import rules as rules
