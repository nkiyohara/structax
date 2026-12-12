"""Validated permutations constructed from a factorization pivot sequence."""

from ... import kernels
from ...operators import Permutation as Permutation
from ...operators.builders import permutation_from_bijection


def pivot_permutation(pivots):
    """Read an LU pivot sequence as a bijection in factor order."""
    return permutation_from_bijection(kernels.pivots_to_permutation(pivots))
