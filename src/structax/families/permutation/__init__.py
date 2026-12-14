"""Validated permutations constructed from a factorization pivot sequence."""

from ... import kernels
from ...kernels import Kernels
from ...operators import Permutation as Permutation
from ...operators import permutation as permutation
from ...operators.builders import permutation_from_bijection
from ...rules.codecs import Codecs


def pivot_permutation(pivots):
    """Read an LU pivot sequence as a bijection in factor order."""
    return permutation_from_bijection(kernels.pivots_to_permutation(pivots))


RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(Permutation,), plan_types=())
