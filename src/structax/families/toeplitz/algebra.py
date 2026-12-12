"""Toeplitz identities and query reductions."""

from math import pi
from typing import Any

from ... import kernels
from ...calculus.factorizations import separate_with_identity
from ...calculus.structured import identity_family, in_shared_basis, shared_basis_forms
from ...operators import (
    Operator,
    Toeplitz,
    dst,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization

Array = Any


def _tridiagonal_toeplitz(a: Toeplitz) -> bool:
    """Whether the structure is a real symmetric tridiagonal Toeplitz matrix: a real
    Toeplitz with at most two stored entries and no row."""
    return a.row is None and int(a.column.shape[0]) <= 2 and a.dtype.kind != "c"


@factorization(
    factored_forms.eigen,
    where=_tridiagonal_toeplitz,
    proof="Structax.Structured.sine",
    reference="G. Strang, The discrete cosine transform, SIAM Review 41 (1999)",
)
def diagonalize_tridiagonal_toeplitz(a: Toeplitz) -> Operator:
    """tridiag(b, a, b) = S diag(a + 2b cos(kπ/(n+1))) S, with S the sine transform."""
    return in_shared_basis(dst(a.n), _sine_values(a))


def _sine_values(a):
    k = kernels.astype(kernels.arange(n=a.n), dtype=a.dtype) + 1
    off_diagonal = a.column[1] if int(a.column.shape[0]) > 1 else 0
    return a.column[0] + 2 * off_diagonal * kernels.cos(k * (pi / (int(a.n) + 1)))


@factorization(
    factored_forms.separated,
    where=identity_family(Toeplitz, _tridiagonal_toeplitz),
    fallback_for=separate_with_identity,
    proof="Structax.Structured.sine_family",
)
def diagonalize_tridiagonal_toeplitzes(
    pair: tuple[Operator, ...],
) -> tuple[Operator, ...]:
    """Real symmetric tridiagonal Toeplitz matrices of one order, and multiples of the
    identity, are diagonalized by the same sine transform."""
    return shared_basis_forms(pair, dst(pair[0].shape[0]), _sine_values)


RULES = (
    diagonalize_tridiagonal_toeplitz,
    diagonalize_tridiagonal_toeplitzes,
)
