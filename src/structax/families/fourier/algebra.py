"""Fourier identities and query reductions."""

from typing import Any

from ... import kernels
from ...calculus.factorizations import separate_with_identity
from ...calculus.structured import identity_family, in_shared_basis, shared_basis_forms
from ...checks import structure_tolerance
from ...ir import guard, verify_promise
from ...operators import (
    Circulant,
    Inverse,
    Operator,
    dft,
)
from ...properties import hermitian
from ...queries import (
    DiagonalEntries,
    Query,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction

Array = Any


@factorization(
    factored_forms.eigen,
    proof="Structax.Structured.circulant",
    reference="P. J. Davis, Circulant Matrices, 1979",
)
def diagonalize_circulant(a: Circulant) -> Operator:
    """C = Fᴴ diag(√n · F c) F, with F the unitary DFT transform."""
    return in_shared_basis(dft(a.shape[0]).H, _circulant_values(a))


def _circulant_values(a):
    values = a.spectrum()
    if hermitian in properties_of(a):
        column = a.column
        threshold = structure_tolerance(a.shape[0], column.dtype) * kernels.max(kernels.abs(column))
        holds = (kernels.abs(kernels.imag(column[0])) <= threshold) & kernels.all(
            kernels.abs(column[1:] - kernels.conj(kernels.flip(column[1:]))) <= threshold
        )
        values = guard(kernels.real(values), verify_promise(hermitian, a, holds))
    return values


@factorization(
    factored_forms.separated,
    where=identity_family(Circulant),
    fallback_for=separate_with_identity,
    proof="Structax.Structured.circulant_family",
)
def diagonalize_circulants(pair: tuple[Operator, ...]) -> tuple[Operator, ...]:
    """Circulants of one order, and multiples of the identity, are diagonalized by the
    same DFT transform."""
    return shared_basis_forms(pair, dft(pair[0].shape[0]).H, _circulant_values)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Inverse)
        and not q.offset
        and isinstance(q.operator.operand, Circulant)
    ),
    proof="Structax.Structured.diagonal_inv_circulant",
)
def diagonal_inv_circulant(query: DiagonalEntries) -> Array:
    """Every inverse circulant diagonal entry is the mean reciprocal spectrum."""
    from ...calculus.closure_parts import checked_reciprocal
    from ...rules.forwarding import as_original

    a = query.operator.operand
    spectrum = _circulant_values(a)
    values = checked_reciprocal(a, spectrum)
    value = kernels.sum(values) / int(a.shape[0])
    return as_original(
        kernels.broadcast_to(value, shape=(a.shape[0],)), query.output_spec(frozenset())[1]
    )


RULES = (
    diagonalize_circulant,
    diagonalize_circulants,
    diagonal_inv_circulant,
)
