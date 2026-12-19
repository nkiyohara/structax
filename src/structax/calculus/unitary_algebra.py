"""Unitary basis and transform witnesses."""

from functools import reduce
from math import pi
from operator import matmul

from .. import kernels
from ..ir import ask, guard
from ..operators import (
    DCT,
    DFT,
    DST,
    Circulant,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Product,
    ReflectiveTridiagonal,
    Sum,
    Toeplitz,
    dct,
    dft,
    diag,
    dst,
    identity,
    kron,
    same,
)
from ..queries import DiagonalEntries
from ..rules import forms as factored_forms
from . import update_parts as updates
from .schur import without_properties as _without_properties


def adjoints(left, right):
    return updates.adjoint_update_bases(_without_properties(left), _without_properties(right))


def sandwich(a):
    if not isinstance(a, Product) or len(a.factors) < 3:
        return None
    basis, *middle, adjoint = a.factors
    if basis.shape[0] != basis.shape[1] or not adjoints(basis, adjoint):
        return None
    diagonal = []
    i = 0
    while i < len(middle):
        part = middle[i]
        if factored_forms.diagonal_expression(part):
            diagonal.append(part)
            i += 1
        elif i + 1 < len(middle) and adjoints(basis, part) and same(basis, middle[i + 1]):
            i += 2
        else:
            return None
    if diagonal:
        return basis, reduce(matmul, diagonal)
    return None


def _merge_transform_bases(left, right):
    if left is None or right is None:
        return None
    if left.shape != right.shape:
        return None
    if isinstance(left, Identity):
        return right
    if isinstance(right, Identity):
        return left
    if isinstance(left, Kronecker) and isinstance(right, Kronecker):
        if len(left.factors) != len(right.factors):
            return None
        parts = tuple(
            _merge_transform_bases(a, b) for a, b in zip(left.factors, right.factors, strict=True)
        )
        return kron(*parts) if all(p is not None for p in parts) else None
    return left if same(left, right) else None


def transform_basis(a):
    """A basis determined by topology alone; identity axes can adopt any basis.

    Leaves exposing ``unitary_basis`` and ``spectral_parts`` promise the same
    fixed basis in both methods. No array arithmetic runs during recognition.
    """
    if isinstance(a, Factored):
        return transform_basis(a.operator)
    if isinstance(a, Inverse):
        return transform_basis(a.operand)
    if isinstance(a, Identity):
        return identity(a.n)
    if isinstance(a, Circulant):
        return dft(a.shape[0]).H
    if isinstance(a, ReflectiveTridiagonal):
        return dct(a.n).H
    if isinstance(a, Toeplitz):
        if a.row is None and a.dtype.kind != "c" and a.column.shape[0] <= 2:
            return dst(a.n)
        return None
    if callable(getattr(a, "unitary_basis", None)):
        return a.unitary_basis()
    if isinstance(a, Kronecker):
        bases = tuple(transform_basis(p) for p in a.factors)
        return kron(*bases) if all(b is not None for b in bases) else None
    if isinstance(a, Product) and (parts := sandwich(a)) is not None:
        basis = parts[0]
        axes = basis.factors if isinstance(basis, Kronecker) else (basis,)
        if not all(isinstance(p, (DFT, DCT, DST, Identity)) for p in axes):
            return None
        # Working dtypes do not change a transform's basis or mode ordering.
        canonical = []
        for p in axes:
            if isinstance(p, DFT):
                q = dft(p.n)
                canonical.append(q.H if p.orientation in ("conjugate", "adjoint") else q)
            elif isinstance(p, DCT):
                q = dct(p.n)
                canonical.append(q.H if p.orientation in ("transpose", "adjoint") else q)
            else:
                canonical.append(dst(p.n) if isinstance(p, DST) else identity(p.n))
        return kron(*canonical)
    if isinstance(a, (Sum, Product)):
        parts = a.terms if isinstance(a, Sum) else a.factors
        return reduce(_merge_transform_bases, (transform_basis(p) for p in parts))
    return None


def sum_parts(a):
    """One leaf equal to this sum, and the size of the terms added to form it, when a leaf
    among them adds its stored entries. Terms that cancel there cancel exactly, while a sum
    of spectra would keep the rounding errors of the transforms."""
    for term in a.terms if isinstance(a, Sum) else ():
        if callable(getattr(term, "sum_parts", None)):
            return term.sum_parts(a)
    return None


def transform_diagonal(a):
    """The spectral diagonal in ``transform_basis(a)``, without a column sweep."""
    if isinstance(a, Factored):
        original, held = transform_basis(a.operator), transform_basis(a.factorization)
        source = (
            a.factorization
            if original is not None and held is not None and same(original, held)
            else a.operator
        )
        return guard(transform_diagonal(source), a.status)
    if isinstance(a, Inverse):
        return ask(DiagonalEntries(operator=Inverse(diag(transform_diagonal(a.operand)))))
    if isinstance(a, Identity):
        return kernels.ones((a.n,), dtype=a.dtype or "real")
    if isinstance(a, Circulant):
        return a.spectrum()
    if isinstance(a, ReflectiveTridiagonal):
        index = kernels.astype(kernels.arange(n=a.n), dtype=a.dtype)
        return a.center + 2 * a.neighbor * kernels.cos(index * (pi / int(a.n)))
    if isinstance(a, Toeplitz):
        index = kernels.astype(kernels.arange(n=a.n), dtype=a.dtype) + 1
        neighbor = a.column[1] if a.column.shape[0] > 1 else 0
        return a.column[0] + 2 * neighbor * kernels.cos(index * (pi / (int(a.n) + 1)))
    if callable(getattr(a, "spectral_parts", None)):
        return a.spectral_parts()[1]
    if isinstance(a, Kronecker):
        return reduce(kernels.kron, (transform_diagonal(p) for p in a.factors))
    if isinstance(a, Product):
        if (parts := sandwich(a)) is not None:
            return ask(DiagonalEntries(operator=parts[1]))
        return reduce(lambda x, y: x * y, (transform_diagonal(p) for p in a.factors))
    if isinstance(a, Sum):
        if (parts := sum_parts(a)) is not None:
            return transform_diagonal(parts[0])
        return sum(w * transform_diagonal(p) for w, p in zip(a.weights, a.terms, strict=True))
    return ask(DiagonalEntries(operator=a))
