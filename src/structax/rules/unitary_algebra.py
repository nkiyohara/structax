"""Unitary cancellation and algebra in a shared diagonal basis."""

from functools import reduce
from math import pi
from operator import matmul

from .. import kernels
from ..ir import ask, guard
from ..operators import (
    AxisPermutation,
    Circulant,
    Cosine,
    Factored,
    Fourier,
    Identity,
    Inverse,
    Kronecker,
    Product,
    ReflectiveTridiagonal,
    Sine,
    Sum,
    Toeplitz,
    cosine,
    diag,
    fourier,
    identity,
    kron,
    same,
    sine,
)
from ..properties import Property, unitary
from ..queries import Apply, Diag, SLogDet, apply, slogdet
from . import shapes
from .core import (
    fact,
    factorization,
    properties_of,
    reduction,
)
from .schur import _without_properties

_CANCEL = "Structax.AlgebraExtra.unitary_cancel"
_SHIFT = "Structax.AlgebraExtra.unitary_shift"


_unitary_pair = Property("product of a unitary and its adjoint")
_unitary_basis = Property("diagonal in a unitary basis")


@fact(unitary, proof="Structax.AxisPerm.orthogonal")
def axis_permutation_unitary(a: AxisPermutation):
    """Reindexing tensor coordinates is an orthogonal bijection."""
    return ()


@reduction(SLogDet, proof="Structax.AxisPerm.determinant")
def axis_permutation_slogdet(a: AxisPermutation):
    """The determinant is the exact permutation sign, with zero log magnitude."""
    phase, magnitude = slogdet(a).result(frozenset())
    return (
        kernels.constant(value=a.determinant_sign(), dtype=phase[1]),
        kernels.constant(value=0, dtype=magnitude[1]),
    )


def _adjoints(left, right):
    return shapes.adjoint_update_bases(_without_properties(left), _without_properties(right))


def _pair(a):
    return (
        len(a.factors) == 2
        and a.factors[0].shape[0] == a.factors[0].shape[1]
        and _adjoints(*a.factors)
    )


@fact(_unitary_pair, when=unitary, where=_pair, proof=_CANCEL)
def unitary_adjoint_pair(a: Product):
    """A unitary and its adjoint are inverse factors."""
    return (a.factors[0],)


@reduction(Apply, batchable=True, when=_unitary_pair, where=_pair, proof=_CANCEL)
def apply_unitary_cancellation(a: Product, vector):
    """U Uᴴ and Uᴴ U both act as identity for square unitary U."""
    return identity(a.shape[0], dtype=a.dtype).matvec(vector)


@factorization(shapes.diagonal, when=_unitary_pair, where=_pair, proof=_CANCEL)
def cancel_unitary(a: Product):
    """A unitary times its adjoint is the identity."""
    return identity(a.shape[0], dtype=a.dtype)


def _unitary_pair_choices(a):
    if len(a.factors) > 2:
        for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
            if (
                left.shape[0] == left.shape[1]
                and _adjoints(left, right)
                and unitary in properties_of(left)
            ):
                yield ("unitary factor", left), i


@reduction(Apply, batchable=True, choices=_unitary_pair_choices, proof=_CANCEL)
def apply_product_with_unitary_pair(a: Product, vector, *, choice):
    """An adjacent unitary pair in a product acts as identity."""
    before, pair, after = (
        a.factors[:choice],
        a.factors[choice : choice + 2],
        a.factors[choice + 2 :],
    )
    if after:
        vector = ask(apply(reduce(matmul, after), vector), columns=True)
    vector = ask(apply(Product(pair), vector), columns=True)
    return ask(apply(reduce(matmul, before), vector), columns=True) if before else vector


def _sandwich(a):
    if not isinstance(a, Product) or len(a.factors) < 3:
        return None
    basis, *middle, adjoint = a.factors
    if basis.shape[0] != basis.shape[1] or not _adjoints(basis, adjoint):
        return None
    diagonal = []
    i = 0
    while i < len(middle):
        part = middle[i]
        if shapes.diagonal_expression(part):
            diagonal.append(part)
            i += 1
        elif i + 1 < len(middle) and _adjoints(basis, part) and same(basis, middle[i + 1]):
            i += 2
        else:
            return None
    if diagonal:
        return basis, reduce(matmul, diagonal)
    return None


def _basis_parts(a):
    if isinstance(a, Product):
        return _sandwich(a) if len(a.factors) > 3 else None
    parts = []
    basis = None
    for term in a.terms:
        if isinstance(term, Identity):
            parts.append(term)
        elif (sandwich := _sandwich(term)) is not None:
            u, diagonal = sandwich
            if basis is not None and not same(u, basis):
                return None
            basis = u
            parts.append(diagonal)
        else:
            return None
    return (basis, Sum(a.weights, tuple(parts))) if basis is not None else None


def _has_shared_basis(a):
    return _basis_parts(a) is not None


@fact(_unitary_basis, when=unitary, where=_has_shared_basis, proof=_SHIFT)
def shared_unitary_basis(a: Sum | Product):
    """A product of conjugates and any scalar shifts share the unitary basis."""
    basis, _ = _basis_parts(a)
    return (basis,)


def _unitary_core(a):
    _, middle = _basis_parts(a)
    return (shapes.Request(middle, shapes.diagonal),)


@factorization(
    shapes.eigen,
    when=_unitary_basis,
    where=_has_shared_basis,
    forms=_unitary_core,
    proof=_SHIFT,
)
def factor_shared_unitary_basis(a: Sum | Product, forms):
    """Multiply the diagonal cores of products and shift them by wI in the same basis."""
    basis, _ = _basis_parts(a)
    return basis @ forms[0] @ basis.H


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
        return transform_basis(a.original)
    if isinstance(a, Inverse):
        return transform_basis(a.operand)
    if isinstance(a, Identity):
        return identity(a.n)
    if isinstance(a, Circulant):
        return fourier(a.shape[0]).H
    if isinstance(a, ReflectiveTridiagonal):
        return cosine(a.n).H
    if isinstance(a, Toeplitz):
        if a.row is None and a.dtype.kind != "c" and a.column.shape[0] <= 2:
            return sine(a.n)
        return None
    if callable(getattr(a, "unitary_basis", None)):
        return a.unitary_basis()
    if isinstance(a, Kronecker):
        bases = tuple(transform_basis(p) for p in a.factors)
        return kron(*bases) if all(b is not None for b in bases) else None
    if isinstance(a, Product) and (parts := _sandwich(a)) is not None:
        basis = parts[0]
        axes = basis.factors if isinstance(basis, Kronecker) else (basis,)
        if not all(isinstance(p, (Fourier, Cosine, Sine, Identity)) for p in axes):
            return None
        # Working dtypes do not change a transform's basis or mode ordering.
        canonical = []
        for p in axes:
            if isinstance(p, Fourier):
                q = fourier(p.n)
                canonical.append(q.H if p.orientation in ("conjugate", "adjoint") else q)
            elif isinstance(p, Cosine):
                q = cosine(p.n)
                canonical.append(q.H if p.orientation in ("transpose", "adjoint") else q)
            else:
                canonical.append(sine(p.n) if isinstance(p, Sine) else identity(p.n))
        return kron(*canonical)
    if isinstance(a, (Sum, Product)):
        parts = a.terms if isinstance(a, Sum) else a.factors
        return reduce(_merge_transform_bases, (transform_basis(p) for p in parts))
    return None


def transform_diagonal(a):
    """The spectral diagonal in ``transform_basis(a)``, without a column sweep."""
    if isinstance(a, Factored):
        original, held = transform_basis(a.original), transform_basis(a.form)
        source = (
            a.form
            if original is not None and held is not None and same(original, held)
            else a.original
        )
        return guard(transform_diagonal(source), a.status)
    if isinstance(a, Inverse):
        return ask(Diag(operator=Inverse(diag(transform_diagonal(a.operand)))))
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
        if (parts := _sandwich(a)) is not None:
            return ask(Diag(operator=parts[1]))
        return reduce(lambda x, y: x * y, (transform_diagonal(p) for p in a.factors))
    if isinstance(a, Sum):
        return sum(w * transform_diagonal(p) for w, p in zip(a.weights, a.terms, strict=True))
    return ask(Diag(operator=a))


@factorization(
    shapes.eigen,
    where=lambda a: transform_basis(a) is not None,
    proof="Structax.AlgebraExtra.unitary_shift",
)
def factor_transform_algebra(a: Sum | Product | Kronecker):
    """Compose fixed unitary spectral diagonals, including identity shifts."""
    basis = transform_basis(a)
    return basis @ diag(transform_diagonal(a)) @ basis.H


rules = (
    axis_permutation_unitary,
    axis_permutation_slogdet,
    unitary_adjoint_pair,
    apply_unitary_cancellation,
    cancel_unitary,
    apply_product_with_unitary_pair,
    shared_unitary_basis,
    factor_shared_unitary_basis,
    factor_transform_algebra,
)
