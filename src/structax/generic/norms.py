"""Scaled Frobenius and spectral norms and their differentials."""

from math import prod
from typing import Any

from .. import checks
from .. import kernels as k
from ..algebra import TensorNetwork
from ..calculus.lowrank import PROOF, concat_lowrank, thin_parts
from ..calculus.network_facts import single_node
from ..calculus.norms import (
    leading_singular,
    norm_pullback,
    norm_tangent,
    spectral_norm_pullback,
    spectral_norm_tangent,
)
from ..calculus.spectral import singular_parts
from ..errors import Unsupported
from ..ir import ask, guard, require
from ..operators import (
    DFT,
    Banded,
    Block,
    BlockDiagonal,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Kronecker,
    Operator,
    Permutation,
    Selection,
    Sum,
    Toeplitz,
    Triangular,
    Zero,
)
from ..operators.capabilities import stored_frobenius_parts, supports
from ..operators.helpers import weight_value
from ..queries import (
    Norm,
    apply,
    dense_entries,
    norm,
    real_dtype,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import reduction

MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
)


def _length(values):
    flat = k.reshape(values, shape=(prod(values.shape),))
    if flat.dtype.kind in "iu":
        flat = k.astype(flat, dtype="real")
    return checks.column_norm(flat)


def _lengths(values):
    return _length(k.concatenate(tuple(x[None] for x in values)))


_STORED_NORM_TYPES = (Dense, Diagonal, Triangular, Banded, Toeplitz, Circulant)


def _stored_norm_candidate(a):
    # Computing the parts can run kernels (e.g. to coalesce sparse entries).
    # Only the rule body reads entries.
    return isinstance(a, _STORED_NORM_TYPES) or supports(a, stored_frobenius_parts)


@reduction(
    Norm,
    where=_stored_norm_candidate,
    proof=PROOF + "frobenius_stored",
)
def norm_stored(a: Operator, ord: str | int) -> Any:
    """The Frobenius norm sums the squared magnitudes of actual entries with multiplicity."""
    if ord != "fro":
        raise Unsupported("stored-entry reduction computes the Frobenius norm")
    if isinstance(a, Dense):
        return _length(a.matrix)
    if isinstance(a, Diagonal):
        return _length(a.checked_values())
    if isinstance(a, Triangular):
        return _length(a.entries())
    if isinstance(a, Banded):
        return _lengths(tuple(_length(band) for band in a.bands))
    if supports(a, stored_frobenius_parts) and (parts := stored_frobenius_parts(a)) is not None:
        if not parts:
            return k.constant(value=0, dtype=Norm(operator=a).output_spec(frozenset())[1])
        return _length(parts[0]) if len(parts) == 1 else _lengths(tuple(_length(p) for p in parts))
    if isinstance(a, Circulant):
        return _length(a.column) * int(a.shape[0]) ** 0.5
    if not isinstance(a, Toeplitz):
        # A registered provider can decline a particular instance.
        return _length(ask(dense_entries(a)))
    n = int(a.n)
    upper = k.conj(a.column) if a.row is None else a.row
    dtype = Norm(operator=a).output_spec(frozenset())[1]

    def weighted(entries, offset):
        positions = k.astype(k.arange(entries, n=entries.shape[0]), dtype=dtype) + offset
        return entries * k.sqrt(n - positions)

    return _length(k.concatenate((weighted(a.column, 0), weighted(upper[1:], 1))))


@reduction(Norm, proof=PROOF + "frobenius_isometry")
def norm_isometric(a: Permutation | Selection | Identity | DFT | Zero, ord: str | int) -> Any:
    """The Frobenius norm of a selection is √k and that of a unitary is √n."""
    if ord != "fro":
        raise Unsupported("entry counts compute the Frobenius norm")
    valid = None
    if isinstance(a, Selection):
        valid = a.index_status()
    elif isinstance(a, Permutation):
        ordered = k.sort(a.indices)
        valid = require(
            k.all(k.eq(ordered, k.arange(ordered, n=a.shape[0]))), otherwise=int(Status.VIOLATED)
        )
    count = (
        0
        if isinstance(a, Zero)
        else (a.indices.shape[0] if isinstance(a, Selection) else a.shape[0])
    )
    value = k.constant(
        value=float(count) ** 0.5, dtype=Norm(operator=a).output_spec(frozenset())[1]
    )
    return value if valid is None else guard(value, valid)


@reduction(Norm, proof=PROOF + "frobenius_blocks")
def norm_blocks(a: Block | BlockDiagonal, ord: str | int) -> Any:
    """Disjoint blocks contribute disjoint entries to the Frobenius sum of squares."""
    if ord != "fro":
        raise Unsupported("block sums compute the Frobenius norm")
    parts = a.blocks if isinstance(a, BlockDiagonal) else tuple(p for row in a.rows for p in row)
    return _lengths(tuple(ask(norm(p)) for p in parts))


@reduction(Norm, proof=PROOF + "frobenius_scale")
def norm_scaled(a: Sum, ord: str | int) -> Any:
    """The norm of w A is |w| times the norm of A."""
    if ord != "fro" or len(a.terms) != 1:
        raise Unsupported("scaling reduction serves the Frobenius norm")
    weight = weight_value(a.weights[0], a.dtype or "real")
    magnitude = k.abs(weight)
    return magnitude * ask(norm(a.terms[0], ord=ord))


@reduction(
    Norm,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.isometric),),
    where=lambda a: thin_parts(a) is not None or isinstance(a, Sum) and concat_lowrank.where(a),
    proof=PROOF + "frobenius_singular",
)
def norm_singular(a: Operator, forms: Any, ord: str | int) -> Any:
    """Isometric factors preserve the Frobenius norm; the largest singular value is the 2-norm."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    _, values, _ = singular_parts(forms[0])
    return _length(values)


def _needs_frobenius_fallback(a):
    if isinstance(a, TensorNetwork):
        # The wire reduction rescales weights before multiplying them.
        if not a.nodes and not a._coefficients:
            return False
        node = single_node(a) or single_node(a, transpose=True)
        if node is not None and isinstance(node.value, Operator):
            return _needs_frobenius_fallback(node.value)
    return (
        not _stored_norm_candidate(a)
        and not isinstance(
            a,
            (
                Permutation,
                Selection,
                Identity,
                DFT,
                Zero,
                Block,
                BlockDiagonal,
                Kronecker,
            ),
        )
        and not (isinstance(a, Sum) and len(a.terms) == 1)
    )


@reduction(
    Norm,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    where=_needs_frobenius_fallback,
    proof=PROOF + "frobenius_entries",
)
def norm_fallback(a: Operator, forms: Any, ord: str | int) -> Any:
    """Form a matrix within Limits.max_dense_entries, then compute its norm with safe scaling."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    return _length(forms[0].matrix)


@reduction(Norm, where=_needs_frobenius_fallback, proof=PROOF + "frobenius_entries")
def norm_by_actions(a: Operator, ord: str | int) -> Any:
    """Evaluate the Frobenius norm by summing column energies on the shorter axis."""
    if ord != "fro":
        raise Unsupported("column energies give the Frobenius norm")
    if 0 in a.shape:
        return k.zeros((), dtype=real_dtype(a))
    source = a if int(a.shape[1]) <= int(a.shape[0]) else a.H
    n = source.shape[1]

    def length(j):
        basis = k.one_hot(j, n=n, dtype=working_precision(a))
        column = ask(apply(source, basis))
        return _length(column)

    lengths = k.map(length, k.arange(n=n), count=n, column_loop=True)
    return checks.column_norm(lengths)


@reduction(Norm, proof=PROOF + "frobenius_kron")
def norm_kronecker(a: Kronecker, ord: str | int) -> Any:
    """Frobenius norms multiply over a Kronecker product, with binary rescaling."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    values = [ask(norm(p, ord=ord)) for p in a.factors]
    fraction, exponent = k.frexp(values[0])
    for value in values[1:]:
        part, power = k.frexp(value)
        fraction, shift = k.frexp(fraction * part)
        exponent = exponent + power + shift
    return k.ldexp(fraction, exponent)


@reduction(Norm, proof=PROOF + "spectral_leading")
def norm_spectral(a: Operator, ord: str | int) -> Any:
    """The spectral norm is the largest singular value, zero for an empty operator."""
    if ord != 2:
        raise Unsupported("the leading singular value computes the spectral norm")
    query = leading_singular(Norm(operator=a))
    return (
        ask(query)[0]
        if query is not None
        else k.zeros((), dtype=Norm(operator=a).output_spec(frozenset())[1])
    )


rules = (
    norm_stored,
    norm_isometric,
    norm_blocks,
    norm_scaled,
    norm_singular,
    norm_fallback,
    norm_by_actions,
    norm_kronecker,
    norm_pullback,
    norm_tangent,
    norm_spectral,
    spectral_norm_pullback,
    spectral_norm_tangent,
)
