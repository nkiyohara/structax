"""Exact matrix-function reductions through unitary eigen and Schur forms."""

from typing import Any

from ... import kernels
from ...backends import working_dtype
from ...calculus.closure_parts import hermitian_leaves
from ...checks import pivot_tolerance, structure_tolerance
from ...errors import Unsupported
from ...ir import ask, guard, hold, require, verify_promise
from ...operators import (
    AppliedFunction,
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Sum,
    Triangular,
    diag,
    orthonormal,
)
from ...properties import hermitian, normal, positive_definite, unitary
from ...queries import Apply, DiagonalEntries, QuadraticForm, Query, Trace, diagonal
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction
from ._common import Array, _on_basis
from .scalar import _domain, _ScalarFunction
from .schur_parlett import (
    SCHUR_PARLETT,
    atomic_blocks,
    cluster_labels,
    function_result,
    parlett,
    reorder,
    spectrum,
)


def _eigen_request(a):
    return (factored_forms.FormRequest(a.operand, factored_forms.eigen),)


def stored_sum(a):
    """Whether A is a stored matrix, or a sum that is factorized as one."""
    if isinstance(a, Dense):
        return True
    return (
        isinstance(a, Sum)
        and all(isinstance(term, (Dense, Diagonal, Identity)) for term in a.terms)
        and any(isinstance(term, Dense) for term in a.terms)
    )


def _resolved_spectra(a, values):
    """Whether the eigenvalues of each factorized part of a positive definite A exceed the
    rounding error of its factorization, one status for each.

    That error is relative to the largest eigenvalue of one part. The spectrum of a product
    or direct sum is therefore read along each axis or block, since it can be spread further
    than that of any part. The entries of a diagonal and the values of another function are
    known to their own relative accuracy. Each column of `values` holds eigenvalues of A."""
    n = int(a.shape[0])
    if not n or isinstance(a, AppliedFunction) or factored_forms.diagonal_expression(a):
        return []
    if isinstance(a, Factored):
        return _resolved_spectra(a.operator, values)
    if isinstance(a, Inverse):
        return _resolved_spectra(a.operand, values)
    if isinstance(a, Sum) and len(a.terms) == 1:
        return _resolved_spectra(a.terms[0], values)
    found = []
    if isinstance(a, Kronecker):
        sizes = tuple(int(part.shape[0]) for part in a.factors)
        grid = kernels.reshape(values, shape=(*sizes, -1))
        for axis, (part, size) in enumerate(zip(a.factors, sizes, strict=True)):
            front = kernels.moveaxis(grid, source=axis, destination=0)
            found += _resolved_spectra(part, kernels.reshape(front, shape=(size, -1)))
    elif isinstance(a, BlockDiagonal):
        start = 0
        for part in a.blocks:
            stop = start + int(part.shape[0])
            found += _resolved_spectra(part, values[start:stop])
            start = stop
    else:
        floor = pivot_tolerance(n, values.dtype) * kernels.max(values, axis=0)
        found.append(kernels.all(values > floor))
    return found


def _spectral_parts(a, form):
    basis, middle = factored_forms.eigen.parts(form)
    if unitary not in properties_of(basis):
        raise Unsupported("a matrix function needs a unitary eigenbasis")
    values = ask(diagonal(middle))
    values, mapped = spectrum(a, values)
    # The eigensolver reads one triangle of each stored matrix, also inside a product.
    for leaf in hermitian_leaves(a.operand):
        if not int(leaf.shape[0]):
            continue
        stored = leaf.matrix
        finite = kernels.isfinite(stored)
        scale = kernels.max(kernels.where(finite, kernels.abs(stored), 0))
        error = kernels.abs(stored - kernels.conj(stored).T)
        matches = error <= structure_tolerance(leaf.shape[0], stored.dtype) * scale
        status = verify_promise(
            hermitian, leaf, kernels.all(kernels.where(finite & finite.T, matches, True))
        )
        mapped = guard(mapped, status, require(kernels.all(finite)))
    if a.function.name == "logm" and positive_definite in properties_of(a.operand):
        # Rounding can leave a zero eigenvalue positive, with a finite logarithm.
        resolved = _resolved_spectra(a.operand, values[:, None])
        mapped = guard(mapped, *map(require, resolved))
    return basis, values, mapped


@factorization(
    factored_forms.eigen,
    forms=_eigen_request,
    proof="Structax.Functions.of_eigen",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def matrix_function_of_eigen(a: AppliedFunction, forms: Any) -> Operator:
    """Apply the scalar function in the operand's unitary eigenbasis."""
    basis, values, mapped = _spectral_parts(a, forms[0])
    if a.function.name == "sqrtm":
        # A sample's fixed zero modes have zero derivative.
        nonzero = kernels.ne(values, 0)
        safe = a.function.scalar(kernels.where(nonzero, values, 1))
        mapped = guard(kernels.where(nonzero, safe, 0), *mapped.guards)
    return basis @ diag(mapped) @ basis.H


def _exact_function_query(q):
    return (
        q.method is None
        and isinstance(q.operator, AppliedFunction)
        and isinstance(q, (Apply, DiagonalEntries, Trace, QuadraticForm))
    )


@reduction(
    Query,
    batchable=True,
    where=_exact_function_query,
    forms=_eigen_request,
    proof="Structax.Functions.of_eigen",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def matrix_function_eigen(query: Query, forms: Any) -> Array:
    """Answer in the operand's unitary eigenbasis."""
    a = query.operator
    basis, _, mapped = _spectral_parts(a, forms[0])
    if isinstance(query, Trace):
        value = kernels.sum(mapped)
    elif isinstance(query, (Apply, QuadraticForm)):
        coordinates = _on_basis(basis.H, query.vector)
        image = diag(mapped).matvec(coordinates)
        value = (
            _on_basis(basis, image)
            if isinstance(query, Apply)
            else kernels.sum(kernels.conj(coordinates) * image, axis=0)
        )
    else:
        value = ask(diagonal(basis @ diag(mapped) @ basis.H, query.offset))
    return function_result(query, value)


def _stored(a):
    return (factored_forms.FormRequest(a, factored_forms.dense),)


def _complex_schur(entries):
    dtype = working_dtype(entries.dtype, "complex")
    core, basis, status = kernels.schur(kernels.astype(entries, dtype=dtype))
    return guard(core, status), guard(basis, status)


@factorization(
    factored_forms.eigen,
    when=normal,
    where=lambda a: hermitian not in properties_of(a),
    forms=_stored,
    proof="Structax.Functions.normal_schur",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def normal_schur_eigen(a: Operator, forms: Any) -> Operator:
    """A triangular normal matrix is diagonal, so a complex Schur form is an eigenform."""
    (stored,) = forms
    core, basis = _complex_schur(stored.in_orientation(stored.matrix))
    n = int(a.shape[0])
    values = kernels.diagonal(core)
    if n:
        magnitude = kernels.max(kernels.abs(core))
        finite = kernels.all(kernels.isfinite(core))
        diagonal_core = kernels.all(
            kernels.abs(kernels.triu(core, k=1)) <= structure_tolerance(n, core.dtype) * magnitude
        )
        values = guard(
            values, verify_promise(normal, a, kernels.where(finite, diagonal_core, True))
        )
    q = orthonormal(basis)
    return q @ diag(values) @ q.H


def _schur_request(a):
    return (factored_forms.FormRequest(a.operand, factored_forms.schur),)


def _schur_parts(form):
    basis, core = factored_forms.schur.parts(form)
    if isinstance(core, Triangular):
        entries = core.entries()
        lower = core.lower != (core.orientation in ("adjoint", "transpose"))
        return (
            kernels.flip(entries, axis=(0, 1)) if lower else entries,
            basis,
            lower,
        )
    entries, rotation = _complex_schur(core.in_orientation(core.matrix))
    return entries, basis @ orthonormal(rotation), False


@reduction(
    Query,
    batchable=True,
    where=lambda q: _exact_function_query(q) and normal not in properties_of(q.operator.operand),
    forms=_schur_request,
    proof="Structax.Functions.schur_parlett",
    reference=SCHUR_PARLETT,
)
def matrix_function_schur(query: Query, forms: Any) -> Array:
    """Evaluate f(A) in complex triangular Schur form."""
    a = query.operator
    core, basis, reverse = _schur_parts(forms[0])
    values, mapped = spectrum(a, kernels.diagonal(core), schur=True)
    if int(a.shape[0]):
        labels = cluster_labels(a.function, values)
        core, rotation, labels = reorder(core, labels)
        values, mapped = spectrum(a, kernels.diagonal(core), schur=True)
        atomic = atomic_blocks(a, core, values, mapped, labels)
        matrix = parlett(core, atomic, labels)
        matrix = guard(matrix, require(kernels.all(kernels.isfinite(matrix))))
        if reverse:
            rotation = kernels.flip(rotation, axis=0)
        basis = basis @ orthonormal(rotation)
    else:
        labels = kernels.arange(n=0)
        matrix = core
    hold("nodes", values)
    hold("values", mapped)
    hold("labels", labels)
    if isinstance(query, Trace):
        value = kernels.sum(mapped)
        if _domain(a.function) == "nonnegative" or (
            isinstance(a.function, _ScalarFunction) and a.function.taylor is None
        ):
            value = guard(value, *matrix.guards)
    elif isinstance(query, (Apply, QuadraticForm)):
        vector = _on_basis(basis.H, query.vector)
        image = matrix @ vector
        if isinstance(query, Apply):
            value = _on_basis(basis, image)
        else:
            value = kernels.sum(kernels.conj(vector) * image, axis=0)
    else:
        value = ask(diagonal(basis @ Triangular(matrix, lower=False) @ basis.H, query.offset))
    return function_result(query, value)
