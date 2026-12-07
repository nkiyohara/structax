"""Unitary reductions and Sylvester solves on two Kronecker axes."""

from dataclasses import replace
from typing import Any

import numpy as np

from .. import kernels
from ..backends import working_dtype
from ..checks import tolerance
from ..errors import Unsupported
from ..fields import literal_one, map_nodes
from ..ir import check, guard
from ..operators import (
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Sum,
    Triangular,
    dense,
    kron,
    operators_in,
    orthonormal,
    triangular,
)
from ..properties import hermitian
from ..queries import Apply, Eigvals
from . import shapes
from .closure import as_original
from .core import factorization, properties_of, reduction
from .schur_values import magnitude_order, schur_eigenvalues

Array = Any


def _square(a):
    return a.shape[0] == a.shape[1]


def _without_properties(a):
    """Read the actual stored orientations without using a symmetry promise."""
    if any(part.properties for part in operators_in(a)):
        return map_nodes(
            a,
            lambda part: (
                replace(part, properties=frozenset()) if isinstance(part, Operator) else part
            ),
        )
    return a


def _stored(a):
    return (shapes.Request(a, shapes.dense),)


@factorization(
    shapes.schur,
    where=_square,
    forms=_stored,
    proof="Structax.Schur.schur",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §§7.4–7.5",
)
def schur_factorization(a: Operator, forms: Any) -> Operator:
    """A = Q T Qᴴ by Schur decomposition, with Q unitary."""
    (matrix,) = forms
    core, basis, status = kernels.schur(matrix.matrix)
    q = orthonormal(guard(basis, status))
    core = guard(core, status)
    t = (
        triangular(core, lower=False)
        if core.dtype.kind == "c"
        else dense(core, shapes.schur_blocks)
    )
    return matrix.in_orientation(q @ t @ q.H)


@reduction(
    Eigvals,
    where=_square,
    forms=lambda a: (shapes.Request(a, shapes.schur),),
    proof="Structax.SoundnessExtra.eigvals_from_schur",
)
def eigvals_from_schur(a: Operator, forms: Any, k: int | None, which: str) -> Array:
    """Read the complex Schur pivots, ordered by magnitude with deterministic ties."""
    if hermitian in properties_of(a):
        raise Unsupported("Hermitian eigenvalues use an orthonormal eigen form")
    _, core = shapes.schur.parts(forms[0])
    entries, _ = _upper_core(core)
    values = schur_eigenvalues(entries)
    order = magnitude_order(values, "largest" if k is None else which)[:k]
    return kernels.gather(values, order)


@factorization(
    shapes.hessenberg,
    where=_square,
    forms=_stored,
    proof="Structax.Schur.hessenberg",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §7.4",
)
def hessenberg_factorization(a: Operator, forms: Any) -> Operator:
    """A = Q H Qᴴ by Householder reduction, with Q unitary."""
    (matrix,) = forms
    core, basis, status = kernels.hessenberg(matrix.matrix)
    q = orthonormal(guard(basis, status))
    return matrix.in_orientation(q @ dense(guard(core, status), shapes.hessenberg_band) @ q.H)


def schur_axes(a):
    """The axes and weights of w₁ (A ⊗ I) + w₂ (I ⊗ B)."""
    coefficient = a.operand
    if not isinstance(coefficient, Sum) or len(coefficient.terms) != 2:
        return None
    terms = coefficient.terms
    if not all(isinstance(t, Kronecker) and len(t.factors) == 2 for t in terms):
        return None
    for i, j in ((0, 1), (1, 0)):
        left, inner_identity = terms[i].factors
        outer_identity, right = terms[j].factors
        if (
            isinstance(inner_identity, Identity)
            and isinstance(outer_identity, Identity)
            and _square(left)
            and _square(right)
            and left.shape[0] == outer_identity.shape[0]
            and right.shape[0] == inner_identity.shape[0]
        ):
            return (left, right), (coefficient.weights[i], coefficient.weights[j])
    return None


def _is_sylvester(a):
    return schur_axes(a) is not None


def _schur_forms(a):
    axes, _ = schur_axes(a)
    return tuple(shapes.Request(axis, shapes.schur) for axis in axes)


def _hessenberg_schur_forms(a):
    axes, _ = schur_axes(a)
    for kinds in ((shapes.hessenberg, shapes.schur), (shapes.schur, shapes.hessenberg)):
        yield tuple(shapes.Request(axis, form) for axis, form in zip(axes, kinds, strict=True))


def _upper_core(core):
    transposed = core.orientation in ("transpose", "adjoint")
    if isinstance(core, Triangular):
        entries = core.entries()
        lower = transposed != core.lower
    else:
        entries = core.oriented(core.matrix)
        lower = transposed
    return (kernels.flip(entries, axis=(0, 1)) if lower else entries), lower


def _solve(a, forms, vector, requests):
    _, weights = schur_axes(a)
    (qa, left), (qb, right) = (
        request.shape.parts(form) for request, form in zip(requests, forms, strict=True)
    )
    grid = (qa.shape[0], qb.shape[0], *vector.shape[1:])
    factor_roundoff = max(
        (
            float(np.finfo(q.dtype).eps)
            for q in (qa, qb)
            if not isinstance(q, Identity) and q.dtype.kind in "fc"
        ),
        default=0.0,
    )
    swap = requests[1].shape == shapes.hessenberg
    if swap:
        left, right = right, left
        weights = weights[::-1]

    left_entries, reverse_rows = _upper_core(left)
    right_entries, reverse_columns = _upper_core(right.T)
    flips = tuple(i for i, flip in enumerate((reverse_rows, reverse_columns)) if flip)
    first, second = left_entries * weights[0], right_entries * weights[1]
    basis = kron(qa, qb)

    def solve(rhs):
        rhs = kernels.reshape(basis.H.matvec(rhs), shape=grid)
        if swap:
            rhs = kernels.moveaxis(rhs, source=0, destination=1)
        if flips:
            rhs = kernels.flip(rhs, axis=flips)
        solution, status = kernels.sylvester_triangular(
            first,
            second,
            rhs,
            left_triangular=isinstance(left, Triangular),
            factor_roundoff=factor_roundoff,
        )
        if flips:
            solution = kernels.flip(solution, axis=flips)
        if swap:
            solution = kernels.moveaxis(solution, source=0, destination=1)
        return guard(basis.matvec(kernels.reshape(solution, shape=vector.shape)), status)

    result = solve(vector)
    if factor_roundoff > np.finfo(result.dtype).eps:
        # One correction in the answer's precision reuses the lower-precision factors.
        result += solve(vector - a.operand.matvec(result))
    return result


@reduction(
    Apply,
    where=_is_sylvester,
    forms=_schur_forms,
    proof="Structax.Schur.solve_sylvester_schur",
    reference="R. H. Bartels and G. W. Stewart, Communications of the ACM 15 (1972), "
    "820–826, doi:10.1145/361573.361582",
)
def solve_sylvester_schur(a: Inverse, forms: Any, vector: Array, *, requests: Any) -> Array:
    """Bartels–Stewart on the Schur forms of both axes of a Kronecker sum."""
    return _solve(a, forms, vector, requests)


@reduction(
    Apply,
    where=_is_sylvester,
    forms=_hessenberg_schur_forms,
    proof="Structax.Schur.solve_sylvester_hessenberg_schur",
    reference="G. H. Golub, S. Nash and C. Van Loan, IEEE Transactions on Automatic "
    "Control 24 (1979), 909–913, doi:10.1109/TAC.1979.1102170",
)
def solve_sylvester_hessenberg_schur(
    a: Inverse, forms: Any, vector: Array, *, requests: Any
) -> Array:
    """Hessenberg–Schur on either choice of Hessenberg axis of a Kronecker sum."""
    return _solve(a, forms, vector, requests)


def _stein_axis(coefficient):
    if not isinstance(coefficient, Sum) or len(coefficient.terms) != 2:
        return None
    for i, j in ((0, 1), (1, 0)):
        unit, grid = coefficient.terms[i], coefficient.terms[j]
        if not (
            isinstance(unit, Identity)
            and literal_one(coefficient.weights[i])
            and type(coefficient.weights[j]) in (int, float, complex)
            and coefficient.weights[j] == -1
            and isinstance(grid, Kronecker)
            and len(grid.factors) == 2
        ):
            continue
        axis, conjugate = grid.factors
        if (
            _square(axis)
            and int(axis.shape[0])
            and shapes.adjoint_update_bases(
                _without_properties(axis).T, _without_properties(conjugate)
            )
        ):
            return axis
    return None


def _triangular_schur_parts(a):
    parts = shapes.schur.parts(a)
    return parts if parts is not None and isinstance(parts[1], Triangular) else None


_triangular_schur = shapes.Shape(
    "triangular Schur", _triangular_schur_parts, part_names=("basis", "Schur core")
)


@factorization(
    _triangular_schur,
    where=_square,
    forms=_stored,
    proof="Structax.Schur.schur",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §§7.4–7.5",
)
def triangular_schur(a: Operator, forms: Any) -> Operator:
    """Use complex Schur so real conjugate eigenvalue pairs have scalar pivots."""
    (matrix,) = forms
    entries = kernels.astype(matrix.matrix, dtype=working_dtype(matrix.dtype, "complex"))
    core, basis, status = kernels.schur(entries)
    q = orthonormal(guard(basis, status))
    return matrix.in_orientation(q @ triangular(guard(core, status), lower=False) @ q.H)


def _stein_form_parts(coefficient):
    axis = _stein_axis(coefficient)
    return (axis,) if axis is not None and _triangular_schur.parts(axis) is not None else None


_stein_form = shapes.Shape("Stein in Schur coordinates", _stein_form_parts, part_names=("axis",))


@factorization(
    _stein_form,
    where=lambda a: _stein_axis(a) is not None,
    forms=lambda a: (shapes.Request(_stein_axis(a), _triangular_schur),),
    proof="Structax.Schur.stein_coefficient_schur",
)
def stein_schur_form(a: Sum, forms: Any) -> Operator:
    """Keep both Kronecker factors in the same Schur basis for further solves."""
    (axis,) = forms
    grid = kron(axis, axis.H.T)
    parts = tuple(grid if isinstance(part, Kronecker) else part for part in a.terms)
    return Sum(a.weights, parts)


def _stein_columns(t, rhs):
    """Solve Y - T Y Tᴴ = C in reverse column order."""
    n = t.shape[0]
    one = kernels.eye(n=n, dtype=t.dtype)
    nodes = kernels.diagonal(t)
    products = nodes[:, None] * kernels.conj(nodes)[None, :]
    eps = max(tolerance(n, t.dtype), tolerance(n, rhs.dtype))
    separate = kernels.all(
        kernels.isfinite(products)
        & (kernels.abs(1 - products) > eps * kernels.maximum(1, kernels.abs(products)))
    )
    solution = image = kernels.zeros(rhs.shape, dtype=rhs.dtype, like=rhs)
    columns = kernels.arange(n=n)
    for j in range(int(n) - 1, -1, -1):
        weights = kernels.reshape(kernels.conj(t[j, :]), shape=(n, *((1,) * (rhs.ndim - 2))))
        residual = rhs[:, j] + kernels.sum(image * weights, axis=1)
        shifted = guard(one - kernels.conj(nodes[j]) * t, check(separate))
        column = kernels.solve_triangular(shifted, residual, lower=False)
        position = kernels.reshape(kernels.eq(columns, j), shape=weights.shape)
        solution += kernels.where(position, column[:, None], 0)
        image += kernels.where(position, (t @ column)[:, None], 0)
    finite = kernels.all(kernels.isfinite(solution), axis=(0, 1))
    return guard(solution, check(separate & finite, per_column=rhs.ndim == 3))


@reduction(
    Apply,
    where=lambda a: _stein_axis(a.operand) is not None,
    forms=lambda a: (shapes.Request(a.operand, _stein_form),),
    proof="Structax.Schur.solve_stein_schur",
    reference="G. Kitagawa, International Journal of Control 25 (1977), "
    "doi:10.1080/00207177708922266",
)
def solve_stein_schur(a: Inverse, forms: Any, vector: Array) -> Array:
    """Reduce the row-major Stein equation to one Schur basis."""
    (axis,) = _stein_form.parts(forms[0])
    q, core = _triangular_schur.parts(axis)
    t, reverse = _upper_core(core)
    basis = kron(q, q.H.T)
    grid = (*core.shape, *vector.shape[1:])
    dtype = working_dtype(a.dtype, vector.dtype)

    def solve(rhs):
        reduced = kernels.reshape(basis.H.matvec(rhs), shape=grid)
        if reverse:
            reduced = kernels.flip(reduced, axis=(0, 1))
        solution = _stein_columns(t, reduced)
        if reverse:
            solution = kernels.flip(solution, axis=(0, 1))
        result = basis.matvec(kernels.reshape(solution, shape=vector.shape))
        return as_original(result, dtype)

    result = solve(vector)
    if np.finfo(t.dtype).eps > np.finfo(dtype).eps:
        result += solve(vector - a.operand.matvec(result))
    return result


rules = (
    eigvals_from_schur,
    schur_factorization,
    hessenberg_factorization,
    solve_sylvester_schur,
    solve_sylvester_hessenberg_schur,
    triangular_schur,
    stein_schur_form,
    solve_stein_schur,
)


# Temporary alias until Batch B2 updates remaining structure callers
_axes = schur_axes
