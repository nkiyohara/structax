"""Queries delegated to equal operators in requested forms."""

from typing import Any

from .. import kernels
from ..calculus.cancellation import resolved_form
from ..calculus.closure_parts import Array
from ..calculus.schur_values import magnitude_order
from ..calculus.structured import homogeneous_leaf_sum
from ..errors import Unsupported
from ..ir import ask, guard
from ..operators import (
    AppliedFunction,
    Block,
    BlockDiagonal,
    Inverse,
    MappedDirectSum,
    Operator,
    Product,
    inv,
    inverse_operand,
)
from ..operators.capabilities import supports, wider_storage_dtype
from ..properties import hermitian, positive_definite
from ..queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Eigenvalues,
    LogAbsDet,
    LogDet,
    Query,
    SLogDet,
    diagonal,
    working_precision,
)
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import reduction
from ..rules.forwarding import as_original, forward_query
from .closure_det import guard_dense_logdet
from .closure_diag import _has_inverse


@reduction(
    DenseEntries,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    proof="Structax.Closure.matrix_from_dense",
)
def dense_entries_from_dense(a: Operator, forms: Any) -> Array:
    """A stored matrix gives all entries in its declared orientation."""
    (stored,) = forms
    return stored.in_orientation(stored.matrix)


def _coefficient(a):
    if isinstance(a, Inverse):
        return a.operand
    return inverse_operand(a) if isinstance(a, MappedDirectSum) else None


def _to_solve_with(a: Operator) -> Any:
    """A request for the operand of an inverse, or for `a` itself, in solvable form."""
    if isinstance(a, AppliedFunction):
        return (factored_forms.FormRequest(a, factored_forms.eigen),)
    coefficient = _coefficient(a)
    subject = a if coefficient is None else coefficient
    # A direct sum delegates these queries to its blocks. Factoring the whole sum
    # here multiplies independent per-block choices, including factors of inverses
    # that the block queries can answer directly through the original coefficients.
    if isinstance(a, BlockDiagonal):
        return ()
    options = (
        []
        if factored_forms.solvable.parts(subject) is not None
        else [(factored_forms.FormRequest(subject, factored_forms.solvable),)]
    )
    if isinstance(a, Inverse):
        options.append((factored_forms.FormRequest(subject, factored_forms.blockwise),))
    if homogeneous_leaf_sum(subject):
        options.append((factored_forms.FormRequest(subject, factored_forms.leaf),))
    return tuple(options)


def _wider_coefficient(query):
    if isinstance(query, Apply) and isinstance(query.operator, Inverse):
        a = query.operator.operand
        if supports(a, wider_storage_dtype):
            return wider_storage_dtype(a, working_precision(a, query.vector))
    return None


@reduction(
    Apply,
    batchable=True,
    where=lambda query: _wider_coefficient(query) is not None,
    proof="Structax.Closure.through_a_form",
)
def solve_in_working_precision(query: Apply) -> Array:
    """Request a separate form on widened storage before any entries are combined."""
    assert isinstance(query.operator, Inverse)
    a = query.operator.operand
    return forward_query(query, inv(a.astype(_wider_coefficient(query))))


@reduction(
    Query,
    batchable=True,
    where=lambda query: (
        (
            isinstance(query, (LogDet, SLogDet, LogAbsDet, DiagonalEntries))
            or isinstance(query, Apply)
            and (
                isinstance(query.operator, AppliedFunction)
                or _coefficient(query.operator) is not None
            )
        )
        # Keep the original grid for the logdet cancellation check.
        and not (
            isinstance(query, LogDet)
            and isinstance(query.operator, Block)
            and positive_definite in query.operator.properties
        )
        # Factoring the completed product hides the solve directions needed
        # to check its projected entries, including traces via the diagonal.
        and not (
            isinstance(query, DiagonalEntries)
            and isinstance(query.operator, Product)
            and _has_inverse(query.operator)
        )
        and _wider_coefficient(query) is None
        and bool(_to_solve_with(query.operator))
    ),
    forms=_to_solve_with,
    proof="Structax.Closure.through_a_form",
)
def through_a_form(query: Query, forms: Any) -> Any:
    """A query on A is the same query on any operator equal to A. For a product with an
    operator that has no action of its own (an inverse or a matrix function), a determinant
    or a diagonal, this asks for A in a form that can be solved with or that shows its
    spectrum, and answers on that. A real query answered through a complex form takes the real
    part, which is exact. A log determinant is answered on the form only by a rule that
    shows the form's definiteness."""
    (form,) = forms
    coefficient = _coefficient(query.operator)
    if isinstance(query.operator, AppliedFunction):
        return forward_query(query, form)
    value = forward_query(query, form if coefficient is None else inv(form))
    if isinstance(query, LogDet):
        value = guard_dense_logdet(query.operator, form, value)
    statuses = resolved_form(query.operator if coefficient is None else coefficient, form)
    if not statuses:
        return value
    return (
        tuple(guard(v, *statuses) for v in value)
        if isinstance(value, tuple)
        else guard(value, *statuses)
    )


@reduction(
    Eigenvalues,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.eigen),),
    proof="Structax.Spectral.eigvals_from_eigen",
)
def eigvals_from_eigen(a: Operator, forms: Any, k: int | None, which: str) -> Array:
    """The eigenvalues of A = X Λ X⁻¹ are the entries of Λ.
    A Hermitian spectrum is returned in ascending order, and its derivatives follow the same order.
    """
    if k is not None:
        raise Unsupported("a partial spectrum needs a named iterative method")
    parts = factored_forms.eigen.parts(forms[0])
    assert parts is not None
    _, middle = parts
    properties = core.properties_of(a)
    _, dtype = Eigenvalues(operator=a).output_spec(properties)
    values = as_original(ask(diagonal(middle)), dtype)
    return (
        kernels.sort(values)
        if hermitian in properties
        else kernels.gather(values, magnitude_order(values, "largest"))
    )


rules = (
    dense_entries_from_dense,
    solve_in_working_precision,
    through_a_form,
    eigvals_from_eigen,
)
