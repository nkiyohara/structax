"""Planning rules for LTI state-space operators."""

from dataclasses import replace

from ... import kernels as k
from ...ir import ask
from ...operators import (
    Array,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Toeplitz,
    diag,
    identity,
    inv,
)
from ...queries import (
    Apply,
    DiagonalEntries,
    LogAbsDet,
    Query,
    SLogDet,
    Trace,
    diagonal,
    logabsdet,
    slogdet,
)
from ...rules import forms
from ...rules.core import factorization, reduction
from ...rules.forwarding import as_original
from .algorithms import _constant_diagonal, _planned
from .operators import (
    _CONJUGATED,
    _TRANSPOSED,
    LTIStateSpace,
    _as_toeplitz,
    _dplr_indices,
    _impulse,
    _oriented_toeplitz,
    _scan_action,
    _spectral_column,
    _state_data,
)

_RECURRENCE = "Structax.LTI.recurrence_toeplitz"
_TRANSFER = "Structax.LTI.diagonal_transfer_fft"
_WOODBURY = "Structax.LTI.dplr_resolvent_woodbury"
_DIAGONAL = "Structax.LTI.diagonal_constant"
_TRACE = "Structax.LTI.trace_constant"
_DETERMINANT = "Structax.LTI.triangular_det"
_S4 = "A. Gu, K. Goel and C. Ré, ICLR 2022, §3.2, arXiv:2111.00396"


# The scan combines callback statuses across RHS columns for implicit transitions.
@reduction(Apply, batchable=False, where=lambda a: not a.truncated, proof=_RECURRENCE)
def apply_lti_scan(a: LTIStateSpace, vector: Array) -> Array:
    """Apply the finite state recurrence, reversing the time order for a transpose."""
    return _scan_action(a, vector, _planned)


@reduction(DiagonalEntries, where=lambda a: not a.truncated, proof=_DIAGONAL)
def diagonal_lti(a: LTIStateSpace, offset: int) -> Array:
    """A diagonal repeats one Markov parameter in the selected triangle."""
    if not offset:
        return k.broadcast_to(_constant_diagonal(a), shape=(a.length,))
    count = diagonal(a, offset).span()[2]
    lag = offset if a.orientation in _TRANSPOSED else -offset
    dtype = diagonal(a).output_spec(frozenset())[1]
    if not count or lag < 0:
        return k.zeros((count,), dtype=dtype, like=a.b)
    _, b, c, d = _state_data(replace(a, orientation="plain"), dtype)
    column = _impulse(replace(a, length=lag + 1), b, c, d, _planned)
    value = k.conj(column[-1]) if a.orientation in _CONJUGATED else column[-1]
    return k.broadcast_to(value, shape=(count,))


@reduction(Trace, where=lambda a: not a.truncated, proof=_TRACE)
def trace_lti(a: LTIStateSpace) -> Array:
    """The trace is the main diagonal entry times the sequence length."""
    if not a.length:
        return k.zeros((), dtype=diagonal(a).output_spec(frozenset())[1], like=a.b)
    return a.length * _constant_diagonal(a)


def _standard_inverse(a):
    return isinstance(a.operand, LTIStateSpace) and not a.operand.truncated


# The scan combines callback statuses across RHS columns for implicit transitions.
@reduction(
    Apply,
    batchable=False,
    where=_standard_inverse,
    proof="Structax.SemiseparableMIMO.inverse_recurrence",
)
def solve_lti_scan(a: Inverse, vector: Array) -> Array:
    """Solve the triangular recurrence by dividing by its constant pivot."""
    return _scan_action(a.operand, vector, _planned, inverse=True)


def _plain_form(a):
    if isinstance(a, Inverse):
        a = a.operand
    return (forms.FormRequest(replace(a, orientation="plain", properties=frozenset()), _toeplitz),)


_toeplitz = forms.FactoredForm(
    "causal Toeplitz", lambda a: (a,) if isinstance(a, Toeplitz) else None
)


def _inexact_lti(a):
    dtype = a.dtype
    return isinstance(dtype, str) or dtype.kind in "fc"


@factorization(
    _toeplitz,
    where=lambda a: _inexact_lti(a) and isinstance(a.transition, (Diagonal, Identity)),
    proof=_TRANSFER,
    reference=_S4,
)
def lti_diagonal_to_toeplitz(a: LTIStateSpace) -> Operator:
    """Evaluate the diagonal transfer function with Cauchy-like products and invert the DFT."""
    return _as_toeplitz(_spectral_column(a, _planned))


@factorization(
    _toeplitz,
    where=lambda a: _inexact_lti(a) and _dplr_indices(a.transition) is not None,
    proof=_WOODBURY,
    reference=_S4,
)
def lti_dplr_to_toeplitz(a: LTIStateSpace) -> Operator:
    """Evaluate the transfer function by diagonal elimination and invert the DFT."""
    return _as_toeplitz(_spectral_column(a, _planned))


@factorization(_toeplitz, where=lambda a: not a.truncated, proof=_RECURRENCE)
def lti_impulse_to_toeplitz(a: LTIStateSpace) -> Operator:
    """Evaluate the impulse response in one sweep to serve several right-hand sides."""
    dtype = diagonal(a).output_spec(frozenset())[1]
    _, b, c, d = _state_data(a, dtype)
    column = _impulse(a, b, c, d, _planned) if a.length else k.zeros((0,), dtype=dtype, like=b)
    return _as_toeplitz(column)


def _toeplitz_query(query):
    a = query.operator
    if isinstance(a, Inverse) and isinstance(query, Apply):
        a = a.operand
    return (
        isinstance(a, LTIStateSpace)
        and _inexact_lti(a)
        and isinstance(query, (Apply, DiagonalEntries, Trace, SLogDet, LogAbsDet))
    )


@reduction(Query, batchable=True, where=_toeplitz_query, forms=_plain_form, proof=_RECURRENCE)
def query_lti_toeplitz(query: Query, forms: tuple[Operator, ...]):
    """Use the same impulse response for a query in any time orientation."""
    a = query.operator
    coefficient = a.operand if isinstance(a, Inverse) else a
    form = _oriented_toeplitz(coefficient, forms[0])
    if not coefficient.length:
        form = identity(0, dtype=coefficient.dtype)
    if isinstance(query, (SLogDet, LogAbsDet)) and coefficient.length:
        form = diag(ask(diagonal(form)))
    operator = inv(form) if isinstance(a, Inverse) else form
    value = ask(replace(query, operator=operator), per_column=isinstance(query, Apply))
    description = query.output_spec(frozenset())
    if isinstance(value, tuple):
        return tuple(as_original(v, desc[1]) for v, desc in zip(value, description, strict=True))
    return as_original(value, description[1])


@reduction(SLogDet, where=lambda a: not a.truncated, proof=_DETERMINANT)
def slogdet_lti(a: LTIStateSpace) -> tuple[Array, Array]:
    """The determinant of a finite recurrence is the product of its constant pivots."""
    return ask(slogdet(diag(diagonal_lti.body(a, 0))))


@reduction(LogAbsDet, where=lambda a: not a.truncated, proof=_DETERMINANT)
def logabsdet_lti(a: LTIStateSpace) -> Array:
    """The log absolute determinant sums the logarithms of the constant pivots."""
    return ask(logabsdet(diag(diagonal_lti.body(a, 0))))


rules = (
    lti_diagonal_to_toeplitz,
    lti_dplr_to_toeplitz,
    lti_impulse_to_toeplitz,
    apply_lti_scan,
    solve_lti_scan,
    diagonal_lti,
    trace_lti,
    slogdet_lti,
    logabsdet_lti,
    query_lti_toeplitz,
)


@reduction(
    Apply,
    batchable=True,
    where=_standard_inverse,
    proof="Structax.SemiseparableMIMO.inverse_recurrence",
)
def solve_lti_parallel(a: Inverse, vector: Array) -> Array:
    """Represent the inverse transition explicitly and compose it in logarithmic depth."""
    return _scan_action(a.operand, vector, _planned, inverse=True, parallel_inverse=True)


rules += (solve_lti_parallel,)
