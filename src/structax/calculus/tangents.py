"""The tangent of each kind of query, in forward mode.

These are the derivatives of `derivatives.py` read the other way, one rule per kind of
query, and they cite the same theorems. A rule takes the tangents of the inputs through
`d`, the derivative of a small function of the varied query, and finishes with ordinary
queries on the operator at its current values, its factors held. So the tangent of a
solve is one more solve with the same factors, or with the same iteration, and no
factorization or loop is ever differentiated, except, as in reverse mode, the square
root a sample was drawn through. Inside `d`, the varied operator carries no promises,
so its adjoint is the true one even along a direction that breaks a promise.

Tangents are complex-linear where the quantity is holomorphic in its arrays, and real-
linear otherwise, as `jax.jvp` expects. A tangent is NaN where its answer's status is
not `OK`, as at equal eigenvalues.
"""

from dataclasses import replace
from typing import Any

from .. import kernels
from ..ir import ask, guard
from ..methods import CirculantEmbedding
from ..operators import AppliedFunction, Dense, Inverse, NullSpace, Product, Pseudoinverse, Sum
from ..properties import hermitian
from ..queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Eigenvalues,
    LeastSquares,
    LogAbsDet,
    LogDet,
    LogPDet,
    QuadraticForm,
    Sample,
    SingularValues,
    SLogDet,
    Trace,
)
from ..rules.core import properties_of, tangent
from . import differentials, spectral
from .derivatives import (
    SLQ_QUERIES,
    SLQ_VARIATION_PROOF,
    SLQ_VARIATION_REFERENCE,
    _is_nested_trace,
    bilinear_variation,
    defining_coefficient,
    diagonal_variation,
    fixed_key_slq,
    fixed_solve_operator,
    has_nested_action,
    jacobi_variation,
    log_pdet_variation,
    matrix_subquery,
    needs_composed_variation,
    operator_variation,
    sketch_pairs,
    slq_variation,
    trace_variation,
    uses_jacobi,
)
from .factorizations import matrix_orientation
from .named import (
    XTRACE_REFERENCE,
    coordinate_diagonal,
    diagonal_probe_samples,
    diagonal_xdiag,
    exchangeable_samples,
    sign_probes,
    trace_hutchpp,
    trace_xtrace,
)
from .named import operator_product as named_product

Array = Any
Differential = Any  # d(f): the derivative of f along the input tangents


@tangent(
    Apply,
    where=lambda query: not isinstance(query.operator, (AppliedFunction, NullSpace, Pseudoinverse)),
    proof="Structax.Derivatives.apply_variation",
)
def apply_tangent(query: Apply, value: Array, d: Differential, *, original=None) -> Array:
    """d(A b) = dA b + A db. For A = K⁻¹, dx = K₀⁻¹ (db − dK x), solved with K₀'s factors
    held, or by the query's method."""
    differentials.require_apply(query.operator)
    if isinstance(query.operator, Inverse):

        def rhs(q):
            return q.vector - operator_variation(query.operator.operand, q.operator.operand, value)

        residual = d(rhs)
        return ask(
            replace(
                query,
                operator=Inverse(
                    fixed_solve_operator(query.operator.operand, defining_coefficient(original))
                ),
                vector=residual,
            ),
            per_column=True,
        )

    def action(q):
        if not has_nested_action(q.operator):
            return ask(q, per_column=True)
        return _product(query.operator, q.vector) + operator_variation(
            query.operator, q.operator, query.vector
        )

    return d(action)


@tangent(QuadraticForm, proof="Structax.Derivatives.quad")
def quadratic_form_tangent(query: QuadraticForm, value: Array, d: Differential, *, held) -> Array:
    """d(bᴴ A b) = dbᴴ A b + bᴴ dA b + bᴴ A db. For A = K⁻¹, with x = K₀⁻¹ b and
    z = K₀⁻ᴴ b, dq = dbᴴ x − zᴴ dK x + zᴴ db."""
    a = query.operator
    differentials.require_apply(a)
    if not isinstance(a, Inverse) and not has_nested_action(a):
        return d(lambda q: ask(q, per_column=True))
    product = Apply(operator=a, vector=query.vector, method=query.method, key=query.key)
    x = held["product"] if "product" in held else ask(product, per_column=True)
    z = x if hermitian in properties_of(a) else ask(replace(product, operator=a.H), per_column=True)

    def form(q):
        if isinstance(a, Inverse):
            change = -operator_variation(a.operand, q.operator.operand, x)
            left = z
        else:
            change = operator_variation(a, q.operator, query.vector)
            left = query.vector
        return kernels.sum(
            kernels.conj(q.vector) * x + kernels.conj(z) * q.vector + kernels.conj(left) * change,
            axis=0,
        )

    return d(form)


@tangent(DenseEntries, via=matrix_subquery, proof="Structax.Derivatives.dense_entries")
def dense_entries_tangent(query: DenseEntries, value: Array, d: Differential, *, delegate) -> Array:
    """Take the directional derivative of every entry of the matrix."""
    a = query.operator
    if isinstance(a, Dense):
        return d(lambda q: q.operator.in_orientation(q.operator.matrix))

    def vary(f):
        return d(lambda q: f(matrix_subquery(q)))

    return matrix_orientation(a, delegate(matrix_orientation(a, value), vary))


@tangent(DiagonalEntries, proof="Structax.Derivatives.selected_entries")
def diagonal_tangent(query: DiagonalEntries, value: Array, d: Differential) -> Array:
    """Take the same diagonal of dA. For A = K⁻¹, dA = −K₀⁻¹ dK K₀⁻¹ with K₀'s factors held.
    A named estimator takes the same estimate on the probes it drew."""
    if query.offset and not int(value.shape[0]):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    return _trace_or_diagonal_tangent(query, d)


@tangent(
    Trace, where=lambda query: not _is_nested_trace(query), proof="Structax.Derivatives.trace_curve"
)
def trace_tangent(query: Trace, value: Array, d: Differential) -> Array:
    """d tr A = tr dA, with dA as for the diagonal. A named estimator takes the same
    estimate of tr dA, on the probes it drew."""
    return _trace_or_diagonal_tangent(query, d)


@tangent(Trace, where=_is_nested_trace, proof="Structax.Derivatives.trace_from_actions")
def nested_trace_tangent(query: Trace, value: Array, d: Differential) -> Array:
    """d tr A for an expression containing a nested inverse or matrix function."""
    differentials.require_apply(query.operator)
    return d(lambda q: trace_variation(query, q.operator))


def _trace_or_diagonal_tangent(query, d):
    differentials.require_apply(query.operator)
    if query.method is None and needs_composed_variation(query.operator):
        variation = diagonal_variation if isinstance(query, DiagonalEntries) else trace_variation
        return d(lambda q: variation(query, q.operator))
    fixed = differentials.inverse_probe_solutions(query)
    if fixed is None:
        return d(lambda q: differentials.trace_or_diagonal_variation(query, q.operator))
    probes, right = fixed
    change = d(lambda q: _product(q.operator.operand, right))
    image = ask(Apply(operator=query.operator, vector=change, method=query.method.inner_method))
    samples = (
        diagonal_probe_samples(query, probes, image)
        if isinstance(query, DiagonalEntries) and query.offset
        else kernels.conj(probes) * image
    )
    diagonal = -kernels.sum(samples / query.method.num_probes, axis=1)
    return kernels.sum(diagonal) if isinstance(query, Trace) else diagonal


def sketch_action_tangent(fixed, get_operator, d, vector, method):
    """Differentiate an action, applying fixed inverse operands outside `d`."""

    def action(operator, rhs):
        return named_product(operator, method)(rhs)

    if isinstance(fixed, Inverse):
        right = action(fixed, vector)
        change = sketch_action_tangent(
            fixed.operand,
            lambda q: get_operator(q).operand,
            d,
            right,
            method,
        )
        return -action(fixed, change)
    if isinstance(fixed, Product):
        rhs = vector
        change = kernels.zeros(vector.shape, dtype=vector.dtype, like=vector)
        for i in reversed(range(len(fixed.factors))):
            part = fixed.factors[i]
            term = sketch_action_tangent(
                part, lambda q, i=i: get_operator(q).factors[i], d, rhs, method
            )
            change = action(part, change) + term
            rhs = action(part, rhs)
        return change
    if isinstance(fixed, Sum):
        terms = []
        for i, (weight, part) in enumerate(zip(fixed.weights, fixed.terms, strict=True)):
            change = sketch_action_tangent(
                part, lambda q, i=i: get_operator(q).terms[i], d, vector, method
            )
            dw = d(lambda q, i=i: get_operator(q).weights[i])
            terms.append(weight * change + dw * action(part, vector))
        return sum(terms)
    return d(lambda q: operator_variation(fixed, get_operator(q), vector))


@tangent(
    Trace,
    producers=(trace_hutchpp, trace_xtrace),
    specializes=trace_tangent,
    proof="Structax.Derivatives.held_probe_contraction",
    reference=XTRACE_REFERENCE,
)
def sketch_trace_tangent(query: Trace, value: Array, d: Differential, *, held) -> Array:
    """Estimate tr dA on the same fixed sketch bases as the reverse mode."""

    if "basis" not in held:
        return kernels.sum(_complete_tangent(query, d))

    def contraction(seed):
        pairs = sketch_pairs(query, held, seed)
        return d(
            lambda q: sum(
                bilinear_variation(
                    query.operator,
                    q.operator,
                    left,
                    right,
                    lambda a, v: named_product(a, query.method)(v),
                )
                for left, right in pairs
            )
        )

    real = contraction(1)
    return real + 1j * contraction(1j) if value.dtype.kind == "c" else real


def _complete_tangent(query, d):
    return coordinate_diagonal(
        query.operator,
        lambda v: sketch_action_tangent(query.operator, lambda q: q.operator, d, v, query.method),
    )


@tangent(
    DiagonalEntries,
    producers=(diagonal_xdiag,),
    specializes=diagonal_tangent,
    proof="Structax.Derivatives.held_probe_contraction",
    reference=XTRACE_REFERENCE,
)
def sketch_diagonal_tangent(
    query: DiagonalEntries, value: Array, d: Differential, *, held
) -> Array:
    """Estimate diag dA with fixed leave-one-out projectors and inverse actions."""
    a, method = query.operator, query.method
    if "basis" not in held:
        return _complete_tangent(query, d)
    basis = held["basis"]
    count = int(basis.shape[1])
    probes = sign_probes(a, query.key, count)
    images = sketch_action_tangent(a, lambda q: q.operator, d, probes, method)
    adjoint = sketch_action_tangent(a.H, lambda q: q.operator.H, d, basis, method)
    samples = exchangeable_samples(
        probes, images, basis, held["leave_one_out"], adjoint, diagonal=True
    )
    return kernels.sum(samples / count, axis=-1)


@tangent(
    SLQ_QUERIES, where=fixed_key_slq, proof=SLQ_VARIATION_PROOF, reference=SLQ_VARIATION_REFERENCE
)
def slq_quadrature_tangent(query, value, d: Differential):
    """The variation of finite log quadrature pairs the fixed probe factors with dK."""
    variation = slq_variation(query)
    magnitude = d(lambda q: variation(q.operator))
    return (value[0] * 0, magnitude) if isinstance(query, SLogDet) else magnitude


@tangent(
    LogDet, where=uses_jacobi, proof="Structax.Derivatives.logdet", reference="Jacobi's formula"
)
def logdet_tangent(query: LogDet, value: Array, d: Differential, *, original=None) -> Array:
    """d log det K = tr(K₀⁻¹ dK), with K₀'s factors held."""
    return kernels.real(d(lambda q: jacobi_variation(query, q.operator, original)))


@tangent(
    LogAbsDet, where=uses_jacobi, proof="Structax.Derivatives.slogdet", reference="Jacobi's formula"
)
def logabsdet_tangent(query: LogAbsDet, value: Array, d: Differential, *, original=None) -> Array:
    """d log |det K| = Re tr(K₀⁻¹ dK)."""
    return kernels.real(d(lambda q: jacobi_variation(query, q.operator, original)))


@tangent(SLogDet, where=uses_jacobi, proof="Structax.Derivatives.slogdet")
def slogdet_tangent(
    query: SLogDet, value: Array, d: Differential, *, original=None
) -> tuple[Array, Array]:
    """With t = tr(K₀⁻¹ dK): d log |det K| = Re t, and the phase φ turns by i φ Im t."""
    variation = d(lambda q: jacobi_variation(query, q.operator, original))
    phase, _ = value
    turn = 1j * phase * kernels.imag(variation) if phase.dtype.kind == "c" else phase * 0
    return turn, kernels.real(variation)


@tangent(
    Sample,
    where=lambda query: query.method is None or isinstance(query.method, CirculantEmbedding),
    differentiates_forms=True,
    proof="Structax.Derivatives.sample",
)
def sample_tangent(query: Sample, value: Array, d: Differential) -> Array:
    """For x = S z, dx = dS z with z fixed by the key and S the factor the plan chose,
    recomputed from A, as for the derivative of a sample."""
    return d(lambda q: ask(q))


@tangent(LeastSquares, proof="Structax.Derivatives.lstsq")
def lstsq_tangent(query: LeastSquares, value: Array, d: Differential) -> Array:
    """For x = A⁺ b with r = b − A x: dx = A⁺ (db − dA x) + (Aᴴ A)⁺ dAᴴ r
    + (I − A⁺ A) dAᴴ A⁺ᴴ x (Golub and Pereyra), as least-squares queries with A held
    fixed. The formula requires full rank or an explicit constant rank. With `rtol`,
    the tangent is that of the truncated problem, and an answer
    whose kept and dropped singular values are not separated is `UNRESOLVED`."""
    differentials.require_apply(query.operator)
    if query.rtol is not None:
        return _truncated_lstsq(query, value, d)
    a = query.operator
    checks = differentials.least_squares_rank_checks(query)

    def fit(operator, rhs):
        return ask(replace(query, operator=operator, vector=rhs), per_column=True)

    residual = query.vector - _product(a, value)
    direct = fit(a, d(lambda q: q.vector - operator_variation(a, q.operator, value)))
    normal = fit(a, fit(a.H, d(lambda q: operator_variation(a.H, q.operator.H, residual))))
    dual = fit(a.H, value)
    change = d(lambda q: operator_variation(a.H, q.operator.H, dual))
    return guard(direct + normal + (change - fit(a, _product(a, change))), *checks)


@tangent(
    Apply,
    where=lambda query: isinstance(query.operator, Pseudoinverse),
    proof="Structax.Derivatives.lstsq",
    reference=differentials.PSEUDOINVERSE_DERIVATIVE,
)
def pseudoinverse_tangent(query: Apply, value: Array, d: Differential) -> Array:
    """Use the least-squares variation of A⁺ b at constant rank or a resolved cutoff."""
    a = query.operator
    if a.rtol is None:
        return d(lambda q: _product(a, q.vector) + operator_variation(a, q.operator, query.vector))
    fit = spectral.pseudoinverse_fit(a, query.vector)

    def varied_fit(f):
        return d(lambda q: f(spectral.pseudoinverse_fit(q.operator, q.vector)))

    return lstsq_tangent.body(fit, value, varied_fit)


@tangent(
    Apply,
    where=lambda query: isinstance(query.operator, NullSpace),
    proof="Structax.Derivatives.null_projector",
    reference=differentials.PSEUDOINVERSE_DERIVATIVE,
)
def null_space_tangent(query: Apply, value: Array, d: Differential) -> Array:
    """For Q = I − A⁺ A, d(Q b) = Q db − A⁺ dA (Q b) − Q dAᴴ (A⁺ᴴ b).

    With a cutoff, differentiate the truncated product A⁺ A instead.
    """
    a = query.operator
    if a.rtol is None:
        return d(lambda q: _product(a, q.vector) + operator_variation(a, q.operator, query.vector))
    differentials.require_apply(a.operand)
    fit = differentials.projection_fit(a, query.vector)

    def varied_fit(f):
        return d(lambda q: f(differentials.projection_fit(q.operator, q.vector)))

    return d(lambda q: q.vector) - _truncated_lstsq(fit, value, varied_fit)


def _product(operator, rhs):
    return ask(Apply(operator=operator, vector=rhs), per_column=True)


def _columns(array):
    return array[:, None] if array.ndim == 1 else array


def _truncated_lstsq(query, value, d):
    if query.rtol >= 1:
        return kernels.zeros(value.shape, dtype=value.dtype)
    left, sigma, right = spectral.singular_parts(query.operator)
    count = sigma.shape[0]
    if not int(count):
        return kernels.zeros(value.shape, dtype=value.dtype)
    keep, reciprocal, status = differentials.truncation(
        sigma, query.rtol, max(query.operator.shape, key=int)
    )
    b = _columns(query.vector)
    u = _product(left.H, b)
    left_null = b - _product(left, u)
    square = (reciprocal * reciprocal)[:, None]
    dual = _product(left, square * u)

    def solution(q):
        def row(index, s, active, h):
            direct, adjoint = differentials.truncated_coefficients(
                sigma, keep, reciprocal, s, active, h
            )
            column = differentials.projected_column(left, q.operator, right, index)
            adjoint_column = differentials.projected_column(right, q.operator.H, left, index)
            mixed = direct * kernels.conj(column) + adjoint * kernels.conj(adjoint_column)
            return kernels.sum(mixed[:, None] * u, axis=0)

        rotations = kernels.map(
            row, (kernels.arange(n=count), sigma, keep, reciprocal), count=count, column_loop=True
        )
        rhs = reciprocal[:, None] * _product(left.H, _columns(q.vector))
        null_change = _product(q.operator.H, dual)
        left_change = square * _product(right.H, _product(q.operator.H, left_null))
        coordinates = rhs + rotations + left_change - _product(right.H, null_change)
        return _product(right, coordinates) + null_change

    result = d(solution)
    return guard(result[:, 0] if value.ndim == 1 else result, status)


@tangent(
    SingularValues,
    where=differentials.spectral_value_derivative,
    proof="Structax.Derivatives.svals",
)
def svdvals_tangent(query: SingularValues, value: Array, d: Differential, *, held) -> Array:
    """dσᵢ = Re(uᵢᴴ dA vᵢ) with U and V held fixed. Equal singular values make the
    answer `UNRESOLVED`."""
    if held:
        return _ritz_tangent(query, held, d)
    left, sigma, right = spectral.singular_parts(query.operator)
    count = int(sigma.shape[0])
    if not count:
        return kernels.zeros(value.shape, dtype=value.dtype)
    order = kernels.flip(kernels.argsort(sigma))
    selected = min(count, int(value.shape[0]))
    inactive = kernels.arange(n=count) >= selected
    status = differentials.singular_value_separation(
        kernels.gather(sigma, order), inactive, max(query.operator.shape, key=int)
    )
    projected = d(lambda q: ask(DiagonalEntries(operator=left.H @ q.operator @ right)))
    changes = kernels.gather(kernels.real(projected), order[:selected])
    if selected < int(value.shape[0]):
        changes = kernels.pad(changes, after=int(value.shape[0]) - selected)
    return guard(changes, status)


@tangent(LogPDet, proof="Structax.PseudoDet.log_pdet_differential")
def log_pdet_tangent(query: LogPDet, value: Array, d: Differential) -> Array:
    """d log pdet(B Bᴴ) = 2 Re tr(B⁺ dB) at constant rank, with the factors of B held."""
    variation = log_pdet_variation(query)
    return d(lambda q: variation(q.operator))


@tangent(
    Eigenvalues,
    proof="Structax.Derivatives.eigvals",
    reference="T. Kato, Perturbation Theory for Linear Operators",
)
def eigvals_tangent(query: Eigenvalues, value: Array, d: Differential, *, held, original) -> Array:
    """dλᵢ = (X⁻¹ dA X)ᵢᵢ for A = X Λ X⁻¹ with X held fixed. Equal eigenvalues and
    magnitude ties affecting the output order make the derivative `UNRESOLVED`."""
    if held:
        return _ritz_tangent(query, held, d)
    variation, checks = differentials.eigenvalue_variation(
        query.operator, value, query.k, query.which, original=original.operator
    )
    return guard(d(lambda q: variation(q.operator)), *checks)


def _ritz_tangent(query, held, d):
    left, right, status = differentials.ritz_directions(query, held)

    def values(q):
        return kernels.real(kernels.sum(kernels.conj(left) * _product(q.operator, right), axis=0))

    return guard(d(values), status)


rules = (
    apply_tangent,
    quadratic_form_tangent,
    diagonal_tangent,
    dense_entries_tangent,
    trace_tangent,
    sketch_trace_tangent,
    sketch_diagonal_tangent,
    nested_trace_tangent,
    logdet_tangent,
    logabsdet_tangent,
    slogdet_tangent,
    slq_quadrature_tangent,
    sample_tangent,
    lstsq_tangent,
    pseudoinverse_tangent,
    null_space_tangent,
    log_pdet_tangent,
    svdvals_tangent,
    eigvals_tangent,
)
