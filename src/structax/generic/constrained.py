"""Solves and determinants on the kernel of a linear constraint.

For Hermitian A and a constraint C of rank r, let the columns of Z be an orthonormal
basis of ker C and Q one of range(Cᴴ). Everything here is read from

    X = Z (Zᴴ A Z)⁻¹ Zᴴ,

the leading block of the inverse of [[A, Cᴴ], [C, 0]]. A may be singular. It only has
to be positive definite on ker C, which every direct rule verifies.

    projected   P A P + γ Q Qᴴ has the inverse X + γ⁻¹ Q Qᴴ for P = Z Zᴴ. Its
                eigenvalues decide whether A is positive definite on ker C.
    grounded    G = A + E Eᴴ is positive definite for r columns E that see the null
                space of A. Two r × r matrices then take E out again, exactly. G keeps
                the band, the sparsity pattern or the eigenvectors of A.

Neither one perturbs the answer: γ and E cancel in exact arithmetic
(`Structax.Constrained.shifted_inverse`, `Structax.Constrained.grounded_inverse`).
"""

from functools import reduce
from operator import matmul
from typing import Any, NamedTuple, cast

from .. import checks, kernels
from ..calculus.derivatives import has_nested_action, operator_variation, pair
from ..calculus.spectral import rank_mask, singular_parts
from ..calculus.structured import combine_terms, homogeneous_leaf_sum
from ..calculus.update_parts import lowrank_base, lowrank_choices
from ..ir import ask, guard, require, verify_promise
from ..ir.trace import current
from ..methods import CG, GMRES, MINRES, Method, iteration_tolerance
from ..operators import (
    Dense,
    Operator,
    Product,
    dense,
    diag,
    inv,
    null_space,
    pinv,
)
from ..operators.restricted import RestrictedInverse, RestrictedShift
from ..properties import (
    assume,
    hermitian,
    invertible,
    positive_definite,
    positive_semidefinite,
)
from ..queries import (
    Apply,
    ConstrainedSolve,
    RestrictedLogDet,
    Trace,
    apply,
    dense_entries,
    diagonal,
    logdet,
    solve,
    trace,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import (
    Pullback,
    derivative,
    fact,
    properties_of,
    reduction,
    tangent,
)
from ..rules.forwarding import as_original

Array = Any

_REFERENCE = "M. Benzi, G. H. Golub and J. Liesen, Acta Numerica 14 (2005), 1–137, §3"
_GMRF = "H. Rue and L. Held, Gaussian Markov Random Fields (2005), §2.3 and §3.2"


@fact(hermitian, when=hermitian, proof="Structax.Constrained.hermitian_restriction")
def hermitian_restriction(a: RestrictedInverse):
    """Z (Zᴴ A Z)⁻¹ Zᴴ is Hermitian when A is."""
    return (a.coefficient,)


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    proof="Structax.Constrained.semidefinite_restriction",
)
def semidefinite_restriction(a: RestrictedInverse):
    """Z (Zᴴ A Z)⁻¹ Zᴴ is positive semidefinite when A is."""
    return (a.coefficient,)


@fact(hermitian, when=hermitian, proof="Structax.Constrained.hermitian_shift")
def hermitian_restricted_shift(a: RestrictedShift):
    """P A P + γ (I − P) is Hermitian when A is."""
    return (a.coefficient,)


@fact(
    positive_definite,
    when=positive_semidefinite,
    proof="Structax.Constrained.definite_shift",
)
def definite_restricted_shift(a: RestrictedShift):
    """P A P + γ (I − P) is positive definite when A is positive semidefinite and the
    constraint removes its whole null space."""
    return (a.coefficient,)


def _act(a, x):
    return ask(apply(a, x), per_column=True)


def _projector(a):
    """The orthogonal projector onto the kernel of the constraint."""
    return null_space(a.constraints, rank=a.rank)


def _right_inverse(a):
    """C⁺, which maps compatible values to the shortest point of the constraint."""
    return pinv(a.constraints, rank=a.rank)


@reduction(Apply, batchable=True, proof="Structax.Constrained.shifted_inverse")
def apply_restricted_shift(a: RestrictedShift, vector):
    """Apply the projector on both sides of A, and the shift on what it removes."""
    inside = _act(_projector(a), vector)
    image = _act(_projector(a), _act(a.coefficient, inside))
    return as_original(
        image + a.shift() * (vector - inside), apply(a, vector).output_spec(frozenset())[1]
    )


def _coefficient_checks(a):
    """A stored coefficient has to be finite and Hermitian. The eigenvalues of P A P do
    not show a skew part, and a factorization reads one triangle."""
    if not isinstance(a.coefficient, Dense):
        return ()
    entries = a.coefficient.matrix
    finite = kernels.all(kernels.isfinite(entries))
    matches = kernels.where(finite, checks.hermitian(entries), True)
    return require(finite), verify_promise(hermitian, a.coefficient, matches)


def _positive(values, floor):
    """OK above the floor, VIOLATED below its negative, and UNRESOLVED between them."""
    finite = kernels.all(kernels.isfinite(values))
    return (
        require(kernels.all(values > floor)),
        require(kernels.where(finite, kernels.all(values >= -floor), True), Status.VIOLATED),
    )


def _shifted(a):
    return RestrictedShift(a.coefficient, a.constraints, a.rank)


def _shifted_form(a):
    return (factored_forms.FormRequest(_shifted(a), factored_forms.eigen),)


def _shifted_spectrum(a, form):
    """Eigenvectors and eigenvalues of P A P + γ Q Qᴴ, with the checks of A on ker C."""
    basis, spectrum = factored_forms.eigen.parts(form)
    values = kernels.real(ask(diagonal(spectrum)))
    floor = checks.pivot_tolerance(a.shape[0], values.dtype) * kernels.max(kernels.abs(values))
    statuses = *_positive(values, floor), *_coefficient_checks(a)
    return basis, guard(kernels.where(values > floor, values, 1), *statuses)


@reduction(
    Apply,
    when=hermitian,
    where=lambda a: a.free,
    forms=_shifted_form,
    proof="Structax.Constrained.shifted_inverse",
    reference=_REFERENCE,
)
def restricted_inverse_projected(a: RestrictedInverse, forms, vector):
    """X b = P (P A P + γ Q Qᴴ)⁻¹ P b."""
    basis, values = _shifted_spectrum(a, forms[0])
    coordinates = _act(basis.H, _act(_projector(a), vector))
    scaled = coordinates / (values if coordinates.ndim == 1 else values[:, None])
    return as_original(
        _act(_projector(a), _act(basis, scaled)), apply(a, vector).output_spec(frozenset())[1]
    )


@reduction(
    RestrictedLogDet,
    when=hermitian,
    where=lambda a: a.free,
    forms=_shifted_form,
    proof="Structax.Constrained.shifted_det",
    reference=_REFERENCE,
)
def restricted_logdet_projected(a: RestrictedInverse, forms):
    """log det(Zᴴ A Z) = Σ log λᵢ − r log γ over the eigenvalues of P A P + γ Q Qᴴ."""
    _, values = _shifted_spectrum(a, forms[0])
    # Dividing first keeps the two sums from cancelling at a large or small scale.
    shift = kernels.astype(
        _shifted(a).shift() * kernels.ones((), dtype=values.dtype), dtype=values.dtype
    )
    return kernels.sum(kernels.log(values / shift)) + a.free * kernels.log(shift)


def _restricted_factor(a):
    """The inverse X and the operator B of a product X B."""
    if not isinstance(a, Product) or not isinstance(a.factors[0], RestrictedInverse):
        return None
    return a.factors[0], reduce(matmul, a.factors[1:])


def _is_restricted_trace(a):
    parts = _restricted_factor(a)
    return parts is not None and bool(parts[0].free) and hermitian in properties_of(parts[0])


@reduction(
    Trace,
    where=_is_restricted_trace,
    forms=lambda a: _shifted_form(a.factors[0]),
    proof="Structax.Constrained.shifted_inverse",
)
def restricted_trace_projected(a: Product, forms):
    """tr(X B) = Σ (P vᵢ)ᴴ B (P vᵢ) / λᵢ for the eigenpairs of P A P + γ Q Qᴴ."""
    inverse, change = cast(tuple, _restricted_factor(a))
    basis, values = _shifted_spectrum(inverse, forms[0])
    inside = dense(ask(dense_entries(_projector(inverse) @ basis)))
    return kernels.sum(ask(diagonal(inside.H @ change @ inside)) / values)


def _row_space(a, form):
    """The n × r array Q, an orthonormal basis of range(Cᴴ), with the rank checks of C."""
    _, values, right = singular_parts(form)
    _, statuses = rank_mask(a.constraints, values, None, a.rank)
    order = kernels.flip(kernels.argsort(values))[: a.rank]
    columns = ask(dense_entries(right)).T
    q = kernels.gather(columns, order).T
    return guard(kernels.astype(q, dtype=working_precision(a)), *statuses)


class _Grounded(NamedTuple):
    """G = A + E Eᴴ and the two r × r matrices that remove E and impose the constraint.

    With T = G⁻¹ Q, S = Qᴴ T, Y = G⁻¹ E − T S⁻¹ Qᴴ G⁻¹ E and H = I − Eᴴ Y,

        X = G⁻¹ − T S⁻¹ Tᴴ + Y H⁻¹ Yᴴ,    det(Zᴴ A Z) = det G · det S · det H.

    H is positive definite exactly when A is positive definite on ker C
    (`Structax.Constrained.grounded_definite`).
    """

    ground: Operator
    row_space: Array
    solved: Array
    pivot: Operator
    correction: Array
    values: Array
    vectors: Array


def _ground(a, ground, anchors, q, scale):
    """Eliminate the r anchors E from G, then certify what is left of A on ker C."""
    r = a.rank
    both = ask(solve(ground, kernels.concatenate((q, anchors), axis=1)), per_column=True)
    solved, anchored = both[:, :r], both[:, r:]
    pivot = kernels.matmul(q.conj().T, solved)
    pivot = assume(dense((pivot + pivot.conj().T) / 2), positive_definite)
    correction = anchored - kernels.matmul(
        solved, ask(solve(pivot, kernels.matmul(q.conj().T, anchored)))
    )
    remainder = kernels.eye(n=r, dtype=q.dtype) - kernels.matmul(anchors.conj().T, correction)
    values, vectors = kernels.eigh((remainder + remainder.conj().T) / 2)
    # A backward error δ of G moves H by at most ‖Y‖² δ, and δ is about n ε ‖G‖.
    growth = scale * kernels.sum(kernels.sum_squares(correction))
    floor = checks.pivot_tolerance(a.shape[0], values.dtype) * (1 + growth)
    statuses = *_positive(values, floor), *_coefficient_checks(a)
    values = guard(kernels.where(values > floor, values, 1), *statuses)
    return _Grounded(ground, q, solved, pivot, correction, values, vectors)


def _independent_rows(y, count):
    """Greedy pivots: each is the longest row of y after removing the earlier ones."""
    rows = []
    for _ in range(count):
        lengths = kernels.sum_squares(y.T)
        index = kernels.argsort(lengths)[-1:]
        rows.append(index)
        row, length = kernels.gather(y, index), kernels.gather(lengths, index)
        along = kernels.matmul(y, row.conj().T) / kernels.where(length > 0, length, 1)
        y = y - kernels.matmul(along, row)
    return kernels.concatenate(tuple(rows))


def _anchorable(a):
    """A in a form whose sum with a few diagonal weights can be factorized.

    A narrow product such as Dᴴ W D would be read as an update of those weights, which
    are singular on their own. It is formed first, within the limits.
    """
    n = int(a.shape[0])
    anchored = a + diag(kernels.zeros((n,), dtype=working_precision(a)))
    if all(
        invertible in properties_of(lowrank_base(anchored, c)) for _, c in lowrank_choices(anchored)
    ):
        return a
    return dense(ask(dense_entries(a)))


def _ground_diagonal(a, q):
    """Anchor A at r coordinates, which keeps its band or sparsity pattern.

    One step of inverse iteration from range(Cᴴ) exposes the null space of A, since no
    null vector of A is orthogonal to range(Cᴴ) in a solvable problem. It only selects
    coordinates, so its small shift never enters a value.
    """
    coefficient = _anchorable(a.coefficient)
    n = int(a.shape[0])
    # The largest diagonal entry of a positive semidefinite A is within a factor n of ‖A‖.
    entries = kernels.abs(ask(diagonal(coefficient)))
    scale = kernels.max(entries)
    scale = kernels.where(scale > 0, scale, 1)
    nudge = scale * checks.midpoint_tolerance(entries.dtype, rule="frechet")
    ones = kernels.ones((n,), dtype=entries.dtype)
    near = assume(coefficient + diag(nudge * ones), positive_definite)
    index = _independent_rows(ask(solve(near, q)), a.rank)
    weights = kernels.scatter_add(scale * ones[: a.rank], index, n=n)
    ground = assume(coefficient + diag(weights), positive_definite)
    if homogeneous_leaf_sum(ground):
        # One band has a selected inverse, which the derivative of the determinant reads.
        ground = combine_terms.body(ground)
    eye = kernels.eye(n=a.rank, dtype=q.dtype)
    anchors = kernels.scatter_add(kernels.sqrt(scale) * eye, index, n=n)
    return _ground(a, ground, anchors, q, scale)


def _ground_spectrum(a, form, q):
    """Anchor A at the eigenvectors of its r smallest eigenvalues."""
    basis, spectrum = factored_forms.eigen.parts(form)
    values = kernels.real(ask(diagonal(spectrum)))
    scale = kernels.max(values)
    floor = checks.pivot_tolerance(a.shape[0], values.dtype) * kernels.abs(scale)
    finite = kernels.all(kernels.isfinite(values))
    negative = verify_promise(
        positive_semidefinite,
        a.coefficient,
        kernels.where(finite, kernels.all(values >= -floor), True),
    )
    scale = guard(kernels.where(scale > 0, scale, 1), negative)
    index = kernels.argsort(values)[: a.rank]
    n = int(a.shape[0])
    lifted = values + kernels.scatter_add(
        scale * kernels.ones((a.rank,), dtype=values.dtype), index, n=n
    )
    ground = assume(basis @ diag(lifted) @ basis.H, positive_definite)
    eye = kernels.eye(n=a.rank, dtype=q.dtype)
    anchors = _act(basis, kernels.scatter_add(kernels.sqrt(scale) * eye, index, n=n))
    return _ground(a, ground, anchors, q, scale)


def _constraint_form(a):
    return (factored_forms.FormRequest(a.constraints, factored_forms.isometric),)


def _spectral_forms(a):
    return (
        factored_forms.FormRequest(a.constraints, factored_forms.isometric),
        factored_forms.FormRequest(a.coefficient, factored_forms.eigen),
    )


def _grounded(a, forms):
    q = _row_space(a, forms[0])
    return _ground_spectrum(a, forms[1], q) if len(forms) == 2 else _ground_diagonal(a, q)


def _grounded_forms(a):
    """The two ways to anchor A: at coordinates or at eigenvectors."""
    yield _constraint_form(a)
    yield _spectral_forms(a)


@reduction(
    Apply,
    when=positive_semidefinite,
    where=lambda a: a.free,
    forms=_grounded_forms,
    proof="Structax.Constrained.grounded_inverse",
    reference=_GMRF,
)
def restricted_inverse_grounded(a: RestrictedInverse, forms, vector):
    """X b = (G⁻¹ − T S⁻¹ Tᴴ + Y H⁻¹ Yᴴ) b for the positive definite G = A + E Eᴴ."""
    parts = _grounded(a, forms)
    b = vector if vector.ndim == 2 else vector[:, None]
    q = parts.row_space

    def inside(x):
        return x - kernels.matmul(q, kernels.matmul(q.conj().T, x))

    def act(x):
        base = ask(solve(parts.ground, x), per_column=True)
        pivot = ask(solve(parts.pivot, kernels.matmul(q.conj().T, base)), per_column=True)
        base = base - kernels.matmul(parts.solved, pivot)
        small = kernels.matmul(parts.vectors.conj().T, kernels.matmul(parts.correction.conj().T, x))
        small = kernels.matmul(parts.vectors, small / parts.values[:, None])
        return inside(base + kernels.matmul(parts.correction, small))

    b = inside(b)
    x = act(b)
    # One refinement step removes the rounding that the anchors amplified.
    x = x + act(inside(b - _act(a.coefficient, x)))
    return as_original(
        x if vector.ndim == 2 else x[:, 0], apply(a, vector).output_spec(frozenset())[1]
    )


@reduction(
    RestrictedLogDet,
    when=positive_semidefinite,
    where=lambda a: a.free,
    forms=_grounded_forms,
    proof="Structax.Constrained.grounded_det",
    reference=_GMRF,
)
def restricted_logdet_grounded(a: RestrictedInverse, forms):
    """log det(Zᴴ A Z) = log det G + log det S + log det H, without forming Z."""
    parts = _grounded(a, forms)
    small = ask(logdet(parts.pivot)) + kernels.sum(kernels.log(parts.values))
    return ask(logdet(parts.ground)) + small


@reduction(
    Trace,
    where=lambda a: (
        _is_restricted_trace(a) and positive_semidefinite in properties_of(a.factors[0])
    ),
    forms=lambda a: _grounded_forms(a.factors[0]),
    proof="Structax.Constrained.grounded_trace",
    reference=_GMRF,
)
def restricted_trace_grounded(a: Product, forms):
    """tr(X B) = tr(G⁻¹ B) − tr(S⁻¹ Tᴴ B T) + tr(H⁻¹ Yᴴ B Y)."""
    inverse, change = cast(tuple, _restricted_factor(a))
    parts = _grounded(inverse, forms)
    r = inverse.rank
    frames = kernels.concatenate((parts.solved, parts.correction), axis=1)
    image = _act(change, frames)
    left = ask(solve(parts.pivot, parts.solved.conj().T))
    removed = kernels.sum(left * image[:, :r].T)
    rotated = kernels.matmul(parts.correction, parts.vectors)
    restored = kernels.sum(rotated.conj() * kernels.matmul(image[:, r:], parts.vectors), axis=0)
    restored = kernels.sum(restored / parts.values)
    return ask(trace(inv(parts.ground) @ change)) - removed + restored


@reduction(
    Apply,
    where=lambda a: not a.free,
    forms=_constraint_form,
    proof="Structax.Constrained.empty_kernel",
)
def restricted_inverse_empty(a: RestrictedInverse, forms, vector):
    """A constraint of rank n leaves no free direction, so X = 0."""
    shape, dtype = apply(a, vector).output_spec(frozenset())
    _, values, _ = singular_parts(forms[0])
    _, statuses = rank_mask(a.constraints, values, None, a.rank)
    return guard(kernels.zeros(shape, dtype=dtype), *statuses)


@reduction(
    RestrictedLogDet,
    where=lambda a: not a.free,
    forms=_constraint_form,
    proof="Structax.Constrained.empty_kernel",
)
def restricted_logdet_empty(a: RestrictedInverse, forms):
    """The determinant on a zero-dimensional kernel is an empty product."""
    _, values, _ = singular_parts(forms[0])
    _, statuses = rank_mask(a.constraints, values, None, a.rank)
    _, dtype = RestrictedLogDet(operator=a).output_spec(frozenset())
    return guard(kernels.zeros((), dtype=dtype), *statuses)


def _solve_free(a, b, method):
    """X b for b of any kind, by a direct rule or by the named iteration."""
    if method is None or not a.free:
        return _act(RestrictedInverse(a.coefficient, a.constraints, a.rank), b)
    x = ask(solve(_shifted(a), _act(_projector(a), b), method=method), per_column=True)
    return _act(_projector(a), x)


def _constrained_point(query):
    a, b, d = query.operator, query.vector, query.values
    if d is None:
        x, image = _solve_free(a, b, query.method), None
    else:
        offset = _act(_right_inverse(a), d)
        image = _act(a.coefficient, offset)
        x = offset + _solve_free(a, b - image, query.method)
    # The free part is orthogonal to range(Cᴴ) only up to its own rounding, which is large
    # when A is close to singular on ker C. The constraint is the exact part of the answer.
    defect = _act(a.constraints, x)
    x = x + _act(_right_inverse(a), -defect if d is None else d - defect)
    return guard(
        as_original(x, query.output_spec(frozenset())[1]), *_solution_checks(query, x, image)
    )


@reduction(
    ConstrainedSolve,
    when=hermitian,
    proof="Structax.Constrained.bordered_solution",
    reference=_REFERENCE,
)
def constrained_solution(query: ConstrainedSolve):
    """x = C⁺ d + X (b − A C⁺ d) is the only point with C x = d where A x − b is
    orthogonal to the kernel of C."""
    return _constrained_point(query)


@reduction(
    ConstrainedSolve,
    when=hermitian,
    where=lambda q: isinstance(q.method, (CG, MINRES, GMRES)),
    method=Method,
    proof="Structax.Constrained.bordered_solution",
    reference=_REFERENCE,
)
def iterative_constrained_solution(query: ConstrainedSolve):
    """Solve P A P y = P (b − A C⁺ d) with the named iteration, which only applies A."""
    return _constrained_point(query)


def _solution_checks(query, x, image):
    """Check both block rows of [[A, Cᴴ], [C, 0]] [x; λ] = [b; d] for each column.

    The first row holds for some λ exactly when b − A x has no component in ker C. The
    values d have to lie in range(C), which a redundant constraint does not imply.
    """
    a, b, d, method = query.operator, query.vector, query.values, query.method
    n, m = int(a.shape[0]), int(a.constraints.shape[0])
    defect = checks.relation_tolerance(max(n, m), x.dtype)
    statuses = []
    bound = a.constraints.norm_bounds().lower
    if d is not None:
        finite = kernels.all(kernels.isfinite(d), axis=0)
        error = checks.backward_error(_act(a.constraints, x), x, d, bound)
        redundant = m > a.rank
        statuses.append(require(finite, per_column=True))
        statuses.append(
            require(
                kernels.where(
                    finite & kernels.all(kernels.isfinite(x), axis=0), error <= defect, True
                ),
                Status.VIOLATED if redundant else Status.UNRESOLVED,
                per_column=True,
            )
        )
    if method is None and not current().verify_residuals:
        return statuses
    residual = _act(_projector(a), b - _act(a.coefficient, x))
    if method is None:
        error = checks.backward_error(b - residual, x, b, a.coefficient.norm_bounds().lower)
        accurate, failure = error <= checks.solve_tolerance(n, x.dtype), Status.UNRESOLVED
    else:
        # The iteration solves for b − A C⁺ d, so both terms set the scale.
        target, reached = b, b - residual
        if image is not None:
            target, reached = (kernels.concatenate((v, image)) for v in (target, reached))
        rtol = max(defect, iteration_tolerance(method, x.dtype))
        accurate = checks.within_tolerance(reached, target, rtol, method.atol)
        failure = Status.NOT_CONVERGED
    return [*statuses, require(accurate, failure, per_column=True)]


def _multiplier(a, b, x):
    """The shortest λ with A x + Cᴴ λ = b at the solution x."""
    return _act(_right_inverse(a).H, b - _act(a.coefficient, x))


@tangent(ConstrainedSolve, proof="Structax.Constrained.sensitivity", reference=_REFERENCE)
def constrained_solve_tangent(query: ConstrainedSolve, value, d, *, original):
    """Differentiate both block rows: A dx + Cᴴ dλ = db − dA x − dCᴴ λ and
    C dx = dd − dC x."""
    a = original.operator
    multiplier = _multiplier(a, query.vector, value)

    def force(q):
        varied = q.operator
        return (
            q.vector
            - operator_variation(a.coefficient, varied.coefficient, value)
            - operator_variation(a.constraints.H, varied.constraints.H, multiplier)
        )

    def constraint(q):
        change = -operator_variation(a.constraints, q.operator.constraints, value)
        return change if q.values is None else q.values + change

    offset = _act(_right_inverse(a), d(constraint))
    return offset + _solve_free(a, d(force) - _act(a.coefficient, offset), query.method)


@derivative(ConstrainedSolve, proof="Structax.Constrained.sensitivity", reference=_REFERENCE)
def constrained_solve_pullback(query: ConstrainedSolve, value, cotangent, *, original):
    """One adjoint solve of the same bordered system gives the cotangents b̄ = X x̄ and
    d̄ = C⁺ᴴ (x̄ − A b̄), which pair with the variations of the two block rows."""
    a = original.operator
    multiplier = _multiplier(a, query.vector, value)
    force = _solve_free(a, cotangent, query.method)
    constraint = _multiplier(a, cotangent, force)

    def scalar(varied):
        change = varied.constraints
        return -(
            pair(force, operator_variation(a.coefficient, varied.coefficient, value))
            + pair(operator_variation(a.constraints, change, force), multiplier)
            + pair(constraint, operator_variation(a.constraints, change, value))
        )

    arguments = {"vector": force}
    if query.values is not None:
        arguments["values"] = constraint
    return Pullback(arguments, scalar)


def _restricted_logdet_variation(a):
    """The map (dA, dC) ↦ Re tr(X dA) − 2 Re tr(dC X A C⁺) at constant rank of C."""
    n, m = int(a.shape[0]), int(a.constraints.shape[0])
    dtype = working_precision(a)
    inverse = RestrictedInverse(a.coefficient, a.constraints, a.rank)
    # X A C⁺ is the rate at which ker C turns into the directions that A couples to it.
    coupling = None
    if a.free:
        lifted = _act(_right_inverse(a), kernels.eye(n=m, dtype=dtype))
        coupling = _act(inverse, _act(a.coefficient, lifted))

    def coefficient_change(varied):
        if not has_nested_action(varied):
            return ask(trace(inverse @ varied))

        def entry(i):
            column = kernels.one_hot(i, n=n, dtype=dtype)
            image = operator_variation(a.coefficient, varied, column)
            return kernels.gather(_act(inverse, image), i)

        return kernels.sum(kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True))

    def variation(varied):
        if coupling is None:
            return kernels.zeros((), dtype=kernels.real(kernels.ones((), dtype=dtype)).dtype)
        turned = operator_variation(a.constraints, varied.constraints, coupling)
        change = coefficient_change(varied.coefficient) - 2 * kernels.sum(kernels.diagonal(turned))
        return kernels.real(change)

    return variation


@tangent(
    RestrictedLogDet, proof="Structax.Constrained.restricted_det_differential", reference=_GMRF
)
def restricted_logdet_tangent(query: RestrictedLogDet, value, d, *, original):
    """d log det(Zᴴ A Z) = Re tr(X dA) − 2 Re tr(dC X A C⁺), with the moving kernel of C
    in the second term."""
    variation = _restricted_logdet_variation(original.operator)
    return d(lambda q: variation(q.operator))


@derivative(
    RestrictedLogDet, proof="Structax.Constrained.restricted_det_differential", reference=_GMRF
)
def restricted_logdet_pullback(query: RestrictedLogDet, value, cotangent, *, original):
    """d log det(Zᴴ A Z) = Re tr(X dA) − 2 Re tr(dC X A C⁺), with the moving kernel of C
    in the second term."""
    variation = _restricted_logdet_variation(original.operator)
    return Pullback({}, lambda varied: cotangent * variation(varied))


rules = (
    hermitian_restriction,
    semidefinite_restriction,
    hermitian_restricted_shift,
    definite_restricted_shift,
    apply_restricted_shift,
    restricted_inverse_projected,
    restricted_inverse_grounded,
    restricted_inverse_empty,
    restricted_logdet_projected,
    restricted_logdet_grounded,
    restricted_logdet_empty,
    restricted_trace_projected,
    restricted_trace_grounded,
    constrained_solution,
    iterative_constrained_solution,
    constrained_solve_tangent,
    constrained_solve_pullback,
    restricted_logdet_tangent,
    restricted_logdet_pullback,
)
