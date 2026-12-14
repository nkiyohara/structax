"""Low-rank inverse complements and their derivatives."""

from dataclasses import replace

from ... import kernels
from ...algebra import TensorNetwork
from ...calculus import derivatives, tangents
from ...calculus import update_parts as updates
from ...calculus.lowrank import push_through_choices
from ...calculus.schur import without_properties as _without_properties
from ...checks import backward_error_metrics, column_norm, solve_tolerance
from ...errors import Unsupported
from ...fields import literal_one
from ...ir import ask, guard, measure, require
from ...ir.trace import current
from ...operators import Identity, Inverse, Product, Sum, Zero, identity, inv, multi_dot
from ...planner.internal_queries import ResidualAction
from ...properties import positive_semidefinite
from ...queries import Apply, DiagonalEntries, apply, norm, solve
from ...rules import forms
from ...rules.core import Pullback, derivative, properties_of, reduction, rewrite, tangent
from ...rules.forwarding import as_original

_COMPLEMENT = "Structax.AlgebraExtra.lowrank_inverse_complement"


def _unit_term(a, w):
    return literal_one(w) and isinstance(a, Identity)


def _lowrank_complement(a):
    if len(a.terms) != 2:
        return None
    for i, j in ((0, 1), (1, 0)):
        unit, inverse = a.terms[i], a.terms[j]
        weight = a.weights[j]
        if not (
            _unit_term(unit, a.weights[i])
            and type(weight) in (int, float, complex)
            and weight == -1
            and isinstance(inverse, Inverse)
            and isinstance(inverse.operand, Sum)
            and len(inverse.operand.terms) == 2
        ):
            continue
        core = inverse.operand
        for x, y in ((0, 1), (1, 0)):
            if not _unit_term(core.terms[x], core.weights[x]) or not literal_one(core.weights[y]):
                continue
            gram = core.terms[y]
            if isinstance(gram, Zero):
                return gram
            factor = forms.gram_factor(gram)
            if (
                factor is not None
                and int(factor.shape[1]) < int(factor.shape[0])
                and forms.gram_factor(_without_properties(gram)) is not None
            ):
                return factor
    return None


@rewrite(where=lambda a: _lowrank_complement(a) is not None, proof=_COMPLEMENT)
def lowrank_inverse_complement(a: Sum):
    """I − (I + V Vᴴ)⁻¹ = V (I + Vᴴ V)⁻¹ Vᴴ, using the smaller inverse."""
    v = _lowrank_complement(a)
    if isinstance(v, Zero):
        yield v
    else:
        yield v @ inv(identity(v.shape[1], dtype=v.dtype) + v.H @ v) @ v.H


def is_lowrank_complement(query):
    a = query.operator
    return query.method is None and isinstance(a, Sum) and _lowrank_complement(a) is not None


def _inner_inverse(a):
    return next(term for term in a.terms if isinstance(term, Inverse))


@tangent(
    Apply,
    specializes=tangents.apply_tangent,
    where=is_lowrank_complement,
    proof="Structax.AlgebraExtra.lowrank_complement_apply_differential",
)
def lowrank_complement_tangent(query: Apply, value, d):
    """d(C b) = C db + A⁻¹ dA A⁻¹ b, where C = I − A⁻¹."""
    a = _inner_inverse(query.operator)
    x = ask(apply(a, query.vector), per_column=True)
    change = d(lambda q: ask(apply(_inner_inverse(q.operator).operand, x), per_column=True))
    direct = ask(apply(query.operator, d(lambda q: q.vector)), per_column=True)
    return direct + ask(apply(a, change), per_column=True)


@derivative(
    Apply,
    specializes=derivatives.apply_pullback,
    where=is_lowrank_complement,
    proof="Structax.AlgebraExtra.lowrank_complement_apply_differential",
)
def lowrank_complement_pullback(query: Apply, value, cotangent):
    """Pair dA with the two inverse actions, using the complement for the RHS."""
    a = _inner_inverse(query.operator)
    x = ask(apply(a, query.vector), per_column=True)
    z = ask(apply(a.H, cotangent), per_column=True)
    adjoint = ask(apply(query.operator.H, cotangent), per_column=True)

    def scalar(operator):
        change = ask(apply(_inner_inverse(operator).operand, x), per_column=True)
        return kernels.real(kernels.sum(kernels.conj(z) * change))

    return Pullback({"vector": as_original(adjoint, query.vector.dtype)}, scalar)


@tangent(
    DiagonalEntries,
    specializes=tangents.diagonal_tangent,
    where=is_lowrank_complement,
    proof="Structax.AlgebraExtra.lowrank_complement_diagonal_differential",
)
def lowrank_complement_diagonal_tangent(query: DiagonalEntries, value, d):
    """The identity contributes zero to the diagonal tangent."""
    inverse = replace(query, operator=_inner_inverse(query.operator))
    return -tangents.diagonal_tangent.body(
        inverse, value, lambda f: d(lambda q: f(replace(q, operator=_inner_inverse(q.operator))))
    )


@derivative(
    DiagonalEntries,
    specializes=derivatives.diagonal_pullback,
    where=is_lowrank_complement,
    proof="Structax.AlgebraExtra.lowrank_complement_diagonal_differential",
)
def lowrank_complement_diagonal_pullback(query: DiagonalEntries, value, cotangent):
    """Send the negated diagonal cotangent to the inverse."""
    inverse = replace(query, operator=_inner_inverse(query.operator))
    rule = derivatives.diagonal_pullback.body(inverse, value, -cotangent)
    return Pullback({}, lambda a: rule.scalar(_inner_inverse(a)))


def _push_action(a, vector, choice):
    _, stop, base, basis, middle, right, weight = choice
    if stop < len(a.factors):
        vector = ask(apply(multi_dot(a.factors[stop:]), vector), per_column=True)
    small = updates.lowrank_core(base, basis, middle @ right, weight, a.dtype)
    coordinates = ask(solve(small, vector), per_column=True)
    value = ask(apply(inv(base) @ basis, coordinates), per_column=True)
    return value, vector, small


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, Sum),
    structured_rhs=True,
    proof="Structax.PushThrough.inverse_update",
)
def solve_projected_update(a: Inverse, vector):
    """Solve (A + U C Uᴴ) x = U b in the update range before expanding the RHS.

    The outer solve checks its residual against the original coefficient and
    tensor RHS. Only the candidate uses the smaller system.
    """
    modes = vector.tucker_modes if isinstance(vector, TensorNetwork) else None
    if modes is None:
        raise Unsupported("RHS needs one projected array")
    core, rows, columns = modes
    if len(rows) != 1 or columns not in ((), ((1, None),)) or core.conjugated:
        raise Unsupported("RHS needs independent columns and one row mode")
    ((axis, projection),) = rows
    if axis != 0 or projection is None:
        raise Unsupported("RHS needs a projection on its leading axis")
    factors = projection.factors if isinstance(projection, Product) else (projection,)
    product = Product((a, *factors))
    for _, choice in push_through_choices(product):
        if choice[0] == 0:
            return _push_action(product, core.value, choice)[0]
    raise Unsupported("RHS does not start with an update basis")


@reduction(
    Apply,
    batchable=True,
    choices=push_through_choices,
    proof="Structax.PushThrough.inverse_update",
)
def apply_push_through(a: Product, vector, *, choice):
    """(A + U C Uᴴ)⁻¹ U b = A⁻¹ U (I + C Uᴴ A⁻¹ U)⁻¹ b.

    Keep the range factor symbolic to avoid subtracting two large inverse
    actions. Check the resulting solution against the original updated matrix.
    """
    i, _, base, basis, middle, _, weight = choice
    value, vector, small = _push_action(a, vector, choice)
    if current().verify_residuals:
        coefficient = a.factors[i].operand
        rhs = ask(apply(basis, vector), per_column=True)
        restored = ask(ResidualAction(operator=coefficient, vector=value), per_column=True)
        bound = coefficient.norm_bounds().lower
        if (
            bound is None
            and isinstance(middle, Identity)
            and literal_one(weight)
            and len(base.terms) == 1
            and _unit_term(base.terms[0], base.weights[0])
        ):
            # I + U Uᴴ has the spectrum of the small core plus n − r unit eigenvalues.
            core_norm = ask(norm(small, "fro"))
            complement = kernels.constant(
                value=int(basis.shape[0] - basis.shape[1]) ** 0.5, dtype=core_norm.dtype
            )
            bound = (
                column_norm(kernels.concatenate((core_norm[None], complement[None])))
                / max(1, int(coefficient.shape[0])) ** 0.5
            )
        elif (
            isinstance(middle, Identity)
            and literal_one(weight)
            and len(base.terms) == 1
            and literal_one(base.weights[0])
            and positive_semidefinite in properties_of(base.terms[0])
        ):
            # For positive semidefinite A the largest eigenvalue cannot
            # decrease under the matched update A + U Uᴴ.
            base_lower = base.terms[0].norm_bounds().lower
            if base_lower is not None:
                bound = base_lower if bound is None else kernels.maximum(bound, base_lower)
        error, residual, rhs_norm = backward_error_metrics(restored, value, rhs, bound)
        measure("backward_error", error)
        measure("residual_norm", residual)
        measure("rhs_norm", rhs_norm)
        cutoff = solve_tolerance(coefficient.shape[0], value.dtype)
        value = guard(value, require(error <= cutoff, per_column=True))
    return ask(apply(multi_dot(a.factors[:i]), value), per_column=True) if i else value


rules = (
    solve_projected_update,
    apply_push_through,
    lowrank_inverse_complement,
    lowrank_complement_tangent,
    lowrank_complement_pullback,
    lowrank_complement_diagonal_tangent,
    lowrank_complement_diagonal_pullback,
)
