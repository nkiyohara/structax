"""Kronecker-sum exponentials and their derivatives."""

from dataclasses import replace

from .. import kernels
from ..calculus.kronecker import kron_axes
from ..calculus.schur import triangular_schur as _triangular_schur
from ..calculus.schur import upper_core as _upper_core
from ..fields import literal_one
from ..ir import guard, hold, require
from ..kernels.kron_multi import kron_axis_exponential
from ..operators import AppliedFunction, Inverse, Kronecker, MatrixFunction, Sum, dense, kron
from ..planner.internal_queries import ResidualAction
from ..queries import Apply, DiagonalEntries, Query, Trace, apply, working_precision
from ..rules import forms as factored_forms
from ..rules.core import Pullback, derivative, reduction, tangent
from ..rules.forwarding import as_original, forward_query
from .matrix_functions import matrix_function_pullback, matrix_function_tangent
from .matrix_functions import rules as matrix_function_rules

_EXP = "Structax.KronMulti.exponential"


def _independent_exponential(a):
    axes = (
        kron_axes(a.operand)
        if isinstance(a, AppliedFunction) and a.function.name == "expm"
        else None
    )
    return axes is not None and not axes[3]


def _exponential_axis_forms(a):
    if isinstance(a, Inverse):
        a = a.operand
    axes, _, _, _ = kron_axes(a.operand)
    return tuple(factored_forms.FormRequest(axis, _triangular_schur) for axis in axes)


def _weighted_axis(axis, weight):
    return axis if literal_one(weight) else Sum((weight,), (axis,))


def _axis_exp(axis, weight, form, name):
    from .matrix_functions.schur_parlett import (
        atomic_blocks,
        cluster_labels,
        parlett,
        reorder,
        spectrum,
    )

    basis, core = _triangular_schur.parts(form)
    f = MatrixFunction("expm")(_weighted_axis(axis, weight))
    t, reverse = _upper_core(core)
    t = weight * t
    labels = cluster_labels(f.function, kernels.diagonal(t))
    t, rotation, labels = reorder(t, labels)
    nodes, values = spectrum(f, kernels.diagonal(t), schur=True)
    hold(f"{name}_nodes", nodes)
    hold(f"{name}_values", values)
    hold(f"{name}_labels", labels)
    matrix = parlett(t, atomic_blocks(f, t, nodes, values, labels), labels)
    if reverse:
        rotation = kernels.flip(rotation, axis=0)
    q = basis.matvec(rotation)
    entries = as_original(q @ matrix @ kernels.conj(q).T, working_precision(f))
    return dense(
        hold(f"{name}_factor", guard(entries, require(kernels.all(kernels.isfinite(entries)))))
    )


@reduction(
    Apply,
    batchable=True,
    where=_independent_exponential,
    forms=_exponential_axis_forms,
    proof=_EXP,
    reference="M. Caliari et al., A μ-mode integrator for solving evolution equations "
    "in Kronecker form, arXiv:2103.01691",
)
def exponential_kronecker_sum(a: AppliedFunction, forms, vector):
    """The exponential of independent Kronecker-axis terms factors across the axes."""
    from .matrix_functions.schur_parlett import function_result

    axes, weights, shift, _ = kron_axes(a.operand)
    factors = tuple(
        _axis_exp(axis, weight, form, f"axis_{j}")
        for j, (axis, weight, form) in enumerate(zip(axes, weights, forms, strict=True))
    )
    scale = hold(
        "shift_scale", kernels.exp(shift + kernels.constant(value=0, dtype=working_precision(a)))
    )
    return function_result(apply(a, vector), scale * kron(*factors).matvec(vector))


def _exponential_linearization(a, held):
    from .matrix_functions.schur_parlett import hermite, polynomial_action

    axes, _, _, _ = kron_axes(a.operand)
    polynomials = tuple(
        hermite(a, held[f"axis_{j}_nodes"], held[f"axis_{j}_values"], held[f"axis_{j}_labels"])
        for j in range(len(axes))
    )
    fixed = tuple(dense(held[f"axis_{j}_factor"]) for j in range(len(axes)))
    scale = held["shift_scale"]
    whole = kron(*fixed) * scale

    def linear(operator, b):
        axes, weights, shift, _ = kron_axes(operator.operand)
        value = shift * whole.matvec(b)
        for j, (axis, weight) in enumerate(zip(axes, weights, strict=True)):
            variable = _weighted_axis(axis, weight)
            factors = (*fixed[:j], variable, *fixed[j + 1 :])
            value = value + scale * Kronecker(factors).action(
                b,
                lambda part, x: (
                    polynomial_action(variable, x, *polynomials[j])
                    if part is variable
                    else part.matvec(x)
                ),
            )
        return value

    return whole, linear


def _exponential_query(query):
    a = query.operator
    if isinstance(a, Inverse):
        return isinstance(query, Apply) and _independent_exponential(a.operand)
    return isinstance(query, (DiagonalEntries, Trace)) and _independent_exponential(a)


@reduction(
    Query,
    where=_exponential_query,
    forms=_exponential_axis_forms,
    proof=_EXP,
)
def query_exponential_kron_multi(query: Query, forms):
    """Read tensor exponential entries or solve using the negative exponent."""
    inverse = isinstance(query.operator, Inverse)
    a = query.operator.operand if inverse else query.operator
    axes, weights, shift, _ = kron_axes(a.operand)
    sign = -1 if inverse else 1
    factors = tuple(
        _axis_exp(axis, sign * weight, form, f"axis_{j}")
        for j, (axis, weight, form) in enumerate(zip(axes, weights, forms, strict=True))
    )
    scale = hold(
        "shift_scale",
        kernels.exp(sign * shift + kernels.constant(value=0, dtype=working_precision(a))),
    )
    return forward_query(query, kron(*factors) * scale)


@reduction(
    ResidualAction,
    batchable=True,
    where=_independent_exponential,
    forms=lambda a: tuple(
        factored_forms.FormRequest(axis, factored_forms.dense) for axis in kron_axes(a.operand)[0]
    ),
    proof=_EXP,
)
def exponential_kron_residual(a: AppliedFunction, forms, vector):
    """Check the original axis exponentials independently of the saved Schur forms."""
    _, weights, shift, _ = kron_axes(a.operand)
    factors = tuple(
        dense(
            kron_axis_exponential(
                kernels.astype(
                    weight * form.in_orientation(form.matrix), dtype=working_precision(a, vector)
                )
            )
        )
        for weight, form in zip(weights, forms, strict=True)
    )
    shift = shift + kernels.constant(value=0, dtype=working_precision(a, vector))
    return kernels.exp(shift) * kron(*factors).matvec(vector)


@tangent(
    Apply,
    specializes=matrix_function_tangent,
    producers=(exponential_kronecker_sum,),
    proof=_EXP + "_apply_differential",
)
def kronecker_exponential_tangent(query: Apply, value, d, *, held):
    """Differentiate each exponential on its own axis and apply the product rule."""
    fixed, linear = _exponential_linearization(query.operator, held)
    return d(
        lambda q: as_original(
            linear(q.operator, query.vector) + fixed.matvec(q.vector), value.dtype
        )
    )


@derivative(
    Apply,
    specializes=matrix_function_pullback,
    producers=(exponential_kronecker_sum,),
    proof=_EXP + "_apply_differential",
)
def kronecker_exponential_pullback(query: Apply, value, cotangent, *, held):
    """Transpose the product rule using the saved exponential factors."""
    fixed, linear = _exponential_linearization(query.operator, held)
    adjoint = as_original(fixed.H.matvec(cotangent), query.vector.dtype)

    def scalar(operator):
        result = as_original(linear(operator, query.vector), value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * result))

    return Pullback({"vector": adjoint}, scalar)


def _entry_variation(query, operator, held):
    _, linear = _exponential_linearization(query.operator, held)
    row, column, length = (
        query.span() if isinstance(query, DiagonalEntries) else (0, 0, query.operator.shape[0])
    )

    def entry(i):
        unit = kernels.one_hot(i + column, n=query.operator.shape[0], dtype=query.operator.dtype)
        return kernels.gather(linear(operator, unit), i + row)

    values = kernels.map(entry, kernels.arange(n=length), count=length)
    return kernels.sum(values) if isinstance(query, Trace) else values


def _entry_tangent(query, value, d, *, held):
    """Contract the tensor exponential product rule with the requested entries."""
    if isinstance(query, DiagonalEntries) and not int(value.shape[0]):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    return d(lambda q: as_original(_entry_variation(query, q.operator, held), value.dtype))


def _entry_pullback(query, value, cotangent, *, held):
    """Transpose the tensor exponential product rule for a trace or diagonal."""
    if isinstance(query, DiagonalEntries) and not int(value.shape[0]):
        return Pullback({}, lambda _: kernels.real(kernels.sum(cotangent)))

    def scalar(operator):
        variation = as_original(_entry_variation(query, operator, held), value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * variation))

    return Pullback({}, scalar)


def _entry_differentials():
    for query, name in ((Trace, "trace"), (DiagonalEntries, "diagonal")):
        for suffix, decorator, body in (
            ("tangent", tangent, _entry_tangent),
            ("pullback", derivative, _entry_pullback),
        ):
            parent = next(
                rule
                for rule in matrix_function_rules
                if rule.name == f"matrix_function_{name}_{suffix}"
            )
            rule = decorator(
                query,
                specializes=parent,
                producers=(query_exponential_kron_multi,),
                proof=f"{_EXP}_{name}_differential",
            )(body)
            yield replace(rule, name=f"kronecker_exponential_{name}_{suffix}")


rules = (
    *_entry_differentials(),
    exponential_kron_residual,
    query_exponential_kron_multi,
    exponential_kronecker_sum,
    kronecker_exponential_tangent,
    kronecker_exponential_pullback,
)
