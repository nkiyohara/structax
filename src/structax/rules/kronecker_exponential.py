"""Kronecker-sum exponentials and their derivatives."""

from .. import kernels
from ..fields import literal_one
from ..functions.matrix_functions import matrix_function_pullback, matrix_function_tangent
from ..ir import check, guard, hold
from ..operators import (
    Applied,
    Kronecker,
    Sum,
    dense,
    exp,
    kron,
)
from ..queries import Apply, apply, working_precision
from . import shapes
from .core import (
    Pullback,
    derivative,
    reduction,
    tangent,
)
from .forwarding import as_original
from .schur import _triangular_schur, _upper_core, schur_axes

_EXP = "Structax.AlgebraExtra.exp_kronecker_sum"


def _independent_exponential(a):
    axes = schur_axes(a) if a.function.name == "exp" else None
    return axes is not None and all(int(axis.shape[0]) for axis in axes[0])


def _exponential_axis_forms(a):
    axes, _ = schur_axes(a)
    return tuple(shapes.Request(axis, _triangular_schur) for axis in axes)


def _weighted_axis(axis, weight):
    return axis if literal_one(weight) else Sum((weight,), (axis,))


def _axis_exp(axis, weight, form, name):
    from ..functions.matrix_functions.schur_parlett import (
        atomic_blocks,
        cluster_labels,
        parlett,
        reorder,
        spectrum,
    )

    basis, core = _triangular_schur.parts(form)
    f = exp(_weighted_axis(axis, weight))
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
        hold(f"{name}_factor", guard(entries, check(kernels.all(kernels.isfinite(entries)))))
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
def exponential_kronecker_sum(a: Applied, forms, vector):
    """The exponential of independent Kronecker-axis terms factors across the axes."""
    from ..functions.matrix_functions.schur_parlett import function_result

    axes, weights = schur_axes(a)
    factors = tuple(
        _axis_exp(*parts, name)
        for parts, name in zip(
            zip(axes, weights, forms, strict=True), ("left", "right"), strict=True
        )
    )
    return function_result(apply(a, vector), kron(*factors).matvec(vector))


def _exponential_linearization(a, held):
    from ..functions.matrix_functions.schur_parlett import hermite, polynomial_action

    first = hermite(a, held["left_nodes"], held["left_values"], held["left_labels"])
    second = hermite(a, held["right_nodes"], held["right_values"], held["right_labels"])
    fixed_left, fixed_right = dense(held["left_factor"]), dense(held["right_factor"])

    def linear(operator, b):
        axes, weights = schur_axes(operator)
        left, right = map(_weighted_axis, axes, weights)
        da = Kronecker((left, fixed_right)).apply_parts(
            b,
            lambda part, x: (
                part.matvec(x) if part is fixed_right else polynomial_action(left, x, *first)
            ),
        )
        db = Kronecker((fixed_left, right)).apply_parts(
            b,
            lambda part, x: (
                part.matvec(x) if part is fixed_left else polynomial_action(right, x, *second)
            ),
        )
        return da + db

    return kron(fixed_left, fixed_right), linear


@tangent(
    Apply, specializes=matrix_function_tangent, producers=(exponential_kronecker_sum,), proof=_EXP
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
    Apply, specializes=matrix_function_pullback, producers=(exponential_kronecker_sum,), proof=_EXP
)
def kronecker_exponential_pullback(query: Apply, value, cotangent, *, held):
    """Transpose the product rule using the same two fixed exponential factors."""
    fixed, linear = _exponential_linearization(query.operator, held)
    adjoint = as_original(fixed.H.matvec(cotangent), query.vector.dtype)

    def scalar(operator):
        result = as_original(linear(operator, query.vector), value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * result))

    return Pullback({"vector": adjoint}, scalar)


rules = (
    exponential_kronecker_sum,
    kronecker_exponential_tangent,
    kronecker_exponential_pullback,
)
