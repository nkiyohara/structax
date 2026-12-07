"""Algebraic reductions for unitary bases, Kronecker sums and low-rank updates."""

from dataclasses import replace
from functools import reduce
from operator import matmul

from .. import kernels
from ..fields import literal_one
from ..ir import ask, check, guard, hold
from ..matrix_functions import matrix_function_pullback, matrix_function_tangent
from ..operators import (
    Applied,
    Circulant,
    Identity,
    Inverse,
    Kronecker,
    Product,
    Selection,
    Sum,
    Zero,
    circulant,
    dense,
    exp,
    fourier,
    identity,
    inv,
    kron,
    same,
    stack,
)
from ..operators.builders import permutation_from_bijection
from ..properties import Property, unitary
from ..queries import Apply, Diag, SLogDet, apply, slogdet, working_precision
from . import derivatives, shapes, tangents
from .closure import as_original
from .core import (
    Pullback,
    derivative,
    fact,
    factorization,
    properties_of,
    reduction,
    rewrite,
    tangent,
)
from .schur import _triangular_schur, _upper_core, _without_properties, schur_axes

_CANCEL = "Structax.AlgebraExtra.unitary_cancel"
_SHIFT = "Structax.AlgebraExtra.unitary_shift"
_EXP = "Structax.AlgebraExtra.exp_kronecker_sum"
_COMPLEMENT = "Structax.AlgebraExtra.lowrank_inverse_complement"
_SUBSAMPLE = "M. Vetterli, IEEE Transactions on ASSP 35 (1987), doi:10.1109/TASSP.1987.1165137"

_unitary_pair = Property("product of a unitary and its adjoint")
_unitary_basis = Property("diagonal in a unitary basis")


def _adjoints(left, right):
    return shapes.adjoint_update_bases(_without_properties(left), _without_properties(right))


def _pair(a):
    return (
        len(a.factors) == 2
        and a.factors[0].shape[0] == a.factors[0].shape[1]
        and _adjoints(*a.factors)
    )


@fact(_unitary_pair, when=unitary, where=_pair, proof=_CANCEL)
def unitary_adjoint_pair(a: Product):
    """A unitary and its adjoint are inverse factors."""
    return (a.factors[0],)


@reduction(Apply, when=_unitary_pair, where=_pair, proof=_CANCEL)
def apply_unitary_cancellation(a: Product, vector):
    """U Uᴴ and Uᴴ U both act as identity for square unitary U."""
    return identity(a.shape[0], a.dtype).matvec(vector)


@factorization(shapes.diagonal, when=_unitary_pair, where=_pair, proof=_CANCEL)
def cancel_unitary(a: Product):
    """A unitary times its adjoint is the identity."""
    return identity(a.shape[0], a.dtype)


def _unitary_pair_choices(a):
    if len(a.factors) > 2:
        for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
            if (
                left.shape[0] == left.shape[1]
                and _adjoints(left, right)
                and unitary in properties_of(left)
            ):
                yield ("unitary factor", left), i


@reduction(Apply, choices=_unitary_pair_choices, proof=_CANCEL)
def apply_product_with_unitary_pair(a: Product, vector, *, choice):
    """An adjacent unitary pair in a product acts as identity."""
    before, pair, after = (
        a.factors[:choice],
        a.factors[choice : choice + 2],
        a.factors[choice + 2 :],
    )
    if after:
        vector = ask(apply(reduce(matmul, after), vector), columns=True)
    vector = ask(apply(Product(pair), vector), columns=True)
    return ask(apply(reduce(matmul, before), vector), columns=True) if before else vector


def _sandwich(a):
    if not isinstance(a, Product) or len(a.factors) < 3:
        return None
    basis, *middle, adjoint = a.factors
    if basis.shape[0] != basis.shape[1] or not _adjoints(basis, adjoint):
        return None
    diagonal = []
    i = 0
    while i < len(middle):
        part = middle[i]
        if shapes.diagonal_expression(part):
            diagonal.append(part)
            i += 1
        elif i + 1 < len(middle) and _adjoints(basis, part) and same(basis, middle[i + 1]):
            i += 2
        else:
            return None
    if diagonal:
        return basis, reduce(matmul, diagonal)
    return None


def _basis_parts(a):
    if isinstance(a, Product):
        return _sandwich(a) if len(a.factors) > 3 else None
    parts = []
    basis = None
    for term in a.terms:
        if isinstance(term, Identity):
            parts.append(term)
        elif (sandwich := _sandwich(term)) is not None:
            u, diagonal = sandwich
            if basis is not None and not same(u, basis):
                return None
            basis = u
            parts.append(diagonal)
        else:
            return None
    return (basis, Sum(a.weights, tuple(parts))) if basis is not None else None


def _has_shared_basis(a):
    return _basis_parts(a) is not None


@fact(_unitary_basis, when=unitary, where=_has_shared_basis, proof=_SHIFT)
def shared_unitary_basis(a: Sum | Product):
    """A product of conjugates and any scalar shifts share the unitary basis."""
    basis, _ = _basis_parts(a)
    return (basis,)


def _unitary_core(a):
    _, middle = _basis_parts(a)
    return (shapes.Request(middle, shapes.diagonal),)


@factorization(
    shapes.eigen,
    when=_unitary_basis,
    where=_has_shared_basis,
    forms=_unitary_core,
    proof=_SHIFT,
)
def factor_shared_unitary_basis(a: Sum | Product, forms):
    """Multiply the diagonal cores of products and shift them by wI in the same basis."""
    basis, _ = _basis_parts(a)
    return basis @ forms[0] @ basis.H


def _independent_exponential(a):
    axes = schur_axes(a) if a.function.name == "exp" else None
    return axes is not None and all(int(axis.shape[0]) for axis in axes[0])


def _exponential_axis_forms(a):
    axes, _ = schur_axes(a)
    return tuple(shapes.Request(axis, _triangular_schur) for axis in axes)


def _weighted_axis(axis, weight):
    return axis if literal_one(weight) else Sum((weight,), (axis,))


def _axis_exp(axis, weight, form, name):
    from ..matrix_functions.schur_parlett import (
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
    where=_independent_exponential,
    forms=_exponential_axis_forms,
    proof=_EXP,
    reference="M. Caliari et al., A μ-mode integrator for solving evolution equations "
    "in Kronecker form, arXiv:2103.01691",
)
def exponential_kronecker_sum(a: Applied, forms, vector):
    """The exponential of independent Kronecker-axis terms factors across the axes."""
    from ..matrix_functions.schur_parlett import function_result

    axes, weights = schur_axes(a)
    factors = tuple(
        _axis_exp(*parts, name)
        for parts, name in zip(
            zip(axes, weights, forms, strict=True), ("left", "right"), strict=True
        )
    )
    return function_result(apply(a, vector), kron(*factors).matvec(vector))


def _exponential_linearization(a, held):
    from ..matrix_functions.schur_parlett import hermite, polynomial_action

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


def _phase_axis(restriction):
    if isinstance(restriction, Kronecker) and len(restriction.factors) == 2:
        outer, phase = restriction.factors
        if (
            isinstance(outer, Identity)
            and isinstance(phase, Selection)
            and phase.orientation in ("plain", "conjugate")
            and int(phase.shape[0]) == 1
            and int(outer.shape[0]) > 0
        ):
            return phase
    return None


def _periodic_principal(a):
    if len(a.factors) == 3:
        r, c, rh = a.factors
        return (
            isinstance(c, Circulant)
            and _phase_axis(r) is not None
            and same(r.H, rh)
            and r.shape[1] == c.shape[0]
        )
    return False


@rewrite(
    where=_periodic_principal,
    proof="Structax.AlgebraExtra.subsample_circulant",
    reference=_SUBSAMPLE,
)
def subsample_circulant(a: Product):
    """Picking the same cyclic phase on both sides retains every dth column entry."""
    r, c, _ = a.factors
    phase = _phase_axis(r)
    indices = phase.checked_indices()
    column = kernels.reshape(c.column, shape=(r.shape[0], phase.n))[:, 0]
    column = guard(column, *indices.guards)
    yield c.in_orientation(circulant(column))


def _periodic_gram(a):
    if len(a.terms) != 2:
        return None
    for i, j in ((0, 1), (1, 0)):
        unit, gram = a.terms[i], a.terms[j]
        if not (
            isinstance(unit, Identity) and isinstance(gram, Product) and len(gram.factors) == 4
        ):
            continue
        ch, rh, r, c = gram.factors
        phase = _phase_axis(r)
        if (
            isinstance(c, Circulant)
            and phase is not None
            and same(r.H, rh)
            and _adjoints(c, ch)
            and r.shape[1] == c.shape[0]
        ):
            return unit, phase, c, r.shape[0], a.weights[i], a.weights[j]
    return None


@factorization(
    shapes.blockwise,
    where=lambda a: _periodic_gram(a) is not None,
    proof="Structax.AlgebraExtra.periodic_fourier_blocks",
    reference=_SUBSAMPLE,
)
def blockwise_periodic_gram(a: Sum):
    """Group modes congruent modulo m into rank-one updates on d frequencies."""
    unit, phase, c, m, shift, weight = _periodic_gram(a)
    d = phase.n
    spectrum = kernels.conj(c.spectrum())
    # For k = r + m t the phase is e^(-2πip t/d) times a common factor for each r.
    # The forward unitary FFT of a coordinate supplies the phase and 1/√d together.
    coordinate = kernels.one_hot(phase.checked_indices()[0], n=d, dtype=spectrum.dtype)
    phase_weights = kernels.fft(coordinate)
    grouped = kernels.reshape(spectrum, shape=(d, m)).T * phase_weights[None, :]

    def block(v, s=shift, w=weight):
        left = dense(v)
        return Sum((s, w), (identity(d, unit.dtype), left @ left.H))

    if hasattr(shift, "dtype") or hasattr(weight, "dtype"):
        ones = kernels.ones((m,), dtype=unit.dtype, like=spectrum)
        blocks = stack(block, grouped[:, :, None], shift * ones, weight * ones)
    else:
        blocks = stack(block, grouped[:, :, None])
    modes = kernels.reshape(kernels.arange(n=m * d), shape=(d, m)).T
    permutation = permutation_from_bijection(kernels.reshape(modes, shape=(m * d,)))
    basis = fourier(m * d).H @ permutation.H
    return basis @ blocks @ basis.H


@reduction(
    SLogDet,
    where=lambda a: _periodic_gram(a) is not None,
    forms=lambda a: (shapes.Request(a, shapes.blockwise),),
    proof="Structax.AlgebraExtra.periodic_fourier_blocks",
    reference=_SUBSAMPLE,
)
def slogdet_periodic_gram(a: Sum, forms):
    """The signed determinant is the product of the independent blocks' determinants."""
    _, blocks = shapes.blockwise.parts(forms[0])
    phase, magnitude = ask(slogdet(blocks))
    (_, phase_type), (_, real_type) = slogdet(a).result(frozenset())
    return as_original(phase, phase_type), as_original(magnitude, real_type)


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
            factor = shapes.gram_factor(gram)
            if (
                factor is not None
                and int(factor.shape[1]) < int(factor.shape[0])
                and shapes.gram_factor(_without_properties(gram)) is not None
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
        yield v @ inv(identity(v.shape[1], v.dtype) + v.H @ v) @ v.H


def is_lowrank_complement(query):
    a = query.operator
    return query.method is None and isinstance(a, Sum) and _lowrank_complement(a) is not None


def _inner_inverse(a):
    return next(term for term in a.terms if isinstance(term, Inverse))


@tangent(Apply, specializes=tangents.apply_tangent, where=is_lowrank_complement, proof=_COMPLEMENT)
def lowrank_complement_tangent(query: Apply, value, d):
    """d(C b) = C db + A⁻¹ dA A⁻¹ b, where C = I − A⁻¹."""
    a = _inner_inverse(query.operator)
    x = ask(apply(a, query.vector), columns=True)
    change = d(lambda q: ask(apply(_inner_inverse(q.operator).operand, x), columns=True))
    direct = ask(apply(query.operator, d(lambda q: q.vector)), columns=True)
    return direct + ask(apply(a, change), columns=True)


@derivative(
    Apply, specializes=derivatives.apply_pullback, where=is_lowrank_complement, proof=_COMPLEMENT
)
def lowrank_complement_pullback(query: Apply, value, cotangent):
    """Pair dA with the two inverse actions, using the complement for the RHS."""
    a = _inner_inverse(query.operator)
    x = ask(apply(a, query.vector), columns=True)
    z = ask(apply(a.H, cotangent), columns=True)
    adjoint = ask(apply(query.operator.H, cotangent), columns=True)

    def scalar(operator):
        change = ask(apply(_inner_inverse(operator).operand, x), columns=True)
        return kernels.real(kernels.sum(kernels.conj(z) * change))

    return Pullback({"vector": as_original(adjoint, query.vector.dtype)}, scalar)


@tangent(
    Diag, specializes=tangents.diagonal_tangent, where=is_lowrank_complement, proof=_COMPLEMENT
)
def lowrank_complement_diagonal_tangent(query: Diag, value, d):
    """The identity contributes zero to the diagonal tangent."""
    inverse = replace(query, operator=_inner_inverse(query.operator))
    return -tangents.diagonal_tangent.body(
        inverse, value, lambda f: d(lambda q: f(replace(q, operator=_inner_inverse(q.operator))))
    )


@derivative(
    Diag, specializes=derivatives.diagonal_pullback, where=is_lowrank_complement, proof=_COMPLEMENT
)
def lowrank_complement_diagonal_pullback(query: Diag, value, cotangent):
    """Send the negated diagonal cotangent to the inverse."""
    inverse = replace(query, operator=_inner_inverse(query.operator))
    rule = derivatives.diagonal_pullback.body(inverse, value, -cotangent)
    return Pullback({}, lambda a: rule.scalar(_inner_inverse(a)))


rules = (
    unitary_adjoint_pair,
    apply_unitary_cancellation,
    cancel_unitary,
    apply_product_with_unitary_pair,
    shared_unitary_basis,
    factor_shared_unitary_basis,
    exponential_kronecker_sum,
    kronecker_exponential_tangent,
    kronecker_exponential_pullback,
    subsample_circulant,
    blockwise_periodic_gram,
    slogdet_periodic_gram,
    lowrank_inverse_complement,
    lowrank_complement_tangent,
    lowrank_complement_pullback,
    lowrank_complement_diagonal_tangent,
    lowrank_complement_diagonal_pullback,
)
