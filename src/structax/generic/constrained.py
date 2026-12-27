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

from dataclasses import replace
from functools import reduce
from operator import add, matmul, mul
from typing import Any, NamedTuple, cast

import numpy as np

from .. import checks, kernels
from ..calculus.derivatives import has_nested_action, operator_variation, pair
from ..calculus.grounded import anchor_at_coordinates
from ..calculus.spectral import rank_mask, singular_parts
from ..calculus.symmetry import hermitian_statuses
from ..fields import map_leaves
from ..ir import ask, guard, require, verify_promise
from ..ir.trace import current
from ..methods import CG, GMRES, MINRES, Method, iteration_tolerance
from ..operators import (
    Banded,
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Guarded,
    Identity,
    Kronecker,
    Linear,
    MappedDirectSum,
    Operator,
    Permutation,
    Product,
    Selection,
    Sparse,
    Sum,
    Triangular,
    Zero,
    dense,
    diag,
    inv,
    null_space,
    operators_in,
    pinv,
)
from ..operators.capabilities import stored_frobenius_parts, supports, wider_storage_dtype
from ..operators.helpers import weight_value
from ..operators.restricted import RestrictedInverse, RestrictedShift
from ..properties import (
    assume,
    hermitian,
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
    fact,
    properties_of,
    pullback,
    reduction,
    tangent,
)
from ..rules.forwarding import as_original

Array = Any

_REFERENCE = "M. Benzi, G. H. Golub and J. Liesen, Acta Numerica 14 (2005), 1–137, §3"
_GMRF = "H. Rue and L. Held, Gaussian Markov Random Fields (2005), §2.3 and §3.2"

# Leaves whose arrays hold their entries, or whose entries are zeros and ones.
_STORED = (
    Dense,
    Diagonal,
    Banded,
    Sparse,
    Triangular,
    Identity,
    Permutation,
    Selection,
    Zero,
)
_COMPOSED = (Guarded, Product, Sum, Block, BlockDiagonal, Kronecker)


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


def _solve(a, b) -> Array:
    return ask(solve(a, b), per_column=True)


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
    basis, spectrum = cast(tuple, factored_forms.eigen.parts(form))
    values = kernels.real(ask(diagonal(spectrum)))
    floor = checks.pivot_tolerance(a.shape[0], values.dtype) * kernels.max(kernels.abs(values))
    # P A P was formed for its eigenvalues, which do not show a skew part of A.
    statuses = *_positive(values, floor), *hermitian_statuses(a.coefficient, formed=True)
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
    where=lambda a: a.free and _is_added(a),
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
    columns = cast(Array, ask(dense_entries(right))).T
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


def _ground(a, ground, anchors, q, scale, *statuses):
    """Eliminate the r anchors E from G, then certify what is left of A on ker C.

    H only decides this for a positive definite G. A null vector of A in ker C that E
    misses leaves G singular and H equal to I, so `statuses` have to certify G itself.
    """
    r = a.rank
    both = _solve(ground, kernels.concatenate((q, anchors), axis=1))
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
    values = guard(kernels.where(values > floor, values, 1), *_positive(values, floor), *statuses)
    return _Grounded(ground, q, solved, pivot, correction, values, vectors)


def _ground_spectrum(a, form, q):
    """Anchor A at the eigenvectors of its r smallest eigenvalues."""
    basis, spectrum = cast(tuple, factored_forms.eigen.parts(form))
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
    return _ground(
        a,
        ground,
        anchors,
        q,
        scale,
        require(kernels.all(lifted > floor)),
        *hermitian_statuses(a.coefficient, formed=isinstance(basis, Dense)),
    )


def _constraint_form(a):
    return (factored_forms.FormRequest(a.constraints, factored_forms.isometric),)


def _spectral_forms(a):
    return (
        factored_forms.FormRequest(a.constraints, factored_forms.isometric),
        factored_forms.FormRequest(a.coefficient, factored_forms.eigen),
    )


def _grounded(a, forms):
    q = _row_space(a, forms[0])
    if len(forms) == 2:
        return _ground_spectrum(a, forms[1], q)
    # A keeps its band or sparsity pattern. No null vector of A is orthogonal to
    # range(Cᴴ) in a solvable problem, so Q selects the coordinates.
    ground, anchors, scale, statuses = anchor_at_coordinates(a.coefficient, q)
    return _ground(a, ground, anchors, q, scale, *statuses)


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
        base = _solve(parts.ground, x)
        pivot = _solve(parts.pivot, kernels.matmul(q.conj().T, base))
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
    where=lambda a: a.free and _is_added(a),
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
    where=lambda a: not a.free and _is_added(a),
    forms=_constraint_form,
    proof="Structax.Constrained.empty_kernel",
)
def restricted_logdet_empty(a: RestrictedInverse, forms):
    """The determinant on a zero-dimensional kernel is an empty product."""
    _, values, _ = singular_parts(forms[0])
    _, statuses = rank_mask(a.constraints, values, None, a.rank)
    _, dtype = RestrictedLogDet(operator=a).output_spec(frozenset())
    return guard(kernels.zeros((), dtype=dtype), *statuses)


@reduction(
    RestrictedLogDet,
    where=lambda a: not _is_added(a),
    proof="Structax.Closure.through_a_form",
)
def restricted_logdet_added(a: RestrictedInverse):
    """The same volume after accumulating A and C in the precision of the result."""
    return ask(RestrictedLogDet(operator=_with_exact_sums(a, working_precision(a))))


def _solve_free(a, b, method):
    """X b for b of any kind, by a direct rule or by the named iteration."""
    if method is None or not a.free:
        return _act(RestrictedInverse(a.coefficient, a.constraints, a.rank), b)
    x = ask(solve(_shifted(a), _act(_projector(a), b), method=method), per_column=True)
    return _act(_projector(a), x)


def _holds_entries(a):
    return isinstance(a, _STORED) or supports(a, stored_frobenius_parts)


def _read(a, dtype) -> Operator:
    """C as an operator whose entries are the |Cᵢⱼ| that bound the rounding of each row.

    The stored entries are promoted to the `dtype` of x first, as the product C x does,
    because they can cancel or overflow when they are added in a lower precision.
    """
    return _formed(_promoted(a, dtype), dtype)


def _formed(a, dtype) -> Operator:
    """C formed within the dense entry limit.

    This cancels what the parts of a sum, a product or a repeated coordinate add to C
    and take out again. It also avoids an FFT, which rounds every row at the size of the
    whole result. Beyond the limit the same holds for each part that can be formed.
    """
    if isinstance(a, Dense):
        return a
    if _can_form(a):
        return dense(_entries(a, dtype))
    if isinstance(a, _COMPOSED):
        return a.with_operands(tuple(_formed(part, dtype) for part in a.operands()))
    if isinstance(a, MappedDirectSum) and a.arrays() and _can_form(a.bind_block()):
        blocks = kernels.map(
            lambda *arrays: _entries(a.bind_block(arrays), dtype), a.arrays(), count=a.num_blocks
        )
        return MappedDirectSum(Dense(blocks), a.num_blocks)
    if (ordinary := getattr(a, "to_sparse", None)) is not None:
        a = ordinary()
    return _coalesced(a) if isinstance(a, Sparse) else a


def _entries(a, dtype) -> Array:
    target = _precision(a, dtype)
    if any(isinstance(part, Linear) and part.dtype != target for part in operators_in(a)):
        # A given action only works in the precision of the vector that it is given.
        return ask(apply(a, kernels.eye(n=a.shape[1], dtype=target)))
    return ask(dense_entries(a))


def _precision(a, dtype):
    """The dtype of x, or its real part where A is real."""
    real = np.empty((), dtype=dtype).real.dtype
    return np.promote_types(real, np.complex64) if np.dtype(a.dtype).kind == "c" else real


def _promoted(a, dtype) -> Operator:
    """The same operator with its stored entries in the precision of x."""
    if isinstance(a, (Linear, Factored)) or a.fixed_precision:
        return a
    if parts := a.operands():
        return a.with_operands(tuple(_promoted(part, dtype) for part in parts))
    if not _is_lower(a, dtype):
        return a
    # A promise on integers need not survive their rounding, and the entries decide here.
    kept = a if a.dtype.kind in "fc" else replace(a, properties=frozenset())
    return kept.astype(_precision(a, dtype))


def _is_lower(a, dtype):
    """Whether a part of A is stored in a lower precision than x."""
    leaves = (part for part in operators_in(a) if not part.operands())
    return any(not isinstance(p.dtype, str) and p.dtype != _precision(p, dtype) for p in leaves)


def _rounded(a, dtype) -> Operator:
    """The same operator with its formed parts in a lower precision."""
    if parts := a.operands():
        return a.with_operands(tuple(_rounded(part, dtype) for part in parts))
    if not isinstance(a, Dense):
        return a
    return replace(a, properties=frozenset()).astype(_precision(a, dtype))


def _is_added(a):
    """Whether A and C are ready for factorization at the requested precision."""
    c = a.constraints
    dtype = working_precision(a)
    return wider_storage_dtype(a.coefficient, dtype) is None and (
        a.added or isinstance(c, Dense) or not _is_lower(c, dtype)
    )


def _with_exact_sums(a, dtype) -> RestrictedInverse:
    """Accumulate the entries of A and C in the precision of x before factoring.

    A kernel of the sum in a lower precision can belong to another matrix. The result
    returns to the precision of C, whose rounding decides its rank.
    """
    if (target := wider_storage_dtype(a.coefficient, dtype)) is not None:
        a = replace(a, coefficient=_promoted(a.coefficient, target))
    c = a.constraints
    if isinstance(c, Dense) or not _is_lower(c, dtype):
        return a
    stored = np.dtype(c.dtype) if not isinstance(c.dtype, str) else np.dtype(dtype)
    read = _read(c, dtype)
    exact = read if stored.kind in "biu" else _rounded(read, stored)
    return replace(a, constraints=exact, added=True)


def _coefficient_variation(fixed, varied, rhs):
    """(dA) b, where repeated entries of dA are added in the precision of b.

    They can cancel in a lower one, which the cotangent of each entry does not see."""
    return operator_variation(fixed, _promoted(varied, rhs.dtype), rhs)


def _constraint_variation(fixed, varied, rhs):
    """(dC) b, where the parts of C and of dC are added in the precision of b."""
    return operator_variation(_promoted(fixed, rhs.dtype), _promoted(varied, rhs.dtype), rhs)


def _can_form(a):
    limit = current().dense_entry_limit
    return limit is None or int(a.shape[0]) * int(a.shape[1]) <= limit


def _coalesced(a: Sparse) -> Operator:
    """The same matrix with the sum of each repeated coordinate at its first place, and
    zeros at the others."""
    count = int(a.values.shape[0])
    if count < 2:
        return a
    rows, cols = a.checked_coordinates()
    # A stable sort by row keeps the order by column within it.
    order = kernels.argsort(cols)
    order = kernels.gather(order, kernels.argsort(kernels.gather(rows, order)))
    rows, cols, values = (kernels.gather(v, order) for v in (rows, cols, a.values))
    changed = kernels.ne(rows[1:], rows[:-1]) | kernels.ne(cols[1:], cols[:-1])
    starts = kernels.pad(kernels.astype(changed, dtype="index"), before=1)
    place = kernels.prefix_sum(starts)
    totals = kernels.gather(kernels.scatter_add(values, place, n=count), place)
    first = kernels.eq(kernels.arange(n=count), 0) | kernels.eq(starts, 1)
    values = kernels.where(first, totals, 0)
    return replace(a, values=values, rows=rows, cols=cols, properties=frozenset())


def _magnitudes(a, v) -> Array:
    """Σⱼ |Aᵢⱼ| vⱼ for each row i and v ≥ 0, for an operator A from `_read`.

    A sum or a product that is too large to form is bounded through its parts, and any
    other such operator by ‖Aᵢ‖ ‖v‖.
    """
    if isinstance(a, Guarded):
        return _magnitudes(a.operator, v)
    if isinstance(a, Product):
        return reduce(lambda image, part: _magnitudes(part, image), reversed(a.factors), v)
    if isinstance(a, Sum):
        weights = (kernels.abs(weight_value(w, working_precision(a))) for w in a.weights)
        images = (_magnitudes(term, v) for term in a.terms)
        return reduce(add, map(mul, weights, images))
    if isinstance(a, (Block, BlockDiagonal, Kronecker, MappedDirectSum)):
        return a.action(v, _magnitudes)
    if _holds_entries(a):
        return cast(Array, ask(apply(_absolute(a), v)))
    rows = kernels.sqrt(kernels.abs(ask(diagonal(a @ a.H))))
    return (rows if v.ndim == 1 else rows[:, None]) * kernels.sqrt(kernels.sum_squares(v))


def _absolute(a):
    """The operator |A| for an A whose arrays are its entries. Coordinates are kept."""
    return map_leaves(
        replace(a, properties=frozenset()),
        lambda _, entries: kernels.abs(entries),
        coordinate_function=lambda _, indices, extent: indices,
    )


def _reaches(constraints, x, step, d):
    """Whether C x = d for each column, where `step` is the last correction of x.

    Each row is compared on its own terms Σⱼ |Cᵢⱼ| (|xⱼ| + |stepⱼ|) + |dᵢ|, so that a
    large entry of C, x or d in other rows does not hide a difference.
    """
    error = kernels.abs(d - _act(constraints, x))
    scale = _magnitudes(constraints, kernels.abs(x) + kernels.abs(step)) + kernels.abs(d)
    tolerance = checks.relation_tolerance(max(map(int, constraints.shape)), x.dtype)
    small = kernels.isfinite(scale) & (error <= tolerance * scale)
    # A value that is not finite has failed an earlier check.
    return kernels.all(kernels.where(kernels.isfinite(error), small, True), axis=0)


def _constrained_point(query):
    a, b, d = query.operator, query.vector, query.values
    dtype = query.output_spec(frozenset())[1]
    constraints, a = _read(a.constraints, dtype), _with_exact_sums(a, dtype)
    inverse = _right_inverse(a)
    image, reached = None, []
    if d is None:
        x = _solve_free(a, b, query.method)
    else:
        x = _act(inverse, d)
        # Refinement removes the rounding that a long row of C leaves in the others.
        for _ in range(2):
            step = _act(inverse, d - _act(constraints, x))
            x = x + step
        # A large b, and so a large solution, would hide values that C cannot reach.
        reached.append(_reaches(constraints, x, step, d))
        image = _act(a.coefficient, x)
        x = x + _solve_free(a, b - image, query.method)
    # The free part is orthogonal to range(Cᴴ) only up to its own rounding, which is large
    # when A is close to singular on ker C. The constraint is the exact part of the answer.
    defect = _act(constraints, x)
    step = _act(inverse, -defect if d is None else d - defect)
    x = x + step
    if d is not None:
        reached.append(_reaches(constraints, x, step, d))
    return guard(
        as_original(x, dtype),
        *_solution_checks(query, a, x, reached, image),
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
    guarantee="numerical",
    proof="Structax.Constrained.bordered_solution",
    reference=_REFERENCE,
)
def iterative_constrained_solution(query: ConstrainedSolve):
    """Solve P A P y = P (b − A C⁺ d) with the named iteration, which only applies A."""
    return _constrained_point(query)


def _solution_checks(query, a, x, reached, image):
    """Check both block rows of [[A, Cᴴ], [C, 0]] [x; λ] = [b; d] for each column.

    The first row holds for some λ exactly when b − A x has no component in ker C. The
    values d have to lie in range(C), which a redundant constraint does not imply.
    `reached` says whether C C⁺ d = d and C x = d.
    """
    b, d, method = query.vector, query.values, query.method
    n, m = int(a.shape[0]), int(a.constraints.shape[0])
    defect = checks.relation_tolerance(max(n, m), x.dtype)
    statuses = []
    if d is not None:
        statuses.append(require(kernels.all(kernels.isfinite(d), axis=0), per_column=True))
        failure = Status.VIOLATED if m > a.rank else Status.UNRESOLVED
        statuses += (require(holds, failure, per_column=True) for holds in reached)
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
    exact = _with_exact_sums(a, value.dtype)
    multiplier = _multiplier(exact, query.vector, value)

    def force(q):
        varied = q.operator
        return (
            q.vector
            - _coefficient_variation(a.coefficient, varied.coefficient, value)
            - _constraint_variation(a.constraints.H, varied.constraints.H, multiplier)
        )

    def constraint(q):
        change = -_constraint_variation(a.constraints, q.operator.constraints, value)
        return change if q.values is None else q.values + change

    offset = _act(_right_inverse(exact), d(constraint))
    return offset + _solve_free(exact, d(force) - _act(a.coefficient, offset), query.method)


@pullback(ConstrainedSolve, proof="Structax.Constrained.sensitivity", reference=_REFERENCE)
def constrained_solve_pullback(query: ConstrainedSolve, value, cotangent, *, original):
    """One adjoint solve of the same bordered system gives the cotangents b̄ = X x̄ and
    d̄ = C⁺ᴴ (x̄ − A b̄), which pair with the variations of the two block rows."""
    a = original.operator
    exact = _with_exact_sums(a, value.dtype)
    multiplier = _multiplier(exact, query.vector, value)
    force = _solve_free(exact, cotangent, query.method)
    constraint = _multiplier(exact, cotangent, force)

    def scalar(varied):
        change = varied.constraints
        return -(
            pair(force, _coefficient_variation(a.coefficient, varied.coefficient, value))
            + pair(_constraint_variation(a.constraints, change, force), multiplier)
            + pair(constraint, _constraint_variation(a.constraints, change, value))
        )

    arguments = {"vector": force}
    if query.values is not None:
        arguments["values"] = constraint
    return Pullback(arguments, scalar)


def _restricted_logdet_variation(a):
    """The map (dA, dC) ↦ Re tr(X dA) − 2 Re tr(dC X A C⁺) at constant rank of C.

    `Constrained.restricted_det_differential` is the case of independent rows. Redundant
    rows reduce to it, since Qᴴ C⁺ C has the kernel of C and full row rank for an
    orthonormal basis Q of range(Cᴴ)."""
    n, m = int(a.shape[0]), int(a.constraints.shape[0])
    dtype = working_precision(a)
    exact = _with_exact_sums(a, dtype)
    inverse = RestrictedInverse(exact.coefficient, exact.constraints, a.rank)
    # X A C⁺ is the rate at which ker C turns into the directions that A couples to it.
    lifted = _act(_right_inverse(exact), kernels.eye(n=m, dtype=dtype))
    coupling = _act(inverse, _act(a.coefficient, lifted))

    def coefficient_change(varied):
        if not a.free:
            # X = 0, so its pairing with dA C⁺ is the trace as well. This one carries the
            # checks of C to every entry of the gradient.
            image = _coefficient_variation(a.coefficient, varied, lifted)
            return kernels.sum(kernels.conj(_act(inverse, lifted)) * image)
        if not has_nested_action(varied):
            return ask(trace(inverse @ _promoted(varied, dtype)))

        def entry(i):
            column = kernels.one_hot(i, n=n, dtype=dtype)
            image = _coefficient_variation(a.coefficient, varied, column)
            return kernels.gather(_act(inverse, image), i)

        return kernels.sum(kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True))

    def variation(varied):
        turned = _constraint_variation(a.constraints, varied.constraints, coupling)
        change = coefficient_change(varied.coefficient) - 2 * kernels.sum(kernels.diagonal(turned))
        return kernels.real(change)

    return variation


@tangent(
    RestrictedLogDet, proof="Structax.Constrained.restricted_det_constant_rank", reference=_GMRF
)
def restricted_logdet_tangent(query: RestrictedLogDet, value, d, *, original):
    """d log det(Zᴴ A Z) = Re tr(X dA) − 2 Re tr(dC X A C⁺), with the moving kernel of C
    in the second term."""
    variation = _restricted_logdet_variation(original.operator)
    return d(lambda q: variation(q.operator))


@pullback(
    RestrictedLogDet, proof="Structax.Constrained.restricted_det_constant_rank", reference=_GMRF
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
    restricted_logdet_added,
    restricted_trace_projected,
    restricted_trace_grounded,
    constrained_solution,
    iterative_constrained_solution,
    constrained_solve_tangent,
    constrained_solve_pullback,
    restricted_logdet_tangent,
    restricted_logdet_pullback,
)
