"""Structured components, congruences, and inexpensive property certificates."""

from dataclasses import replace
from numbers import Real

from .. import kernels
from ..fields import map_leaves
from ..ir import ask, guard, verify_promise
from ..operators import (
    AppliedFunction,
    Diagonal,
    Identity,
    ImagPart,
    Inverse,
    Operator,
    Permutation,
    Product,
    RealPart,
    Sum,
    dense,
    diag,
    inv,
    inverse_operand,
    multi_dot,
    operators_in,
    same,
)
from ..properties import (
    diagonally_dominant,
    hermitian,
    invertible,
    positive_definite,
    positive_diagonal,
    skew_hermitian,
    unitary,
)
from ..queries import Apply, DiagonalEntries, Trace, apply, dense_entries, quadratic_form
from ..rules import forms as factored_forms
from ..rules.core import fact, factorization, reduction
from ..rules.forwarding import as_original
from .weights import real_weights

_PROOF = "Structax.SoundnessExtra."


@reduction(Apply, batchable=True, proof=_PROOF + "component_apply")
def apply_complex_part(a: RealPart | ImagPart, vector):
    """Apply real and imaginary components using real right-hand sides."""
    return a.action(vector, lambda part, x: ask(apply(part, x), per_column=True))


@reduction(
    (DiagonalEntries, Trace),
    where=lambda q: isinstance(q.operator, (RealPart, ImagPart)),
    proof=_PROOF + "component_entries",
)
def complex_part_entries(query: DiagonalEntries | Trace):
    """Diagonal extraction and trace commute with entrywise real or imaginary parts."""
    a = query.operator
    values = ask(replace(query, operator=a.operand))
    return (kernels.imag if a.imaginary else kernels.real)(values)


@factorization(
    factored_forms.diagonal,
    where=lambda a: isinstance(a.operand, Diagonal),
    proof=_PROOF + "component_diagonal",
)
def complex_part_diagonal(a: RealPart | ImagPart):
    """An entrywise component of a diagonal map remains diagonal."""
    d = a.operand
    values = kernels.conj(d.values) if d.orientation in ("adjoint", "conjugate") else d.values
    return diag((kernels.imag if a.imaginary else kernels.real)(values))


@factorization(
    factored_forms.dense,
    forms=lambda a: (factored_forms.FormRequest(a.operand, factored_forms.dense),),
    proof=_PROOF + "component_matrix",
)
def complex_part_dense_entries(a: RealPart | ImagPart, forms):
    """Read a component of the stored entries in their actual orientation."""
    (stored,) = forms
    return dense(
        (kernels.imag if a.imaginary else kernels.real)(stored.in_orientation(stored.matrix))
    )


@reduction(
    DiagonalEntries,
    where=lambda q: q.offset == 0 and factored_forms.congruent_product(q.operator) is not None,
    proof=_PROOF + "diagonal_congruence",
)
def diagonal_congruence(query: DiagonalEntries):
    """diag(Bᴴ M B) consists of the column quadratic forms of M on B."""
    basis, middle = factored_forms.congruent_product(query.operator)
    # A typeless transform may form at the backend default precision. Preserve
    # the enclosing operator's declared precision when forwarding its diagonal.
    return as_original(
        ask(quadratic_form(middle, ask(dense_entries(basis.H)))), query.output_spec(frozenset())[1]
    )


def _inverse_congruence(a):
    return _inverse_congruence_parts(a) is not None


def _inverse_congruence_parts(a):
    """Recognize inverse coefficients even after inv distributes over root factors."""
    if not isinstance(a, Product):
        return None
    factors = a.factors
    for count in range(1, (len(factors) + 1) // 2):
        if not factored_forms.adjoint_pair(factors[count - 1], factors[-count]):
            break
        middle = multi_dot(factors[count:-count])
        coefficient = middle.operand if isinstance(middle, Inverse) else inverse_operand(middle)
        if coefficient is not None:
            return multi_dot(factors[:count]), coefficient
    return None


def _congruence_forms(a):
    basis, coefficient = _inverse_congruence_parts(a)
    return (
        factored_forms.FormRequest(coefficient, factored_forms.sqrt_factor),
        factored_forms.FormRequest(basis.H, factored_forms.dense),
    )


@factorization(
    factored_forms.dense,
    where=_inverse_congruence,
    forms=_congruence_forms,
    proof=_PROOF + "congruence_through_root",
)
def congruence_through_sqrt_factor(a: Product, forms):
    """Bᴴ K⁻¹ B = (L⁻¹ B)ᴴ (L⁻¹ B) for K = L Lᴴ; solve only thin columns."""
    (root,) = factored_forms.sqrt_factor.parts(forms[0])
    stored = forms[1]
    whitened = ask(apply(inv(root), stored.in_orientation(stored.matrix)))
    return dense(kernels.transpose(kernels.conj(whitened)) @ whitened)


@fact(skew_hermitian, when=skew_hermitian, where=real_weights, proof=_PROOF + "skew_sum")
def skew_hermitian_sum(a: Sum):
    """Real linear combinations of skew-Hermitian matrices are skew-Hermitian."""
    return a.terms


@fact(
    skew_hermitian,
    when=skew_hermitian,
    where=lambda a: factored_forms.congruent_product(a) is not None,
    proof=_PROOF + "skew_congruence",
)
def skew_hermitian_congruence(a: Product):
    """X S Xᴴ is skew-Hermitian when S is."""
    return (factored_forms.congruent_product(a)[1],)


@fact(
    hermitian,
    when=skew_hermitian,
    where=lambda a: all(type(w) is complex and w.real == 0 for w in a.weights),
    proof=_PROOF + "imaginary_skew",
)
def imaginary_skew_hermitian(a: Sum):
    """A purely imaginary combination of skew-Hermitian matrices is Hermitian."""
    return a.terms


@fact(
    unitary,
    when=skew_hermitian,
    where=lambda a: a.function.name == "expm",
    proof=_PROOF + "exp_skew_unitary",
)
def exp_skew_hermitian(a: AppliedFunction):
    """The exponential of a skew-Hermitian map is unitary."""
    return (a.operand,)


def _shift(a):
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    for i, j in ((0, 1), (1, 0)):
        if (
            isinstance(a.terms[i], Identity)
            and type(a.weights[i]) in (int, float)
            and a.weights[i] == 1
            and isinstance(a.weights[j], Real)
        ):
            return a.terms[j], a.weights[j]
    return None


@fact(
    invertible,
    when=skew_hermitian,
    where=lambda a: _shift(a) is not None,
    proof=_PROOF + "skew_shift_invertible",
)
def skew_shift_invertible(a: Sum):
    """Both I + S and I - S are invertible for skew-Hermitian S."""
    return (_shift(a)[0],)


def _cayley(a):
    if len(a.factors) != 2 or not isinstance(a.factors[0], Inverse):
        return None
    left, right = _shift(a.factors[0].operand), _shift(a.factors[1])
    if left and right and left[1] == -right[1] and same(left[0], right[0]):
        return left[0]
    return None


@fact(
    unitary,
    when=skew_hermitian,
    where=lambda a: _cayley(a) is not None,
    proof=_PROOF + "cayley_unitary",
)
def cayley_unitary(a: Product):
    """The Cayley transform of a skew-Hermitian map is unitary."""
    return (_cayley(a),)


@fact(
    positive_definite,
    when=(hermitian, positive_diagonal, diagonally_dominant),
    proof=_PROOF + "dominant_positive_definite",
)
def dominant_positive_definite(a: Operator):
    """Hermitian strict diagonal dominance with positive diagonal implies positivity."""
    return (a,)


@fact(
    diagonally_dominant,
    when=diagonally_dominant,
    where=lambda a: len(a.terms) == 1 and isinstance(a.weights[0], Real) and a.weights[0] > 0,
    proof=_PROOF + "dominant_scale",
)
def dominant_positive_scale(a: Sum):
    """Positive scalar multiplication preserves strict diagonal dominance."""
    return a.terms


@fact(
    diagonally_dominant,
    when=diagonally_dominant,
    where=lambda a: (
        (parts := factored_forms.congruent_product(a)) is not None
        and isinstance(parts[0], Permutation)
    ),
    proof=_PROOF + "dominant_permutation",
)
def dominant_permutation(a: Product):
    """A simultaneous permutation of rows and columns preserves strict dominance."""
    return (factored_forms.congruent_product(a)[1],)


def verify_promises(a, result):
    """Attach cheap certificates to every candidate that reads these promised leaves."""
    statuses = []
    for part in operators_in(a):
        promised = part.properties.intersection((diagonally_dominant, positive_diagonal))
        if not promised or (margins := part.diagonal_margins()) is None:
            continue
        diagonal, off = margins
        if diagonally_dominant in promised:
            holds = kernels.all(
                kernels.isfinite(diagonal) & kernels.isfinite(off) & (kernels.abs(diagonal) > off)
            )
            statuses.append(verify_promise(diagonally_dominant, part, holds))
        if positive_diagonal in promised:
            holds = kernels.all(
                kernels.isfinite(diagonal)
                & (kernels.real(diagonal) > 0)
                & kernels.eq(kernels.imag(diagonal), 0)
            )
            statuses.append(verify_promise(positive_diagonal, part, holds))
    if not statuses:
        return result
    return map_leaves(result, lambda _, value: guard(value, *statuses))


rules = (
    apply_complex_part,
    complex_part_entries,
    complex_part_diagonal,
    complex_part_dense_entries,
    diagonal_congruence,
    congruence_through_sqrt_factor,
    skew_hermitian_sum,
    skew_hermitian_congruence,
    imaginary_skew_hermitian,
    exp_skew_hermitian,
    skew_shift_invertible,
    cayley_unitary,
    dominant_positive_definite,
    dominant_positive_scale,
    dominant_permutation,
)
