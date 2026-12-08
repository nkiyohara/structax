"""Real symplectic operators in position-then-momentum coordinate order."""

from dataclasses import dataclass, replace
from typing import ClassVar

from .. import checks, kernels
from ..backends import arithmetic_dtype
from ..fields import static
from ..ir import ask, guard, verify
from ..operators import (
    Applied,
    Dense,
    Identity,
    Inverse,
    Operator,
    Product,
    Sum,
    identity,
    operators_in,
    product,
)
from ..operators.expressions import is_real
from ..operators.helpers import DType, static_size
from ..properties import hermitian, invertible, skew_hermitian, symplectic, unitary
from ..queries import Apply, LogAbsDet, SLogDet, action_dtype, apply, logabsdet, slogdet
from .core import fact, properties_of, reduction

_PROOF = "Structax.SymplecticAngles."


@dataclass(frozen=True, repr=False, eq=False)
class SymplecticForm(Operator):
    """The symplectic form J with upper-right block I and lower-left block −I."""

    serializable: ClassVar[bool] = True

    m: int = static()
    scalar_type: DType = static(default="real")
    transposed: bool = static(default=False)

    @property
    def shape(self):
        return (2 * self.m, 2 * self.m)

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def _transform(self, adjoint):
        return replace(self, transposed=not self.transposed)

    def matvec(self, x):
        return _form_action(x, self.m, action_dtype(self, x), self.transposed)


def symplectic_form(m: int, *, dtype: DType = "real") -> Operator:
    """Return the canonical real 2m × 2m form, mapping (q, p) to (p, −q)."""
    size = static_size(m, "symplectic form half-order")
    if dtype not in (None, "real"):
        dtype = arithmetic_dtype(dtype)
        if dtype.kind not in "fi":
            raise ValueError("symplectic form dtype must be signed and real")
    return SymplecticForm(size, dtype, properties=frozenset((unitary,)))


def _form_action(x, m, dtype, transpose=False):
    x = x if x.dtype == dtype else kernels.astype(x, dtype=dtype)
    if not m:
        return x
    q, p = x[:m], x[m:]
    return kernels.concatenate((-p, q)) if transpose else kernels.concatenate((p, -q))


def _real_even_square(a):
    rows, columns = map(int, a.shape)
    return rows == columns and rows % 2 == 0 and is_real(a.dtype)


@fact(invertible, when=symplectic, where=_real_even_square, proof=_PROOF + "symplectic_invertible")
def symplectic_invertible(a: Operator):
    """A real symplectic operator is square, has even order, and is invertible."""
    return (a,)


@fact(symplectic, when=symplectic, where=_real_even_square, proof=_PROOF + "symplectic_mul")
def symplectic_product(a: Product):
    """A product of real symplectic operators preserves the same form."""
    return a.factors


@fact(symplectic, when=symplectic, where=_real_even_square, proof=_PROOF + "symplectic_inv")
def symplectic_inverse(a: Inverse):
    """The inverse of a symplectic operator preserves the form."""
    return (a.operand,)


@fact(
    symplectic,
    when=symplectic,
    where=lambda a: len(a.terms) == 1 and type(a.weights[0]) in (int, float) and a.weights[0] == -1,
    proof=_PROOF + "symplectic_neg",
)
def symplectic_negation(a: Sum):
    """Negating a real symplectic operator preserves the form."""
    return a.terms


@fact(symplectic, where=_real_even_square, proof=_PROOF + "symplectic_identity")
def symplectic_identity(a: Identity):
    """The real identity of even order is symplectic."""
    return ()


@fact(
    symplectic,
    unitary,
    skew_hermitian,
    where=lambda a: not a.transposed,
    proof=_PROOF + "symplectic_form_properties",
)
def symplectic_form_properties(a: SymplecticForm):
    """J is symplectic and orthogonal, with Jᵀ = −J and J² = −I."""
    return ()


@fact(
    unitary,
    skew_hermitian,
    where=lambda a: a.transposed,
    proof=_PROOF + "symplectic_form_transpose",
)
def symplectic_form_transpose(a: SymplecticForm):
    """The transpose of the standard form is skew-symmetric and orthogonal."""
    return ()


@fact(
    symplectic,
    when=symplectic,
    where=lambda a: a.transposed,
    proof=_PROOF + "symplectic_transpose",
)
def transpose_symplectic_form(a: SymplecticForm):
    """Over the reals, transposing the standard form preserves symplecticity."""
    return (a.T,)


def _hamiltonian_factor(a):
    if a.function.name != "exp" or not _real_even_square(a):
        return None
    if isinstance(a.operand, SymplecticForm):
        return identity(a.shape[0], dtype=a.dtype)
    if isinstance(a.operand, Product) and len(a.operand.factors) > 1:
        factors = a.operand.factors
        if isinstance(factors[0], SymplecticForm):
            return product(*factors[1:])
        if isinstance(factors[-1], SymplecticForm):
            return product(*factors[:-1])
    return None


@fact(
    symplectic,
    when=hermitian,
    where=lambda a: _hamiltonian_factor(a) is not None,
    proof=_PROOF + "symplectic_exp_hamiltonian",
)
def symplectic_exponential(a: Applied):
    """The exponential of JH or HJ is symplectic when H is real symmetric."""
    return (_hamiltonian_factor(a),)


@reduction(Apply, batchable=True, proof=_PROOF + "symplectic_form_apply")
def apply_symplectic_form(a: SymplecticForm, vector):
    """Apply the standard form by swapping coordinate halves and negating one half."""
    return a.matvec(vector)


def _verify_dense(a):
    dtype = logabsdet(a).result(frozenset())[1]
    entries = kernels.astype(a.oriented(a.matrix), dtype=dtype)
    m = int(a.shape[0]) // 2
    if not m:
        return verify(symplectic, a, kernels.all(kernels.isfinite(entries)))
    # The two diagonal blocks of J are zero. In the off-diagonal blocks the
    # signed diagonal entries are +1 and −1, in coordinate order.
    j_entries = _form_action(entries, m, entries.dtype)
    gram = entries.T @ j_entries
    row = kernels.arange(entries, n=2 * m)[:, None]
    column = kernels.arange(entries, n=2 * m)
    j = kernels.where(
        kernels.eq(column - row, m), 1, kernels.where(kernels.eq(row - column, m), -1, 0)
    )
    tolerance = checks.tolerance(2 * m, entries.dtype)
    valid = kernels.all(kernels.isfinite(entries)) & kernels.all(kernels.abs(gram - j) <= tolerance)
    return verify(symplectic, a, valid)


def _certificates(a):
    for part in operators_in(a):
        if isinstance(part, Dense) and symplectic in part.properties:
            yield _verify_dense(part)
        if (
            isinstance(part, Applied)
            and isinstance(h := _hamiltonian_factor(part), Dense)
            and hermitian in properties_of(h)
        ):
            entries = h.oriented(h.matrix)
            tolerance = checks.tolerance(h.shape[0], entries.dtype)
            yield verify(
                hermitian,
                h,
                kernels.all(kernels.isfinite(entries))
                & kernels.all(
                    kernels.abs(entries - entries.T)
                    <= tolerance * kernels.maximum(kernels.abs(entries), kernels.abs(entries.T))
                ),
            )


def _inverse_has_symplectic_coefficient(a):
    return _real_even_square(a.operand) and symplectic in properties_of(a.operand)


@reduction(
    Apply,
    where=_inverse_has_symplectic_coefficient,
    batchable=True,
    proof=_PROOF + "symplectic_inv_formula",
)
def solve_symplectic(a: Inverse, vector):
    """Apply S⁻¹ = −J Sᵀ J by one transpose action and two signed half-swaps."""
    dtype = action_dtype(a, vector)
    m = int(a.shape[0]) // 2
    if isinstance(a.operand, SymplecticForm):
        result = a.operand.T.matvec(vector)
    elif not m:
        result = kernels.astype(vector, dtype=dtype)
    else:
        image = ask(apply(a.operand.T, _form_action(vector, m, dtype)), columns=True)
        result = _form_action(image, m, dtype, transpose=True)
    return guard(result, *_certificates(a.operand))


@reduction(
    LogAbsDet, when=symplectic, where=_real_even_square, proof=_PROOF + "symplectic_det_abs_one"
)
def logabsdet_symplectic(a: Operator):
    """The log absolute determinant of a real symplectic matrix is zero."""
    magnitude = kernels.constant(value=0, dtype=logabsdet(a).result(frozenset())[1])
    return guard(magnitude, *_certificates(a))


@reduction(SLogDet, when=symplectic, where=_real_even_square, proof=_PROOF + "symplectic_det_one")
def slogdet_symplectic(a: Operator):
    """A real symplectic matrix has determinant +1."""
    phase_dtype, magnitude_dtype = (dtype for _, dtype in slogdet(a).result(frozenset()))
    statuses = tuple(_certificates(a))
    return (
        guard(kernels.constant(value=1, dtype=phase_dtype), *statuses),
        guard(kernels.constant(value=0, dtype=magnitude_dtype), *statuses),
    )


rules = (
    symplectic_invertible,
    symplectic_product,
    symplectic_inverse,
    symplectic_negation,
    symplectic_identity,
    symplectic_form_properties,
    symplectic_form_transpose,
    transpose_symplectic_form,
    symplectic_exponential,
    apply_symplectic_form,
    solve_symplectic,
    logabsdet_symplectic,
    slogdet_symplectic,
)
