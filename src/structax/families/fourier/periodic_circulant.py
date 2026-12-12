"""Periodic restrictions and DFT blocks of circulant matrices."""

from ... import kernels
from ...calculus.unitary_algebra import adjoints as _adjoints
from ...ir import ask, guard
from ...operators import (
    Circulant,
    Identity,
    Kronecker,
    Product,
    Selection,
    Sum,
    circulant,
    dense,
    dft,
    identity,
    mapped_direct_sum,
    same,
)
from ...operators.builders import permutation_from_bijection
from ...queries import SLogDet, slogdet
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction, rewrite
from ...rules.forwarding import as_original

_SUBSAMPLE = "M. Vetterli, IEEE Transactions on ASSP 35 (1987), doi:10.1109/TASSP.1987.1165137"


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
    factored_forms.blockwise,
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
        return Sum((s, w), (identity(d, dtype=unit.dtype), left @ left.H))

    if hasattr(shift, "dtype") or hasattr(weight, "dtype"):
        ones = kernels.ones((m,), dtype=unit.dtype, like=spectrum)
        blocks = mapped_direct_sum(block, grouped[:, :, None], shift * ones, weight * ones)
    else:
        blocks = mapped_direct_sum(block, grouped[:, :, None])
    modes = kernels.reshape(kernels.arange(n=m * d), shape=(d, m)).T
    permutation = permutation_from_bijection(kernels.reshape(modes, shape=(m * d,)))
    basis = dft(m * d).H @ permutation.H
    return basis @ blocks @ basis.H


@reduction(
    SLogDet,
    where=lambda a: _periodic_gram(a) is not None,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.blockwise),),
    proof="Structax.AlgebraExtra.periodic_fourier_blocks",
    reference=_SUBSAMPLE,
)
def slogdet_periodic_gram(a: Sum, forms):
    """The signed determinant is the product of the independent blocks' determinants."""
    _, blocks = factored_forms.blockwise.parts(forms[0])
    phase, magnitude = ask(slogdet(blocks))
    (_, phase_type), (_, real_type) = slogdet(a).output_spec(frozenset())
    return as_original(phase, phase_type), as_original(magnitude, real_type)


rules = (
    subsample_circulant,
    blockwise_periodic_gram,
    slogdet_periodic_gram,
)
