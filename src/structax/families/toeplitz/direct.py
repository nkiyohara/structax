"""Direct reductions for toeplitz operators."""

from typing import Any

from ... import kernels
from ...ir import guard, verify_promise
from ...kernels import structured as structured_kernels
from ...operators import (
    Inverse,
    Operator,
    Toeplitz,
    ToeplitzLevinson,
)
from ...properties import hermitian, positive_definite
from ...queries import (
    Apply,
    DiagonalEntries,
    LogDet,
    diagonal,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction
from ..banded import Banded
from ..fourier import Circulant

Array = Any


@reduction(DiagonalEntries, proof="Structax.Structured.stored_diagonal")
def diagonal_structured(a: Circulant | Toeplitz | Banded, offset: int) -> Array:
    """Read the stored band or repeat the entry of a constant diagonal."""
    if offset:
        _, _, length = diagonal(a, offset).span()
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        if not int(length):
            return kernels.zeros((length,), dtype=a.dtype)
        if isinstance(a, Banded):
            if k not in a.offsets:
                return kernels.zeros((length,), dtype=a.dtype)
            values = kernels.astype(a.bands[a.offsets.index(k)], dtype=a.dtype)
        elif isinstance(a, Circulant):
            values = kernels.broadcast_to(a.column[-k % int(a.shape[0])], shape=(length,))
        else:
            source = a.column if k < 0 or a.row is None else a.row
            if abs(k) >= int(source.shape[0]):
                return kernels.zeros((length,), dtype=a.dtype)
            entry = kernels.astype(source[abs(k)], dtype=a.dtype)
            if k > 0 and a.row is None:
                entry = kernels.conj(entry)
            values = kernels.broadcast_to(entry, shape=(length,))
        return kernels.conj(values) if a.orientation in ("conjugate", "adjoint") else values
    if isinstance(a, Banded):
        values = (
            kernels.astype(a.bands[a.offsets.index(0)], dtype=a.dtype)
            if 0 in a.offsets
            else kernels.zeros((a.shape[0],), dtype=a.dtype)
        )
    else:
        values = kernels.ones((a.shape[0],), dtype=a.dtype) * a.column[0]
    return kernels.conj(values) if a.orientation in ("conjugate", "adjoint") else values


# Hermitian positive definite Toeplitz matrices.


@factorization(
    factored_forms.solvable,
    when=(hermitian, positive_definite),
    verifies=(hermitian, positive_definite),
    proof="Structax.Structured.levinson",
    reference="N. Levinson, J. Math. Phys. 25 (1946); J. Durbin, Rev. Inst. Int. Stat. 28 (1960)",
)
def levinson(a: Toeplitz) -> Operator:
    """The Levinson–Durbin recursion gives the last column of the inverse and the
    prediction error variances of a Hermitian positive definite Toeplitz matrix."""
    column = kernels.pad(a.column, after=a.n - a.column.shape[0])
    holds = kernels.eq(kernels.imag(column[0]), 0)
    if a.row is not None:
        row = kernels.pad(a.row, after=a.n - a.row.shape[0])
        holds = holds & kernels.all(kernels.eq(row[1:], kernels.conj(column[1:])))
    column = kernels.astype(column, dtype=a.dtype)
    last, variances = structured_kernels.levinson(
        guard(column, verify_promise(hermitian, a, holds))
    )
    status = verify_promise(
        positive_definite, a, kernels.all(kernels.isfinite(variances) & (variances > 0))
    )
    return ToeplitzLevinson(
        guard(last, status),
        guard(variances, status),
        orientation=a.orientation,
        properties=frozenset((hermitian, positive_definite)),
    )


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, ToeplitzLevinson),
    proof="Structax.Structured.gohberg_semencul",
    reference=(
        "N. Levinson, J. Math. Phys. 25 (1946); "
        "I. Gohberg and A. Semencul, Matematicheskie Issledovaniya 7 (1972)"
    ),
)
def solve_toeplitz(a: Inverse, vector: Array) -> Array:
    """T⁻¹ x for a Hermitian positive definite Toeplitz T, by the Gohberg–Semencul
    formula T⁻¹ = (L₁ L₁ᴴ − L₂ L₂ᴴ) / δ with triangular Toeplitz L₁ and L₂ built from the
    Levinson recursion: O(n²) once, then four convolutions per right-hand side.
    A variance that is not positive refutes positive definiteness."""
    t = a.operand
    last = kernels.conj(t.last) if t.orientation in ("transpose", "conjugate") else t.last
    first = kernels.conj(kernels.flip(last))
    shifted = kernels.pad(last[:-1], before=1)
    left = Toeplitz(first, first[:1], t.shape[0])
    right = Toeplitz(shifted, shifted[:1], t.shape[0])
    difference = left.matvec(left.H.matvec(vector)) - right.matvec(right.H.matvec(vector))
    return difference / t.variances[-1]


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    proof="Structax.Structured.toeplitz_logdet",
    reference="J. Durbin, Rev. Inst. Int. Stat. 28 (1960)",
)
def logdet_toeplitz(a: ToeplitzLevinson) -> Array:
    """log det T = Σ log σₖ², the prediction error variances of the Levinson–Durbin
    recursion. A variance that is not positive refutes positive definiteness."""
    return kernels.sum(kernels.log(a.variances))


RULES = (
    diagonal_structured,
    levinson,
    solve_toeplitz,
    logdet_toeplitz,
)
