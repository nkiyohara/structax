"""Determinants and log magnitudes through products, sums and congruences."""

from functools import reduce
from math import log, prod
from operator import add, mul
from typing import Any, cast

import numpy as np

from .. import checks, kernels
from ..calculus.cancellation import resolved_form
from ..calculus.closure_parts import Array, determinant_of_part
from ..errors import Unsupported
from ..fields import array_leaves
from ..ir import Value, ask, guard, require, verify_promise
from ..ir.trace import checked_input
from ..kernels.linalg import mimo_block_slogdet
from ..operators import (
    DFT,
    AppliedFunction,
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Orthonormal,
    Permutation,
    PositiveScalar,
    Product,
    Sum,
    Triangular,
    Zero,
    block,
    block_diag,
    dense,
    diag,
    inv,
    operators_in,
)
from ..operators.expressions import is_real
from ..operators.helpers import weight_dtype, weight_value
from ..properties import hermitian, positive_definite, positive_semidefinite, unitary
from ..queries import (
    LogAbsDet,
    LogDet,
    SLogDet,
    Trace,
    dense_entries,
    diagonal,
    logabsdet,
    logdet,
    real_dtype,
    slogdet,
    trace,
    working_precision,
)
from ..result import Status
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import reduction
from ..rules.forms import (
    unit_block,
)
from ..rules.forwarding import as_original


def _ask_scalar(query: LogDet | LogAbsDet | Trace) -> Value:
    return cast(Value, ask(query))


def _ask_slogdet(a: Operator) -> tuple[Value, Value]:
    return cast(tuple[Value, Value], ask(slogdet(a)))


def _congruence_parts(a: Product) -> tuple[Operator, Operator]:
    parts = factored_forms.congruent_product(a)
    assert parts is not None
    return parts


def _magnitude_of_part(part, operator):
    value = _ask_scalar(logabsdet(part))
    return kernels.astype(value, dtype=logabsdet(operator).output_spec(frozenset())[1])


def _square_congruence(a):
    parts = factored_forms.congruent_product(a)
    return parts is not None and parts[0].shape[0] == parts[0].shape[1]


@reduction(SLogDet, where=_square_congruence, proof="Structax.Closure.det_congr")
def slogdet_congruent(a: Product) -> tuple[Array, Array]:
    """det(X M Xᴴ) = |det X|² det M: the phase is that of det M, and the log magnitude
    is that of M plus twice that of X."""
    basis, middle = _congruence_parts(a)
    phase, magnitude = determinant_of_part(middle, a)
    basis_magnitude = _magnitude_of_part(basis, a)
    return kernels.where(
        kernels.eq(basis_magnitude, -np.inf), 0, phase
    ), magnitude + 2 * basis_magnitude


@reduction(
    SLogDet, where=lambda a: a.shape[0] == a.shape[1], proof="Structax.Closure.slogdet_unitary"
)
def slogdet_orthonormal(a: Orthonormal) -> tuple[Array, Array]:
    """A square matrix with orthonormal columns has |det| = 1 exactly; its phase is that
    of the determinant of the stored matrix."""
    matrix = Dense(a.matrix, orientation=a.orientation)
    phase, _ = _ask_slogdet(matrix)
    return phase, kernels.constant(value=0, dtype=logdet(a).output_spec(frozenset())[1])


@reduction(
    SLogDet,
    when=unitary,
    where=lambda a: not isinstance(a, Identity) and not array_leaves(a),
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    proof="Structax.Closure.slogdet_unitary",
)
def slogdet_unitary_form(a: Leaf, forms):
    """Read the phase of a storage-free unitary transform from its budgeted dense form."""
    stored = forms[0]
    entries = kernels.astype(stored.in_orientation(stored.matrix), dtype=working_precision(a))
    phase, _, finite = mimo_block_slogdet(entries)
    zero = kernels.constant(value=0, dtype=logabsdet(a).output_spec(frozenset())[1])
    return guard(phase, require(finite)), zero


@reduction(SLogDet, proof="Structax.Closure.det_mul")
def slogdet_product(a: Product) -> tuple[Array, Array]:
    """det(A B) = det A · det B for square factors."""
    if not all(int(part.shape[0]) == int(part.shape[1]) for part in a.factors):
        raise Unsupported("the determinant product needs square factors")
    determinants = tuple(determinant_of_part(part, a) for part in a.factors)
    return reduce(mul, (phase for phase, _ in determinants)), reduce(
        add, (magnitude for _, magnitude in determinants)
    )


def _unit_phase(value):
    radius = kernels.abs(value)
    return value / kernels.where(radius > 0, radius, kernels.constant(value=1, dtype=radius.dtype))


def _phase_sources(a, repeat=1):
    """Yield potential angular errors and their multiplicities before powering."""
    if (
        not repeat
        or not int(a.shape[0])
        or isinstance(a, (Identity, Permutation))
        or positive_definite in core.properties_of(a)
    ):
        return
    dtype = working_precision(a)
    if dtype == "real" or isinstance(dtype, np.dtype) and dtype.kind != "c":
        return
    parts = a.operands()
    square_parts = all(p.shape[0] == p.shape[1] for p in parts)
    if square_parts and isinstance(a, (Kronecker, BlockDiagonal)):
        for part, times in _determinant_factors(a):
            yield from _phase_sources(part, repeat * times)
    elif square_parts and isinstance(a, Product):
        for part in a.factors:
            yield from _phase_sources(part, repeat)
    elif isinstance(a, Inverse):
        yield from _phase_sources(a.operand, repeat)
    elif (
        isinstance(a, AppliedFunction)
        and a.function.name == "fractional_matrix_power"
        and float(a.function.exponent).is_integer()
    ):
        yield from _phase_sources(a.operand, repeat * abs(int(a.function.exponent)))
    elif square_parts and isinstance(a, Sum) and len(a.terms) == 1:
        yield a, repeat * int(a.shape[0])
        yield from _phase_sources(a.terms[0], repeat)
    else:
        if a.shape[0] == a.shape[1]:
            yield a, repeat * int(a.shape[0])
        # Rectangular blocks have no determinant but can contain square powers.
        for part in parts:
            yield from _phase_sources(part, repeat)


def _exact_octants(source):
    """Only raw entries can certify angles in multiples of π/4."""
    if isinstance(source, (Diagonal, Triangular)):
        values = _checked_pivots(source)
        if values is None:
            return kernels.constant(value=True, dtype="bool")
    elif isinstance(source, Sum) and len(source.terms) == 1:
        values = weight_value(source.weights[0], working_precision(source))
    elif isinstance(source, Operator):
        return kernels.constant(value=False, dtype="bool")
    else:
        values = source
    x, y = kernels.real(values), kernels.imag(values)
    return kernels.all(
        kernels.eq(x, 0) | kernels.eq(y, 0) | kernels.eq(kernels.abs(x), kernels.abs(y))
    )


def _octant_phase(phase):
    """Remove roundoff from a product already proved to be an eighth root."""

    def component(x):
        one = kernels.constant(value=1, dtype=x.dtype)
        return kernels.where(kernels.abs(x) > 0.5, kernels.where(x > 0, one, -one), 0)

    imaginary = kernels.constant(value=1j, dtype=phase.dtype)
    root = _unit_phase(component(kernels.real(phase)) + imaginary * component(kernels.imag(phase)))
    # Projection must not hide an invalid phase or turn a nonzero into zero.
    return guard(root, require(kernels.abs(phase - root) < 0.25))


def _phase_power(base, exponent, *, source=None, singular=None):
    """Raise a phase without amplifying radial error or trusting a lost angle."""
    if exponent == 0:
        return kernels.constant(value=1, dtype=base.dtype)
    if exponent == 1:
        return base
    if base.dtype.kind != "c":
        return base if exponent % 2 else base * base

    # Each source can contribute O(eps) angle error per occurrence. Include
    # prior powers and repetitions even when each separately fits the budget.
    structured = isinstance(source, Operator)
    sources = tuple(_phase_sources(source)) if structured else ((source, 1),)
    eps = np.finfo(base.dtype).eps
    count = 0
    for part, times in sources:
        count += times
        # Casting a factor's phase to a wider Kronecker result does not
        # recover the precision lost while evaluating that factor.
        if isinstance(part, Operator):
            dtype = working_precision(part)
            if isinstance(dtype, np.dtype):
                eps = max(eps, np.finfo(dtype).eps)
    if 4 * exponent * max(1, count) * eps > np.sqrt(eps):
        if source is None:
            exact = kernels.eq(base, 0)
        else:
            exact = kernels.constant(value=True, dtype="bool")
            for part, _ in sources:
                exact = exact & _exact_octants(part)
        base = guard(base, require(exact if singular is None else exact | singular))
        if structured:
            base = _octant_phase(base)

    # Factor x²-y² so equal components cancel even with fused multiply-add.
    # All subsequent squares of an eighth root stay on the axes. Keep the
    # full exponent in the arithmetic so derivatives still see every factor.
    x, y = kernels.real(base), kernels.imag(base)
    imaginary = kernels.constant(value=1j, dtype=base.dtype)
    power = _unit_phase((x - y) * (x + y) + imaginary * (2 * x * y))
    result = base if exponent & 1 else None
    exponent >>= 1
    while exponent:
        if exponent & 1:
            result = power if result is None else _unit_phase(result * power)
        exponent >>= 1
        if exponent:
            power = _unit_phase(power * power)
    return result


def _determinant_factors(a):
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    if not all(int(p.shape[0]) == int(p.shape[1]) for p in parts):
        raise Unsupported("determinants of individual factors require square factors")
    for axis, part in enumerate(parts):
        repeat = (
            prod(int(p.shape[0]) for i, p in enumerate(parts) if i != axis)
            if isinstance(a, Kronecker)
            else 1
        )
        yield part, repeat


@reduction(SLogDet, proof="Structax.Closure.det_kron")
def slogdet_kron(a: Kronecker | BlockDiagonal) -> tuple[Array, Array]:
    """det(A ⊗ B) = (det A)ⁿ (det B)ᵐ for A of order m and B of order n, and
    det(A ⊕ B) = det A · det B."""
    phases, magnitudes = [], []
    factors = [
        (part, determinant_of_part(part, a), repeat) for part, repeat in _determinant_factors(a)
    ]
    singular = None
    if isinstance(a, Kronecker):
        for _, (phase, _), repeat in factors:
            if repeat:
                zero = kernels.eq(phase, 0)
                singular = zero if singular is None else singular | zero
    for part, (phase, magnitude), repeat in factors:
        phases.append(_phase_power(phase, repeat, source=part, singular=singular))
        magnitudes.append(
            repeat * magnitude if repeat else kernels.constant(value=0, dtype=magnitude.dtype)
        )
    return reduce(mul, phases), reduce(add, magnitudes)


@reduction(SLogDet, proof="Structax.Closure.det_inv")
def slogdet_inverse(a: Inverse) -> tuple[Array, Array]:
    """det(A⁻¹) = (det A)⁻¹."""
    phase, magnitude = _ask_slogdet(a.operand)
    valid = require(kernels.abs(phase) > 0)
    return guard(kernels.conj(phase), valid), guard(-magnitude, valid)


def _checked_pivots(a):
    if isinstance(a, (Identity, Permutation)) or isinstance(a, Triangular) and a.unit:
        return None
    values = a.values if isinstance(a, Diagonal) else kernels.diagonal(a.matrix)
    if a.orientation in ("adjoint", "conjugate"):
        values = kernels.conj(values)
    return guard(values, require(kernels.all(kernels.isfinite(values))))


def _pivot_magnitude(a, values):
    if values is None:
        return kernels.constant(value=0, dtype=logabsdet(a).output_spec(frozenset())[1])
    return kernels.sum(kernels.log(kernels.abs(values)))


@reduction(SLogDet, proof="Structax.Closure.slogdet_leaf")
def slogdet_leaf(a: Diagonal | Triangular | Permutation | Identity) -> tuple[Array, Array]:
    """The determinant of a diagonal or triangular matrix is the product of its
    diagonal, and that of a permutation is its sign."""
    values = _checked_pivots(a)
    magnitude = _pivot_magnitude(a, values)
    if values is None:
        if isinstance(a, Permutation):
            indices = a.checked_indices()
            guards = tuple(g for g in indices.guards if g not in a.indices.guards)
            phase = kernels.astype(kernels.permutation_sign(indices), dtype=working_precision(a))
            return phase, guard(magnitude, *guards) if guards else magnitude
        return kernels.constant(value=1, dtype=working_precision(a)), magnitude
    absolute = kernels.abs(values)
    phase = kernels.prod(
        values
        / kernels.where(absolute > 0, absolute, kernels.constant(value=1, dtype=absolute.dtype))
    )
    return phase, magnitude


@reduction(LogAbsDet, proof="Structax.Closure.logabsdet_slogdet")
def logabsdet_from_slogdet(a: Operator) -> Array:
    """log |det A| is the magnitude part of slogdet A."""
    return _ask_slogdet(a)[1]


@reduction(
    LogAbsDet,
    when=unitary,
    where=lambda a: not isinstance(a, Permutation),
    proof="Structax.Closure.logabsdet_unitary",
)
def logabsdet_unitary(a: Operator) -> Array:
    """|det Q| = 1 for a unitary Q."""
    return kernels.constant(value=0, dtype=logabsdet(a).output_spec(frozenset())[1])


@reduction(
    LogAbsDet,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Closure.det_mul",
)
def logabsdet_product(a: Product) -> Array:
    """log |det(A B)| = log |det A| + log |det B| for square factors."""
    return reduce(add, (_magnitude_of_part(part, a) for part in a.factors))


@reduction(LogAbsDet, proof="Structax.Closure.det_kron")
def logabsdet_kron(a: Kronecker | BlockDiagonal) -> Array:
    """log |det(A ⊗ B)| = n log |det A| + m log |det B| for A of order m and B of order n,
    and log |det(A ⊕ B)| = log |det A| + log |det B|."""
    return _sum_log_magnitudes(a)


def _sum_log_magnitudes(a):
    zero = kernels.constant(value=0, dtype=logabsdet(a).output_spec(frozenset())[1])
    return sum(
        (
            repeat * _magnitude_of_part(part, a)
            for part, repeat in _determinant_factors(a)
            if repeat
        ),
        zero,
    )


@reduction(LogAbsDet, proof="Structax.Closure.det_inv")
def logabsdet_inverse(a: Inverse) -> Array:
    """log |det A⁻¹| = −log |det A|."""
    value = _ask_scalar(logabsdet(a.operand))
    return guard(-value, require(kernels.isfinite(value)))


@reduction(LogDet, when=positive_definite, proof="Structax.Closure.logdet_inverse")
def logdet_inverse(a: Inverse) -> Array:
    """log det(A⁻¹) = −log det A, for positive definite A⁻¹ and so A."""
    return -_ask_scalar(logdet(inv(a)))


@reduction(LogDet, when=positive_definite, proof="Structax.Closure.logdet_kron")
def logdet_kron(a: Kronecker) -> Array:
    """log det(A₁ ⊗ … ⊗ A_k) = Σᵢ (N / nᵢ) log |det Aᵢ| when the product, of side N, is
    positive definite; nᵢ is the side of Aᵢ, and no factor need be positive definite."""
    magnitude = _sum_log_magnitudes(a)
    return guard(
        magnitude,
        require(kernels.ne(magnitude, -np.inf), Status.VIOLATED),
        require(kernels.isfinite(magnitude)),
    )


def _resolved_logdet_pivots(pivots, scale):
    """Reject pivots indistinguishable from zero at their local scale.

    A matrix-size multiplier would reject resolved float32 covariance
    pivots even when the log determinant is accurate.
    """
    magnitude = kernels.abs(pivots)
    threshold = checks.pivot_tolerance(1, magnitude.dtype) * kernels.abs(scale)
    return kernels.all(kernels.isfinite(pivots) & (magnitude > threshold))


def _cholesky_logdet(entries):
    finite = kernels.all(kernels.isfinite(entries))
    if not int(entries.shape[0]):
        return kernels.sum(kernels.real(entries)), finite, finite
    identity = kernels.eye(entries, n=entries.shape[0], dtype=entries.dtype)
    lower = kernels.cholesky(kernels.where(finite, entries, identity))
    pivots = kernels.real(kernels.diagonal(lower))
    definite = checks.hermitian_pairs(entries) & kernels.all(kernels.isfinite(lower))
    definite = definite & kernels.all(pivots > 0)
    magnitude = 2 * kernels.sum(kernels.log(kernels.where(pivots > 0, pivots, 1)))
    resolved = _resolved_logdet_pivots(pivots * pivots, kernels.diagonal(entries))
    return guard(magnitude, require(resolved)), definite, finite


def _checked_logdet_result(a, magnitude, definite, finite):
    valid = verify_promise(positive_definite, a, definite | ~finite)
    return guard(
        as_original(magnitude, real_dtype(a)), valid, require(finite & kernels.isfinite(magnitude))
    )


def _needs_definiteness_check(a):
    # Leave established definiteness to the existing structured and shared factor paths.
    return positive_definite not in core.properties_of(a)


@reduction(
    LogDet,
    where=_needs_definiteness_check,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    proof="Structax.Dense.cholesky",
)
def logdet_checked_dense(a: Operator, forms: Any) -> Array:
    """Check Hermitian positive definiteness in the budgeted dense form."""
    (matrix,) = forms
    entries = kernels.astype(matrix.in_orientation(matrix.matrix), dtype=working_precision(a))
    return _checked_logdet_result(a, *_cholesky_logdet(entries))


@reduction(
    LogDet,
    where=lambda a: (
        _needs_definiteness_check(a) and all(part.shape[0] == part.shape[1] for part in a.factors)
    ),
    forms=lambda a: tuple(
        factored_forms.FormRequest(part, factored_forms.dense)
        for part in a.factors
        if part.shape != (1, 1)
    ),
    proof="Structax.Closure.logdet_kron",
)
def logdet_checked_kron(a: Kronecker, forms: Any) -> Array:
    """Check definiteness of each phase-normalized factor and cancellation of their phases."""
    size = int(a.shape[0])
    if not size:
        return kernels.constant(value=0, dtype=real_dtype(a))
    dtype = working_precision(a)
    magnitude, phase = 0, kernels.constant(value=1, dtype=dtype)
    definite, finite = True, True
    matrices = iter(forms)
    for part, repeat in _determinant_factors(a):
        if part.shape == (1, 1):
            # A scalar factor supplies its only entry without forming a matrix.
            entries = _ask_scalar(trace(part)).reshape((1, 1))
        else:
            matrix = next(matrices)
            entries = matrix.in_orientation(matrix.matrix)
        entries = kernels.astype(entries, dtype=dtype)
        leading = entries[0, 0]
        scale = kernels.component_abs(leading)
        pivot = leading / kernels.where(scale > 0, scale, 1)
        unit = pivot / kernels.where(scale > 0, kernels.abs(pivot), 1)
        normalized = entries * kernels.conj(unit)
        value, valid, resolved = _cholesky_logdet(normalized)
        magnitude += repeat * value
        phase = phase * unit
        definite = definite & valid & (scale > 0)
        finite = finite & resolved
    definite = definite & (
        kernels.abs(phase - 1) <= checks.structure_tolerance(len(a.factors), phase.dtype)
    )
    return _checked_logdet_result(a, magnitude, definite, finite)


@reduction(LogAbsDet, proof="Structax.Closure.logabsdet_leaf")
def logabsdet_leaf(a: Diagonal | Triangular | Permutation | Identity) -> Array:
    """The log |det| of a diagonal or triangular matrix is the sum of the logs of the
    magnitudes of its diagonal; that of a permutation is zero."""
    if isinstance(a, Permutation):
        checked = a.checked_indices()
        guards = tuple(g for g in checked.guards if g not in a.indices.guards)
        value = _pivot_magnitude(a, None)
        return guard(value, *guards) if guards else value
    return _pivot_magnitude(a, _checked_pivots(a))


@reduction(LogAbsDet, where=_square_congruence, proof="Structax.Closure.det_congr")
def logabsdet_congruent(a: Product) -> Array:
    """log |det(X M Xᴴ)| = 2 log |det X| + log |det M|."""
    basis, middle = _congruence_parts(a)
    return 2 * _magnitude_of_part(basis, a) + _magnitude_of_part(middle, a)


@reduction(
    SLogDet, where=lambda a: unit_block(a) is not None, proof="Structax.Closure.det_unit_block"
)
def slogdet_unit_block(a: Block) -> tuple[Array, Array]:
    """det [[I, 0], [C, I]] = det [[I, B], [0, I]] = 1."""
    return kernels.constant(value=1, dtype=working_precision(a)), kernels.constant(
        value=0, dtype=slogdet(a).output_spec(frozenset())[1][1]
    )


@reduction(SLogDet, where=lambda a: len(a.terms) == 1, proof="Structax.Closure.det_smul")
def slogdet_weighted(a: Sum) -> tuple[Array, Array]:
    """det(c A) = cⁿ det A, for a sum of one term."""
    phase, magnitude = _ask_slogdet(a.terms[0])
    (weight,) = a.weights
    weight = weight_value(weight, working_precision(a))
    absolute = kernels.abs(weight)
    unit = _unit_phase(weight)
    order = int(a.shape[0])
    if order == 0:
        return phase, magnitude
    valid = require(kernels.isfinite(weight))
    factor = _phase_power(unit, order, source=weight, singular=kernels.eq(phase, 0))
    return guard(factor * phase, valid), guard(magnitude + order * kernels.log(absolute), valid)


@reduction(
    LogDet,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.blocks),
    proof="Structax.Closure.logdet_blockDiag",
)
def logdet_block_diagonal(a: BlockDiagonal) -> Array:
    """The log determinant of a direct sum is the sum of the blocks' log determinants."""
    return reduce(add, (_ask_scalar(logdet(part)) for part in a.blocks))


def _dense_grid(rows):
    return all(
        isinstance(row[i], Dense)
        and all(isinstance(p, (Dense, Zero)) and p.shape == rows[0][0].shape for p in row)
        and not _isolated(rows, i)
        for i, row in enumerate(rows)
    )


def _isolated(rows, i):
    return all(
        j == i or isinstance(p, Zero) and isinstance(rows[j][i], Zero)
        for j, p in enumerate(rows[i])
    )


def _direct_grid(a):
    # Two-row grids retain both factorizations. For larger grids with
    # a fixed pivot order, expanding every cyclic partition and its forms
    # repeats the same determinant probes and can exhaust the search budget.
    return (
        isinstance(a, Block)
        and positive_definite in a.properties
        and len(a.rows) >= 3
        and all(len(row) == len(a.rows) for row in a.rows)
        and all(
            (p := row[i]) is not None and p.shape[0] == p.shape[1] for i, row in enumerate(a.rows)
        )
        and (_dense_grid(a.rows) or any(_isolated(a.rows, i) for i in range(len(a.rows))))
    )


@reduction(
    LogDet,
    # Delegate direct sums before a factorization can hide a promised grid.
    where=lambda a: (
        not _direct_grid(a)
        and not (
            isinstance(a, BlockDiagonal)
            and any(isinstance(p, Block) and positive_definite in p.properties for p in a.blocks)
        )
    ),
    forms=lambda a: (
        (factored_forms.FormRequest(a, factored_forms.congruence),),
        (factored_forms.FormRequest(a, factored_forms.blockwise),),
    ),
    proof="Structax.Closure.inertia",
)
def logdet_congruent(a: Operator, forms: Any) -> Array:
    """log det(X M Xᴴ) = log det M + 2 log |det X| for square invertible X, where M is a
    real diagonal (a congruence) or a direct sum of blocks (blockwise); with a diagonal
    M it also verifies definiteness, by Sylvester's law of inertia."""
    value = _congruent_logdet(a, forms)
    if isinstance(a, Block) and positive_definite in a.properties:
        # A rounded pivot alone has lost the scale of the subtraction.
        return _guard_block_logdet(a, value)
    return guard_dense_logdet(a, forms[0], value)


def guard_dense_logdet(a, form, value):
    """Validate a stored coefficient against the factor already used by LogDet."""
    if not isinstance(a, Dense) or not int(a.shape[0]):
        return value
    entries = as_original(a.matrix, working_precision(a))
    parts = factored_forms.sqrt_factor.parts(form)
    if parts and isinstance(parts[0], Triangular) and not parts[0].unit:
        # Dense Cholesky already checks finiteness and Hermitian symmetry.
        # A singular Gram matrix can still acquire a positive pivot from roundoff.
        pivots = kernels.real(kernels.diagonal(parts[0].matrix))
        resolved = _resolved_logdet_pivots(pivots * pivots, kernels.diagonal(entries))
        return guard(value, require(resolved))
    finite = kernels.all(kernels.isfinite(entries))
    symmetry = require(checks.hermitian_pairs(entries) | ~finite, Status.VIOLATED)
    value = guard(value, symmetry, require(finite))
    spectrum = factored_forms.congruence.parts(form)
    if spectrum and isinstance(spectrum[1], Diagonal):
        eigenvalues = spectrum[1].values
        scale = kernels.max(kernels.abs(eigenvalues))
        return guard(value, require(_resolved_logdet_pivots(eigenvalues, scale)))
    return value


def _congruence_axes(basis):
    if isinstance(basis, Kronecker):
        for factor in basis.factors:
            yield from _congruence_axes(factor)
    else:
        yield basis


def _real_congruence_spectrum(basis, values):
    """Only modes of the same Fourier transform share a roundoff scale."""
    axes = tuple(_congruence_axes(basis))
    fourier = tuple(i for i, axis in enumerate(axes) if isinstance(axis, DFT))
    if not int(values.shape[0]) or not fourier:
        return kernels.all(kernels.is_zero(kernels.imag(values)))
    shape = tuple(axis.shape[0] for axis in axes)
    length = prod(int(shape[i]) for i in fourier)
    stages = max(1, (length - 1).bit_length())
    tolerance = checks.structure_tolerance(stages, values.dtype)
    # Reduce both sides over the transformed axes, leaving one comparison
    # per stored coordinate so a large diagonal entry cannot mask a small one.
    grid = kernels.reshape(values, shape=shape)
    scale = kernels.max(kernels.component_abs(grid), axis=fourier)
    skew = kernels.max(kernels.abs(kernels.imag(grid)), axis=fourier)
    return kernels.all(2 * skew <= tolerance * scale)


def _congruent_logdet(a, forms):
    (form,) = forms
    basis, middle = factored_forms.congruence.parts(form) or factored_forms.blockwise.parts(form)
    magnitude = _magnitude_of_part(basis, a)
    if statuses := resolved_form(a, form):
        magnitude = guard(magnitude, *statuses)
    if isinstance(middle, Identity):
        return guard(2 * magnitude, _basis_status(a, magnitude))
    finite = kernels.isfinite(magnitude)
    nonsingular = kernels.ne(magnitude, -np.inf)
    if isinstance(middle, Diagonal):
        values = middle.values
        real = kernels.real(values)
        positive = kernels.all(real > 0)
        if values.dtype.kind == "c":
            positive = positive & _real_congruence_spectrum(basis, values)
        resolved = kernels.all(kernels.isfinite(values))
        status = verify_promise(positive_definite, a, (positive | ~resolved) & nonsingular)
        return guard(
            2 * magnitude + kernels.sum(kernels.log(checked_input(real, real > 0))),
            status,
            require(finite & resolved),
        )
    return guard(
        2 * magnitude + _ask_scalar(logdet(middle)),
        require(nonsingular, Status.VIOLATED),
        require(finite),
    )


def _basis_status(a, magnitude):
    """A log magnitude of minus infinity disproves nonsingularity. NaN and overflow
    leave the status unresolved."""
    valid = verify_promise(positive_definite, a, kernels.isfinite(magnitude))
    return kernels.where(magnitude < np.inf, valid, int(Status.UNRESOLVED))


@reduction(
    LogDet,
    where=lambda a: (
        _square_congruence(a)
        and factored_forms.congruence.parts(a) is None
        and factored_forms.blockwise.parts(a) is None
    ),
    proof="Structax.Closure.inertia",
)
def logdet_congruent_product(a: Product) -> Array:
    """A square congruence needs only a planned finite log magnitude for its basis."""
    basis, middle = _congruence_parts(a)
    magnitude = _magnitude_of_part(basis, a)
    return guard(2 * magnitude + _ask_scalar(logdet(middle)), _basis_status(a, magnitude))


def _dense_grid_determinant(rows, a):
    # A positive definite grid admits every leading pivot. Choose one order
    # for the shifted probes instead of searching permutations at every step.
    # Each Schur entry remains subject to the caller's formation limit.
    phase, magnitude = determinant_of_part(rows[0][0], a)
    while len(rows) > 1:
        pivot = inv(rows[0][0])
        rows = [
            [
                part
                if isinstance(row[0], Zero) or isinstance(upper, Zero)
                else dense(ask(dense_entries(part - row[0] @ pivot @ upper)))
                for part, upper in zip(row[1:], rows[0][1:], strict=True)
            ]
            for row in rows[1:]
        ]
        sign, value = determinant_of_part(rows[0][0], a)
        phase, magnitude = phase * sign, magnitude + value
    return phase, magnitude


def _grid_determinant(rows, a):
    if len(rows) >= 3 and _dense_grid(rows):
        return _dense_grid_determinant(rows, a)
    return determinant_of_part(_probe_grid(rows), a)


def _probe_grid(rows):
    # Split off isolated principal blocks before planning the probes. Their
    # order does not affect the determinant (the same permutation on both axes).
    coupled = []
    isolated = []
    for i, row in enumerate(rows):
        if _isolated(rows, i):
            isolated.append(row[i])
        else:
            coupled.append(i)
    if coupled:
        isolated.append(block([[rows[i][j] for j in coupled] for i in coupled]))
    return block_diag(*isolated) if len(isolated) > 1 else isolated[0]


def _shift_diagonal_block(part, floor):
    if part is None or part.shape[0] != part.shape[1]:
        raise Unsupported("the determinant probe needs square diagonal blocks")
    shift = floor * kernels.abs(ask(diagonal(part)))
    # Underflow must not turn the probe into a no-op on any coordinate.
    shift = guard(shift, require(kernels.all((shift > 0) & kernels.isfinite(shift))))
    if isinstance(part, Dense):
        # Update stored entries directly, even when the formation limit
        # excludes materializing a sum of this size.
        entries = part.in_orientation(part.matrix)
        indices = kernels.arange(entries, n=part.shape[0])
        return dense(entries + kernels.where(kernels.eq(indices[:, None], indices), shift, 0))
    return part + diag(shift)


@reduction(
    LogDet,
    when=positive_definite,
    where=lambda a: positive_definite in a.properties,
    proof="Structax.StructuredNorms.logdet_from_slogdet",
)
def logdet_from_slogdet(a: Block) -> Array:
    """Recover a promised block log determinant from a signed Schur reduction.

    The phase must be one up to roundoff. This still relies on positive
    definiteness since an even number of negative eigenvalues also passes.
    """
    if _direct_grid(a):
        phase, magnitude = _grid_determinant(a.rows, a)
    else:
        phase, magnitude = _ask_slogdet(a)
    tolerance = checks.structure_tolerance(a.shape[0], phase.dtype)
    valid = require(kernels.abs(phase - 1) <= tolerance, Status.VIOLATED)
    return _guard_block_logdet(a, guard(magnitude, valid))


def _guard_block_logdet(a: Block, magnitude: Array) -> Array:
    """Probe the original grid without carrying its PD promise into the probes."""
    dtype = working_precision(a)
    tolerance = checks.structure_tolerance(a.shape[0], dtype)
    if len(a.rows) < 2 or any(len(row) != len(a.rows) for row in a.rows):
        raise Unsupported("the determinant probe needs a square block grid")
    # Bound the total perturbation for large grids, keeping the step
    # representable even when 1/n is below the working precision.
    n = int(a.shape[0])
    cap = max(1 / max(1, n), checks.cancellation_tolerance(1, dtype))
    step = min(checks.cancellation_tolerance(n, dtype), cap)

    def probe(amount):
        rows = [list(row) for row in a.rows]
        for i, row in enumerate(rows):
            row[i] = _shift_diagonal_block(row[i], amount)
        sign, value = _grid_determinant(rows, a)
        return guard(value, require(kernels.abs(sign - 1) <= tolerance))

    # For the unit-diagonal scaling of A, each eigenvalue λ contributes
    # log((1 + t/λ)² / (1 + 2t/λ)) to the concavity defect. The linear
    # term cancels even for strongly coupled blocks, while λ ≪ t dominates.
    shifted = probe(step)
    first = shifted - magnitude
    second = probe(2 * step) - shifted
    defect = first - second
    # The increments must be nonnegative and decreasing up to roundoff
    # in the three log magnitudes. Keep the upper cutoff independent of n.
    slack = tolerance + checks.cancellation_tolerance(4, dtype) * kernels.abs(magnitude)
    monotone = (first >= -slack) & (second >= -slack)
    resolved = monotone & (defect >= -slack) & (defect < log(2))
    return guard(magnitude, require(resolved))


@reduction(
    SLogDet,
    when=positive_definite,
    # A signed query on the elimination product or its direct sum must
    # not re-enter guarded logdet through a promised Schur block either.
    where=lambda a: (
        not any(
            isinstance(part, Block) and positive_definite in part.properties
            for part in operators_in(a)
        )
    ),
    proof="Structax.Closure.slogdet_of_posdef",
)
def slogdet_from_logdet(a: Operator) -> tuple[Array, Array]:
    """For a positive definite A, det A > 0, so slogdet A = (1, log det A)."""
    magnitude = _ask_scalar(logdet(a))
    phase = kernels.constant(value=1, dtype=working_precision(a))
    return guard(phase, require(kernels.isfinite(magnitude))), magnitude


def _scale_logdet_part(part, phase):
    """Absorb the phase, or leave it on the smallest part that cannot store it."""
    scaled = _absorb_logdet_phase(part, phase)
    return part * phase if scaled is None else scaled


def _absorb_logdet_phase(part, phase):
    """Move the phase to one factor, preserving the remaining operator structure."""
    if isinstance(part, (Dense, Diagonal)):
        dtype = working_precision(part, phase)
        properties = (
            (hermitian,) if is_real(phase.dtype) and hermitian in core.properties_of(part) else ()
        )
        if isinstance(part, Dense):
            entries = part.in_orientation(part.matrix)
            return dense(phase * kernels.astype(entries, dtype=dtype), *properties)
        entries = part.checked_values()
        if part.orientation in ("adjoint", "conjugate"):
            entries = kernels.conj(entries)
        return diag(phase * kernels.astype(entries, dtype=dtype), *properties)
    if isinstance(part, BlockDiagonal):
        return BlockDiagonal(tuple(_scale_logdet_part(b, phase) for b in part.blocks))
    if isinstance(part, Inverse):
        # For a unit phase u, u X⁻¹ = (conj(u) X)⁻¹.
        return inv(_scale_logdet_part(part.operand, kernels.conj(phase)))
    if (
        isinstance(part, Sum)
        and len(part.terms) == 1
        and type(part.weights[0]) in (int, float, complex)
        and part.weights[0] == -1
    ):
        # Unary negation is represented as a one-term sum.
        return _absorb_logdet_phase(part.terms[0], -phase)
    if isinstance(part, Product) and positive_semidefinite in core.properties_of(part):
        # Keep a Gram product intact for the positive semidefinite scaling rule.
        return None
    if isinstance(part, Product) and _square_congruence(part):
        # Keep the adjoint pair intact so the basis never needs to be formed.
        basis, middle = _congruence_parts(part)
        return basis @ _scale_logdet_part(middle, phase) @ basis.H
    if isinstance(part, (Product, Kronecker)):
        order = range(len(part.factors))
        if isinstance(part, Kronecker):
            order = sorted(order, key=lambda i: isinstance(part.factors[i], Inverse))
        for i in order:
            scaled = _absorb_logdet_phase(part.factors[i], phase)
            if scaled is not None:
                return type(part)((*part.factors[:i], scaled, *part.factors[i + 1 :]))
        if isinstance(part, Kronecker):
            # The checked Kronecker rule requests a budgeted form for each
            # factor. Only the first form needs the extra phase.
            first, *rest = part.factors
            return Kronecker((Sum((phase,), (first,)), *rest))
    return None


@reduction(LogDet, where=lambda a: len(a.terms) == 1, proof="Structax.Closure.logdet_weighted")
def logdet_weighted(a: Sum) -> Array:
    """Positive real scaling adds n log(w) to the positive log determinant.

    For general weights, check the phase together with the operator.
    """
    (w,), (part,) = a.weights, a.terms
    # A real scalar remains real even when the operator has complex entries.
    weight = weight_value(w, real_dtype(a) if is_real(weight_dtype(w)) else working_precision(a))
    finite = kernels.isfinite(weight)
    n = int(a.shape[0])
    if not n:
        return guard(kernels.constant(value=0, dtype=real_dtype(a)), require(finite))

    if (
        factored_forms.positive_literal_weights(a)
        or isinstance(w, PositiveScalar)
        or positive_semidefinite in core.properties_of(part)
    ):
        scale = kernels.real(weight) if weight.dtype.kind == "c" else weight
        valid = scale > 0
        if weight.dtype.kind == "c":
            valid = valid & kernels.eq(kernels.imag(weight), 0)
    else:
        scale = kernels.abs(weight)
        valid = scale > 0
        safe = finite & valid
        phase = checked_input(weight, safe) / checked_input(scale, safe)
        # An unknown phase must not let the substituted unit refute definiteness.
        part = _absorb_logdet_phase(part, kernels.where(finite, phase, np.nan))
        if part is None:
            raise Unsupported("the weight's phase must be checked on the whole operator")

    # Inversion preserves definiteness. Checking the original operands
    # avoids forming each inverse, including in a Kronecker product.
    if isinstance(part, Inverse) or (
        isinstance(part, Kronecker) and all(isinstance(p, Inverse) for p in part.factors)
    ):
        magnitude = -_ask_scalar(logdet(inv(part)))
    else:
        magnitude = _ask_scalar(logdet(part))
    value = n * kernels.log(checked_input(scale, finite & valid)) + magnitude
    return _checked_logdet_result(a, value, valid, finite)


@reduction(
    LogDet,
    where=lambda a: a.function.name == "expm" and hermitian in core.properties_of(a.operand),
    proof="Structax.Closure.logdet_exp",
)
def logdet_exp(a: AppliedFunction) -> Array:
    """The log determinant of a Hermitian exponential is its operand's real trace."""
    value = _ask_scalar(trace(a.operand))
    return guard(
        kernels.real(value), require(kernels.isfinite(value) & kernels.eq(kernels.imag(value), 0))
    )


@reduction(
    LogDet,
    where=lambda a: (
        a.function.name == "fractional_matrix_power"
        and positive_definite in core.properties_of(a.operand)
    ),
    proof="Structax.Closure.logdet_power",
)
def logdet_power(a: AppliedFunction) -> Array:
    """A real power of a positive matrix scales its log determinant."""
    assert a.function.exponent is not None
    return a.function.exponent * _ask_scalar(logdet(a.operand))


@reduction(
    SLogDet,
    where=lambda a: (
        a.function.name == "fractional_matrix_power" and float(a.function.exponent).is_integer()
    ),
    proof="Structax.Closure.slogdet_power",
)
def slogdet_power(a: AppliedFunction) -> tuple[Array, Array]:
    """Integer powers raise the phase and multiply the log magnitude."""
    assert a.function.exponent is not None
    p = int(a.function.exponent)
    if p == 0:
        return kernels.constant(value=1, dtype=working_precision(a)), kernels.constant(
            value=0, dtype=logdet(a).output_spec(frozenset())[1]
        )
    phase, magnitude = _ask_slogdet(a.operand)
    value = _phase_power(phase if p > 0 else kernels.conj(phase), abs(p), source=a.operand)
    if p < 0:
        status = require(kernels.isfinite(magnitude) & kernels.ne(phase, 0))
        return guard(value, status), guard(p * magnitude, status)
    return value, p * magnitude


def _positive_inverse_sum(a):
    from .identities import _inverse_terms

    return _inverse_terms(a) is not None and factored_forms.positive_literal_weights(a)


@reduction(LogDet, where=_positive_inverse_sum, proof="Structax.Closure.logdet_sum_of_inverses")
def logdet_sum_of_inverses(a: Sum) -> Array:
    """The positive inverse sum has determinant det(w₁ B + w₂ A)/(det A det B)."""
    from .identities import _inverse_terms

    first, second = _inverse_terms(a)
    middle = Sum(a.weights, (second, first))
    return _ask_scalar(logdet(middle)) - _ask_scalar(logdet(first)) - _ask_scalar(logdet(second))


rules = (
    logdet_sum_of_inverses,
    logdet_weighted,
    logdet_exp,
    logdet_power,
    slogdet_power,
    logdet_congruent_product,
    slogdet_from_logdet,
    logdet_from_slogdet,
    slogdet_product,
    slogdet_inverse,
    slogdet_leaf,
    slogdet_orthonormal,
    slogdet_unitary_form,
    slogdet_congruent,
    logabsdet_unitary,
    logabsdet_product,
    logabsdet_kron,
    logabsdet_inverse,
    logabsdet_leaf,
    logabsdet_congruent,
    logabsdet_from_slogdet,
    logdet_congruent,
    logdet_inverse,
    logdet_kron,
    logdet_checked_kron,
    logdet_checked_dense,
    logdet_block_diagonal,
    slogdet_kron,
    slogdet_weighted,
    slogdet_unit_block,
)
