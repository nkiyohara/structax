"""Preconditioners for the iterative methods.

Pass one as `preconditioner=` to a named Krylov method, as in
`stx.methods.CG(preconditioner=incomplete_cholesky_preconditioner(A))`. A preconditioner
changes how fast an iteration converges, never what it converges to: the residual is
still checked against the operator as written. `Nystrom` and `PivotedCholesky` build
one from the operator when the plan runs.
"""

from dataclasses import replace
from math import asin, ceil, cos, hypot, isfinite, log, log1p, pi, prod, sin, sqrt
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .. import kernels
from ..backends import array_dtype, backend_of, canonical_dtype, register_kinds
from ..calculus.derivatives import apply_pullback
from ..calculus.structured import circulant_column
from ..checks import within_tolerance
from ..errors import Unsupported
from ..families.toeplitz.algorithms import bccb_preconditioner
from ..fields import array_leaves
from ..generic.schur import schur_axes
from ..ir import ask, guard, measure, require
from ..ir.trace import current
from ..kernels import streams
from ..kernels.library import Kernels
from ..methods import ADI, Nystrom, PivotedCholesky, iteration_tolerance, shift_sequence_length
from ..operators import (
    Array,
    Banded,
    Block,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Toeplitz,
    Triangular,
    Zero,
    block,
    block_diag,
    circulant,
    dense,
    diag,
    identity,
    inv,
)
from ..operators.capabilities import principal_slice, supports
from ..properties import (
    assume,
    hermitian,
    implied,
    positive_definite,
    positive_semidefinite,
    symmetric,
)
from ..queries import Apply, apply, solve, working_precision
from ..result import Status
from ..rules.core import Pullback, derivative, infer, reduction

__all__ = [
    "block_jacobi_preconditioner",
    "block_schur_preconditioner",
    "chan_preconditioner",
    "strang_preconditioner",
    "bccb_preconditioner",
    "kronecker_nearest_preconditioner",
    "incomplete_cholesky_preconditioner",
    "adaptive_nystrom_preconditioner",
    "Nystrom",
    "PivotedCholesky",
]


def __dir__() -> list[str]:
    return sorted(__all__)


def _builder():
    try:
        return current()
    except LookupError:
        return None


def _action(a, x):
    return ask(apply(a, x)) if _builder() is not None else a.matvec(x)


def _off_diagonals(a):
    lower = kernels.pad(a.column[1:], after=a.n - a.column.shape[0])
    upper = (
        kernels.conj(lower) if a.row is None else kernels.pad(a.row[1:], after=a.n - a.row.shape[0])
    )
    return lower, upper


def toeplitz_circulant_column(a: Toeplitz, *, kind: Literal["chan", "strang"] = "chan"):
    """The Chan or Strang approximation column, before orientation and promises.

    Shared by explicit constructors and symbolic automatic preconditioner trials.
    All arithmetic uses kernels so eager arrays and traced values agree.
    """
    n = int(a.n)
    lower, upper = _off_diagonals(a)
    if kind == "strang":
        half = (n - 1) // 2
        middle = kernels.pad(lower[:half], after=int(n % 2 == 0))
        return kernels.concatenate((a.column[:1], middle, kernels.flip(upper[:half])))
    if kind != "chan":
        raise ValueError(f"unknown Toeplitz circulant approximation {kind!r}")
    counts = n - kernels.arange(a.column, n=a.n)[1:]
    fractional = a.dtype.kind in "fc"
    dtype = np.result_type(a.dtype, np.float32) if fractional else "real"
    weights = kernels.div(kernels.astype(counts, dtype=dtype), n)
    sides = kernels.add(kernels.mul(weights, lower), kernels.flip(kernels.mul(weights, upper)))
    if fractional and dtype != a.dtype:
        sides = kernels.astype(sides, dtype=a.dtype)
    return kernels.concatenate((a.column[:1], sides))


def strang_preconditioner(a: Operator) -> Circulant:
    """Keep the central Toeplitz diagonals in a circulant (G. Strang, 1986).

    At even orders the tied middle diagonal is set to zero.
    """
    if not isinstance(a, Toeplitz):
        raise TypeError("strang_preconditioner needs a Toeplitz operator")
    column = toeplitz_circulant_column(a, kind="strang")
    properties = implied(a.properties).intersection((hermitian, symmetric))
    return Circulant(column, orientation=a.orientation, properties=properties)


def chan_preconditioner(a: Operator) -> Circulant:
    """Build the nearest circulant in Frobenius norm (T. F. Chan, 1988).

    Averaging the cyclic conjugates preserves positive definiteness.
    """
    if not isinstance(a, Toeplitz):
        raise TypeError("chan_preconditioner needs a Toeplitz operator")
    column = toeplitz_circulant_column(a, kind="chan")
    properties = implied(a.properties).intersection(
        (hermitian, symmetric, positive_semidefinite, positive_definite)
    )
    return Circulant(column, orientation=a.orientation, properties=properties)


def _stored_diagonal(a, like):
    if isinstance(a, Identity):
        return kernels.ones((a.shape[0],), dtype=a.dtype, like=like)
    if isinstance(a, Diagonal):
        return a.in_orientation(a.values)
    if isinstance(a, (Dense, Triangular)):
        values = kernels.diagonal(a.matrix)
        if a.orientation in ("conjugate", "adjoint"):
            values = kernels.conj(values)
        if isinstance(a, Triangular) and a.unit:
            return kernels.ones(values.shape, dtype=values.dtype, like=values)
        return values
    if isinstance(a, Banded) and 0 in a.offsets:
        return a.in_orientation(_as_dtype(a.bands[a.offsets.index(0)], a.dtype))
    if isinstance(a, (Circulant, Toeplitz)):
        entry = a.in_orientation(_as_dtype(a.column[:1], a.dtype))
        return kernels.broadcast_to(entry, shape=(a.shape[0],))
    raise ValueError("pass schur= when the pivot has no stored diagonal and D is zero")


def block_schur_preconditioner(
    a: Operator, *, schur: Operator | None = None, form: str = "diagonal"
) -> Operator:
    """Build a block preconditioner (Murphy, Golub and Wathen, 2000).

    Use the supplied approximation to the Schur complement. By default use a
    structurally nonzero D, or D - C diag(1 / diag(A)) B when D is a zero block
    and A has a stored diagonal. Use "diagonal", "upper", or "lower" form.
    """
    if not isinstance(a, Block) or len(a.rows) != 2 or len(a.rows[0]) != 2:
        raise TypeError("block_schur_preconditioner needs a 2 by 2 Block operator")
    (pivot, upper), (lower, end) = a.rows
    if pivot.shape[0] != pivot.shape[1] or end.shape[0] != end.shape[1]:
        raise ValueError("block_schur_preconditioner needs square diagonal blocks")
    if form not in ("diagonal", "upper", "lower"):
        raise ValueError('form must be "diagonal", "upper", or "lower"')
    if schur is None:
        if isinstance(end, Zero):
            values = _stored_diagonal(pivot, _source(a))
            schur = -(lower @ diag(kernels.div(1, values)) @ upper)
        else:
            schur = end
    if not isinstance(schur, Operator) or schur.shape != end.shape:
        raise ValueError(f"schur must be an operator of shape {end.shape}")
    if form == "diagonal":
        return block_diag(pivot, schur)
    if form == "upper":
        return block(((pivot, upper), (None, schur)))
    return block(((pivot, None), (lower, schur)))


def _positive_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 1


def _nonnegative(value):
    return isinstance(value, Real) and isfinite(value) and value >= 0


def _adjoint(x):
    return kernels.transpose(kernels.conj(x))


def _projected_eigh(gram):
    """Diagonalize a normalized Hermitian projection and check its two promises."""
    finite = kernels.all(kernels.isfinite(gram))
    gram = kernels.where(finite, gram, 0)
    scale = kernels.max(kernels.abs(gram))
    scale = kernels.where(scale > 0, scale, 1)
    gram = gram / scale
    adjoint = _adjoint(gram)
    eigenvalues, vectors = kernels.eigh((gram + adjoint) / 2)
    roundoff = 8 * int(gram.shape[0]) * float(np.finfo(canonical_dtype(eigenvalues)).eps)
    valid = (kernels.max(kernels.abs(gram - adjoint)) <= roundoff) & (eigenvalues[0] >= -roundoff)
    return eigenvalues, vectors, scale, roundoff, valid, finite


def adaptive_nystrom_preconditioner(
    a: Operator, *, max_rank, key, rtol=1e-2, block_size=8, shift=None
) -> Operator:
    """Build an SPD inverse preconditioner from a bounded Nyström sketch.

    Draw Gaussian blocks from key. Once the smallest projected eigenvalue is at
    most rtol times the largest, mask later blocks at their fixed shapes. The
    effective rank also drops Nyström eigenvalues below that relative tolerance.
    Pass the returned inverse operator to CG or LOBPCG as its preconditioner.

    Frangella, Tropp and Udell, SIAM J. Matrix Anal. Appl. 44 (2023), §5.
    """
    settings = Nystrom(max_rank, key=key, shift=shift)
    if not _positive_integer(block_size) or not _nonnegative(rtol):
        raise ValueError(
            "adaptive_nystrom_preconditioner needs positive block_size and finite nonnegative rtol"
        )
    n, m = map(int, a.shape)
    rank = int(settings.rank)
    if n != m or rank >= n:
        raise ValueError(
            "adaptive_nystrom_preconditioner requires max_rank below the operator order"
        )
    builder = _builder()
    if builder is None:
        from ..generic.catalog import core_rules

        properties = infer(a, core_rules)
    else:
        properties = builder.properties(a)
    if positive_semidefinite not in properties:
        raise Unsupported(
            "adaptive_nystrom_preconditioner needs a positive semidefinite coefficient"
        )

    sizes = tuple(min(block_size, rank - i) for i in range(0, rank, block_size))
    key = kernels.fold_in(settings.key, tag=streams.ADAPTIVE_NYSTROM)
    keys = kernels.split_key(key, count=len(sizes))
    draws = tuple(
        kernels.normal(k, shape=(n, size), dtype=working_precision(a))
        for k, size in zip(keys, sizes, strict=True)
    )
    omega, _ = kernels.qr(kernels.concatenate(draws, axis=1))
    blocks = kernels.split(omega, sizes=sizes, axis=1)
    active = kernels.ones((), dtype=bool, like=omega)
    images, projections, masks = [], [], []
    adjoint = _adjoint(omega)
    width = 0
    for size, basis in zip(sizes, blocks, strict=True):
        masks.append(kernels.broadcast_to(active, shape=(size,)))
        image = _action(a, kernels.where(active, basis, 0))
        images.append(image)
        projections.append(kernels.matmul(adjoint, image))
        width += size
        if width < rank and rtol > 0:
            gram = kernels.concatenate(projections, axis=1)[:width]
            values, _, _, _, _, _ = _projected_eigh(gram)
            active = active & (values[0] > rtol * values[-1])

    sketch = kernels.concatenate(images, axis=1)
    gram = kernels.concatenate(projections, axis=1)
    # Project the Gram matrix onto the active columns on both sides.
    used = kernels.concatenate(masks)
    gram = kernels.where(used[:, None], gram, 0)
    spectrum, rotation, scale, roundoff, valid, finite_gram = _projected_eigh(gram)
    retained = spectrum > roundoff * kernels.maximum(spectrum[-1], 0)
    roots = kernels.sqrt(kernels.where(retained, spectrum, 1))
    normalized = kernels.matmul(sketch / scale, rotation) / roots
    normalized = kernels.where(retained, normalized, 0)
    finite_sketch = kernels.all(kernels.isfinite(normalized))
    vectors, singular, _ = kernels.svd(kernels.where(finite_sketch, normalized, 0))
    eigenvalues = singular * singular
    keep = eigenvalues > rtol * eigenvalues[0]
    discarded = kernels.max(kernels.where(keep, 0, eigenvalues))
    tail = kernels.where(kernels.all(keep), eigenvalues[-1], discarded)
    eigenvalues = kernels.where(keep, eigenvalues, 0)
    regularizer = kernels.maximum(
        rtol * eigenvalues[0], roundoff * kernels.maximum(1, eigenvalues[0])
    )
    if settings.shift is not None:
        regularizer = kernels.maximum(
            settings.shift / scale, roundoff * kernels.maximum(1, eigenvalues[0])
        )
    correction = kernels.where(keep, (tail - eigenvalues) / (eigenvalues + regularizer), 0)
    finite = finite_gram & finite_sketch & kernels.all(kernels.isfinite(correction))
    if builder is None:
        correction = kernels.where(valid & finite, correction, float("nan"))
    else:
        consistent = kernels.where(finite_gram, valid, True)
        correction = guard(correction, require(consistent, Status.VIOLATED), require(finite))
    basis = dense(vectors)
    inverse = identity(n, dtype=canonical_dtype(omega)) + basis @ diag(correction) @ basis.H
    return inv(assume(inverse, positive_definite))


_ADI_REFERENCE = (
    "D. W. Peaceman and H. H. Rachford, J. SIAM 3 (1955); "
    "D. Fortunato and A. Townsend, IMA J. Numer. Anal. 40 (2020), §2"
)


def _jacobi_midpoints(complement, count):
    """Jacobi dn, sn and cn at odd half steps of K by AGM (DLMF §22.20)."""
    arithmetic, geometric = 1.0, complement
    ratios = []
    while arithmetic - geometric > 2e-16 * arithmetic:
        mean = (arithmetic + geometric) / 2
        ratios.append((arithmetic - geometric) / (2 * mean))
        geometric = sqrt(arithmetic * geometric)
        arithmetic = mean
    for j in range(count):
        phase = (2 ** len(ratios)) * pi * (2 * j + 1) / (4 * count)
        for ratio in reversed(ratios):
            phase = (phase + asin(ratio * sin(phase))) / 2
        sn, cn = sin(phase), cos(phase)
        yield hypot(cn, complement * sn), sn, cn


def _bounded_shifts(bounds, rtol, max_iterations):
    (a, b), (lo, hi) = bounds
    c, d, sign = -hi, -lo, 1
    if a > d:
        a, b, c, d, sign = -b, -a, -d, -c, -1
    if a == b or c == d:
        pair = sign * (a / 2 + b / 2), sign * (c / 2 + d / 2)
        for _ in range(max_iterations or 1):
            yield pair
        return

    magnitude = max(map(abs, (a, b, c, d)))

    def span(lo, hi):
        length = hi - lo
        return length / magnitude if isfinite(length) else hi / magnitude - lo / magnitude

    outer = span(a, d)
    gap = span(b, c)
    if not gap:
        raise Unsupported("ADI bounds have an unresolved separation; pass explicit shifts")

    # Map [-alpha, -1] and [1, alpha] to [a, b] and [c, d] by a Möbius map.
    left_width, right_width = span(a, b), span(c, d)
    cross_excess = (left_width / outer) * (right_width / gap)
    root = sqrt(cross_excess) + sqrt(1 + cross_excess)
    complement = (1 / root) ** 2
    if not complement:
        raise Unsupported("ADI bounds have an unresolved cross-ratio; pass explicit shifts")
    if max_iterations is None:
        log_ratio = log(16) + log1p(cross_excess)
        log_error = log(4) - log(max(rtol, 2e-16)) + log(outer) - log(gap)
        count = max(1, ceil(log_ratio * log_error / pi**2))
    else:
        count = max_iterations

    # Use barycentric distances to the outer endpoints on each interval.
    # Computing 1 - dn directly loses accuracy for nearly collapsed intervals.
    left_scale = left_width * complement / gap
    right_gap = span(a, c) / outer
    for dn, sn, cn in _jacobi_midpoints(complement, count):
        scale = 2 * (1 + complement) / ((complement + dn) * (1 + dn))
        left = left_scale * scale * sn**2
        p_fraction = left / (1 + left)
        right = scale * cn**2 * right_gap
        right_complement = ((1 + complement) * sn / (1 + dn)) ** 2
        q_fraction = right / (right_complement + right)
        p = (1 - p_fraction) * a + p_fraction * c
        q = (1 - q_fraction) * c + q_fraction * d
        yield sign * p, sign * q


def _shift_vectors(method, rtol):
    if method.bounds is not None:
        return tuple(zip(*_bounded_shifts(method.bounds, rtol, method.max_iterations), strict=True))
    if method.shifts is None:
        raise Unsupported("pass ADI shifts=(p, q) or bounds=((a_min, a_max), (b_min, b_max))")
    return method.shifts


def _adi_regions(step, solution, left, right):
    parameters = ((solution, solution.shape), (left, ()), (right, ()))
    return (kernels.RegionArgument(0, "step", parameters, left.shape[0]),)


@kernels.kernel(
    result=lambda step, x, p, q: ((x.shape, x.dtype), ((), "index")),
    flops=lambda step, x, p, q: p.shape[0] * (1 + sum(i.work.flops for i in step.body)),
    memory=lambda step, x, p, q: (
        2 * prod(x.shape) + sum(i.work.stored_entries for i in step.body) + 1
    ),
    regions=_adi_regions,
    kind="iteration",
)
def _adi_scan(step, solution, left, right):
    """Carry one iterate and the worst shifted solve status."""


@kernels.kernel(
    result=lambda like, *, values, dtype: ((len(values),), dtype),
    flops=lambda like, *, values, dtype: 0,
)
def _adi_shift_array(like, *, values, dtype):
    """Load a precomputed shift vector."""


def _shift_vector(values, rhs, count, dtype):
    if isinstance(values, tuple):
        return _adi_shift_array(rhs, values=values[:count], dtype=dtype)
    if shift_sequence_length(values) is None:
        return kernels.broadcast_to(_as_dtype(values, dtype), shape=(count,))
    return _as_dtype(values, dtype)[:count]


def _as_dtype(value, dtype):
    if hasattr(value, "shape"):
        return kernels.astype(value, dtype=dtype) if value.dtype != dtype else value
    return kernels.constant(value=value, dtype=dtype)


def _shifted_axis(axis, weight, shift, dtype):
    """Build w A + s I using the axis's structured diagonal where available."""
    n = axis.shape[0]
    if isinstance(axis, Banded):
        bands = {offset: _as_dtype(band, dtype) for offset, band in zip(axis.offsets, axis.bands)}
        if axis.orientation in ("transpose", "adjoint"):
            bands = {-offset: band for offset, band in bands.items()}
        if axis.orientation in ("conjugate", "adjoint"):
            bands = {offset: kernels.conj(band) for offset, band in bands.items()}
        bands = {offset: weight * band for offset, band in bands.items()}
        bands[0] = bands[0] + shift if 0 in bands else kernels.broadcast_to(shift, shape=(n,))
        return Banded(tuple(bands.values()), tuple(bands))
    if isinstance(axis, Circulant):
        column = weight * _as_dtype(circulant_column(axis), dtype)
        return circulant(kernels.concatenate((column[:1] + shift, column[1:])))
    if isinstance(axis, Diagonal):
        return diag(weight * _as_dtype(axis.in_orientation(axis.values), dtype) + shift)
    if isinstance(axis, Identity):
        return diag(kernels.broadcast_to(weight + shift, shape=(n,)))
    return axis * weight + identity(n, dtype=dtype) * shift


@reduction(
    Apply,
    method=ADI,
    proof="Structax.Preconditioning.adi_step",
    reference=_ADI_REFERENCE,
)
def solve_adi(a: Inverse, vector: Array, method: ADI) -> Array:
    """Solve a weighted Kronecker sum by alternating shifted axis solves.
    Check the final residual on the original coefficient."""
    axes = schur_axes(a)
    if axes is None:
        raise Unsupported("ADI needs w1 (A ⊗ I) + w2 (I ⊗ B)")
    (left, right), (left_weight, right_weight) = axes
    dtype = current().descriptions(apply(a, vector))[0][1]
    rtol = iteration_tolerance(method, dtype)
    shifts = _shift_vectors(method, rtol)
    length = next((n for v in shifts if (n := shift_sequence_length(v)) is not None), None)
    count = min(length, method.max_iterations or length) if length else method.max_iterations or 1
    arithmetic = np.result_type(
        dtype,
        *(
            np.complex64
            for values in shifts
            for shift in (values if isinstance(values, tuple) else (values,))
            if array_dtype(shift if hasattr(shift, "dtype") else type(shift)).kind == "c"
        ),
    )
    rhs = _as_dtype(vector, arithmetic)
    m, n = left.shape[0], right.shape[0]
    width = vector.shape[1:]
    grid = (m, n, *width)
    solution = kernels.zeros(vector.shape, dtype=arithmetic, like=rhs)

    def on_axis(action, values, transpose):
        values = kernels.reshape(values, shape=grid)
        if transpose:
            values = kernels.moveaxis(values, source=0, destination=1)
        shape = values.shape
        columns = shape[1] * (width[0] if width else 1)
        result = action(kernels.reshape(values, shape=(shape[0], columns)))
        result = kernels.reshape(result, shape=shape)
        if transpose:
            result = kernels.moveaxis(result, source=0, destination=1)
        return kernels.reshape(result, shape=vector.shape)

    left_weight = _as_dtype(left_weight, arithmetic)
    right_weight = _as_dtype(right_weight, arithmetic)

    def step(solution, p, q):
        b_x = on_axis(lambda x: ask(apply(right, x)), solution, True)
        first = rhs - (right_weight * b_x + q * solution)
        left_shifted = _shifted_axis(left, left_weight, -q, arithmetic)
        half = on_axis(lambda x: ask(solve(left_shifted, x)), first, False)
        a_x = on_axis(lambda x: ask(apply(left, x)), half, False)
        second = rhs - (left_weight * a_x - p * half)
        right_shifted = _shifted_axis(right, right_weight, p, arithmetic)
        return on_axis(lambda x: ask(solve(right_shifted, x)), second, True)

    solution = _adi_scan(
        step, solution, *(_shift_vector(v, rhs, count, arithmetic) for v in shifts)
    )

    if dtype.kind != "c" and arithmetic.kind == "c":
        solution = kernels.real(solution)
    ax = ask(apply(a.operand, solution), per_column=True)
    converged = within_tolerance(ax, vector, rtol, method.atol)
    measure("iterations", kernels.ones(width, dtype="index", like=rhs) * count)
    return guard(solution, require(converged, Status.NOT_CONVERGED, per_column=True))


def is_adi(query):
    return isinstance(query.method, ADI)


@derivative(
    Apply,
    specializes=apply_pullback,
    where=is_adi,
    proof="Structax.Derivatives.apply",
    reference=_ADI_REFERENCE,
)
def adi_pullback(query: Apply, value: Array, cotangent: Array) -> Pullback:
    """Solve the adjoint equation using conjugated shifts."""
    return apply_pullback.body(replace(query, method=query.method._adjoint()), value, cotangent)


def block_jacobi_preconditioner(a: Operator, block_size=None) -> Operator:
    """Diagonal-block approximation M; solvers apply M⁻¹ blockwise.

    Only thin coordinate products are used for unpartitioned operators.
    Algebra: Structax.RandNLA.block_jacobi_inverse_diagonal.
    """
    from ..families.block_banded.operators import BlockBanded
    from ..operators import BlockDiagonal

    if a.shape[0] != a.shape[1]:
        raise ValueError("block Jacobi needs a square operator")
    properties = implied(a.properties).intersection((positive_definite, hermitian, symmetric))
    if block_size is not None and not _positive_integer(block_size):
        raise ValueError("block_size must be a positive integer")
    if a.shape[0] == 0 or (block_size is not None and block_size >= a.shape[0]):
        return a
    if block_size is None and isinstance(a, BlockDiagonal):
        parts = a.blocks
    elif block_size is None and isinstance(a, Block):
        if len(a.rows) != len(a.rows[0]):
            raise ValueError("block Jacobi needs a square block partition")
        parts = tuple(row[i] for i, row in enumerate(a.rows))
    elif block_size is None and isinstance(a, BlockBanded):
        if a.blocks[0] != a.blocks[1] or a.bands[0].shape[1] != a.bands[0].shape[2]:
            raise ValueError("block Jacobi needs square diagonal blocks")
        if 0 not in a.offsets:
            raise ValueError("block Jacobi requires a stored diagonal band")
        band = a.bands[a.offsets.index(0)]
        parts = tuple(a.in_orientation(dense(band[i])) for i in range(a.blocks[0]))
    else:
        if block_size is None:
            raise ValueError("provide block_size for an unpartitioned operator")
        n = int(a.shape[0])
        indices = kernels.arange(_source(a), n=n)
        parts = []
        for start in range(0, n, block_size):
            stop = min(n, start + block_size)
            if supports(a, principal_slice) and _builder() is not None:
                part = principal_slice(a, start, stop, kernels.constant(value=0, dtype="index"))
            else:
                units = kernels.transpose(
                    kernels.one_hot(indices[start:stop], n=n, dtype=working_precision(a))
                )
                part = dense(_action(a, units)[start:stop])
            parts.append(part)
    if any(part.shape[0] != part.shape[1] for part in parts):
        raise ValueError("block Jacobi needs square diagonal blocks")
    return assume(block_diag(*(assume(part, *properties) for part in parts)), *properties)


def kronecker_nearest_preconditioner(a: Operator) -> Operator:
    """Nearest two-factor Kronecker product via a thin rearrangement SVD.

    Van Loan and Pitsianis (1993). The core order is the number of summands;
    the full Kronecker matrix is never formed. Fix the common phase of PD
    factors using their traces. Algebra: Structax.SelectionLowRank.thin_svd.
    """
    from ..operators import Kronecker, Sum, kron

    if isinstance(a, Kronecker):
        return a
    if not isinstance(a, Sum) or any(
        not isinstance(term, Kronecker) or len(term.factors) != 2 for term in a.terms
    ):
        raise TypeError("nearest Kronecker needs a sum of two-factor Kronecker products")
    shapes = tuple(f.shape for f in a.terms[0].factors)
    if any(tuple(f.shape for f in term.factors) != shapes for term in a.terms):
        raise ValueError("Kronecker factors must have matching shapes")
    columns = [[], []]
    for weight, term in zip(a.weights, a.terms, strict=True):
        for side, factor in enumerate(term.factors):
            indices = kernels.arange(_source(a), n=factor.shape[1])
            units = kernels.one_hot(indices, n=factor.shape[1], dtype=working_precision(a))
            value = _action(factor, units)
            value = kernels.reshape(value, shape=(prod(factor.shape), 1))
            columns[side].append(weight * value if side == 0 else kernels.conj(value))
    left, lr = kernels.qr(kernels.concatenate(tuple(columns[0]), axis=1))
    right, rr = kernels.qr(kernels.concatenate(tuple(columns[1]), axis=1))
    u, s, vh = kernels.svd(lr @ _adjoint(rr))
    x = kernels.reshape((left @ u[:, :1]) * kernels.sqrt(s[0]), shape=shapes[0])
    y = kernels.reshape((vh[:1] @ _adjoint(right)) * kernels.sqrt(s[0]), shape=shapes[1])
    pd = all(positive_definite in implied(f.properties) for t in a.terms for f in t.factors)
    pd = pd and all(isinstance(w, Real) and w > 0 for w in a.weights)
    if pd:
        trace = kernels.sum(kernels.diagonal(x))
        phase = trace / kernels.where(kernels.abs(trace) > 0, kernels.abs(trace), 1)
        x, y = x * kernels.conj(phase), y * phase
        x, y = (x + _adjoint(x)) / 2, (y + _adjoint(y)) / 2
    properties = (positive_definite,) if pd else ()
    return kron(dense(x, *properties), dense(y, *properties))


def incomplete_cholesky_preconditioner(a: Operator) -> Operator:
    """Return L Lᴴ with zero-fill incomplete Cholesky in the input lower pattern.

    Nonpositive or nonfinite pivots are guarded UNRESOLVED; no unrequested
    shift is introduced. Dynamic COO coordinates are frozen on eager calls;
    use static_sparse for a traced factory. Algebra: Structax.RandNLA.ic0_entry.
    """
    from ..families.sparse.direct.analysis import (
        SparseTriangular,
        StaticSparse,
        static_sparse,
        stored_values,
    )
    from ..operators import Sparse

    if isinstance(a, Sparse):
        if _builder() is not None or not all(
            backend_of(x).is_concrete(x) for x in (a.rows, a.cols)
        ):
            raise Unsupported("IC(0) needs static coordinates while tracing; use static_sparse")
        rows, cols = (tuple(map(int, x.tolist())) for x in (a.rows, a.cols))
        a = replace(
            static_sparse(a.values, rows, cols, a.size, *a.properties), orientation=a.orientation
        )

    if a.shape[0] != a.shape[1]:
        raise ValueError("IC(0) needs a square operator")
    n = int(a.shape[0])
    entries = {}
    if isinstance(a, Banded):
        for offset, band in zip(a.offsets, a.bands, strict=True):
            offset = -offset if a.orientation in ("transpose", "adjoint") else offset
            band = kernels.conj(band) if a.orientation in ("conjugate", "adjoint") else band
            for p in range(int(band.shape[0])):
                i, j = (p - offset, p) if offset < 0 else (p, p + offset)
                if i >= j:
                    entries[i, j] = band[p]
    elif isinstance(a, StaticSparse):
        values = stored_values(a, dtype=working_precision(a))
        rows, cols = (
            (a.cols, a.rows) if a.orientation in ("transpose", "adjoint") else (a.rows, a.cols)
        )
        for p, (i, j) in enumerate(zip(rows, cols, strict=True)):
            if i >= j:
                entries[i, j] = entries.get((i, j), 0) + values[p]
    else:
        raise TypeError("IC(0) needs Banded, Sparse or StaticSparse storage")
    if not n or any((i, i) not in entries for i in range(n)):
        raise ValueError("IC(0) requires a nonempty stored diagonal")
    factor = {}
    valid = kernels.ones((), dtype="bool", like=_source(a))
    if isinstance(a, StaticSparse):
        valid = valid & kernels.all(kernels.isfinite(a.values))
    for i in range(n):
        columns = sorted(j for row, j in entries if row == i)
        for j in columns:
            common = (p for p in range(j) if (i, p) in factor and (j, p) in factor)
            residual = entries[i, j] - sum(
                factor[i, p] * kernels.conj(factor[j, p]) for p in common
            )
            if i == j:
                real = kernels.real(residual)
                valid = valid & (real > 0) & kernels.isfinite(residual)
                valid = valid & (
                    kernels.abs(kernels.imag(residual))
                    <= 8 * np.finfo(a.dtype).eps * kernels.abs(real)
                )
                factor[i, j] = kernels.sqrt(kernels.where(real > 0, real, 1))
            else:
                factor[i, j] = residual / factor[j, j]
    pattern = sorted(factor)
    values = kernels.concatenate(tuple(kernels.reshape(factor[p], shape=(1,)) for p in pattern))
    values = (
        kernels.where(valid, values, float("nan"))
        if _builder() is None
        else guard(values, require(valid, Status.UNRESOLVED))
    )
    rows, cols = zip(*pattern, strict=True)
    lower = SparseTriangular(values, tuple(rows), tuple(cols), (n, n))
    return assume(lower @ lower.H, positive_definite)


def _source(a):
    return next(iter(array_leaves(a)), None)


register_kinds()
rules = (solve_adi, adi_pullback)


KERNELS = Kernels(
    _adi_scan,
    _adi_shift_array,
)
