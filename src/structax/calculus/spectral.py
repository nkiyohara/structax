"""Reading singular data and applying rank cutoffs."""

from functools import reduce
from typing import Any

from .. import kernels
from ..checks import gap_tolerance, pivot_tolerance
from ..errors import Unsupported
from ..ir import require, verify_promise
from ..kernels.safe_math import guarded_branch
from ..operators import (
    BlockDiagonal,
    Diagonal,
    Identity,
    Kronecker,
    Operator,
    Pseudoinverse,
    Triangular,
    block_diag,
    diag,
    kron,
    orthonormal,
)
from ..properties import Property
from ..queries import (
    LeastSquares,
)
from ..rules import forms as factored_forms

Array = Any


def singular_parts(form: Operator) -> tuple[Operator, Array, Operator]:
    """An isometric form read as U diag(s) Vᴴ with s ≥ 0: a diagonal core as it is, its
    phases moved into U; a triangular core through a small SVD of its entries, composed
    with the outer factors. The triplets are thin and stay in basis order unless the core's
    SVD sorts them."""
    if isinstance(form, (Kronecker, BlockDiagonal)):
        tensor = isinstance(form, Kronecker)
        axes = form.factors if tensor else form.blocks
        left, spectra, right = zip(*(singular_parts(axis) for axis in axes), strict=True)
        combine = kron if tensor else block_diag
        values = reduce(kernels.kron, spectra) if tensor else kernels.concatenate(spectra)
        return combine(*left), values, combine(*right)
    parts = factored_forms.isometric.parts(form)
    if parts is None:
        raise Unsupported("the singular subspaces need an isometric form")
    left, core, right = parts
    if isinstance(core, Identity):
        ones = kernels.ones((core.n,), dtype=form.dtype or "real")
        return left, kernels.real(ones), right
    if isinstance(core, Triangular):
        u, values, vh = kernels.svd(core.entries())
        v = orthonormal(kernels.conj(kernels.transpose(vh)))
        return left @ orthonormal(u), values, right @ v
    entries = core.values
    if core.orientation in ("adjoint", "conjugate"):
        entries = kernels.conj(entries)
    values = kernels.abs(entries)
    nonzero = values > 0
    phases = guarded_branch(nonzero, lambda e, v: e / v, 1, entries, values, safe_true=(None, 1))
    return left @ diag(phases), values, right


def kept_singular_values(values, rtol):
    magnitude = kernels.abs(values)
    if rtol is None or not int(values.shape[0]):
        return magnitude > 0
    return magnitude > rtol * kernels.max(magnitude)


def cutoff_status(a, values, rtol):
    """Require separation in units of σ_max, including any implicit zero modes."""
    if not int(values.shape[0]):
        return require(kernels.constant(value=not min(map(int, a.shape)), dtype="bool"))
    scale = kernels.max(values)
    normalized = values / kernels.where(scale > 0, scale, 1)
    gap = gap_tolerance(max(a.shape, key=int), values.dtype)
    valid = (scale > 0) & kernels.all(kernels.abs(normalized - rtol) > gap)
    if int(values.shape[0]) < min(map(int, a.shape)) and rtol <= gap:
        valid = kernels.constant(value=False, dtype="bool")
    return require(valid)


def resolved_singular_values(a, values):
    """The singular values that exceed the rounding error at the scale of A."""
    scale = kernels.max(values) if int(values.shape[0]) else 0
    return values > pivot_tolerance(max(a.shape, key=int), values.dtype) * scale


def rank_mask(a, values, rtol, rank):
    """The retained singular values, with the checks of a cutoff or an exact rank promise."""
    keep = kept_singular_values(values, rtol)
    finite = kernels.all(kernels.isfinite(values))
    statuses = [require(finite)]
    if rtol is None:
        resolved = resolved_singular_values(a, values)
        if rank is None:
            statuses.append(require(kernels.all(kernels.where(keep, resolved, True))))
        else:
            count = kernels.sum(kernels.astype(resolved, dtype="index"))
            nonzero = kernels.sum(kernels.astype(keep, dtype="index"))
            if isinstance(a, Diagonal):
                # The stored diagonal determines rank exactly, even below the SVD error scale.
                exact = kernels.sum(kernels.astype(kernels.ne(a.values, 0), dtype="index"))
                can_have_rank = kernels.eq(exact, rank)
            else:
                can_have_rank = (count <= rank) & (nonzero >= rank)
            statuses.append(
                verify_promise(
                    Property(f"rank={rank}"), a, kernels.where(finite, can_have_rank, True)
                )
            )
            statuses.append(require(kernels.eq(count, rank)))
            keep = resolved
    return keep, statuses


def pseudoinverse_fit(a: Pseudoinverse, vector: Array) -> LeastSquares:
    return LeastSquares(operator=a.operand, vector=vector, rtol=a.rtol, rank=a.rank)
