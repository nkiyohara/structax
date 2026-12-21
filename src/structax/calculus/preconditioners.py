"""Named randomized and low-rank preconditioners on abstract operators."""

from dataclasses import replace

import numpy as np

from .. import kernels
from ..checks import structure_tolerance
from ..errors import Unsupported
from ..fields import map_nodes
from ..ir import ask, guard, require
from ..kernels import streams
from ..methods import Nystrom, PivotedCholesky
from ..operators import (
    Operator,
    dense,
    diag,
    identity,
    inv,
)
from ..properties import Property, assume, positive_definite, positive_semidefinite
from ..queries import apply, diagonal, working_precision
from ..result import Status


def nystrom(a: Operator, method: Nystrom, *, source_properties: frozenset[Property]) -> Operator:
    """The inverse preconditioner from Algorithm 2.1 and Eq. (5.3) of Frangella,
    Tropp and Udell, SIAM J. Matrix Anal. Appl. 44 (2023), expressed as a solve.
    """
    n = int(a.shape[0])
    rank = int(method.rank)
    if method.key is None:
        raise Unsupported("pass key=... to stx.preconditioning.Nystrom to draw its sketch")
    if a.shape[0] != a.shape[1] or rank >= n:
        raise Unsupported(f"Nystrom rank must be smaller than the square operator's order {n}")
    if positive_semidefinite not in source_properties:
        raise Unsupported("Nystrom needs a positive semidefinite coefficient")

    key = kernels.fold_in(method.key, tag=streams.PRECONDITIONER)
    omega, _ = kernels.qr(kernels.normal(key, shape=(n, rank), dtype=working_precision(a)))
    sketch = ask(apply(a, omega))
    scale = kernels.max(kernels.abs(sketch))
    scale = kernels.where(scale > 0, scale, 1)
    sketch = sketch / scale
    magnitudes = kernels.abs(sketch)
    eps = np.finfo(magnitudes.dtype).eps
    jitter = float(8 * eps) * kernels.maximum(kernels.sqrt(kernels.sum(magnitudes * magnitudes)), 1)
    gram = kernels.conj(omega).T @ sketch
    adjoint = kernels.conj(gram).T
    hermitian_gram = (gram + adjoint) / 2
    chol = kernels.cholesky(hermitian_gram + jitter * kernels.eye(n=rank, dtype=omega.dtype))
    shifted = sketch + jitter * omega
    normalized = kernels.solve_triangular(chol, kernels.conj(shifted).T, lower=True)
    vectors, singular, _ = kernels.svd(kernels.conj(normalized).T)
    eigenvalues = kernels.maximum(singular * singular - jitter, 0)

    # In the sketched subspace the inverse scales by (lambda_min + shift) / (lambda + shift).
    # Floor the shift at the rounding scale so the correction to I stays greater than -1.
    shift = kernels.maximum(jitter, float(8 * eps) * eigenvalues[0])
    if method.shift is not None:
        shift = kernels.maximum(shift, float(method.shift) / scale)
    values = eigenvalues + shift
    correction = (eigenvalues[-1] - eigenvalues) / values
    # A failed projected check refutes the promise. Passing only tests the sketched subspace.
    scale_gram = kernels.maximum(kernels.max(kernels.abs(gram)), 1)
    hermitian = (
        kernels.max(kernels.abs(gram - adjoint)) <= structure_tolerance(n, gram.dtype) * scale_gram
    )
    projected_psd = hermitian & kernels.all(kernels.isfinite(chol))
    consistent = kernels.where(kernels.all(kernels.isfinite(gram)), projected_psd, True)
    violated = require(consistent, Status.VIOLATED)
    resolved = require(kernels.all(kernels.isfinite(correction)))
    basis = dense(vectors)
    eye = identity(n, dtype=omega.dtype)
    inverse = eye + basis @ diag(guard(correction, violated, resolved)) @ basis.H
    return inv(assume(inverse, positive_definite))


def pivoted_cholesky(
    a: Operator, method: PivotedCholesky, *, source_properties: frozenset[Property]
) -> Operator:
    """Harbrecht, Peters and Schneider's partial Cholesky factor of a PSD operator."""
    n, rank = int(a.shape[0]), int(method.rank)
    if a.shape[0] != a.shape[1] or rank >= n:
        raise Unsupported(
            f"PivotedCholesky rank must be smaller than the square operator's order {n}"
        )
    if positive_semidefinite not in source_properties:
        raise Unsupported("PivotedCholesky needs a positive semidefinite coefficient")

    entries = kernels.astype(ask(diagonal(a)), dtype=working_precision(a))
    # Use the actual adjoint to check the sampled rows even when A was promised Hermitian.
    adjoint = map_nodes(a, lambda part: replace(part, properties=frozenset())).H
    factor, remainder, consistent = kernels.pivoted_cholesky(
        lambda unit: (ask(apply(a, unit)), ask(apply(adjoint, unit))), entries, rank=rank
    )
    violated = require(consistent, Status.VIOLATED)
    scale = kernels.max(kernels.abs(entries))
    eps = float(np.finfo(scale.dtype).eps)
    shift = (
        kernels.maximum(remainder, eps**0.5 * kernels.where(scale > 0, scale, 1))
        if method.shift is None
        else kernels.constant(value=float(method.shift), dtype=scale.dtype)
    )
    # Diagonalize only the thin factor. The spectral form evaluates the Woodbury
    # inverse and the determinant lemma without asking to form even a small dense goal.
    vectors, singular, _ = kernels.svd(factor)
    update = singular * singular
    values = shift + update
    resolved = require(
        (shift > 0) & kernels.isfinite(remainder) & kernels.all(kernels.isfinite(values))
    )
    eye, basis = identity(n, dtype=entries.dtype), dense(vectors)
    shift = guard(shift, violated, resolved)
    inverse = (eye + basis @ diag(guard(-update / values, violated, resolved)) @ basis.H) * (
        1 / shift
    )
    return inv(assume(inverse, positive_definite))
