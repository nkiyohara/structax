"""The affine support of a singular Gaussian law.

A law of rank r on a space of dimension n is μ + B z with a standard normal z. Its
covariance B Bᴴ has no inverse, so every density is taken on μ + range(B), with
respect to Lebesgue measure there. All of it reads B alone. The precision on the
support is (B⁺)ᴴ B⁺ (`Structax.PseudoDet.gram_pinv`), and neither the n × n
covariance nor the Gram matrix Bᴴ B is formed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from math import ceil, sqrt
from operator import matmul

import numpy as np

from .. import kernels
from .._domain import stop_gradient
from ..backends import canonical_dtype, register_kinds
from ..checks import column_norm, relation_tolerance
from ..fields import PyTreeNode, static
from ..operators import (
    Dense,
    Diagonal,
    Identity,
    NullSpace,
    Operator,
    Permutation,
    Product,
    Selection,
    Sparse,
    Sum,
    Zero,
    dense,
    diag,
    null_space,
    pinv,
    polar,
)
from ..properties import assume, positive_semidefinite
from ..queries import apply, dense_entries, log_pdet, svdvals
from ..result import Diagnostics, Result, Status
from ._common import _adjoint, _residual_result, _result


@dataclass(frozen=True, eq=False)
class AffineSupport(PyTreeNode):
    """The directions B of the support and the promise that B has exactly this rank.

    The columns of B may be redundant. The rank is static, so it stays fixed under
    transformations, and a derivative holds it constant.
    """

    factor: Operator
    rank: int = static()

    def __post_init__(self):
        # Building the pseudoinverse validates the static rank against the factor.
        object.__setattr__(self, "rank", pinv(self.factor, rank=self.rank).rank)

    @property
    def covariance(self) -> Operator:
        return assume(self.factor @ self.factor.H, positive_semidefinite)

    @property
    def inverse(self) -> Operator:
        """B⁺, which maps a displacement in the support to its shortest coordinates."""
        return pinv(self.factor, rank=self.rank)

    @property
    def complement(self) -> Operator:
        """The orthogonal projector I − B B⁺ onto the directions with no variance."""
        return null_space(self.factor.H, rank=self.rank)

    def reduced(self, compute):
        """A factor with exactly r columns and the same covariance.

        B W has it for any orthonormal basis W of the row space of B. With the left
        singular basis U held, W is the QR basis of Bᴴ U. That has full rank near B,
        so W moves with B and the covariance keeps all its derivatives.
        """
        if self.rank == self.factor.shape[1]:
            return self.factor, ()
        if not self.rank:
            return Zero((self.factor.shape[0], 0), self.factor.dtype), ()
        form = compute(dense_entries(self.factor))
        left = kernels.svd(stop_gradient(form.value))[0][:, : self.rank]
        rows, _ = kernels.qr(_adjoint(form.value) @ left)
        return dense(form.value @ rows), (form,)

    def rank_query(self, like):
        """An action of B⁺ that fails unless the numerical rank is the promised one."""
        zero = kernels.zeros((self.factor.shape[0],), dtype=like.dtype, like=like)
        return apply(self.inverse, zero)

    def density_queries(self, displacement):
        """B⁺ c, (I − B B⁺) c and log pdet(B Bᴴ), which share one thin SVD of B."""
        queries = apply(self.inverse, displacement), apply(self.complement, displacement)
        return (*queries, log_pdet(self.factor, rank=self.rank)) if self.rank else queries

    def log_volume(self, answers):
        """log pdet(B Bᴴ), which is an empty product for a point mass."""
        if self.rank:
            return answers[2]
        return _result(kernels.zeros((), dtype="real", like=answers[0].value))

    def squared_distance(self, answers, displacement):
        """‖B⁺ c‖² for each displacement c.

        The term 0 · c connects every entry of c to the answer, so that the derivative of
        a failed answer is NaN in all of them, even where B⁺ has a zero or no row.
        """
        linked = 0 * kernels.sum(kernels.real(displacement), axis=0)
        return squared_length(answers[0].value, axis=0) + linked

    def membership(self, answers, displacement, *points, origin):
        """Decide whether each displacement c lies in range(B).

        `answers` starts with B⁺ c and (I − B B⁺) c. The displacement is in the range
        when the second is rounding error of c itself, and the two `points` that c
        subtracts do not enter, so a large mean cannot hide a displacement. It is not
        in the range when the second also exceeds the rounding errors of B B⁺ c and of
        the stored points. Between these, at this precision, neither is known.
        """
        coordinates, outside = (stop_gradient(answer.value) for answer in answers[:2])
        residual, scale = column_norm(outside), column_norm(stop_gradient(displacement))
        dtype = canonical_dtype(residual)
        rtol = _span_tolerance(dtype, self.factor)
        bound = self.factor.norm_bound()
        loosest = None
        if bound is not None:
            # Errors δᵢ in the entries of c leave a component of at most Σ |rᵢ| |δᵢ| / ‖r‖
            # along the residual r, which ignores the entries where r vanishes.
            direction = kernels.abs(outside) / kernels.where(residual > 0, residual, 1)
            stored = sum(kernels.abs(stop_gradient(point)) for point in points)
            representation = np.finfo(dtype).eps * kernels.sum(direction * stored, axis=0)
            action = rtol * (scale + stop_gradient(bound) * column_norm(coordinates))
            loosest = kernels.maximum(action, representation)
        status = _membership_status(residual, rtol * scale, loosest)
        error = residual / kernels.where(scale > 0, scale, 1)
        return _measurement(error, status, residual, scale, origin)


def _span_tolerance(dtype, *factors):
    """The relative rounding error of a projection onto the range of a factor.

    The n errors of each inner product accumulate as √n. A bound that grows as n would
    accept a tilt of 1e-4 at n = 128 in single precision.
    """
    size = max(1, *(length for factor in factors for length in factor.shape))
    return relation_tolerance(ceil(sqrt(size)), dtype)


def squared_length(x, axis=None):
    """Σ |xᵢ|² as a polynomial, so that it is smooth at zero."""
    return kernels.sum(kernels.real(kernels.conj(x) * x), axis=axis)


def _membership_status(defect, tightest, loosest):
    """OK below one bound, VIOLATED above another, and UNRESOLVED between or at NaN."""
    outside = int(Status.UNRESOLVED)
    if loosest is not None:
        outside = kernels.where(defect > loosest, int(Status.VIOLATED), outside)
    return kernels.where(defect <= tightest, int(Status.OK), outside)


def _measurement(error, status, residual, scale, origin):
    value = kernels.where(status == int(Status.OK), error, float("nan"))
    return Result(
        value, status, Diagnostics(error, residual_norm=residual, rhs_norm=scale, origin=origin)
    )


def absolute_action(compute, operator, lengths):
    """A bound |A| v on the terms that each entry of A x adds, for |x| ≤ v.

    Rounding of A x is about ε |A| |x|, however far its terms cancel. A product or sum
    is bounded through its parts, because its own entries may already have cancelled.
    Other structures use a norm, which only makes the bound larger.
    """
    lengths = stop_gradient(lengths)
    if isinstance(operator, Product):
        for part in reversed(operator.factors):
            lengths = absolute_action(compute, part, lengths)
        return lengths
    if isinstance(operator, Sum):
        return sum(
            abs(stop_gradient(weight) if hasattr(weight, "dtype") else weight)
            * absolute_action(compute, term, lengths)
            for weight, term in zip(operator.weights, operator.terms, strict=True)
        )
    if isinstance(operator, Dense):
        entries = operator.in_orientation(operator.matrix)
        operator = dense(kernels.abs(stop_gradient(entries)))
    elif isinstance(operator, Diagonal):
        operator = diag(kernels.abs(stop_gradient(operator.values)))
    elif isinstance(operator, Sparse):
        values = kernels.abs(stop_gradient(operator.values))
        operator = replace(operator, values=values, properties=frozenset())
    elif not isinstance(operator, (Identity, Permutation, Selection, Zero)):
        bound = operator.norm_bound()
        if bound is None:
            entries = compute(dense_entries(operator)).value
            operator = dense(kernels.abs(stop_gradient(entries)))
        else:
            ones = kernels.ones((operator.shape[0],), dtype=lengths.dtype, like=lengths)
            length = stop_gradient(bound) * column_norm(lengths)
            return ones * length if lengths.ndim == 1 else ones[:, None] * length
    return stop_gradient(compute(apply(operator, lengths)).value)


def row_lengths(compute, factor):
    """A bound on the norm of each row of a factor, and on the parts it is built from."""
    *leading, last = factor.factors if isinstance(factor, Product) else (factor,)
    lengths = column_norm(_adjoint(stop_gradient(compute(dense_entries(last)).value)))
    for part in reversed(leading):
        lengths = absolute_action(compute, part, lengths)
    return lengths


def equal_supports(compute, first: AffineSupport, second: AffineSupport):
    """Decide whether two factors of equal rank span the same subspace.

    The defect is the sine of the angle between the ranges, measured on an
    orthonormal basis of the first one. Rounding of a factor B turns its range by at
    most about √n ε σ₁ / σᵣ, so a smaller defect does not prove that the spans differ.
    """
    if first.rank in (0, first.factor.shape[0]):
        return ()
    rank = first.rank
    forms = compute((dense_entries(first.factor), dense_entries(second.factor)))
    # The check selects no value, so its singular bases never enter a derivative.
    left, right = (dense(stop_gradient(form.value)) for form in forms)
    basis, spectrum, other = compute(
        (
            dense_entries(null_space(right.H, rank=rank) @ polar(left, rank=rank)),
            svdvals(left),
            svdvals(right),
        )
    )
    defect = column_norm(kernels.reshape(basis.value, shape=(-1,)))
    rtol = _span_tolerance(canonical_dtype(defect), left, right)
    condition = sum(values.value[0] / values.value[rank - 1] for values in (spectrum, other))
    status = _membership_status(defect, rtol, rtol * condition)
    one = kernels.ones((), dtype=defect.dtype, like=defect)
    parts = (replace(part, status=kernels.max(part.status)) for part in (*forms, basis))
    return (*parts, _measurement(defect, status, defect, one, "equal affine supports"))


def check_zero_image(compute, observation, basis, image):
    """Verify that an observation map vanishes on the support."""
    observed_bound, basis_bound = observation.norm_bound(), basis.norm_bound()
    dtype = image.value.dtype
    values = image.value
    parts = (image,)
    if observed_bound is not None and basis_bound is not None:
        reference = basis_bound * kernels.ones((1, basis.shape[1]), dtype=dtype, like=values)
    elif isinstance(basis, Product) and isinstance(basis.factors[-1], NullSpace):
        # For a solved root the coefficient may not give a norm bound.
        # The unprojected design still gives a scale for this contraction.
        root = reduce(matmul, basis.factors[:-1])
        unprojected = compute(dense_entries(observation @ root))
        parts += (unprojected,)
        values, reference = values.reshape(-1), unprojected.value.reshape(-1)
        observed_bound = 1
    else:
        # With no norm bound the zero-rank promise requires a resolved zero.
        reference = values
        observed_bound = 0
    residual = _residual_result(
        values,
        reference,
        None,
        observed_bound,
        relation_tolerance(max(1, *image.value.shape), canonical_dtype(image.value)),
        origin="zero-rank image",
        outside=Status.VIOLATED,
        whole=True,
    )
    return (*parts, residual)


register_kinds(AffineSupport)
