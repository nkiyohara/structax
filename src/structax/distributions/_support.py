"""The affine support of a singular Gaussian law.

A law of rank r on a space of dimension n is μ + B z with a standard normal z. Its
covariance B Bᴴ has no inverse, so every density is taken on μ + range(B), with
respect to Lebesgue measure there. All of it reads B alone. The precision on the
support is (B⁺)ᴴ B⁺ (`Structax.PseudoDet.gram_pinv`), and neither the n × n
covariance nor the Gram matrix Bᴴ B is formed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial, reduce
from math import ceil, sqrt
from operator import matmul

import numpy as np

from .. import kernels
from .._domain import stop_gradient
from ..backends import canonical_dtype, register_kinds, working_dtype
from ..checks import column_norm, relation_tolerance
from ..fields import PyTreeNode, array_leaves, map_leaves, static
from ..operators import (
    Dense,
    Diagonal,
    Factored,
    Identity,
    Leaf,
    Linear,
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
    operators_in,
    pinv,
    polar,
)
from ..operators.positive_scalars import PositiveScalar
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


def promoted(operand, dtype):
    """Store an operand in at least the precision of `dtype`, keeping real entries real.

    A product is then formed in that precision however it is grouped. Without this, two
    single-precision factors can underflow or round before they meet double-precision
    data. A map known by its action, and retained factors, keep their own precision.
    """
    real = np.finfo(dtype).dtype
    cast = {}

    def promote(_, leaf):
        stored = canonical_dtype(leaf) if hasattr(leaf, "dtype") else None
        if getattr(stored, "kind", None) not in ("f", "c"):
            return leaf
        target = np.result_type(stored, real)
        if target == stored:
            return leaf
        # Shared storage stays shared, so a Gram product is still recognized as one.
        if id(leaf) not in cast:
            cast[id(leaf)] = kernels.astype(leaf, dtype=target)
        return cast[id(leaf)]

    if isinstance(operand, Operator) and any(
        isinstance(part, (Linear, Factored)) for part in operators_in(operand)
    ):
        return operand
    return map_leaves(operand, promote)


def underflow_bound(compute, *operands):
    """A bound on what each entry of a product can lose to underflow, in any grouping.

    An entry adds one term for each path through nonzero entries of the operands. A
    partial product of a path loses less than the smallest normal number, and only the
    entries outside that partial product can enlarge the loss. A bound from the norms
    would let an entry that is not observed, or another column, decide this one.

    A backend that flushes subnormal numbers also reads a stored one as zero.
    """
    stored = (_coarsest_dtype(operand) for operand in operands)
    sized = (dtype for dtype in stored if not isinstance(dtype, str) and dtype.kind in "fc")
    tiny = max((float(np.finfo(dtype).tiny) for dtype in sized), default=0.0)
    *chain, last = (
        part
        for operand in operands
        for part in (operand.factors if isinstance(operand, Product) else (operand,))
    )
    if isinstance(last, Operator):
        chain.append(last)
        like = next(iter(array_leaves(last)), None)
        size = kernels.ones((last.shape[1],), dtype=_real_dtype(last), like=like)
        started = lost = 0 * size
    else:
        last = kernels.abs(stop_gradient(last))
        size, started = _enlarging(last), _nonzero(last)
        lost = 0 * started
    # `size` bounds the paths so far, `started` counts those inside a partial product that
    # is still open, and `lost` bounds the losses of the partial products that are closed.
    for part in reversed(chain):
        through = partial(absolute_action, compute, part)
        enlarged = through(size, _enlarging)
        lost = through(lost, _enlarging) + through(started, _nonzero)
        if not isinstance(part, _STORED):
            # The operand forms partial products of its own.
            lost = lost + enlarged
        started = through(started + size, _nonzero)
        size = enlarged
    # Each term can underflow once when it is formed and once when it is added.
    return 2 * tiny * lost


def _unchanged(size):
    return size


def _enlarging(size):
    """A factor, at least one for a nonzero entry, by which a loss can grow."""
    return (size != 0) * (size + 1)


def _nonzero(size):
    return (size != 0) * (0 * size + 1)


def _real_dtype(operand):
    dtype = working_dtype(_coarsest_dtype(operand))
    return dtype if isinstance(dtype, str) else np.finfo(dtype).dtype


def rounding_unit(*operands):
    """The largest ε at which a product of these operands may be rounded.

    A plan can group the product in any order, and each group is rounded in the dtype of
    its own members. A promotion that happens later does not refine it.
    """
    chain = tuple(
        part
        for operand in operands
        for part in (operand.factors if isinstance(operand, Product) else (operand,))
        if not isinstance(part, (Identity, Permutation, Selection))
    )
    stored = tuple(map(_coarsest_dtype, chain))
    pairs = (_epsilon(left, right) for left, right in zip(stored, stored[1:], strict=False))
    return max((*pairs, *map(_internal_unit, chain)), default=0.0)


def _epsilon(*dtypes):
    dtype = working_dtype(*dtypes)
    return 0.0 if isinstance(dtype, str) else float(np.finfo(dtype).eps)


def _coarsest_dtype(operand):
    arrays = array_leaves(operand) if isinstance(operand, Operator) else (operand,)
    inexact = [d for d in map(canonical_dtype, arrays) if getattr(d, "kind", None) in ("f", "c")]
    return max(inexact, key=_epsilon) if inexact else canonical_dtype(operand)


def coarsest_unit(operand):
    """The ε of the least precise array stored in an operand."""
    return _epsilon(_coarsest_dtype(operand))


def _internal_unit(operand):
    """The ε at which an operand is itself computed, or zero for stored entries."""
    if isinstance(operand, Product):
        return rounding_unit(operand)
    if not isinstance(operand, Operator) or isinstance(operand, Leaf):
        return _epsilon(canonical_dtype(operand)) if isinstance(operand, Linear) else 0.0
    return coarsest_unit(operand)


# Operators that multiply by their stored entries, or by an action taken as given.
_STORED = (Dense, Diagonal, Sparse, Identity, Permutation, Selection, Zero, Linear)


def absolute_action(compute, operator, lengths, measure=_unchanged):
    """A bound |A| v on the terms that each entry of A x adds, for |x| ≤ v.

    Rounding of A x is about ε |A| |x|, however far its terms cancel. A product or sum
    is bounded through its parts, because its own entries may already have cancelled.
    Other structures use a norm, which only makes the bound larger. `measure` replaces
    each |Aᵢⱼ| by another nonnegative function of it.
    """
    lengths = stop_gradient(lengths)
    if isinstance(operator, Product):
        for part in reversed(operator.factors):
            lengths = absolute_action(compute, part, lengths, measure)
        return lengths
    if isinstance(operator, Sum):
        return _absolute_sum(
            operator, lambda term: absolute_action(compute, term, lengths, measure), measure
        )
    if isinstance(operator, Dense):
        entries = operator.in_orientation(operator.matrix)
        operator = dense(measure(kernels.abs(stop_gradient(entries))))
    elif isinstance(operator, Diagonal):
        operator = diag(measure(kernels.abs(stop_gradient(operator.values))))
    elif isinstance(operator, Sparse):
        values = measure(kernels.abs(stop_gradient(operator.values)))
        operator = replace(operator, values=values, properties=frozenset())
    elif not isinstance(operator, (Identity, Permutation, Selection, Zero)):
        bound = operator.norm_bound()
        if bound is None:
            entries = kernels.abs(stop_gradient(compute(dense_entries(operator)).value))
            if not isinstance(operator, Linear):
                # A computed entry can be zero because it underflowed.
                smallest = float(np.finfo(canonical_dtype(entries)).tiny)
                entries = kernels.maximum(entries, smallest)
            operator = dense(measure(entries))
        else:
            ones = kernels.ones((operator.shape[0],), dtype=lengths.dtype, like=lengths)
            # The norm of A bounds its rows, but it bounds measured entries one at a time.
            total = column_norm(lengths) if measure is _unchanged else kernels.sum(lengths, axis=0)
            length = measure(stop_gradient(bound)) * total
            return ones * length if lengths.ndim == 1 else ones[:, None] * length
    return stop_gradient(compute(apply(operator, lengths)).value)


def _absolute_sum(operator, bound, measure=_unchanged):
    """Σ |wᵢ| times the bound of each term, which is blind to cancellation between them."""
    values = (w.value if isinstance(w, PositiveScalar) else w for w in operator.weights)
    weights = (abs(stop_gradient(w) if hasattr(w, "dtype") else w) for w in values)
    return sum(measure(w) * bound(term) for w, term in zip(weights, operator.terms, strict=True))


def row_lengths(compute, factor):
    """A bound on the norm of each row of a factor, and on the parts it is built from."""
    if isinstance(factor, Product):
        *leading, last = factor.factors
        lengths = row_lengths(compute, last)
        for part in reversed(leading):
            lengths = absolute_action(compute, part, lengths)
        return lengths
    if isinstance(factor, Sum):
        return _absolute_sum(factor, lambda term: row_lengths(compute, term))
    bound = None if isinstance(factor, Leaf) else factor.norm_bound()
    if bound is None:
        return entry_lengths(compute, factor)
    ones = kernels.ones((factor.shape[0],), dtype="real", like=array_leaves(factor)[0])
    return ones * stop_gradient(bound)


def entry_lengths(compute, factor):
    """The norm of each row of a factor, from its computed entries."""
    return column_norm(_adjoint(stop_gradient(compute(dense_entries(factor)).value)))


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
