"""Conditioning, precision updates, and linear maps of Gaussian laws."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from math import sqrt
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import kernels
from .._domain import stop_gradient
from ..algebra import einsum
from ..api import results as execute_results
from ..backends import backend_of, canonical_dtype
from ..checks import column_norm, relation_tolerance
from ..errors import PlanningError
from ..operators import (
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Sum,
    Zero,
    dense,
    guard_operator,
    identity,
    inv,
    null_space,
    pinv,
    selection,
)
from ..operators.helpers import weight_value
from ..properties import assume, positive_definite, positive_semidefinite
from ..queries import (
    apply,
    dense_entries,
    diagonal,
    real_dtype,
    solve,
    sqrt_factor,
    working_precision,
)
from ..result import Diagnostics, Result, Status
from ..rules import forms, infer
from ._common import (
    _adjoint,
    _align_outputs,
    _hermitian_storage,
    _positive_operator,
    _replace,
    _residual_result,
    _result,
    _shift_columns,
    _vector,
    _worst,
)
from ._support import (
    AffineSupport,
    absolute_action,
    check_zero_image,
    coarsest_unit,
    entry_lengths,
    promoted,
    rounding_unit,
    row_lengths,
    underflow_bound,
)
from .geometry import _geometry_root, _positive_root

if TYPE_CHECKING:
    from ..queries import Apply
    from .gaussian import Gaussian


def condition(
    model: Gaussian,
    observation: Operator,
    y,
    *,
    noise=None,
    noise_precision=None,
    rank: int | None = None,
) -> Gaussian:
    if not isinstance(observation, Operator):
        raise TypeError("observation must be an operator")
    rows, cols = observation.shape
    if cols != model.operator.shape[0]:
        raise ValueError(f"observation must have {model.operator.shape[0]} columns")
    y = _vector(y, rows)
    if noise is None and noise_precision is None:
        # The geometry root checks the covariance. Only a canonical mean
        # needs a checked solve before that root is used.
        prior, status = model._checked_prior() if model._form == "canonical" else (model, None)
        posterior = _condition_noiseless(prior, observation, y, rank)
    else:
        if rank is not None:
            raise ValueError("rank applies only to noiseless conditioning")
        if model._support is not None:
            return _condition_coordinates(
                model, model._support, observation, y, noise, noise_precision
            )
        prior, status = model._checked_prior()
        return _condition_noisy(prior, observation, y, noise, noise_precision, status)
    if status is None:
        return posterior
    parameter = posterior._parameter_result()
    return _replace(posterior, _parameter=_result(parameter.value, parameter, status=status))


def _condition_noisy(model: Gaussian, observation, y, noise, noise_precision, prior_status):
    rows = observation.shape[0]
    weight, status = model._noise(rows, y, noise, noise_precision)
    if prior_status is not None:
        status = prior_status if status is None else kernels.maximum(status, prior_status)
    backproject = observation.H @ weight
    precision = model._precision
    gain = backproject @ observation
    posterior = precision + gain
    resolution = _precision_resolution(model, posterior, gain)
    if resolution is not None:
        status = resolution if status is None else kernels.maximum(status, resolution)
    saved = model.operator if isinstance(model.operator, Factored) else None
    source = saved.factorization if saved is not None else model.operator
    root_parts = forms.sqrt_factor.parts(source) if model._form == "covariance" else None
    if root_parts:
        mean = model.mean.results()
        projected = model._compute(apply(observation, mean.value))
        observed, predicted = _align_outputs(y, projected.value)
        residual = observed - predicted
        if saved is not None:
            status = saved.status if status is None else kernels.maximum(status, saved.status)
        # Keep the noise precision in the defining expression, including at masked zeros.
        covariance = _guarded(_positive_operator(inv(posterior)), status)
        equation = "ij,j->i" if residual.ndim == 1 else "ij,jk->i|k"
        rhs = einsum(equation, backproject, residual)
        correction = model._compute(solve(posterior, rhs))
        prior_mean, delta_mean = _align_outputs(mean.value, correction.value)
        location = _result(
            prior_mean + delta_mean,
            mean,
            projected,
            correction,
            status=status,
            nan_derivatives=True,
        )
        return _replace(model, operator=covariance, _parameter=location, _form="covariance")
    parameter = model._parameter_result()
    update = apply(backproject, y)
    if model._form == "canonical" or model._parameter is None:
        correction = model._compute(update)
        prior = parameter
    else:
        prior, correction = model._compute((apply(precision, parameter.value), update))
    prior_value, correction_value = _align_outputs(prior.value, correction.value)
    linear = _result(
        prior_value + correction_value,
        parameter,
        prior,
        correction,
        status=status,
        nan_derivatives=True,
    )
    operator = _guarded(_positive_operator(posterior), status)
    return _replace(model, operator=operator, _parameter=linear, _form="canonical")


def _guarded(operator, status):
    if status is None:
        return operator
    return guard_operator(operator, status, origin="Gaussian conditioning")


def _precision_resolution(model: Gaussian, posterior, gain):
    """Refuse a posterior precision Σ⁻¹ + Hᴴ W H that cannot hold the prior it adds to.

    Eliminating the other coordinates from the posterior precision leaves 1 / sᵢ² for
    coordinate i, where sᵢ² is its posterior variance. Its diagonal entry holds the
    observed precision dᵢ = (Hᴴ W H)ᵢᵢ and is rounded on that scale. That rounding alone
    moves 1 / sᵢ² by about ε dᵢ, which changes the variance by ε dᵢ sᵢ² relative to
    itself. A precise observation of a combination that the prior leaves uncertain makes
    this large: for a unit prior and H = [1, 1], noise 1e-18 gives d = 1e18, while the
    variance 2 of x₁ − x₂ is the prior's and keeps each sᵢ² near 1/2.

    The variance is computed by a plan of its own, so a later query may still use the
    rounded precision. A variance that rounding has decided is about 1 / (ε dᵢ) itself,
    so this check refuses it as well. Accept the posterior when half of the digits survive.

    The check reads dᵢ and sᵢ² exactly, whatever estimator the law uses for its own
    queries. A stored H is weighted before it is squared, so dᵢ sᵢ² then does not depend
    on the scale of the coordinates. Without a plan for both within the law's limits, as
    for an operator known only by its action, the posterior is not checked: return None.
    """
    queries = (diagonal(inv(_positive_operator(posterior))), diagonal(gain))
    try:
        answers = execute_results(
            queries,
            rules=model._rules,
            limits=model.limits,
            verify_residuals=model.verify_residuals,
        )
    except PlanningError:
        return None
    spread, observed = (kernels.abs(kernels.real(stop_gradient(part.value))) for part in answers)
    unit = _unit(spread)
    error = unit * _worst(observed * spread)
    status = kernels.where(error <= sqrt(unit), int(Status.OK), int(Status.UNRESOLVED))
    return kernels.astype(status, dtype=np.int32)


def _condition_coordinates(
    model: Gaussian, support: AffineSupport, observation, y, noise, noise_precision
):
    """Condition the coordinates z of a singular prior x = μ + B z, then map them back.

    The coordinates are standard normal and are observed through H B, so their
    posterior precision I + (H B)ᴴ N⁻¹ H B is positive definite even where the prior
    covariance is not (`Structax.PseudoDet.condition_coordinates`). A posterior draw
    stays in μ + range(B), and the posterior factor B L⁻ᴴ has exactly r columns.

    A precise observation makes some eigenvalues of that precision so large that forming
    it would round the identity away in the other directions. The coordinates are
    therefore turned to the eigenbasis V of (H B)ᴴ N⁻¹ H B first, where each entry is
    rounded on the scale of its own row and column. B V is another factor of the same
    prior, so V is held constant in a derivative.

    The products with H, with N⁻¹ and within B itself may already have cancelled. Their
    rounding errors are bounded from the sizes of the terms that they add, and a
    posterior that these errors can change is refused (`_posterior_resolution`).
    """
    mean = model.mean.results()
    weight, noise_status = model._noise(observation.shape[0], y, noise, noise_precision)
    stored = support.factor
    dtype = working_precision(stored, observation, mean.value, y, weight)
    observation, prior, weight = (promoted(a, dtype) for a in (observation, stored, weight))
    center, y = promoted(mean.value, dtype), promoted(y, dtype)
    covariance = noise if isinstance(noise, Operator) else None
    if isinstance(noise_precision, Inverse):
        covariance = noise_precision.operand
    weighting = _Weighting(
        assume(weight, positive_semidefinite),
        None if covariance is None else promoted(covariance, dtype),
    )

    # Rounding in redundant columns would outweigh the support of a precise posterior.
    factor, parts = AffineSupport(prior, support.rank).reduced(model._compute)
    predicted = model._compute(apply(observation, center))
    residual = kernels.astype(_difference(y, predicted.value), dtype=dtype)
    design = model._compute(dense_entries(observation @ factor))
    image = dense(kernels.astype(design.value, dtype=dtype))
    assert isinstance(image, Dense)
    width = factor.shape[1]
    if width:
        fixed = dense(stop_gradient(image.matrix))
        gain = model._compute(dense_entries(fixed.H @ weighting.operator @ fixed))
        rotation = _eigenbasis(stop_gradient(gain.value))
        factor, image = factor @ dense(rotation), dense(image.matrix @ rotation)

    # Form the r × r precision. Its eigenvalues are at least one, so Cholesky is stable,
    # while eliminating through a precise observation would cancel.
    backproject = image.H @ weighting.operator
    formed, linear = model._compute(
        (
            dense_entries(identity(width, dtype=dtype) + backproject @ image),
            apply(backproject, residual),
        )
    )
    state = _replace(
        model,
        operator=dense(formed.value, positive_definite),
        _parameter=linear.value,
        _form="canonical",
        _support=None,
    ).factor()
    coordinates = state._compute(solve(state.operator, linear.value))
    shift = model._compute(apply(factor, coordinates.value))
    before, after = _align_outputs(center, shift.value)
    parts += (mean, predicted, design, linear, coordinates, shift)
    if width:
        root, root_parts = _geometry_root(state, kernels.zeros((), dtype=dtype, like=residual))
        support = AffineSupport(factor @ root, width)
        # A redundant factor was rounded before it was reduced to r columns.
        reduced_unit = coarsest_unit(stored) if stored.shape[1] > width else 0.0
        errors = _coordinate_errors(model, prior, observation, center, residual, reduced_unit)
        parts += (*root_parts, model._compute(support.rank_query(shift.value)))
        parts += _posterior_resolution(
            state, coordinates.value, formed.value, image, weighting, residual, *errors
        )
    # One status for each channel of y, so that a failure stays in its own channel.
    status = kernels.zeros(residual.shape[1:], dtype=np.int32, like=residual)
    status = kernels.maximum(status, kernels.max(formed.status))
    if noise_status is not None:
        status = kernels.maximum(status, noise_status)
    location = _result(before + after, *parts, status=status, nan_derivatives=True)
    return model._with_support(support, location)


def _difference(left, right):
    left, right = _align_outputs(left, right)
    return left - right


def _eigenbasis(matrix):
    """Orthonormal eigenvectors, or the identity where an entry is not finite."""
    finite = kernels.all(kernels.isfinite(matrix))
    indices = kernels.arange(matrix, n=matrix.shape[0])
    eye = kernels.astype(indices[:, None] == indices, dtype=canonical_dtype(matrix))
    return kernels.eigh(kernels.where(finite, matrix, eye))[1]


def _coordinate_errors(model: Gaussian, factor, observation, mean, residual, reduced_unit):
    """Bounds on the rounding of H B and y − H μ, and of B relative to its length.

    The last entry is the coarsest ε among them.
    """
    compute = model._compute
    mean, residual = stop_gradient(mean), stop_gradient(residual)
    stored = _unit(residual)
    image_unit = max(stored, reduced_unit, rounding_unit(observation, factor))
    mean_unit = max(stored, rounding_unit(observation, mean))
    lengths = row_lengths(compute, factor)
    image_error = image_unit * absolute_action(compute, observation, lengths)
    products: tuple[Any, ...] = (observation, factor)
    if reduced_unit:
        # The orthonormal basis that reduces the factor has entries of at most one.
        shape = factor.shape[1], model.rank
        products += (dense(kernels.ones(shape, dtype=lengths.dtype, like=lengths)),)
    image_error = image_error + underflow_bound(compute, *products)
    mean_error = mean_unit * absolute_action(compute, observation, kernels.abs(mean))
    mean_error = mean_error + underflow_bound(compute, observation, mean)
    mean_error, size = _align_outputs(mean_error, kernels.abs(residual))
    residual_error = mean_error + stored * size
    factor_error = kernels.zeros((), dtype=lengths.dtype, like=lengths)
    within = rounding_unit(factor)
    if within:
        measured = kernels.max(entry_lengths(compute, factor))
        # A factor whose computed entries are all zero has no scale to compare with.
        measured = kernels.where(measured > 0, measured, float("nan"))
        factor_error = within * kernels.max(lengths) / measured
    return image_error, residual_error, factor_error, max(image_unit, mean_unit)


def _unit(array):
    return float(np.finfo(canonical_dtype(array)).eps)


@dataclass(frozen=True)
class _Weighting:
    """The noise precision W, with the covariance R when W = R⁻¹ is applied by solving.

    Rounding of xᴴ W y is at most ε times the product of `terms` of x and of y. With
    entries of W it is |x|ᴴ |W| |y|. A solve is exact for a nearby R + E, where the
    factorization has |Eᵢⱼ| ≤ ε (|R|ᵢⱼ + √(Rᵢᵢ Rⱼⱼ)), so it is |W x|ᴴ |E| |W y|.
    """

    operator: Operator
    covariance: Operator | None

    def unit(self, like):
        if self.covariance is None:
            return max(_unit(like), rounding_unit(self.operator, like))
        # A covariance can be factored in its own precision before it meets the vectors.
        return max(_unit(like), coarsest_unit(self.covariance))

    def deviations(self, state):
        """Row norms of a precision root, respecting the law's formation limits."""
        if self.covariance is not None:
            try:
                lengths = _precision_root_lengths(state, self.covariance)
                if lengths is not None:
                    return lengths
            except PlanningError:
                # A selected diagonal can still fit when the root cannot be formed.
                pass
        levels = state._compute(diagonal(self.operator))
        return replace(levels, value=kernels.sqrt(kernels.real(stop_gradient(levels.value))))

    def terms(self, compute, vectors):
        """W x, and the two nonnegative arrays whose inner products bound the rounding."""
        weighted = compute(apply(self.operator, vectors))
        size, solved = kernels.abs(vectors), kernels.abs(stop_gradient(weighted.value))
        if self.covariance is None:
            return weighted, size, absolute_action(compute, self.operator, size)
        variances = stop_gradient(compute(diagonal(self.covariance)).value)
        deviations = kernels.sqrt(kernels.abs(variances))[:, None]
        spread = deviations * kernels.sum(deviations * solved, axis=0)
        perturbed = absolute_action(compute, self.covariance, solved) + spread
        return (
            weighted,
            kernels.concatenate((solved, size)),
            kernels.concatenate((perturbed, solved)),
        )


def _precision_root_lengths(state, covariance, scale=1):
    """For R = L Lᴴ, the observation error scales are row lengths of L⁻ᴴ.

    Direct sums concatenate these vectors and tensor products multiply them
    on the product grid. Only the individual roots need to fit the budget.
    """
    if not covariance.shape[0]:
        return _result(kernels.zeros((0,), dtype=real_dtype(covariance), like=state._parameter))
    if isinstance(covariance, Sum) and len(covariance.terms) == 1:
        weight = weight_value(covariance.weights[0], working_precision(covariance))
        return _precision_root_lengths(state, covariance.terms[0], scale * stop_gradient(weight))
    if isinstance(covariance, (Identity, Diagonal)):
        entries = (
            covariance.in_orientation(covariance.values)
            if isinstance(covariance, Diagonal)
            else state._compute(diagonal(covariance)).value
        )
        return _positive_root(scale * stop_gradient(entries), inverse=True)
    if isinstance(covariance, Dense):
        limit = state.limits.max_dense_entries
        if limit is not None and covariance.shape[0] ** 2 > limit:
            return None
        entries = covariance.in_orientation(covariance.matrix)
        matrix, status, _ = _hermitian_storage(dense(scale * stop_gradient(entries)))
        root = state._compute(sqrt_factor(inv(_positive_operator(matrix))))
        return _result(column_norm(_adjoint(root.value)), root, status=status)
    if isinstance(covariance, (BlockDiagonal, Kronecker)):
        if isinstance(covariance, BlockDiagonal):
            parts = covariance.blocks
        else:
            parts = covariance.factors
        lengths = []
        for index, part in enumerate(parts):
            factor = scale
            if isinstance(covariance, Kronecker) and index < len(parts) - 1:
                # Move each axis's phase to the last axis, where the sign
                # and phase of the complete product are checked.
                factor = 1
                if part.shape[0] and positive_definite not in infer(part, state._rules):
                    pivot = stop_gradient(state._compute(diagonal(part)).value[0])
                    magnitude = kernels.abs(pivot)
                    factor = kernels.conj(pivot) / kernels.where(magnitude > 0, magnitude, 1)
                    scale = scale * kernels.conj(factor)
            axis = _precision_root_lengths(state, part, factor)
            if axis is None:
                return None
            lengths.append(axis)
        values = tuple(item.value for item in lengths)
        vector = (
            kernels.concatenate(values)
            if isinstance(covariance, BlockDiagonal)
            else reduce(kernels.kron, values)
        )
        return _result(vector, *lengths)
    return None


def _posterior_resolution(
    state: Gaussian,
    center,
    precision,
    image,
    weighting: _Weighting,
    residual,
    image_error,
    residual_error,
    factor_error,
    unit,
):
    """Decide whether rounding of the observed coordinates changes the posterior.

    With W the noise precision and A = W^½ H B V, a column of length s has posterior
    variance 1 / d² with d² = 1 + s². Four roundings can move the posterior.

    - Each column of A moves by δ, which is √n ε ‖A‖ for the turn by V and the weighted
      length of `image_error` for the product H B. The variance changes by the relative
      amount (2 s + δ) δ / d², and the mean by δ / d² times the weighted misfit.
    - The weighted length of `residual_error` moves the mean by s / d² times as much.
    - Products with W change the precision by E and the linear term by e, which changes
      the variances by Eᵢⱼ / (dᵢ dⱼ) and the mean z by (e + E |z|) / d².
    - The factor B has the relative error `factor_error` before it is observed.

    `unit` is the coarsest ε of the products with H. Accept the posterior when half of
    the digits of the coarsest product survive, with the mean measured against its
    length and spread.
    """
    center, precision, image, residual = map(
        stop_gradient, (center, precision, image.matrix, residual)
    )
    vector = center.ndim == 1
    if vector:
        center, residual = center[:, None], residual[:, None]
    if residual_error.ndim == 1:
        residual_error = residual_error[:, None]
    compute = state._compute
    misfit = residual - image @ center
    weighted, size, reach = weighting.terms(compute, misfit)
    _, image_size, image_reach = weighting.terms(compute, image)
    _, _, residual_reach = weighting.terms(compute, residual)
    levels = weighting.deviations(state)
    deviations = levels.value
    weight_unit = weighting.unit(image)
    tolerance = sqrt(max(unit, weight_unit))

    # Rounding errors of different observations have unrelated signs.
    moved = column_norm(deviations * image_error)
    displaced = column_norm(deviations[:, None] * residual_error)
    misfit = kernels.real(kernels.sum(kernels.conj(misfit) * weighted.value, axis=0))
    misfit = kernels.maximum(misfit, 0) + weight_unit * kernels.sum(size * reach, axis=0)

    scales = kernels.sqrt(kernels.real(kernels.diagonal(precision)))[:, None]
    lengths = kernels.sqrt(kernels.maximum(scales**2 - 1, 0))
    change = sqrt(sum(image.shape)) * _unit(image) * kernels.max(lengths) + moved
    gain_error = weight_unit * (kernels.transpose(image_size) @ image_reach)
    linear_error = weight_unit * (kernels.transpose(image_size) @ residual_reach)
    linear_error = linear_error + gain_error @ kernels.abs(center)

    relative = kernels.sum(gain_error / (scales * scales[:, 0]), axis=1)
    spread = kernels.max((2 * lengths + change) * change / scales**2)
    spread = kernels.maximum(kernels.maximum(spread, kernels.max(relative)), factor_error)
    shift = change * kernels.sqrt(misfit) + (lengths + change) * displaced + linear_error
    shift = shift / (scales**2 * (column_norm(center) + 1 / scales))
    error = kernels.maximum(spread, kernels.max(shift, axis=0))
    error = error[0] if vector else error
    ok = error <= tolerance
    status = kernels.where(ok, int(Status.OK), int(Status.UNRESOLVED))
    origin = "posterior of a precise observation"
    measured = Result(
        kernels.where(ok, error, float("nan")), status, Diagnostics(error, origin=origin)
    )
    levels = replace(levels, status=_worst(levels.status), status_axes=())
    return weighted, levels, measured


def _center_exact_prior(model: Gaussian, observation, basis, design, prior, rank):
    """Choose an equivalent prior location by eliminating its observed directions.

    Translating the prior by Σ Hᴴ u leaves the conditional mean unchanged.
    Pivot on independent columns of Σ Hᴴ and zero one prior coordinate at
    each step. This keeps a large, fully observed component out of the final
    update without subtracting a shift computed from rounded singular vectors.
    """
    # Pivoted Gram-Schmidt on the rows of H L selects independent observations.
    # Only the discrete pivot choices depend on these residuals.
    rows = stop_gradient(design)
    scale = kernels.max(kernels.abs(rows))
    rows = rows / kernels.where(scale > 0, scale, 1)
    indices = kernels.arange(rows, n=rows.shape[0])
    # A stored observation and covariance can supply their original entries.
    # Otherwise use L (H L)ᴴ, which needs only the prior factor's forward action.
    stored = (
        model._form == "covariance"
        and isinstance(model.operator, (Dense, Diagonal))
        and isinstance(observation, Dense)
    )
    cross = model.operator @ observation.H if stored else basis @ dense(design).H
    dtype = working_precision(cross, prior)
    # Accumulate the affine shift with guard digits when the backend supports
    # them, then return to the model's public precision for the rank checks.
    wider = backend_of(prior).accumulation_dtype(dtype, like=prior)
    prior = kernels.astype(prior, dtype=wider)
    columns: list[tuple[Any, Any, Any]] = []
    parts = []
    for _ in range(rank):
        norms = kernels.sum(kernels.abs(rows) ** 2, axis=1)
        index = kernels.argsort(norms)[-1]
        row = kernels.gather(rows, index)
        norm = kernels.gather(norms, index)
        unit = row / kernels.sqrt(kernels.where(norm > 0, norm, 1))
        rows = rows - (rows @ kernels.conj(unit))[:, None] * unit

        select_column = kernels.astype(indices == index, dtype=wider if stored else dtype)
        column = model._compute(apply(cross, select_column))
        parts.append(column)
        direction = kernels.astype(column.value, dtype=wider)
        for pivot, previous, entry in columns:
            direction = direction - previous * (kernels.gather(direction, pivot) / entry)
        pivot = kernels.argsort(kernels.abs(direction))[-1]
        # Scale by an exact power of two. Dividing the entire column by its
        # pivot would round its direction before multiplying by the large mean.
        _, exponent = kernels.frexp(kernels.component_abs(kernels.gather(direction, pivot)))
        direction = kernels.ldexp(direction, 1 - exponent)
        entry = kernels.gather(direction, pivot)
        entry = kernels.where(kernels.abs(entry) > 0, entry, 1)
        columns.append((pivot, direction, entry))
        multiplier = kernels.gather(prior, pivot) / entry
        direction, _ = _align_outputs(direction, prior)
        prior = prior - direction * multiplier
    return kernels.astype(prior, dtype=dtype), parts


def _condition_noiseless(model: Gaussian, observation, value, rank):
    rows, cols = observation.shape
    observed = value if isinstance(value, Result) else _result(value)
    mean = model.mean.results()
    basis, root_parts = _geometry_root(model, mean.value)
    design = observation @ basis
    limit = min(rows, model.rank)
    rank = limit if rank is None else rank
    if rank > limit:
        raise ValueError(f"rank must be between 0 and {limit}")
    pinv(design, rank=rank)  # Validate the static rank before evaluating the observation.
    if rows == 0:
        prior, empty = _align_outputs(mean.value, observed.value)
        zero = kernels.sum(empty, axis=0)
        location = _result(prior + zero, mean, observed, *root_parts)
        return model._with_support(AffineSupport(basis, model.rank), location)
    buffer = model._compute(dense_entries(design))
    materialized = dense(buffer.value)
    if rank == 0 and basis.shape[1]:
        root_parts += check_zero_image(model._compute, observation, basis, buffer)
        materialized = Zero(design.shape, design.dtype)
    inverse = pinv(materialized, rank=rank)
    centered = mean.value
    parts = (mean, observed, *root_parts, buffer)
    if rank == cols:
        # The observation fixes the point regardless of its prior location.
        centered = kernels.zeros(centered.shape, dtype=centered.dtype, like=centered)
    elif rank and model._parameter is not None:
        centered, shifts = _center_exact_prior(
            model, observation, basis, buffer.value, centered, rank
        )
        # Remove the remaining homogeneous correction before introducing y.
        # Its observed coordinates can still be large when the prior also has
        # a large component in the posterior support.
        offset = model._compute(apply(observation, centered))
        shift = model._compute(apply(basis @ inverse, offset.value))
        centered = centered - shift.value
        parts += (*shifts, offset, shift)
    projected = model._compute(apply(observation, centered))
    target, previous = _align_outputs(observed.value, projected.value)
    innovation = target - previous
    correction, unfit = model._compute(
        (
            apply(basis @ inverse, innovation),
            apply(null_space(materialized.H, rank=rank), innovation),
        )
    )
    rtol = relation_tolerance(max(1, *design.shape), canonical_dtype(unfit.value))
    scale = kernels.maximum(kernels.abs(innovation), kernels.abs(target))
    scale = kernels.maximum(scale, kernels.abs(previous))
    # A target outside the observed support defines no conditional law, even
    # when optional verification of the posterior mean and support is off.
    consistent = _residual_result(
        unfit.value,
        scale,
        None,
        1,
        rtol,
        origin="exact observation consistency",
        outside=Status.VIOLATED,
        rhs_norm=column_norm(innovation),
    )
    centered, delta = _align_outputs(centered, correction.value)
    updated = centered + delta
    parts += (projected, correction, unfit, consistent)
    remaining = model.rank - rank
    projector = None
    if not remaining:
        support = Zero((cols, 0), basis.dtype)
    elif not rank:
        support = basis
    else:
        projector = null_space(materialized, rank=rank)
        support = basis @ projector
    if model.verify_residuals:
        parts += _verify_exact(model, observation, updated, target, buffer.value, projector, rtol)
    location = _result(updated, *parts, nan_derivatives=True)
    return model._with_support(AffineSupport(support, remaining), location)


def _verify_exact(model: Gaussian, observation, updated, target, design, projector, rtol):
    """Verify the posterior mean and free directions against the original observation."""
    queries: tuple[Apply, ...] = (apply(observation, updated),)
    if projector is not None:
        # Evaluate (H L')ᴴ without forming the square projector or L'.
        adjoint = _adjoint(design)
        queries += (apply(projector.H, adjoint),)
    image, *projected = model._compute(queries)
    parts: tuple[Result, ...] = (
        image,
        _residual_result(
            image.value,
            updated,
            target,
            observation.norm_bound(),
            rtol,
            origin="exact observation mean",
        ),
    )
    if projected:
        (support_image,) = projected
        parts += (
            replace(support_image, status=_worst(support_image.status), status_axes=()),
            _residual_result(
                support_image.value,
                adjoint,
                None,
                1,
                rtol,
                origin="exact observation support",
                whole=True,
            ),
        )
    return parts


def _pushforward_mean(model: Gaussian, operator, offset):
    mean = model.mean.results()
    mapped = model._compute(apply(operator, mean.value))
    value = (
        mapped.value
        if offset is None
        else mapped.value + _shift_columns(_vector(offset, operator.shape[0]), mapped.value)
    )
    return _result(value, mean, mapped, nan_derivatives=model._support is not None)


def precision_update(
    model: Gaussian, observation: Operator, y, *, noise=None, noise_precision=None
) -> Gaussian:
    if model._form != "canonical" or not hasattr(model.operator, "matrix"):
        raise ValueError("call to_dense_precision before precision_update")
    return condition(
        model, observation, y, noise=noise, noise_precision=noise_precision
    ).to_dense_precision()


def pushforward(
    model: Gaussian, operator: Operator, offset=None, *, rank: int | None = None
) -> Gaussian:
    location = _pushforward_mean(model, operator, offset)
    if model._support is not None or rank is not None or operator.shape[0] > operator.shape[1]:
        # The root does not depend on the mean, so a NaN channel of it must not reach its status.
        value = location.value
        like = kernels.zeros(value.shape, dtype=value.dtype, like=value)
        basis, parts = _geometry_root(model, like)
        rank = min(operator.shape[0], model.rank) if rank is None else rank
        if rank > model.rank:
            raise ValueError("image rank cannot exceed the prior rank")
        support = AffineSupport(operator @ basis, rank)
        if rank == 0:
            if model.rank and operator.shape[0]:
                image = model._compute(dense_entries(support.factor))
                parts += check_zero_image(model._compute, operator, basis, image)
            support = AffineSupport(Zero((operator.shape[0], 0), support.factor.dtype), 0)
        else:
            parts += (model._compute(support.rank_query(location.value)),)
        location = _result(value, location, *parts, nan_derivatives=True)
        return model._with_support(support, location)
    return _replace(
        model,
        operator=_positive_operator(operator @ model._covariance @ operator.H),
        _parameter=location,
        _form="covariance",
    )


def marginal(model: Gaussian, indices, *, rank: int | None = None) -> Gaussian:
    return pushforward(
        model,
        selection(
            indices, model.operator.shape[0], distinct=True, like=model._parameter_result().value
        ),
        rank=rank,
    )


def predict(
    model: Gaussian,
    observation: Operator,
    *,
    noise=None,
    noise_precision=None,
    offset=None,
    rank: int | None = None,
) -> Gaussian:
    if noise is None and noise_precision is None:
        return pushforward(model, observation, offset, rank=rank)
    if rank is None:
        location = _pushforward_mean(model, observation, offset)
        covariance = observation @ model._covariance @ observation.H
    else:
        prediction = pushforward(model, observation, offset, rank=rank)
        location, covariance = prediction._parameter, prediction.operator
    weight, status = model._noise(observation.shape[0], location.value, noise, noise_precision)
    return _replace(
        model,
        operator=_positive_operator(covariance + inv(weight)),
        _parameter=_result(location.value, location, status=status),
        _form="covariance",
        _support=None,
    )


def cross_covariance(model: Gaussian, left: Operator, right: Operator | None = None) -> Operator:
    covariance = left @ model.covariance
    return covariance if right is None else covariance @ right.H


def density_product(model: Gaussian, other: Gaussian, *, key=None) -> Result[tuple[Gaussian, Any]]:
    if model.operator.shape != other.operator.shape or model._complex() != other._complex():
        raise ValueError("density_product requires matching dimensions and real/complex laws")
    first, second = model.mean.results(), other.mean.results()
    h1 = model._compute(apply(model._precision, first.value))
    h2 = other._compute(apply(other._precision, second.value))
    first_linear, second_linear = _align_outputs(h1.value, h2.value)
    fused = _replace(
        model,
        operator=_positive_operator(model._precision + other._precision),
        _parameter=_result(first_linear + second_linear, first, second, h1, h2),
        _form="canonical",
    )
    first_mean, second_mean = _align_outputs(first.value, second.value)
    # Expand singleton channel axes before evaluating the overlap density.
    difference = second_mean - first_mean
    overlap = _replace(
        model,
        operator=_positive_operator(model._covariance + other._covariance),
        _parameter=None,
        _form="covariance",
    )
    normalization = overlap.log_prob.results(difference, event_axis=0, key=key)
    answer = _result(normalization.value, normalization, first, second)
    return Result((fused, answer.value), answer.status, answer.diagnostics)
