"""Conditioning, precision updates, and linear maps of Gaussian laws."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import kernels
from ..backends import backend_of, canonical_dtype, working_dtype
from ..checks import column_norm, tolerance
from ..functions.matrix_functions import sqrtm
from ..operators import (
    Dense,
    Diagonal,
    Factored,
    Operator,
    Zero,
    block,
    dense,
    identity,
    inv,
    null_space,
    pinv,
)
from ..queries import apply, dense_entries, working_precision
from ..result import Result, Status
from ..rules import shapes
from ._common import (
    _adjoint,
    _align_outputs,
    _positive_operator,
    _replace,
    _residual_result,
    _result,
    _selection,
    _shift_columns,
    _stop_gradient,
    _vector,
    _worst,
)
from .geometry import _geometry_root

if TYPE_CHECKING:
    from .gaussian import Gaussian


def _noise_whitener(weight):
    """The factor W½ for a Gram, diagonal or dense precision, when available."""
    gram = shapes.gram_factor(weight.factorization if isinstance(weight, Factored) else weight)
    if gram is not None:
        return gram.H
    if isinstance(weight, (Diagonal, Dense)):
        return sqrtm(weight)
    return None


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
            raise ValueError("noisy conditioning requires a positive definite prior")
        prior, status = model._checked_prior()
        posterior = _condition_noisy(prior, observation, y, noise, noise_precision)
    if status is None:
        return posterior
    parameter = posterior._parameter_result()
    return _replace(posterior, _parameter=_result(parameter.value, parameter, status=status))


def _condition_noisy(model: Gaussian, observation, y, noise, noise_precision):
    rows, cols = observation.shape
    weight, status = model._noise(rows, y, noise, noise_precision)
    backproject = observation.H @ weight
    precision = model._precision
    posterior = precision + backproject @ observation
    saved = isinstance(model.operator, Factored)
    source = model.operator.factorization if saved else model.operator
    root_parts = shapes.root.parts(source) if model._form == "covariance" else None
    if root_parts:
        L = root_parts[0]
        mean = model.mean.results()
        projected = model._compute(apply(observation, mean.value))
        observed, predicted = _align_outputs(y, projected.value)
        residual = observed - predicted
        design = observation @ L
        whitener = _noise_whitener(weight)
        if whitener is not None:
            # Group the whitened design so the planner recognizes its Gram factor.
            weighted = block(((whitener @ design,),))
            gram, update = weighted.H @ weighted, weighted.H @ whitener
        else:
            design = block(((design,),))
            update = design.H @ weight
            gram = update @ design
        inner = _positive_operator(identity(cols, dtype=L.dtype) + gram)
        # Retain W in the defining expression for derivatives at masked zeros.
        # The Gram form can use the precision of L before the planner returns
        # the public dtype.
        public_cov = _positive_operator(inv(posterior))
        form_status = kernels.zeros((), dtype=np.int32, like=y) if status is None else status
        if saved:
            form_status = kernels.maximum(form_status, model.operator.status)
        covariance = Factored(
            public_cov,
            _positive_operator(L @ inv(inner) @ L.H),
            form_status,
            properties=public_cov.properties,
        )
        gain = Factored(public_cov @ backproject, L @ inv(inner) @ update, form_status)
        correction = model._compute(apply(gain, residual))
        prior_mean, delta_mean = _align_outputs(mean.value, correction.value)
        location = _result(prior_mean + delta_mean, mean, projected, correction)
        return _replace(model, operator=covariance, _parameter=location, _form="covariance")
    parameter = model._parameter_result()
    update = apply(backproject, y)
    if model._form == "canonical" or model._parameter is None:
        correction = model._compute(update)
        prior = parameter
    else:
        prior, correction = model._compute((apply(precision, parameter.value), update))
    prior_value, correction_value = _align_outputs(prior.value, correction.value)
    linear = _result(prior_value + correction_value, parameter, prior, correction, status=status)
    return _replace(
        model, operator=_positive_operator(posterior), _parameter=linear, _form="canonical"
    )


def _center_exact_prior(model: Gaussian, observation, basis, design, prior, rank):
    """Choose an equivalent prior location by eliminating its observed directions.

    Translating the prior by Σ Hᴴ u leaves the conditional mean unchanged.
    Pivot on independent columns of Σ Hᴴ and zero one prior coordinate at
    each step. This keeps a large, fully observed component out of the final
    update without subtracting a shift computed from rounded singular vectors.
    """
    # Pivoted Gram-Schmidt on the rows of H L selects independent observations.
    # Only the discrete pivot choices depend on these residuals.
    rows = _stop_gradient(design)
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
    wider = working_dtype(dtype, np.float64)
    backend = backend_of(prior).name
    if backend == "jax":
        from jax.dtypes import canonicalize_dtype

        wider = canonicalize_dtype(wider)
    elif backend == "torch" and prior.device.type == "mps":
        wider = dtype
    prior = kernels.astype(prior, dtype=wider)
    columns = []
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
        return model._with_support(basis, location, model.rank)
    buffer = model._compute(dense_entries(design))
    materialized = dense(buffer.value)
    if rank == 0 and basis.shape[1]:
        root_parts += model._check_zero_image(observation, basis, buffer)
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
    rtol = tolerance(max(1, *design.shape), canonical_dtype(unfit.value))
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
    return model._with_support(support, _result(updated, *parts), remaining)


def _verify_exact(model: Gaussian, observation, updated, target, design, projector, rtol):
    """Verify the posterior mean and free directions against the original observation."""
    queries = (apply(observation, updated),)
    if projector is not None:
        # Evaluate (H L')ᴴ without forming the square projector or L'.
        adjoint = _adjoint(design)
        queries += (apply(projector.H, adjoint),)
    image, *projected = model._compute(queries)
    parts = (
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
            replace(support_image, status=_worst(support_image.status)),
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
    return _result(value, mean, mapped)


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
        basis, parts = _geometry_root(model, location.value)
        rank = min(operator.shape[0], model.rank) if rank is None else rank
        if rank > model.rank:
            raise ValueError("image rank cannot exceed the prior rank")
        image = operator @ basis
        pinv(image, rank=rank)  # Validate rank even on the zero-column path.
        if rank == 0:
            if model.rank and image.shape[0]:
                parts += model._check_zero_image(
                    operator, basis, model._compute(dense_entries(image))
                )
            image = Zero((operator.shape[0], 0), image.dtype)
        else:
            parts += (model._validate_support(image, rank, location.value),)
        return model._with_support(image, _result(location.value, location, *parts), rank)
    return _replace(
        model,
        operator=_positive_operator(operator @ model._covariance @ operator.H),
        _parameter=location,
        _form="covariance",
    )


def marginal(model: Gaussian, indices, *, rank: int | None = None) -> Gaussian:
    return pushforward(
        model,
        _selection(indices, model.operator.shape[0], model._parameter_result().value),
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
        _rank=None,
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
