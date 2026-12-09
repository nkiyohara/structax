"""Gaussian draws and coordinate transformations through covariance roots."""

from dataclasses import replace

from .. import kernels
from ..methods import Lanczos, LanczosFunction
from ..operators import dense, inv, power
from ..queries import Sample, apply, root, sample, solve, working_precision
from ..result import Result
from ..rules import shapes
from ._checks import _columns, _event_axis, _key, _result, _shift_columns, _worst


def _lanczos_method(model, policy):
    if isinstance(policy, LanczosFunction):
        return policy
    return LanczosFunction(
        steps=policy.max_iterations or min(30, model.operator.shape[0]), rtol=policy.rtol
    )


def _sample(model, key, count, method):
    parameter = model._parameter_result()
    key = _key(key, parameter.value)
    channels = parameter.value.shape[1] if parameter.value.ndim == 2 else None
    draws = count if channels is None else channels * (1 if count is None else count)
    if model._support is not None:
        if method is not None:
            raise ValueError("affine-support sampling uses the covariance factor directly")
        if count is not None and count < 0:
            raise ValueError("count must be nonnegative")
        width = model._support.shape[1]
        shape = (width,) if draws is None else (width, draws)
        noise = kernels.normal(
            key, shape=shape, dtype=working_precision(model.operator, parameter.value)
        )
        draw = model._compute(apply(model._support, noise))
        return parameter.value, draw, (parameter,)
    covariance = model._covariance
    # A complex mean on a real covariance still denotes a circular complex law.
    extra_complex = model._complex() and working_precision(covariance).kind != "c"
    if extra_complex:
        key, second = kernels.split_key(key, count=2)
    policy = method or model._method(Sample)
    if isinstance(policy, (Lanczos, LanczosFunction)):
        if count is not None and count < 0:
            raise ValueError("count must be nonnegative")
        action_method = _lanczos_method(model, policy)
        shape = (model.operator.shape[0],) if draws is None else (model.operator.shape[0], draws)
        noise = kernels.normal(
            key, shape=shape, dtype=working_precision(model.operator, parameter.value)
        )
        transform = power(model.operator, 0.5 if model._form == "covariance" else -0.5)
        draw = model._compute(apply(transform, noise, method=action_method))
        mean = model.mean(return_result=True)
        return mean.value, draw, (mean, parameter)
    query = sample(covariance, key, count=draws, method=method)
    if model._form == "canonical":
        mean, draw = model._compute((model._mean_query(parameter), query))
        parts = (mean, parameter)
    else:
        mean, draw, parts = parameter, model._compute(query), (parameter,)
    if extra_complex:
        imaginary = model._compute(sample(covariance, second, count=draws, method=method))
        draw = _result((draw.value + 1j * imaginary.value) / 2**0.5, draw, imaginary)
    return mean.value, draw, parts


def _sample_result(model, mean, draw, parts, count, status=None):
    batch = (mean.shape[1],) if mean.ndim == 2 else ()
    if count is not None:
        batch += (count,)
    value = kernels.reshape(draw.value, shape=(model.operator.shape[0], *batch))
    shifted = mean if count is None else mean[..., None]
    # Collapse per-column status before restoring the output layout.
    collapsed = tuple(replace(part, status=_worst(part.status)) for part in (draw, *parts))
    answer = _result(draw.value, *collapsed, status=status)
    final = _result(shifted + value, status=kernels.max(answer.status))
    return Result(final.value, final.status, answer.diagnostics)


def _root_operator(model):
    saved = model.factor()
    parts = shapes.root.parts(saved.operator.factorization)
    if parts is not None:
        return parts[0], saved.operator.status
    answer = model._compute(root(model.operator))
    return dense(answer.value), answer.status


def _transform(model, x, event_axis, inverse):
    if model._support is not None:
        raise ValueError("ambient whitening requires a positive definite covariance")
    axis = _event_axis(
        x, model.operator.shape[0], model.event_axis if event_axis is None else event_axis
    )
    columns, batch = _columns(x, model.operator.shape[0], axis)
    mean = model.mean(return_result=True)
    policy = model._method(Sample)
    action_method = None
    if isinstance(policy, (Lanczos, LanczosFunction)):
        status = mean.status
        exponent = 0.5 if model._form == "covariance" else -0.5
        transform = power(model.operator, exponent if inverse else -exponent)
        action_method = _lanczos_method(model, policy)
    else:
        L, status = _root_operator(model)
        transform = L if model._form == "covariance" else inv(L.H)
    if inverse:
        answer = model._compute(apply(transform, columns, method=action_method))
        value = answer.value + _shift_columns(mean.value, columns, batch)
    else:
        centered = columns - _shift_columns(mean.value, columns, batch)
        query = (
            apply(transform, centered, method=action_method)
            if action_method
            else solve(transform, centered)
        )
        answer = model._compute(query)
        value = answer.value
    # A retained root works in its saved precision; only the final public
    # coordinates adopt the dtype of the distribution and observations.
    value = kernels.astype(value, dtype=working_precision(model.operator, x, mean.value))
    answer = _result(value, mean, answer, status=status)
    value = kernels.moveaxis(
        kernels.reshape(answer.value, shape=(model.operator.shape[0], *batch)),
        source=0,
        destination=axis,
    )
    return Result(value, answer.status, answer.diagnostics)
