"""Array normalization, parameter promises, and distribution result aggregation."""

from collections.abc import Mapping
from dataclasses import fields, replace
from math import isnan, prod

import numpy as np

from .. import kernels
from .._domain import guard_derivatives
from ..api.defaults import default_rules
from ..backends import array_dtype, backend_of, canonical_dtype, working_dtype
from ..backends.base import array_namespace
from ..checks import backward_error_metrics, structure_tolerance
from ..fields import array_leaves, copy_structure
from ..methods import SLQ, Hutchinson, HutchPP, Lanczos, LanczosFunction, Method, XDiag, XTrace
from ..operators import Operator
from ..properties import assume, positive_definite
from ..queries import Apply, DiagonalEntries, LogDet, QuadraticForm, Sample, Trace
from ..result import Diagnostics, Result, Status
from ..rules import infer

_EMPTY_DIAGNOSTICS = Diagnostics()


def _method_kinds(method):
    if method is None:
        return ()
    if not isinstance(method, Method):
        raise TypeError("distribution method must be a supported Method or a query-type mapping")
    if method._solves_system:
        return (Apply, QuadraticForm, Sample)
    if isinstance(method, SLQ):
        return (LogDet,)
    if isinstance(method, XDiag):
        return (DiagonalEntries,)
    if isinstance(method, Hutchinson):
        return (Trace, DiagonalEntries)
    if isinstance(method, (HutchPP, XTrace)):
        return (Trace,)
    if isinstance(method, (Lanczos, LanczosFunction)):
        return (Sample,)
    raise ValueError(f"unsupported distribution method {type(method).__name__}")


def _validate_method(method):
    if isinstance(method, Mapping):
        for kind, policy in method.items():
            if policy is None:
                if kind not in (Apply, QuadraticForm, Sample, LogDet, DiagonalEntries, Trace):
                    raise ValueError(f"unsupported distribution query type {kind!r}")
            elif kind not in _method_kinds(policy):
                raise ValueError(
                    f"{type(policy).__name__} does not support distribution query {kind!r}"
                )
    else:
        _method_kinds(method)


def _replace(model, **changes):
    result = copy_structure(model)
    for name, value in changes.items():
        object.__setattr__(result, name, value)
    return result


def _unmeasured(value):
    return value is None or type(value) is float and isnan(value)


def _density_result(value, parts, batch, scale, *, status=None, nan_derivatives=False):
    answer = _result(value, *parts, batch=batch, status=status, nan_derivatives=nan_derivatives)
    # The determinant is the last numerical query, followed by the parameter.
    determinant = parts[-2].diagnostics.standard_error
    others = (*parts[:-2], parts[-1])
    error = (
        None
        if any(not _unmeasured(p.diagnostics.standard_error) for p in others)
        else (determinant if _unmeasured(determinant) else abs(scale) * determinant)
    )
    return replace(answer, diagnostics=replace(answer.diagnostics, standard_error=error))


def _positive_operator(operator):
    if not isinstance(operator, Operator):
        raise TypeError("expected a square operator, wrap a matrix with stx.dense(...)")
    if len(operator.shape) != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError(f"expected a 2D square operator, got shape {operator.shape}")
    if positive_definite in operator.properties or positive_definite in infer(
        operator, default_rules
    ):
        return operator
    return assume(operator, positive_definite)


def _array(value):
    dtype = canonical_dtype(value)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iufc":
        raise TypeError("distributions require numeric arrays")
    return kernels.astype(value, dtype=working_dtype(dtype)) if dtype.kind in "iu" else value


def _vector(value, size):
    if isinstance(value, Result):
        data = _vector(value.value, size)
        xp = array_namespace(data)
        code = xp.asarray(value.status, dtype=xp.int32, device=getattr(data, "device", None))
        return replace(value, value=data, status=code)
    shape = getattr(value, "shape", ())
    if len(shape) not in (1, 2) or shape[0] != size:
        raise ValueError(f"expected a vector of shape ({size},) or ({size}, D), got {shape}")
    return _array(value)


def _event_axis(x, size, event_axis):
    if not -x.ndim <= event_axis < x.ndim:
        raise ValueError(
            f"event axis {event_axis} is out of range for observations of shape {x.shape}"
        )
    axis = event_axis % x.ndim
    if x.shape[axis] != size:
        message = f"expected event size {size} on axis {axis}, got {x.shape}"
        if axis == 0 and x.ndim >= 2 and x.shape[-1] == size:
            message += ". pass event_axis=-1 for (..., n) row events"
        elif axis == x.ndim - 1 and x.ndim >= 2 and x.shape[0] == size:
            message += ". pass event_axis=0 for (n, ...) column events"
        raise ValueError(message)
    return axis


def _sample_axis(ndim, event_axis):
    """Where a sample with this many axes holds its events.

    A single vector has only its event axis. Batched samples need the model's
    event axis to exist, as the observations of `log_prob` do.
    """
    if ndim == 1:
        return 0
    if not -ndim <= event_axis < ndim:
        raise ValueError(
            f"event axis {event_axis} is out of range for samples with {ndim} axes; "
            "use event_axis=0 for (n, ...) column events or event_axis=-1 for (..., n) row events"
        )
    return event_axis % ndim


def _place_events(value, event_axis):
    """Move the leading event axis of a sample to the model's event axis."""
    axis = _sample_axis(value.ndim, event_axis)
    return kernels.moveaxis(value, source=0, destination=axis) if axis else value


def _columns(x, size, event_axis):
    """Move the selected event axis first and flatten the remaining batch axes."""
    x = _array(x)
    axis = _event_axis(x, size, event_axis)
    x = kernels.moveaxis(x, source=axis, destination=0)
    batch = x.shape[1:]
    return kernels.reshape(x, shape=(size, prod(batch))) if batch else x, batch


def _shift_columns(vector, x, batch=None):
    if vector.ndim == 1:
        return vector if x.ndim == 1 else vector[:, None]
    if x.ndim == 1:
        raise ValueError("multi-output observations must include the channel axis")
    if batch is None or len(batch) <= 1:
        if x.shape[1] != vector.shape[1]:
            raise ValueError("the first batch axis must match the number of channels")
        return vector
    if batch[0] != vector.shape[1]:
        raise ValueError("the first batch axis must match the number of channels")
    expanded = kernels.reshape(vector, shape=(*vector.shape, *((1,) * (len(batch) - 1))))
    return kernels.reshape(
        expanded + kernels.zeros((1, *batch), dtype=vector.dtype, like=vector), shape=x.shape
    )


def _align_outputs(left, right):
    """Broadcast a shared vector across a second argument's output channels."""
    if left.ndim == 1 and right.ndim == 2:
        left = left[:, None]
    if right.ndim == 1 and left.ndim == 2:
        right = right[:, None]
    return left, right


def _adjoint(x):
    return kernels.conj(kernels.transpose(x))


def _promise_status(finite, holds, *, failure=Status.VIOLATED):
    return kernels.where(
        finite, kernels.where(holds, int(Status.OK), int(failure)), int(Status.UNRESOLVED)
    )


def _hermitian_storage(operator):
    values = _array(operator.matrix)
    finite = kernels.all(kernels.isfinite(values))
    indices = kernels.arange(values, n=values.shape[0])
    eye = kernels.astype(indices[:, None] == indices, dtype=canonical_dtype(values))
    safe = kernels.where(finite, values, eye)
    rounding = structure_tolerance(values.shape[0], canonical_dtype(values)) * kernels.max(
        kernels.abs(safe)
    )
    symmetric = kernels.all(kernels.abs(safe - _adjoint(safe)) <= rounding)
    status = _promise_status(finite, symmetric)
    return (
        replace(operator, matrix=kernels.where(status == int(Status.OK), values, eye)),
        status,
        eye,
    )


def _residual_result(
    image,
    vector,
    target,
    norm,
    rtol,
    *,
    origin,
    outside=Status.UNRESOLVED,
    whole=False,
    rhs_norm=None,
):
    """Measure an affine constraint with the same backward error as a planned solve."""
    if target is None:
        target = kernels.zeros(image.shape, dtype=image.dtype, like=image)
    error, residual, rhs = backward_error_metrics(image, vector, target, norm)
    if rhs_norm is not None:
        rhs = rhs_norm
    if whole:
        error, residual, rhs = map(_worst, (error, residual, rhs))
    status = _promise_status(kernels.isfinite(error), error <= rtol, failure=outside)
    diagnostics = Diagnostics(error, residual_norm=residual, rhs_norm=rhs, origin=origin)
    return Result(kernels.where(status == int(Status.OK), error, float("nan")), status, diagnostics)


def _worst(value):
    if prod(value.shape):
        return kernels.max(value)
    return kernels.zeros((), dtype=value.dtype, like=value)


def _collapsed(part):
    """A result with one status and one measurement for all of its channels."""
    measured = {
        field.name: _worst(value)
        for field in fields(Diagnostics)
        if not field.metadata.get("static")
        and getattr(value := getattr(part.diagnostics, field.name), "shape", ())
    }
    return replace(
        part,
        status=_worst(part.status),
        status_axes=(),
        diagnostics=replace(part.diagnostics, **measured),
    )


def _restore_batch(value, shape):
    if getattr(value, "ndim", 0) and value.shape != shape:
        if prod(value.shape) != prod(shape):
            return kernels.max(value)
        return kernels.reshape(value, shape=shape)
    return value


def _merge_measurements(a, b):
    if not prod(getattr(a, "shape", ())):
        return b
    if not prod(getattr(b, "shape", ())):
        return a
    if _unmeasured(a):
        return b
    if _unmeasured(b):
        return a
    if getattr(a, "shape", ()) and getattr(b, "shape", ()) and a.shape != b.shape:
        a, b = kernels.max(a), kernels.max(b)
    return kernels.where(
        kernels.ne(a, a), b, kernels.where(kernels.ne(b, b), a, kernels.maximum(a, b))
    )


def _mask_with_derivatives(value, ok):
    """NaN in failed entries, for the value, its tangent and its nonzero cotangents.

    A plain `where` has a zero derivative in the entries it replaces, which reads as a
    stationary point. As in a plan, a zero cotangent does not reach a failed entry.
    """
    missing = float("nan")

    def tangent(arguments, directions, result):
        direction = directions[0]
        return None if direction is None else kernels.where(arguments[1], direction, missing)

    def pullback(arguments, result, cotangent):
        if cotangent is None:
            return None, None
        used = kernels.where(kernels.eq(cotangent, 0), cotangent, missing)
        return kernels.where(arguments[1], cotangent, used), None

    def second(arguments, result, cotangents, directions):
        # The pullback does not depend on the value, so it has no change to report.
        return pullback(arguments, result, None if cotangents is None else 0 * cotangents)

    mask = backend_of(value).implicit(
        lambda value, ok: kernels.where(ok, value, missing),
        vjp=pullback,
        jvp=tangent,
        second=second,
    )
    return mask(value, ok)


def _result(value, *parts, status=None, batch=None, event_shape=(), nan_derivatives=False):
    """Keep the worst status and the largest available diagnostic in each field.

    With `nan_derivatives` a failed value also has NaN derivatives.
    """
    if status is None:
        status = kernels.zeros((), dtype=np.int32, like=value)
    diagnostics = _EMPTY_DIAGNOSTICS
    origins = []
    uncertain = 0
    for part in parts:
        if part.diagnostics.origin and part.diagnostics.origin not in origins:
            origins.append(part.diagnostics.origin)
        uncertain += not _unmeasured(part.diagnostics.standard_error)
        part_status = part.status
        if not prod(getattr(part_status, "shape", ())):
            continue
        if getattr(part_status, "shape", ()) not in ((), value.shape, value.shape[1:]):
            part_status = kernels.max(part_status)
        if status.shape and part_status.shape and status.shape != part_status.shape:
            status = kernels.max(status)
            part_status = kernels.max(part_status)
        status = kernels.maximum(status, part_status)
        diagnostics = Diagnostics(
            *(
                _merge_measurements(
                    getattr(diagnostics, field.name), getattr(part.diagnostics, field.name)
                )
                for field in fields(Diagnostics)
                if not field.metadata.get("static")
            )
        )
    finite = kernels.isfinite(value)
    if value.ndim > status.ndim:
        finite = kernels.all(finite, axis=0)
        if not status.ndim:
            finite = kernels.all(finite)
    unresolved = (status == int(Status.OK)) & ~finite
    status = kernels.astype(
        kernels.where(unresolved, int(Status.UNRESOLVED), status), dtype=np.int32
    )
    fill = 0 if array_dtype(value).kind in "iu" else float("nan")
    ok = status == int(Status.OK)
    value = _mask_with_derivatives(value, ok) if nan_derivatives else kernels.where(ok, value, fill)
    if batch is not None:
        value = _restore_batch(value, (*event_shape, *batch))
        status = _restore_batch(status, batch)
        diagnostics = Diagnostics(
            *(
                _restore_batch(getattr(diagnostics, field.name), batch)
                for field in fields(Diagnostics)
                if not field.metadata.get("static")
            )
        )
    diagnostics = replace(diagnostics, origin="; ".join(origins) or None)
    if uncertain > 1:
        diagnostics = replace(diagnostics, standard_error=None)
    return Result(value, status, diagnostics, _masked=True)


def _connect(value, ok, *trees):
    """Give a value NaN derivatives with respect to every floating array of `trees` unless ok."""
    sources = tuple(a for a in array_leaves(trees) if array_dtype(a).kind in "fc")
    return guard_derivatives(value, ok, sources)
