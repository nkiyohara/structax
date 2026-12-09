"""Array normalization, parameter promises, and distribution result aggregation."""

from collections.abc import Mapping
from dataclasses import fields, replace
from math import isnan, prod

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from ..backends import backend_of, canonical_dtype, working_dtype
from ..checks import backward_error_metrics, tolerance
from ..fields import copy_structure
from ..methods import SLQ, Hutchinson, HutchPP, Lanczos, LanczosFunction, Method, XDiag, XTrace
from ..operators import Dense, Diagonal, dense, select, sqrt
from ..properties import assume, positive_definite, positive_semidefinite
from ..queries import Apply, Diag, LogDet, Quad, Sample, Trace, apply, root
from ..result import Diagnostics, Result, Status
from ..rules import default_rules, infer

_EMPTY_DIAGNOSTICS = Diagnostics()

_STOCHASTIC = (SLQ, Hutchinson, HutchPP, XTrace, XDiag)


def _method_kinds(method):
    if method is None:
        return ()
    if not isinstance(method, Method):
        raise TypeError("distribution method must be a supported Method or a query-type mapping")
    if method._solves_system:
        return (Apply, Quad, Sample)
    if isinstance(method, SLQ):
        return (LogDet,)
    if isinstance(method, XDiag):
        return (Diag,)
    if isinstance(method, Hutchinson):
        return (Trace, Diag)
    if isinstance(method, (HutchPP, XTrace)):
        return (Trace,)
    if isinstance(method, (Lanczos, LanczosFunction)):
        return (Sample,)
    raise ValueError(f"unsupported distribution method {type(method).__name__}")


def _validate_method(method):
    if isinstance(method, Mapping):
        for kind, policy in method.items():
            if policy is None:
                if kind not in (Apply, Quad, Sample, LogDet, Diag, Trace):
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


def _density_result(value, parts, batch, scale, *, status=None):
    answer = _result(value, *parts, batch=batch, status=status)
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
    rows, cols = operator.shape
    if rows != cols:
        raise ValueError(f"expected a square operator, got {operator.shape}")
    if positive_definite in infer(operator, default_rules):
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
    if not x.ndim:
        raise ValueError(f"expected observations with event size {size}, got {x.shape}")
    if event_axis is None:
        event_axis = 0 if x.shape[0] == size else x.ndim - 1
    if not -x.ndim <= event_axis < x.ndim or x.shape[event_axis] != size:
        raise ValueError(f"expected observations with event size {size}, got {x.shape}")
    return event_axis % x.ndim


def _columns(x, size, event_axis=None):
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


def _stop_gradient(x):
    backend = backend_of(x).name
    if backend == "torch":
        return x.detach()
    if backend == "jax":
        from jax.lax import stop_gradient

        return stop_gradient(x)
    return x


def _check_status(finite, holds, *, failure=Status.VIOLATED):
    return kernels.where(
        finite, kernels.where(holds, int(Status.OK), int(failure)), int(Status.UNRESOLVED)
    )


def _hermitian_storage(operator):
    values = _array(operator.matrix)
    finite = kernels.all(kernels.isfinite(values))
    indices = kernels.arange(values, n=values.shape[0])
    eye = kernels.astype(indices[:, None] == indices, dtype=canonical_dtype(values))
    safe = kernels.where(finite, values, eye)
    rounding = tolerance(values.shape[0], canonical_dtype(values)) * kernels.max(kernels.abs(safe))
    symmetric = kernels.all(kernels.abs(safe - _adjoint(safe)) <= rounding)
    status = _check_status(finite, symmetric)
    return replace(operator, matrix=kernels.where(status == Status.OK, values, eye)), status, eye


def _checked_entries(values, *, semidefinite=False):
    """Check scalar or diagonal entries and substitute a safe value on failure."""
    real = kernels.real(values)
    sign = real >= 0 if semidefinite else real > 0
    status = _check_status(
        kernels.all(kernels.isfinite(values)), kernels.all(sign & (kernels.imag(values) == 0))
    )
    return kernels.where(status == Status.OK, values, 1), status


def _checked_stored(operator, evaluate, *, semidefinite=False):
    """Validate stored parameters even when subsequent queries only read some entries."""
    if isinstance(operator, Diagonal):
        values, status = _checked_entries(operator.values, semidefinite=semidefinite)
        return replace(operator, values=values), status
    if not isinstance(operator, Dense) or not operator.shape[0]:
        return operator, None
    operator, status, eye = _hermitian_storage(operator)
    values = operator.matrix
    # Cholesky reads just one triangle. Check storage before asking the planner
    # to verify definiteness at the model's working precision.
    safe = _stop_gradient(values)
    if semidefinite:
        # Applying the PSD square root tests its domain, including zero modes.
        zero = kernels.zeros((values.shape[0],), dtype=values.dtype, like=values)
        query = apply(sqrt(dense(safe, positive_semidefinite)), zero)
    else:
        query = root(dense(safe, positive_definite))
    status = kernels.maximum(status, evaluate(query).status)
    return replace(operator, matrix=kernels.where(status == Status.OK, values, eye)), status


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
    status = _check_status(kernels.isfinite(error), error <= rtol, failure=outside)
    diagnostics = Diagnostics(error, residual_norm=residual, rhs_norm=rhs, origin=origin)
    return Result(kernels.where(status == Status.OK, error, float("nan")), status, diagnostics)


def _worst(value):
    if prod(value.shape):
        return kernels.max(value)
    return kernels.zeros((), dtype=value.dtype, like=value)


def _key(key, like):
    """Normalize native generators to the scalar keys consumed by core sampling."""
    backend = backend_of(like).name
    if backend == "numpy":
        if isinstance(key, np.random.Generator):
            key = key.integers(0, 2**63 - 1)
        return np.asarray(key, dtype=np.int64)
    if backend == "torch":
        import torch

        if isinstance(key, torch.Generator):
            return torch.randint(2**63 - 1, (), generator=key, device=like.device)
        return torch.as_tensor(key, dtype=torch.int64, device=like.device)
    from jax import random

    return random.key(key) if isinstance(key, int) else key


def _selection(indices, n, like):
    if backend_of(like).name == "torch":
        import torch

        if isinstance(indices, slice):
            indices = range(*indices.indices(n))
        if isinstance(indices, range):
            indices = list(indices)
        indices = torch.as_tensor(indices, dtype=torch.int64, device=like.device)
    return select(indices, n, distinct=True)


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


def _result(value, *parts, status=None, batch=None):
    """Keep the worst status and the largest available diagnostic in each field."""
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
    unresolved = (status == Status.OK) & ~finite
    status = kernels.where(unresolved, int(Status.UNRESOLVED), status)
    fill = 0 if canonical_dtype(value).kind in "iu" else float("nan")
    value = kernels.where(status == Status.OK, value, fill)
    if batch is not None:
        value = _restore_batch(value, batch)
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
    return Result(value, status, diagnostics)
