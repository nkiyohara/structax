"""A fixed set of observation slots and a Woodbury solve on their row space."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..api import results
from ..backends import array_dtype, backend_of, native_backend_of, register_kinds
from ..fields import PyTreeNode
from ..kernels.safe_math import Gate
from ..operators import Operator, guard_operator, low_rank
from ..operators.helpers import checked_index_data
from ..properties import assume, positive_definite
from ..queries import apply, working_precision
from ..result import Status
from ._common import _adjoint, _columns, _connect, _restore_batch, _result, _shift_columns, _worst
from ._online_noise import (
    DiagonalWhitener,
    _cast,
    _rows,
    is_correlated,
    prepare_whitener,
)
from ._online_rows import describe_local, prepare_dense_rows
from ._online_update import Buffer, Slot, Storage


@dataclass(frozen=True, eq=False)
class Window(PyTreeNode):
    """Prior moments and scaled observations in slot order.

    Rows from a correlated update retain their noise covariance after row
    scaling. The covariance correction uses matched Cholesky factors for
    positive weights and a residual update for zero precision derivatives.
    """

    covariance: Operator
    location: Any
    spread: Any
    design: Any
    targets: Any
    weight: Any
    correlation: Any
    active: Any
    root: Any
    residual: Any
    reference_mean: Any
    variance: Any


register_kinds(Window)


def _storage(size: int, shape: tuple[int, ...]) -> Storage:
    """Budget the carry and rebuild together, including the K-column prior action."""
    n = shape[0]
    return Storage(
        (
            Slot({"rows": Buffer((size, n))}, copies=8),
            Slot({"targets": Buffer((size, *shape[1:]))}, copies=3),
            Slot({"weight": Buffer((size,))}, copies=2),
            Slot({"capacitance": Buffer((size, size), formed=True)}, copies=6),
            Slot({"mean": Buffer(shape)}, copies=3),
            Slot({"variance": Buffer((n,))}, copies=2),
            Slot({"status": Buffer(())}),
        ),
        hint="reduce max_observations= or increase Limits",
    )


def initialize(cls, prior, size):
    parameter = prior._parameter_result().value
    shape = tuple(parameter.shape)
    storage = _storage(size, shape)
    storage.require(prior.limits, (prior.operator, parameter), shape[0])
    model, code = prior._checked_prior()
    mean = model.mean.results()
    variance = model.variance.results()
    gate = Gate.start(_worst(mean.status)).merge(_worst(variance.status))
    if code is not None:
        gate = gate.merge(code)
    dtype = working_precision(model.operator, parameter)
    location = gate.sanitize(k.astype(mean.value, dtype=dtype))
    spread = gate.sanitize(_cast(variance.value, k.real(location)))
    design = k.zeros((size, shape[0]), dtype=dtype, like=location)
    window = Window(
        model.covariance,
        location,
        spread,
        design,
        k.zeros((size, *shape[1:]), dtype=dtype, like=location),
        k.zeros((size,), dtype=spread.dtype, like=location),
        eye_like(size, location),
        k.zeros((size,), dtype=np.bool_, like=location),
        design,
        design,
        location,
        spread,
    )
    return cls(
        window,
        location,
        gate.status,
        "window",
        type(prior),
        prior.limits,
        prior.errors,
        prior.event_axis,
        prior.verify_residuals,
        prior._rules,
    )


def _block(state, observation, y, noise, noise_precision, gate):
    """Scale each row separately so any principal submatrix still represents its slots."""
    m = observation.shape[0]
    like = state._rhs
    # Validate diagonal variances as strictly positive entries. Inverting the
    # variance before taking its square root can overflow the reciprocal VJP
    # even with a zero seed from recover.
    variance = noise is not None and not is_correlated(noise)
    whitener, gate = prepare_whitener(
        m,
        like,
        None if variance else noise,
        noise if variance else noise_precision,
        state._entries,
        gate.status,
        strict=variance,
    )
    eye = eye_like(m, like)
    correlation = eye
    if not isinstance(whitener, DiagonalWhitener):
        # Whitening mixes observations. Recover a covariance root and retain
        # its normalized Gram matrix so deletion marginalizes the original noise.
        root, gate = gate.check_finite(whitener.root, fallback=eye)
        inverse = k.solve_triangular(root, eye, lower=noise is not None)
        inverse, gate = gate.check_finite(inverse, fallback=eye)
        peak = k.max(k.component_abs(stop_gradient(inverse)), axis=1)
        peak, gate = gate.check(peak, k.all(peak > 0), fallback=1)
        unit = inverse / peak[:, None]
        correlation = unit @ _adjoint(unit)
        whitener = DiagonalWhitener(k.ones((m,), dtype=peak.dtype, like=like))
        scale = 1 / peak
    else:
        scale = None

    rows = prepare_dense_rows(
        observation,
        describe_local(observation, like.shape[0]),
        y,
        like,
        whitener,
        state._entries,
        gate,
        lambda name, value: value,
    )
    gate = rows.gate
    weight = k.ones((m,), dtype=rows.weight.dtype, like=like)
    if variance:
        # The reciprocal VJP squares the inverse scale. Mask subnormal
        # variances first, even when recover will send a zero cotangent.
        tiny = float(np.finfo(array_dtype(rows.weight)).tiny)
        safe, gate = gate.check(rows.weight, k.all(rows.weight >= tiny), fallback=1)
        scale = 1 / k.sqrt(safe)
    elif scale is None:
        # Absorb the value of positive precision into the rows, but keep
        # its variation linear in weight. No square root is taken at zero.
        reference = stop_gradient(k.where(rows.weight > 0, rows.weight, 1))
        weight = rows.weight / reference
        scale = k.sqrt(reference)
    scale, gate = gate.check_finite(scale)
    design, gate = gate.check_finite(rows.design * scale[:, None])
    targets, gate = gate.check_finite(rows.observed * _rows(scale, rows.observed))
    return design, targets, weight, correlation, gate


def condition(state, observation, y, noise, noise_precision):
    window = state._factor
    m, n = observation.shape
    if m < 1:
        raise ValueError("a window update requires at least one observation")
    size = window.active.shape[0]
    gate = Gate.start(state.status)
    if m > size:
        metric = noise if noise is not None else noise_precision
        if isinstance(metric, Operator):
            if metric.shape != (m, m):
                raise ValueError("noise shape must match observation rows")
        elif getattr(metric, "shape", ()) not in ((), (m,)):
            raise ValueError("noise must be scalar, diagonal or a square operator")
        return replace(state, status=gate.merge(int(Status.VIOLATED)).status)
    storage = _storage(size, tuple(state._rhs.shape))
    storage.require(state.limits, window, n)
    free = ~window.active
    rank = k.prefix_sum(k.astype(free, dtype=np.int32))
    gate = gate.require(rank[-1] >= m, failure=Status.VIOLATED)
    design, targets, weight, correlation, gate = _block(
        state, observation, y, noise, noise_precision, gate
    )
    # A partial permutation inserts the block into the lowest free slots.
    insert = free & (rank <= m) & gate.ok
    mapping = insert[:, None] & (rank[:, None] == k.arange(free, n=m)[None, :] + 1)
    scatter = k.astype(mapping, dtype=design.dtype)
    block = scatter @ correlation @ _adjoint(scatter)
    candidate = replace(
        window,
        design=k.where(insert[:, None], scatter @ design, window.design),
        targets=k.where(_rows(insert, targets), scatter @ targets, window.targets),
        weight=k.where(insert, k.real(scatter) @ weight, window.weight),
        correlation=k.where(insert[:, None] & insert[None, :], block, window.correlation),
        active=window.active | insert,
    )
    return _rebuild(state, candidate, gate, storage)


def remove(state, index):
    window = state._factor
    active = window.active
    size = active.shape[0]
    gate = Gate.start(state.status)
    storage = _storage(size, tuple(state._rhs.shape))
    storage.require(state.limits, window, state._rhs.shape[0])
    if isinstance(index, Integral):
        index = (index,)
    if isinstance(index, (tuple, list)):
        if not index or any(isinstance(i, bool) or not isinstance(i, Integral) for i in index):
            raise ValueError("provide a nonempty sequence of integer slots")
        indices = k.constant(
            active, value=tuple(int(i) if 0 <= int(i) < size else -1 for i in index), dtype=np.int32
        )
    else:
        if getattr(index, "ndim", -1) not in (0, 1) or array_dtype(index).kind not in "iu":
            raise ValueError("provide an integer slot or vector of slots")
        indices = index[None] if index.ndim == 0 else index
    count = indices.shape[0]
    if not count:
        raise ValueError("provide at least one slot")
    if count > size:
        return replace(state, status=gate.merge(int(Status.VIOLATED)).status)
    indices, code = checked_index_data(indices, size)
    matches = indices[:, None] == k.arange(active, n=size)[None, :]
    drop = ~k.all(~matches, axis=0)
    valid = k.sum(k.astype(drop & active, dtype=np.int32)) == count
    gate = gate.merge(code).require(valid, failure=Status.VIOLATED)
    keep = ~(drop & gate.ok)
    candidate = replace(
        window,
        design=k.where(keep[:, None], window.design, 0),
        targets=k.where(_rows(keep, window.targets), window.targets, 0),
        weight=k.where(keep, window.weight, 0),
        correlation=k.where(
            keep[:, None] & keep[None, :], window.correlation, eye_like(size, window.design)
        ),
        active=active & keep,
    )
    return _rebuild(state, candidate, gate, storage)


def _rebuild(state, window: Window, gate: Gate, storage: Storage):
    """Apply C only to K columns. Empty slots contribute identity pivots."""
    size = window.active.shape[0]
    eye = eye_like(size, window.design)
    gate = gate.merge(pd_status(window.correlation))
    lower = k.cholesky(gate.sanitize(window.correlation, fallback=eye))
    design = k.solve_triangular(lower, gate.sanitize(window.design), lower=True)
    targets = k.solve_triangular(lower, gate.sanitize(window.targets), lower=True)
    design, gate = gate.check_finite(design)
    targets, gate = gate.check_finite(targets)
    applied = results(
        apply(window.covariance, _adjoint(design)),
        limits=state.limits,
        rules=state._rules,
        verify_residuals=state.verify_residuals,
    )
    projection, gate = gate.merge(_worst(applied.status)).check_finite(_adjoint(applied.value))
    positive = window.weight > 0
    # With B = H C and W = diag(weight), solve (I + W B Hᴴ) A = W B.
    # Keeping W on one side gives the finite derivative at zero precision.
    weighted = window.weight[:, None] * projection
    system = storage.hold("capacitance", eye + weighted @ _adjoint(design))
    # Zero weights give identity rows. Only the positive principal block
    # needs a definiteness check before the differentiable solve.
    measured = k.where(positive[:, None], design, 0)
    basis = k.where(positive[:, None], projection, 0)
    symmetric = eye + basis @ _adjoint(measured)
    gate = gate.require_finite(system).require(pd_status(symmetric) == 0)
    solve = backend_of(system).kernels["solve_checked"]
    gain, solved = solve(gate.sanitize(system, fallback=eye), gate.sanitize(weighted))
    gain, gate = gate.check(gain, solved)
    # Positive weights are normalized to one. Their matched Cholesky factors
    # preserve Hermiticity without multiplying by an explicit inverse.
    lower = k.cholesky(gate.sanitize(symmetric, fallback=eye))
    root = k.solve_triangular(lower, gate.sanitize(basis), lower=True)
    root, gate = gate.check_finite(root)
    innovation, gate = gate.check_finite(targets - design @ window.location)
    # Reference posterior at fixed precision. Its projected covariance D
    # and mean allow exact likelihood reweighting, even at zero precision.
    residual, gate = gate.check_finite(projection - (design @ _adjoint(root)) @ root)
    offset = k.solve_triangular(lower, gate.sanitize(innovation), lower=True)
    reference_mean, gate = gate.check_finite(window.location + _adjoint(root) @ offset)
    location, gate = gate.check_finite(window.location + _adjoint(gain) @ innovation)
    variance = window.spread - k.sum(k.real(k.conj(projection) * gain), axis=0)
    variance, gate = gate.check_finite(variance)
    # Same half-precision resolution criterion as noisy batch conditioning.
    # Every positive weight is already absorbed in the scaled design.
    precision = k.sum(k.abs(stop_gradient(measured)) ** 2, axis=0)
    limit = np.finfo(array_dtype(variance)).eps ** -0.5
    # Also bound the digits lost in prior minus correction. Compare without
    # dividing by a possibly zero or negative posterior variance.
    post = stop_gradient(variance)
    resolved = (post > 0) & (stop_gradient(window.spread) / limit <= post)
    gate = gate.require(k.all(resolved & (precision * post <= limit)))
    updated = replace(
        window,
        root=storage.hold("rows", root),
        residual=storage.hold("rows", residual),
        reference_mean=storage.hold("mean", reference_mean),
        variance=storage.hold("variance", variance),
    )
    return replace(
        state,
        _factor=updated,
        _rhs=storage.hold("mean", location),
        status=storage.hold("status", gate.status),
    )


def checked(answer, state):
    """Keep the ordinary array derivative on success, including higher orders."""
    ok = answer.status == 0
    xp = native_backend_of(ok)

    def guarded():
        return _connect(answer.value, ok, state)

    value = guarded() if xp.is_compiling() else xp.cond(k.all(ok), lambda: answer.value, guarded)
    return replace(answer, value=value)


def _law(state, covariance, mean):
    return state._law.from_covariance(
        guard_operator(covariance, state.status),
        mean=mean,
        limits=state.limits,
        rules=state._rules,
        errors=state.errors,
        event_axis=state.event_axis,
        verify_residuals=state.verify_residuals,
    )


def _reweight(state):
    """A precision change dW about the Cholesky posterior, zero in value.

    D = H C_post. Keeping dW linear gives the exact derivatives of the
    likelihood and covariance without differentiating sqrt(w) at zero.
    """
    window = state._factor
    gate = Gate.start(state.status)
    change = gate.sanitize(window.weight - stop_gradient(window.weight))
    eye = eye_like(change.shape[0], window.design)
    lower = k.cholesky(gate.sanitize(window.correlation, fallback=eye))
    design = k.solve_triangular(lower, gate.sanitize(window.design), lower=True)
    system = eye + (change[:, None] * window.residual) @ _adjoint(design)
    return change, lower, design, system


def log_prob(state, x, event_axis):
    window = state._factor
    if not native_backend_of(window.weight).is_differentiated(window.weight):
        return as_gaussian(state).log_prob.results(x, event_axis=event_axis)

    # Evaluate the matched-factor density at the reference precision. The
    # log likelihood ratio for dW is zero in value and carries its derivatives.
    covariance = window.covariance - low_rank(_adjoint(window.root))
    reference = _law(state, covariance, window.reference_mean)
    answer = reference.log_prob.results(x, event_axis=event_axis)
    change, lower, design, system = _reweight(state)
    targets = k.solve_triangular(lower, window.targets, lower=True)
    axis = state.event_axis if event_axis is None else event_axis
    columns, batch = _columns(x, window.location.shape[0], axis)
    dtype = working_precision(window.covariance, window.design, columns)
    predicted = k.astype(design, dtype=dtype) @ k.astype(columns, dtype=dtype)
    residual = _shift_columns(targets, predicted, batch) - predicted
    error = k.sum(k.real(k.conj(residual) * _rows(change, residual) * residual), axis=0)
    # The normalizer uses the two innovation vectors before and after
    # reweighting, since (I + H C_post Hᴴ dW) after = before.
    before = targets - design @ window.reference_mean
    after = targets - design @ state._rhs
    quadratic = k.sum(k.real(k.conj(before) * _rows(change, before) * after), axis=0)
    _, logdet = k.slogdet(system)
    if quadratic.ndim and len(batch) > 1:
        quadratic = k.reshape(quadratic, shape=(batch[0], *((1,) * (len(batch) - 1))))
    factor = 1 if array_dtype(predicted).kind == "c" else 0.5
    value = answer.value + factor * (logdet + quadratic - _restore_batch(error, batch))
    return checked(_result(value, answer), state)


def as_gaussian(state):
    window = state._factor
    base = window.covariance
    if native_backend_of(window.weight).is_differentiated(window.weight):
        change, _, _, system = _reweight(state)
        solve = backend_of(system).kernels["solve_checked"]
        gain, valid = solve(system, change[:, None] * window.residual)
        # The correction is zero in value, so the prior retains its PD promise.
        correction = low_rank(_adjoint(window.residual), _adjoint(gain))
        base = guard_operator(
            assume(base - correction, positive_definite),
            Gate.start(state.status).require(valid).status,
        )
    return _law(state, base - low_rank(_adjoint(window.root)), state.mean.results())
