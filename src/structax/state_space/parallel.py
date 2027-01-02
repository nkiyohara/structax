"""Associative Gaussian filtering with checked status for each prefix."""

from functools import partial
from typing import Any, NamedTuple

import numpy as np
from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import adjoint as _adjoint
from .._domain import eye_like, stop_gradient
from ..api import batch, results
from ..backends import canonical_dtype, native_backend_of
from ..families.lti_state_space.algorithms import time_scan
from ..operators import dense
from ..queries import solve
from ..result import Diagnostics, Result, Status
from ._numerics import Observations, _eye, _mv, congruence, contained, unchecked


def _checked_elements(values, status):
    """Record every failure before storing the prefix, including unused fields."""
    xp = array_namespace(values[0])
    a, b, c, eta, j = values
    matrices = xp.isfinite(a) & xp.isfinite(c) & xp.isfinite(j)
    vectors = xp.isfinite(b) & xp.isfinite(eta)
    valid = xp.all(matrices & vectors[..., None], axis=(1, 2))
    status = xp.where((status == 0) & ~valid, int(Status.UNRESOLVED), status)
    return *values, status


def _masked(elements):
    """Substitute finite placeholders on read, before any arithmetic.

    Keeping the verdict with the raw fields lets a gather fuse the masks instead
    of waiting for every field to be checked before writing the scan buffers.
    """
    *values, status = elements
    xp = array_namespace(status)
    valid = status == 0
    safe = tuple(xp.where(valid.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0) for x in values)
    return *safe, status


def _prefix_schedule(length):
    """Schedule the balanced reduction and prefix expansion in fixed-width rows.

    Slots [0, length) hold the original elements. A merge appends to the
    earliest free row after both inputs. With O(T/log T) lanes there are
    O(log T) full rows, plus at most the tree depth of partial rows.
    """
    levels = length.bit_length() - 1
    width = min(length // 2, (length + levels - 1) // levels)
    initial = (length + width - 1) // width
    totals = list(range(length))
    rows: list[list[tuple[int, int]]] = []
    first_free = 0

    def merge(a, b):
        nonlocal first_free
        row = max(first_free, max(a, b) // width + 1 - initial)
        while row < len(rows) and len(rows[row]) == width:
            row += 1
        if row == len(rows):
            rows.append([])
        slot = (initial + row) * width + len(rows[row])
        rows[row].append((a, b))
        while first_free < len(rows) and len(rows[first_free]) == width:
            first_free += 1
        return slot

    for end in range(1, length):
        # Reduce the largest aligned power-of-two range ending here.
        stride = 1
        while (end + 1) % (2 * stride) == 0:
            totals[end] = merge(totals[end - stride], totals[end])
            stride *= 2

    # Expand coarse prefixes before fine ones. Each missing prefix
    # appends one aligned range to a prefix from the previous level.
    for level in reversed(range(levels)):
        stride = 1 << level
        for end in range(3 * stride - 1, length, 2 * stride):
            totals[end] = merge(totals[end - stride], totals[end])

    # Unused slots repeat a real pair and are never read.
    for pairs in rows:
        pairs.extend([pairs[-1]] * (width - len(pairs)))
    return initial, np.asarray(rows, dtype=np.int32), np.asarray(totals, dtype=np.int32)


def _blocked_scan(combine, elements):
    """One compiled combine body for the entire up- and down-sweep."""
    length = elements[0].shape[0]
    if length < 2:
        return elements
    xp = array_namespace(elements[0])
    backend = native_backend_of(elements[0])
    initial, rows, slots = _prefix_schedule(length)
    count, width, _ = rows.shape

    def indices(a):
        return backend.asarray(a, like=elements[0])

    def allocate(a):
        unused = (initial + count) * width - length
        tail = xp.zeros((unused, *a.shape[1:]), dtype=a.dtype, device=backend.device_of(a))
        return xp.concat((a, tail), axis=0).reshape((-1, width, *a.shape[1:]))

    def read(work, positions):
        return tuple(a.reshape((-1, *a.shape[2:]))[positions] for a in work)

    def step(work, row):
        i, pairs = row
        result = combine(read(work, pairs[:, 0]), read(work, pairs[:, 1]))
        return tuple(k.set_at(a, i, b) for a, b in zip(work, result, strict=True)), ()

    targets = indices(np.arange(initial, initial + count, dtype=np.int32))
    work, _ = k.scan(step, tuple(map(allocate, elements)), (targets, indices(rows)))
    return read(work, indices(slots))


def _symmetrize(a):
    return a * 0.5 + _adjoint(a) * 0.5


def execute_results(query, **options):
    """Keep the two checked substitutions together as one prefix result."""
    solved = results(query, **options)
    if isinstance(solved, Result):
        return solved
    first, second = solved
    xp = array_namespace(first.status)
    status = xp.maximum(first.status, second.status)
    return Result((first.value, second.value), status, Diagnostics(), status_axes=first.status_axes)


def _combine(left, right, *, limits, rules, verify_residuals, defer_mask=False):
    """Särkkä–García-Fernández's five-element Gaussian filtering operator.

    Temporal Parallelization of Bayesian Smoothers, IEEE TAC 66 (2021),
    https://doi.org/10.1109/TAC.2020.2976316, equations (15)–(16).
    """
    if defer_mask:
        left, right = _masked(left), _masked(right)
    ai, bi, ci, ei, ji, left_status = left
    aj, bj, cj, ej, jj, right_status = right
    if not ai.shape[0]:
        return left
    xp = array_namespace(ai)
    unit = _eye(ai)
    status = xp.maximum(left_status, right_status)

    def paired(matrix, first, second):
        op = dense(matrix)
        return solve(op, first), solve(op.H, second)

    # Every product here becomes a factor of a later one. Zeros leave the
    # identity in the transfer solve of a failed lane.
    status, coupling, state, message = contained(
        status, ci @ jj, bi + _mv(ci, ej), ej - _mv(jj, bi)
    )
    # Hermitian messages give I + J_j C_i = (I + C_i J_j)ᴴ. Share the
    # packed LU while checking both original equations, even when A_i = 0.
    query = batch(paired, _adjoint(unit + coupling), _adjoint(aj), ai)
    solved = execute_results(query, limits=limits, rules=rules, verify_residuals=verify_residuals)
    status = xp.maximum(status, xp.max(solved.status, axis=-1))
    status, transfer, information = contained(status, *map(_adjoint, solved.value))
    status, spread, weight = contained(status, transfer @ ci, information @ jj)
    values = (
        transfer @ ai,
        _mv(transfer, state) + bj,
        _symmetrize(spread @ _adjoint(aj) + cj),
        _mv(information, message) + ei,
        _symmetrize(weight @ ai + ji),
    )
    result = _checked_elements(values, status)
    return result if defer_mask else _masked(result)


# The largest bound on the covariance error, relative to the innovation variance,
# that a filter may report as resolved. The bound exceeds the error itself. In
# comparisons with exact filters this admits errors of at most one percent.
_CANCELLATION = 1 / 16

# A measured error carries none of that slack. Hold the variances it reaches to
# one part in 128.
_MEASURED = 8


class Causal(NamedTuple):
    """Each step of the sequential recursion, as a filter computed it."""

    variances: Any
    gains: Any
    innovations: Any
    covariances: Any


def _deviations(p):
    xp = array_namespace(p)
    return xp.sqrt(xp.abs(xp.real(xp.linalg.diagonal(p))))


def _diagonal(v):
    return v[..., None] * eye_like(v.shape[-1], v)


def _accumulate(transfers, sources, parallel):
    """Solve E[t] = A[t] E[t−1] A[t]ᴴ + D[t] for each source D, in the filter's own order."""
    if parallel:

        def compose(left, right):
            (a, *errors), (b, *added) = left, right
            return b @ a, *(b @ e @ _adjoint(b) + d for e, d in zip(errors, added, strict=True))

        return _blocked_scan(compose, (transfers, *sources))[1:]

    def step(errors, row):
        a, *added = row
        errors = tuple(a @ e @ _adjoint(a) + d for e, d in zip(errors, added, strict=True))
        return errors, errors

    xp = array_namespace(transfers)
    initial = tuple(xp.zeros_like(d[0]) for d in sources)
    return time_scan(step, initial, (transfers, *sources))[1]


def cancellation_status(status, data, covariances, causal, *, parallel):
    """Refuse a trajectory whose covariances or innovations may be mostly rounding.

    Bound the error of every filtered covariance by E in the order −E ≼ δC ≼ E.
    The bound obeys the recursion of the error itself, E ← A F E (A F)ᴴ + D with
    A = I − K H, so the contraction of the filter applies to it. Entrywise
    bounds would use |A| |F| and grow without limit on stable problems.

    Compare H E Hᴴ with the innovation variance S. That accepts nearly exact
    sensors, whose updates lose nothing that matters, and ignores directions
    that H never observes. Each returned variance must also exceed its error.
    An earlier failure keeps its own status, since its values are placeholders.
    """
    f, q, h, r, _, p = map(stop_gradient, data[:6])
    covariances = stop_gradient(covariances)
    variances, gains, innovations, computed = map(stop_gradient, causal)
    xp = array_namespace(f)
    n, m = gains.shape[-2:]
    eps = float(np.finfo(canonical_dtype(f)).eps)

    def loads(a, *columns):
        """|A| times nonnegative vectors."""
        result = xp.abs(a) @ xp.stack(columns, axis=-1)
        return tuple(result[..., i] for i in range(len(columns)))

    # An error of at most u_i u_j in each entry is ordered by n diag(u²),
    # whatever the units of each state coordinate.
    steps = xp.concat((_eye(p)[None], f), axis=0)
    departures = xp.concat((p[None], covariances[:-1]), axis=0)
    (moved,) = loads(steps, _deviations(departures))
    added = xp.concat((xp.zeros_like(moved[:1]), _deviations(q)), axis=0)
    predicted = xp.astype(_diagonal(n * eps * (moved + added) ** 2), f.dtype)

    # Rounding in S = H P Hᴴ + R, relative to S as tr(S⁻¹ δS).
    prior, posterior, noise = map(_deviations, (variances, computed, r))
    seen, seen_posterior = loads(h, prior, posterior)
    precision = 1 / innovations if m == 1 else xp.linalg.inv(innovations)
    weights = xp.abs(xp.real(xp.linalg.diagonal(precision)))
    formation = m * eps * xp.sum(weights * (seen**2 + noise**2), axis=-1)

    # The products A P Aᴴ and K R Kᴴ cancel nothing, so their rounding is
    # relative to |A| and |K|. An error in A or K enters at first order only
    # through A P = P₊ and at second order through P. The latter is the whole
    # posterior variance once H P Hᴴ exceeds R by more than 1/eps².
    correction = _eye(p) - gains @ h
    (kept,) = loads(correction, prior)
    returned = loads(gains, noise, _deviations(innovations), seen, seen_posterior)
    second = eps * (prior + returned[2]) + formation[:, None] * returned[1]
    update = eps * ((kept + returned[0]) ** 2 + (posterior + returned[3]) ** 2) + second**2
    # A skew part of P perturbs the gain, and A does not contract that error.
    skew = (variances - _adjoint(variances)) @ _adjoint(h) / 2
    local = correction @ predicted @ _adjoint(correction) + skew @ precision @ _adjoint(skew)
    sources: tuple[Any, ...] = (local + _diagonal(n * update),)
    if parallel:
        # The tree merges messages in another order, with transfer solves of its
        # own. Its defects against the causal updates are known with their signs,
        # and mostly cancel between steps. Propagate them without taking bounds.
        sources += (covariances - computed,)

    def observed(error, rounding):
        """H (F E Fᴴ + rounding) Hᴴ, the error of S from the previous posterior."""
        incoming = f @ error[:-1] @ _adjoint(f)
        incoming = xp.concat((xp.zeros_like(error[:1]), incoming), axis=0) + rounding
        return h @ incoming @ _adjoint(h)

    bound, *drift = _accumulate(correction @ steps, sources, parallel)
    spread = xp.sum(xp.real(precision * observed(bound, predicted).conj()), axis=(-2, -1))
    relative = formation + spread
    bounds, values = (xp.real(xp.linalg.diagonal(a)) for a in (bound, covariances))
    for error in drift:
        # The Frobenius norm of S^(−1/2) δS S^(−1/2), for an indefinite δS.
        scaled = precision @ observed(error, 0)
        square = xp.sum(xp.real(scaled * scaled.swapaxes(-1, -2)), axis=(-2, -1))
        relative = relative + xp.sqrt(xp.abs(square))
        bounds = bounds + _MEASURED * xp.abs(xp.real(xp.linalg.diagonal(error)))
    # Comparisons with a nonfinite bound are false, so they refuse as well.
    resolved = xp.all(relative <= _CANCELLATION) & xp.all(bounds <= _CANCELLATION * values)
    return xp.where((status == 0) & ~resolved, int(Status.UNRESOLVED), status)


def parallel_filter(data: Observations, update, *, limits, rules, verify_residuals):
    f, q, h, r, mean, p, y, _, status, offset, _ = data
    xp = array_namespace(f)
    shifts = xp.zeros_like(y[1:, :1]) * mean[None] if offset is None else offset
    means = xp.concat((mean[None], shifts), axis=0)
    priors = xp.concat((p[None], q), axis=0)
    transitions = xp.concat((xp.zeros_like(p[None]), f), axis=0)
    code, hf = contained(unchecked(r), h @ transitions)
    local = update(means, priors, h, r, y, projected=hf)
    code, ph = contained(xp.maximum(code, local.status), priors @ _adjoint(h))
    # With S Hermitian, (S⁻¹ H F)ᴴ y is the local information vector.
    weighted = local.projection
    eta = _mv(_adjoint(weighted), y if offset is None else y - _mv(h, means))
    information = _adjoint(hf) @ weighted
    gain_hf = ph @ weighted

    # Input validation has already recorded any covariance violation. Restore
    # Hermitian storage on the messages before entering the single scan.
    combine = partial(
        _combine, defer_mask=True, limits=limits, rules=rules, verify_residuals=verify_residuals
    )
    elements = _checked_elements(
        (
            transitions - gain_hf,
            local.mean,
            _symmetrize(local.covariance),
            eta,
            _symmetrize(information),
        ),
        code,
    )
    _, filtered, covariances, _, _, codes = _masked(_blocked_scan(combine, elements))
    predictions = _mv(f, filtered[:-1])
    if offset is not None:
        predictions = predictions + offset
    predicted_mean = xp.concat((mean[None], predictions), axis=0)
    predicted_cov = xp.concat((p[None], congruence(f, covariances[:-1]) + q), axis=0)
    codes, predicted_mean, predicted_cov = contained(codes, predicted_mean, predicted_cov)
    # One causal update per step from the computed predictions. It supplies the
    # likelihood and measures the error of the merged covariances.
    causal = update(predicted_mean, predicted_cov, h, r, y)
    status = xp.maximum(status, xp.max(xp.maximum(codes, causal.status)))
    status = cancellation_status(
        status,
        data,
        covariances,
        Causal(predicted_cov, causal.gain, causal.innovation, causal.covariance),
        parallel=True,
    )
    return filtered, covariances, causal.likelihood_term, status, predicted_mean, predicted_cov
