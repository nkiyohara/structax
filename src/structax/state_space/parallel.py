"""Associative Gaussian filtering with checked status for each prefix."""

from functools import partial

import numpy as np
from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import adjoint as _adjoint
from ..api import batch, results
from ..backends import native_backend_of
from ..operators import dense
from ..queries import solve
from ..result import Diagnostics, Result, Status
from ._numerics import (
    Observations,
    _eye,
    _innovation,
    _mv,
    congruence,
    contained,
    unchecked,
)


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

    def step(work, row):
        i, source_rows, lanes = row
        # Gather both operands in the carry's layout. The transpose can then
        # scatter once per field without copying a flattened carry at every step.
        inputs = tuple(a[source_rows, lanes] for a in work)
        result = combine(tuple(x[:, 0] for x in inputs), tuple(x[:, 1] for x in inputs))
        return tuple(k.set_at(a, i, b) for a, b in zip(work, result, strict=True)), ()

    targets = indices(np.arange(initial, initial + count, dtype=np.int32))
    schedule = targets, indices(rows // width), indices(rows % width)
    work, _ = k.scan(step, tuple(map(allocate, elements)), schedule)
    positions = indices(slots)
    return tuple(a.reshape((-1, *a.shape[2:]))[positions] for a in work)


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


def _combine(left, right, *, limits, rules, verify_residuals):
    """Särkkä–García-Fernández's five-element Gaussian filtering operator.

    Temporal Parallelization of Bayesian Smoothers, IEEE TAC 66 (2021),
    https://doi.org/10.1109/TAC.2020.2976316, equations (15)–(16).
    """
    ai, bi, ci, ei, ji, left_status = _masked(left)
    aj, bj, cj, ej, jj, right_status = _masked(right)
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
    return _checked_elements(values, status)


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
    combine = partial(_combine, limits=limits, rules=rules, verify_residuals=verify_residuals)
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
    likelihood = _innovation(
        predicted_mean,
        predicted_cov,
        h,
        r,
        y,
        limits=limits,
        rules=rules,
        verify_residuals=verify_residuals,
    )
    status = xp.maximum(status, xp.max(xp.maximum(codes, likelihood.status)))
    return filtered, covariances, likelihood.likelihood_term, status, predicted_mean, predicted_cov
