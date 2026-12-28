"""Associative Gaussian filtering with checked status for each prefix."""

from functools import partial

import numpy as np
from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import adjoint as _adjoint
from ..api import batch
from ..api import results as execute_results
from ..backends import native_backend_of
from ..operators import dense
from ..queries import solve
from ..result import Status
from ._numerics import Observations, _eye, _innovation, _mv


def _checked_elements(values, status):
    """A failed prefix carries its code and finite placeholders for subsequent solves."""
    xp = array_namespace(values[0])
    valid = status == 0
    for x in values:
        valid = valid & xp.all(xp.isfinite(x), axis=tuple(range(1, x.ndim)))
    status = xp.where((status == 0) & ~valid, int(Status.UNRESOLVED), status)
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


def _combine(left, right, *, hermitian, limits, rules, verify_residuals):
    """Särkkä–García-Fernández's five-element Gaussian filtering operator.

    Temporal Parallelization of Bayesian Smoothers, IEEE TAC 66 (2021),
    https://doi.org/10.1109/TAC.2020.2976316, equations (15)–(16).
    """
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

    def execute(query):
        return execute_results(query, limits=limits, rules=rules, verify_residuals=verify_residuals)

    if hermitian:
        # M = I + C_i J_j, N = M^H. The planner shares the packed LU
        # but checks each substitution against its own original equation.
        query = batch(paired, _adjoint(unit + ci @ jj), _adjoint(aj), ai)
        a, b = execute(query)
    else:

        def checked(matrix, rhs):
            query = batch(lambda a, b: solve(dense(a), b), _adjoint(matrix), rhs)
            return execute(query)

        a = checked(unit + ci @ jj, _adjoint(aj))
        b = checked(unit + jj @ ci, ai)
    transfer, information = _adjoint(a.value), _adjoint(b.value)
    status = xp.maximum(status, xp.max(xp.maximum(a.status, b.status), axis=-1))
    covariance = transfer @ ci @ _adjoint(aj) + cj
    precision = information @ jj @ ai + ji
    values = (
        transfer @ ai,
        _mv(transfer, bi + _mv(ci, ej)) + bj,
        _symmetrize(covariance) if hermitian else covariance,
        _mv(information, ej - _mv(jj, bi)) + ei,
        _symmetrize(precision) if hermitian else precision,
    )
    return _checked_elements(values, status)


def parallel_filter(data: Observations, update, *, limits, rules, verify_residuals):
    f, q, h, r, mean, p, y, _, status, offset, _ = data
    xp = array_namespace(f)
    shifts = xp.zeros_like(y[1:, :1]) * mean[None] if offset is None else offset
    means = xp.concat((mean[None], shifts), axis=0)
    priors = xp.concat((p[None], q), axis=0)
    transitions = xp.concat((xp.zeros_like(p[None]), f), axis=0)
    hf = h @ transitions
    local = update(means, priors, h, r, y, projected=hf)
    # With S Hermitian, (S⁻¹ H F)ᴴ y is the local information vector.
    weighted = local.projection
    eta = _mv(_adjoint(weighted), y if offset is None else y - _mv(h, means))
    information = _adjoint(hf) @ weighted
    gain_hf = priors @ _adjoint(h) @ weighted

    def prefixes(hermitian):
        combine = partial(
            _combine,
            hermitian=hermitian,
            limits=limits,
            rules=rules,
            verify_residuals=verify_residuals,
        )
        covariance = _symmetrize(local.covariance) if hermitian else local.covariance
        precision = _symmetrize(information) if hermitian else information
        elements = _checked_elements(
            (transitions - gain_hf, local.mean, covariance, eta, precision), local.status
        )
        _, filtered, covariances, _, _, codes = _blocked_scan(combine, elements)
        return filtered, covariances, codes

    # Only project away roundoff when exact storage establishes Hermiticity.
    hermitian = xp.all(priors == _adjoint(priors)) & xp.all(r == _adjoint(r))
    filtered, covariances, codes = k.branch(
        hermitian, lambda: prefixes(True), lambda: prefixes(False)
    )
    status = xp.maximum(status, xp.max(codes))
    predictions = _mv(f, filtered[:-1])
    if offset is not None:
        predictions = predictions + offset
    predicted_mean = xp.concat((mean[None], predictions), axis=0)
    predicted_cov = xp.concat((p[None], f @ covariances[:-1] @ _adjoint(f) + q), axis=0)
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
    status = xp.maximum(status, xp.max(likelihood.status))
    return filtered, covariances, likelihood.likelihood_term, status, predicted_mean, predicted_cov
