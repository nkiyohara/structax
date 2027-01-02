"""Shared Schur–Parlett and confluent interpolation operations.

These public internal functions build kernel expressions; they never inspect array
values in Python. Spectral nodes, mapped values and cluster labels must use the
same order. Reordering returns that order along with its unitary change of basis."""

from collections.abc import Sequence

import numpy as np

from ... import kernels
from ...ir import ask, guard, require, verify_promise
from ...operators import AppliedFunction, MatrixFunction, Operator
from ...properties import invertible, positive_definite, positive_semidefinite
from ...queries import Apply, QuadraticForm, Query, apply
from ...result import Status
from ...rules.forwarding import as_original
from ._common import Array
from .scalar import (
    _cosh,
    _domain,
    _factorial_inverse,
    _map_nodes,
    _ScalarFunction,
    inv_sqrtm,
    tanhm,
)

_TAYLOR_TAIL = 12


SCHUR_PARLETT = "P. I. Davies and N. J. Higham, SIAM J. Matrix Anal. Appl. 25 (2003), 464–485"


def spectrum(
    a: AppliedFunction, nodes: Array, *, ritz: bool = False, schur: bool = False
) -> tuple[Array, Array]:
    """Return safe spectral nodes and guarded scalar values of ``a.function``.

    Nodes outside the domain are replaced before evaluation. Ritz nodes report
    unresolved domain checks; exact nodes report violated checks. ``schur`` allows
    roundoff in the imaginary part of real roots and avoids verifying a property
    of the original operand from its Schur diagonal alone.
    """
    safe, mapped, allowed, finite = _map_nodes(a, nodes, schur=schur)
    domain = _domain(a.function)
    defined = kernels.all(allowed)
    premise = (
        {
            "positive": positive_definite,
            "nonnegative": positive_semidefinite,
            "nonzero": invertible,
        }.get(domain)
        if isinstance(domain, str)
        else None
    )
    if premise is not None and not ritz and not schur:
        status = verify_promise(premise, a.operand, defined)
    else:
        status = require(defined, Status.UNRESOLVED if ritz else Status.VIOLATED)
    return safe, guard(mapped, status, require(kernels.all(finite)))


def function_result(query: Query, value: Array) -> Array:
    """Restore the query dtype and guard finiteness, per column for batched actions."""
    value = as_original(value, query.output_spec(frozenset())[1])
    finite = kernels.isfinite(value)
    per_column = isinstance(query, (Apply, QuadraticForm)) and query.vector.ndim == 2
    if isinstance(query, Apply) and per_column:
        finite = kernels.all(finite, axis=0)
    return guard(
        value, require(finite if per_column else kernels.all(finite), per_column=per_column)
    )


def cluster_labels(function: MatrixFunction, values: Array) -> Array:
    """Label connected components of close Schur roots by first occurrence.

    The one-dimensional node array need not already be clustered. Closeness uses
    the function domain and available Taylor coefficients to keep interpolation
    within its convergence region. Pass these labels to `reorder`.
    """
    n = int(values.shape[0])
    grid = kernels.arange(n=n)
    x, y = values[:, None], values[None, :]
    magnitude_x, magnitude_y = kernels.abs(x), kernels.abs(y)
    local = -kernels.maximum(-magnitude_x, -magnitude_y)
    domain = _domain(function)
    if domain == "complex" and function.name != "fractional_matrix_power":
        local = 1
    elif function is tanhm:
        distance = kernels.abs(_cosh(values))
        distance = -kernels.maximum(-distance, -1)
        local = -kernels.maximum(-distance[:, None], -distance[None, :])
    gap = kernels.abs(x - y)
    # Leave room for the within-block series to converge after transitive clustering.
    near = gap <= (0.0625 / max(n, 1)) * local
    if (
        isinstance(function, _ScalarFunction)
        and function.taylor is None
        and function is not inv_sqrtm
    ):
        near = kernels.eq(gap, 0)
    for k in range(n):
        near = kernels.where(near, True, near[:, k, None] & near[k, None, :])
    return -kernels.max(kernels.where(near, -grid[None, :], -n), axis=1)


def _replace_pair(x, k, pair, *, axis):
    x = x if axis == 0 else x.T
    x = kernels.concatenate((x[:k], pair if axis == 0 else pair.T, x[k + 2 :]), axis=0)
    return x if axis == 0 else x.T


def reorder(core: Array, labels: Array) -> tuple[Array, Array, Array]:
    """Return a reordered triangular core, unitary rotation and reordered labels.

    Adjacent unitary exchanges make equal labels contiguous while preserving
    ``old_core = rotation @ new_core @ rotation.H`` up to roundoff. The core must
    be a nonempty upper-triangular square array; labels have one entry per root.
    """
    n = int(core.shape[0])
    rotation = kernels.eye(n=n, dtype=core.dtype)
    order = [labels[k] for k in range(n)]
    columns = kernels.arange(n=n)
    for end in range(n - 1, 0, -1):
        for k in range(end):
            swap = order[k] > order[k + 1]
            difference = core[k + 1, k + 1] - core[k, k]
            entry = core[k, k + 1]
            scale = kernels.maximum(kernels.abs(entry), kernels.abs(difference))
            safe = kernels.where(scale > 0, scale, 1)
            x, y = entry / safe, difference / safe
            norm = kernels.sqrt(kernels.abs(x) * kernels.abs(x) + kernels.abs(y) * kernels.abs(y))
            norm = kernels.where(norm > 0, norm, 1)
            x = kernels.where(swap, x / norm, 1)
            y = kernels.where(swap, y / norm, 0)
            # The first new vector is the eigenvector for the second root.
            u = kernels.concatenate((x[None], y[None]), axis=0)
            v = kernels.concatenate((-kernels.conj(y)[None], kernels.conj(x)[None]), axis=0)
            pair = kernels.concatenate((u[:, None], v[:, None]), axis=1)
            core = _replace_pair(core, k, core[:, k : k + 2] @ pair, axis=1)
            rows = pair.conj().T @ core[k : k + 2]
            rows = kernels.where(columns[None, :] >= k + kernels.arange(n=2)[:, None], rows, 0)
            core = _replace_pair(core, k, rows, axis=0)
            rotation = _replace_pair(rotation, k, rotation[:, k : k + 2] @ pair, axis=1)
            order[k], order[k + 1] = (
                kernels.where(swap, order[k + 1], order[k]),
                kernels.where(swap, order[k], order[k + 1]),
            )
    return core, rotation, kernels.concatenate(tuple(i[None] for i in order))


def _coefficient(function, center, k):
    if k == 0:
        return function.scalar(center)
    if k == 1:
        return function.slope(center)
    if isinstance(function, _ScalarFunction) and function.taylor is not None:
        return function.taylor(center, k)
    if function.name == "expm":
        return kernels.exp(center) * _factorial_inverse(k)
    if function.name == "logm":
        return ((-1) ** (k - 1) / k) * kernels.power(center, exponent=-k)
    if function.name in ("sqrtm", "fractional_matrix_power") and not isinstance(
        function, _ScalarFunction
    ):
        exponent = 0.5 if function.name == "sqrtm" else function.exponent
    elif function is inv_sqrtm:
        exponent = -0.5
    else:
        return kernels.ones(center.shape, dtype=center.dtype, like=center) * float("nan")
    scale = 1.0
    for j in range(k):
        scale *= (exponent - j) / (j + 1)
    if scale == 0:
        return kernels.zeros(center.shape, dtype=center.dtype, like=center)
    return scale * kernels.power(center, exponent=exponent - k)


def _lost(x, info):
    """A few times the smallest normal number where an entry may have underflowed.

    The margin keeps this change representable after multiplying by a phase, even
    where the processor flushes subnormal numbers.
    """
    # Between two Python numbers, where would choose the default dtype of the backend.
    change = kernels.constant(value=4 * float(info.tiny), dtype=info.dtype)
    return kernels.where(kernels.abs(x) < float(info.tiny), change, 0)


def _with_underflow(function, centers, coefficients):
    """Change each Taylor coefficient that may have underflowed.

    An exact zero, such as an odd coefficient of the cosine at the origin, is not
    an underflow. Its successor is then a normal number. Coefficients lost to
    underflow are followed by others that are lost too. Without a successor, the
    value of the function takes its place.
    """
    info = np.finfo(centers.dtype)
    value = kernels.abs(function.scalar(centers))
    sizes = [kernels.abs(c) for c in coefficients]
    changed = []
    for k, c in enumerate(coefficients):
        following = sizes[k + 1] if k + 1 < len(sizes) else sizes[k] * float("nan")
        following = kernels.where(kernels.isfinite(following), following, value)
        changed.append(c + kernels.where(following < float(info.tiny), _lost(c, info), 0))
    return changed


def _taylor_table(function, values, labels, *, perturbed=False):
    """Newton divided differences within blocks, with a confluent Taylor expansion.

    The ``perturbed`` table stops earlier and includes the effect of underflow.
    """
    n = int(values.shape[0])
    same = kernels.eq(labels[:, None], labels[None, :])
    weights = kernels.where(same, 1, 0)
    centers = kernels.sum(kernels.where(same, values[None, :], 0), axis=1)
    centers = centers / kernels.sum(weights, axis=1)
    has_taylor = not isinstance(function, _ScalarFunction) or function.taylor is not None
    degree = _TAYLOR_TAIL - 2 if perturbed else _TAYLOR_TAIL
    tail = degree if has_taylor or function is inv_sqrtm else 0
    coeff = [_coefficient(function, centers, k) for k in range(1, n + tail)]
    if perturbed:
        coeff = _with_underflow(function, centers, coeff)
    one = kernels.ones(values.shape, dtype=values.dtype, like=values)
    homogeneous = [one]
    for j in range(tail):
        homogeneous.append(homogeneous[-1] * (values - centers))
    for k in range(1, n):
        length = n - k
        shift = values[k:] - centers[:length]
        current = [one[:length]]
        for j in range(1, tail + 1):
            current.append(homogeneous[j][:length] + shift * current[-1])
        homogeneous = current
        terms = [coeff[k - 1][:length]]
        for j in range(1, tail + 1):
            power = current[j]
            used = kernels.ne(power, 0)
            term = kernels.where(used, coeff[k + j - 1][:length] * power, 0)
            if perturbed:
                used &= kernels.ne(coeff[k + j - 1][:length], 0)
                term += kernels.where(used, _lost(term, np.finfo(values.dtype)), 0)
            terms.append(term)
        yield sum(terms[1:], terms[0])


def atomic_blocks(
    a: AppliedFunction, core: Array, values: Array, mapped: Array, labels: Array
) -> Array:
    """Evaluate diagonal clusters of an upper-triangular core by Newton interpolation.

    ``values`` are the core diagonal, ``mapped`` its scalar function values, and
    equal ``labels`` must be contiguous. The returned square array is zero outside
    these atomic blocks and supplies the initial values for `parlett`.
    """
    n = int(values.shape[0])
    same = kernels.eq(labels[:, None], labels[None, :])
    block = kernels.where(same, core, 0)
    identity = kernels.eye(n=n, dtype=core.dtype)
    diagonal_map = identity * mapped
    result = diagonal_map
    product = identity
    for k, coefficients in enumerate(_taylor_table(a.function, values, labels), start=1):
        # The kth row Newton product vanishes in blocks of size ≤ k.
        nodes = kernels.pad(values[k - 1 :], after=k - 1)
        products = product @ block - nodes[:, None] * product
        rows = kernels.arange(n=n)
        valid = kernels.pad(kernels.eq(labels[:-k], labels[k:]), after=k)
        product = kernels.where(valid[:, None] & (rows[:, None] + k <= rows[None, :]), products, 0)
        weights = kernels.pad(coefficients, after=k)
        result += kernels.where(kernels.ne(product, 0), product * weights[:, None], 0)
    return result


def parlett(core: Array, atomic: Array, labels: Array) -> Array:
    """Complete atomic blocks by triangular substitution in Sylvester equations.

    ``core`` is upper triangular, ``atomic`` holds its evaluated diagonal clusters,
    and ``labels`` identifies contiguous clusters with separated spectra. The
    returned array is the function of the entire triangular core.
    """
    n = int(core.shape[0])
    roots = kernels.diagonal(core)
    mapped = kernels.diagonal(atomic)
    indices = kernels.arange(n=n)
    result = atomic
    # The distance from the diagonal orders every dependency in the substitution.
    for gap in range(1, n):
        length = n - gap
        rows, cols = indices[:length], indices[gap:]
        separate = kernels.ne(labels[:length], labels[gap:])
        difference = kernels.where(separate, roots[:length] - roots[gap:], 1)
        between = (rows[:, None] < indices[None, :]) & (indices[None, :] < cols[:, None])
        products = result[:length, :] * core.T[gap:, :] - core[:length, :] * result.T[gap:, :]
        correction = kernels.sum(kernels.where(between, products, 0), axis=1)
        direct = kernels.diagonal(core[:length, gap:]) * (mapped[:length] - mapped[gap:])
        update = kernels.where(separate, (direct + correction) / difference, 0)
        flat = kernels.scatter_add(update, rows * n + cols, n=n * n)
        result += kernels.reshape(flat, shape=core.shape)
    return result


def _phases(length, k, dtype):
    """Uneven unit factors for the entries of one column of divided differences.

    Divided differences weight neighbouring entries with alternating signs, so
    a slowly varying pattern would cancel. Quadratic phases do not.
    """
    index = kernels.arange(n=length) + k
    return kernels.exp(1j * kernels.astype(index * index, dtype=dtype))


def hermite(
    a: AppliedFunction, values: Array, mapped: Array, labels: Array, *, perturbed: bool = False
) -> tuple[Array, list[Array]]:
    """Return Newton nodes and coefficients on two copies of the spectrum.

    The polynomial matches ``a.function`` and the derivatives needed for its
    Fréchet action. Values and mapped values must follow the same contiguous
    cluster order as labels. An empty spectrum returns an empty coefficient list.

    ``perturbed`` coefficients measure how far to trust the ordinary ones. Every
    divided difference then changes by the unit roundoff, and by more than the
    smallest normal number if it may have underflowed. An exact zero of a Taylor
    coefficient stays zero. The Taylor expansions stop earlier. The changes grow
    as the errors do, by division through each small gap.
    """
    n = int(values.shape[0])
    if not n:
        return values, []
    doubled = kernels.concatenate((values[:, None], values[:, None]), axis=1)
    values = kernels.reshape(doubled, shape=(2 * n,))
    pairs = kernels.concatenate((labels[:, None], labels[:, None]), axis=1)
    labels = kernels.reshape(pairs, shape=values.shape)
    doubled = kernels.concatenate((mapped[:, None], mapped[:, None]), axis=1)
    row = kernels.reshape(doubled, shape=values.shape)
    # A callback may return a wider dtype, but the gaps still round at this one.
    info = np.finfo(values.dtype)
    unit = 0.5 * float(info.eps)
    if perturbed:
        row = row + (unit * row + _lost(row, info)) * _phases(2 * n, 0, info.dtype)
    coefficients = [row[0]]
    table = _taylor_table(a.function, values, labels, perturbed=perturbed)
    for k, inside in enumerate(table, start=1):
        separated = kernels.ne(labels[k:], labels[:-k])
        gap = kernels.where(separated, values[k:] - values[:-k], 1)
        outside = (row[1:] - row[:-1]) / gap
        row = kernels.where(separated, outside, inside)
        if perturbed:
            lost = kernels.where(separated, _lost(row, info), 0)
            row = row + (unit * row + lost) * _phases(2 * n - k, k, info.dtype)
        coefficients.append(row[0])
    return values, coefficients


def polynomial_action(
    a: Operator, vector: Array, nodes: Array, coefficients: Sequence[Array]
) -> Array:
    """Apply a Newton polynomial using only operator actions on a vector or matrix.

    Nodes and coefficients come from `hermite`. Differentiating this action
    yields the upper-right block of the polynomial on ``[A,E;0,A]``. Empty
    coefficients give zero; otherwise the result carries a finiteness guard.
    """
    if not coefficients:
        return vector * 0
    # Real results can use complex coefficients internally for conjugate pairs.
    result = coefficients[-1] * vector
    for k in range(len(coefficients) - 2, -1, -1):
        result = (
            ask(apply(a, result), per_column=True) - nodes[k] * result + coefficients[k] * vector
        )
    return guard(result, require(kernels.all(kernels.isfinite(result))))
