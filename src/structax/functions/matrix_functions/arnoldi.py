"""Arnoldi function actions and held-subspace Fréchet derivatives."""

from dataclasses import dataclass
from math import isfinite, lgamma, log, prod
from numbers import Integral

import numpy as np

from ... import checks, kernels
from ...backends import working_dtype
from ...calculus.derivatives import operator_variation
from ...calculus.differentials import times_power
from ...ir import ask, guard, hold, measure, require
from ...kernels.linalg import semisep_matrix_exponential as matrix_exponential
from ...methods import Arnoldi, ArnoldiFunction, TaylorExp, iteration_tolerance
from ...operators import AppliedFunction
from ...queries import Apply, apply, working_precision
from ...result import Status
from ...rules.core import Pullback, pullback, reduction, tangent
from ...rules.forwarding import as_original
from ..spectral.queries import KrylovProjection
from ._common import Array, _columns, _length
from .derivatives import matrix_function_pullback, matrix_function_tangent
from .scalar import _factorial_inverse, _map_nodes, coshm, cosm, matrix_function, sinhm, sinm
from .schur_parlett import atomic_blocks, cluster_labels, hermite, parlett, reorder
from .taylor import phi_sum as _taylor_phi_sum

_PROOF = "Structax.ExpClosures.arnoldi_function_exact"
_REFERENCE = "Y. Saad, SIAM J. Numer. Anal. 29 (1992), https://doi.org/10.1137/0729014"


def _normal_projection(h):
    """Check the commutator at unit scale, before balancing or φ augmentation."""
    peak = kernels.max(kernels.abs(h))
    x = h / kernels.where(peak > 0, peak, 1)
    adjoint = x.conj().T
    return _length(x @ adjoint - adjoint @ x) <= checks.relation_tolerance(h.shape[0], h.dtype)


def _projected_exp(matrix):
    """Extend the native squaring range and reduce single-precision phase error."""
    norm = kernels.max(kernels.sum(kernels.abs(matrix), axis=0))
    # Use two power-of-two stages so the squaring count stays static
    # under tracing. Start earlier in single precision for oscillatory H.
    single = np.finfo(matrix.dtype).bits == 32
    factor = 2**7 if single else 2**14
    threshold = 8 if single else 2**10
    first = norm > threshold
    second = norm > threshold * factor
    reduced = kernels.where(first, matrix / factor, matrix)
    f = matrix_exponential(kernels.where(second, reduced / factor, reduced))
    for active in (first, second):
        powered = kernels.matrix_power(kernels.where(active, f, 0), exponent=factor)
        f = kernels.where(active, powered, f)
    return f


def _phi_one(x):
    """Evaluate (exp(x) - 1) / x without cancellation near zero."""
    small = kernels.abs(x) < np.finfo(x.dtype).eps ** (1 / 4)
    ratio = (kernels.exp(x) - 1) / kernels.where(small, 1, x)
    return kernels.where(small, 1 + x * (0.5 + x * (1 / 6 + x / 24)), ratio)


@dataclass(frozen=True)
class _TimedPhi:
    """The entire scalar function z ↦ φ_order(time z), with φ₀ = exp."""

    time: float
    order: int

    def _augmented(self, h, rhs):
        # The last column of exp([[tH, rhs e₁ᵀ], [0, J]]) gives φ_k(tH) rhs.
        # J has ones on its superdiagonal. Only H is scaled by t.
        m, k = int(h.shape[0]), self.order
        if not k:
            return h * self.time
        eye = kernels.eye(n=k, dtype=h.dtype)
        top = kernels.concatenate((h * self.time, rhs[:, None] * eye[:1]), axis=1)
        bottom = kernels.concatenate(
            (kernels.zeros((k, m + 1), dtype=h.dtype, like=h), eye[:, :-1]), axis=1
        )
        return kernels.concatenate((top, bottom))

    def action(self, h, rhs):
        f = _projected_exp(self._augmented(h, rhs))
        return f[: h.shape[0], -1] if self.order else f @ rhs

    def checked_action(self, h, unit, scale, normal):
        """Check the projected exponential independently of Krylov convergence."""
        matrix = self._augmented(h, unit)
        # A large nonnormal compression can lose the dynamics to cancellation
        # in a single product. Normality only relaxes this scale guard,
        # never the tolerance on the independent consistency check below.
        limit = checks.relation_tolerance(matrix.shape[0], h.dtype) ** -0.5
        norm = _length(matrix)
        rounding = checks.relation_tolerance(1, h.dtype) * norm
        safe = kernels.isfinite(norm) & ((normal & (rounding < 1)) | (norm <= limit))
        matrix = kernels.where(safe, matrix, 0)
        column = -1 if self.order else 0
        direct = _projected_exp(matrix)[:, column]
        # A half-step can repeat the very same scaling and squaring. Thirds
        # change the scaled argument, including the augmentation for φ.
        third = _projected_exp(matrix / 3)
        repeated = third @ (third @ third[:, column])
        m = h.shape[0]
        direct, repeated = direct[:m], repeated[:m]
        if self.order <= 1:
            # Squaring a stiff Hermitian compression can lose the slow modes.
            # Compare one step with three in orthonormal spectral coordinates.
            spectral = safe & normal & checks.hermitian_pairs(h) & (norm > 8)
            z, u = kernels.eigh(kernels.where(spectral, matrix[:m, :m], 0))
            d = kernels.exp(z / 3)
            if self.order:
                whole, thirds = _phi_one(z), _phi_one(z / 3) * (1 + d + d * d) / 3
            else:
                whole, thirds = kernels.exp(z), d * d * d
            direct = kernels.where(spectral, u @ (whole * u[0].conj()), direct)
            repeated = kernels.where(spectral, u @ (thirds * u[0].conj()), repeated)
        weights = scale * direct
        discrepancy = _length(weights - scale * repeated)
        return weights, discrepancy, safe

    def __call__(self, nodes):
        # Scalar callback for the matrix-function descriptor.
        flat = kernels.reshape(nodes, shape=(prod(nodes.shape),))
        eye = kernels.eye(n=flat.shape[0], dtype=nodes.dtype)
        values = self.action(eye * flat, kernels.ones(flat.shape, dtype=nodes.dtype, like=nodes))
        return kernels.reshape(values, shape=nodes.shape)


def _timed_actions(operator, vector, order, *, times, steps=None, method=None):
    """One independent query per static real time, in input order."""
    if isinstance(order, bool) or not isinstance(order, Integral) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    if method is None:
        method = ArnoldiFunction() if steps is None else ArnoldiFunction(num_steps=steps)
    elif not isinstance(method, ArnoldiFunction):
        raise TypeError("method must be ArnoldiFunction or None")
    elif steps is not None:
        raise TypeError("supply either steps or method=ArnoldiFunction(...)")
    times = tuple(float(t) for t in times)
    if not times:
        raise ValueError("expected nonempty times")
    return tuple(
        apply(
            matrix_function("timed_phi", _TimedPhi(t, int(order)))(operator), vector, method=method
        )
        for t in times
    )


def exp_action(operator, vector, *, times, steps=None, method=None):
    """Return unweighted exp(t A)b queries in input order, each with its own status.

    Submit the tuple together with timed φ queries to share one priced Arnoldi
    basis per RHS column, operator, working dtype and effective step count.
    Times are static real scalars. Nonfinite times fail individually. AD holds
    the basis fixed, including at breakdown. Zero time uses the exact identity.
    Primal convergence alone does not certify derivative convergence.
    For width m and order k the projected exponential has size m+k. Even
    at full width, an unsafe scale or disagreement with three shorter
    steps can prevent convergence. Only the basis, compression and diagonal
    scaling are retained for derivatives.

    Examples:
        >>> from structax.functions.matrix_functions import exp_action
        >>> a = stx.dense(np.array([[0., 1.], [0., 0.]]))
        >>> b = np.array([0., 1.])
        >>> queries = exp_action(a, b, times=(2., 0.), steps=2)
        >>> basis = stx.methods.ArnoldiFunction(num_steps=2)
        >>> queries += stx.linalg.phi_actions(a, b, order=1, times=(2.,), method=basis)
        >>> with stx.use_backend("numpy"):
        ...     values = stx.compute(queries)
        >>> np.testing.assert_allclose(values, [[2., 1.], [0., 1.], [1., 1.]])
    """
    return _timed_actions(operator, vector, 0, times=times, steps=steps, method=method)


def phi_sum(a, *rhs, method=None):
    """Return the Taylor sum Σ φⱼ(A) rhsⱼ."""
    return _taylor_phi_sum(a, *rhs, method=TaylorExp() if method is None else method)


def phi_actions(a, b, *, order, times, method=None):
    """Return unweighted φₖ(t A)b queries in time order using a shared Arnoldi basis.

    For ``k = order``, φₖ(z) = Σⱼ zʲ/(k+j)!, so the value at zero is b/k!.
    Times are static real scalars. Each query has its own status. Derivatives
    hold the basis fixed, including at breakdown. Primal convergence alone
    does not certify derivative convergence.

    Examples:
        >>> a = stx.dense(np.array([[0., 1.], [0., 0.]]))
        >>> b = np.array([0., 1.])
        >>> queries = stx.linalg.phi_actions(a, b, order=2, times=(0., 3.))
        >>> with stx.use_backend("numpy"):
        ...     values = stx.compute(queries)
        >>> np.testing.assert_allclose(values, [[0., 0.5], [0.5, 0.5]])
    """
    return _timed_actions(a, b, order, times=times, method=method)


def _timed(a):
    fn = getattr(a.function, "fn", None)
    return fn if isinstance(fn, _TimedPhi) else None


def _basis(operand, vector, steps):
    """Share the spectral Arnoldi region, including its priced operator captures.

    Only the start, operator and width enter this region. Time, function and
    stopping tolerance belong to each consumer of the resulting Q and AQ.
    """
    n = int(vector.shape[0])
    magnitude = _length(vector)
    finite = kernels.isfinite(magnitude)
    nonzero = finite & (magnitude > 0)
    rows = kernels.arange(vector, n=n)
    fallback = kernels.astype(kernels.eq(rows, 0), dtype=vector.dtype)
    start = kernels.where(nonzero, vector, fallback)
    projection = ask(
        KrylovProjection(
            operator=operand, vector=start, method=Arnoldi(), steps=steps, function_action=True
        )
    )
    assert isinstance(projection, tuple)
    q, h, links = projection
    valid = finite & kernels.all(kernels.isfinite(h)) & kernels.all(kernels.isfinite(q))
    valid &= kernels.all(kernels.isfinite(links))
    # Keep invalid data out of Schur and the small exponential.
    q = kernels.where(valid, q, 0)
    h = kernels.where(valid, h, 0)
    size = kernels.where(nonzero, steps, 0)
    return q, h, links, magnitude, size, valid


def _balance(h, links, time):
    """Scale tiny Hessenberg links before exponentiating a large compression.

    D[0] = 1. Across a small link, reduce D by a power of two so the
    subdiagonal of D⁻¹(tH)D is O(1). This also shrinks large return entries
    that would force excessive squaring in the projected exponential.
    """
    large = kernels.max(kernels.abs(h)) * time > 1 / checks.relation_tolerance(1, h.dtype) ** 0.5
    scaled = links[:-1] * time
    _, exponent = kernels.frexp(scaled)
    shifts = kernels.where(large & (scaled > 0) & (scaled < 1), exponent - 1, 0)
    powers = kernels.pad(kernels.prefix_sum(shifts), before=1)
    powers = kernels.maximum(powers, int(np.finfo(links.dtype).minexp))
    proposal = kernels.ldexp(kernels.ones(links.shape, dtype=links.dtype), powers)
    # Small subdiagonal entries alone need not imply a useful similarity.
    # Accept it only if the Frobenius norm does not increase.
    norm = _length(h * (proposal[None, :] / proposal[:, None]))
    return kernels.where(kernels.isfinite(norm) & (norm <= _length(h)), proposal, 1)


def _contractive_error(operand, links, magnitude, time, order, fallback):
    """Use a contraction bound only when the full operator certifies it.

    Gershgorin on the Hermitian part of tA also bounds every compression.
    In variation of constants each subdiagonal crossing costs at most
    |t| βⱼ. We can omit any crossing by bounding the remaining projected
    evolution by one. Integrating the φ kernel contributes 1/k!.
    """
    rows = operand.diagonal_margins()
    if rows is None:
        return fallback
    columns = operand.H.diagonal_margins()
    if columns is None:
        return fallback
    diagonal, off = rows
    sign = 1 if time > 0 else -1
    contractive = kernels.all(sign * kernels.real(diagonal) + off / 2 + columns[1] / 2 <= 0)
    factors = abs(time) * links
    clipped = kernels.where((factors > 0) & (factors < 1), factors, 1)
    bound = magnitude * kernels.exp(kernels.sum(kernels.log(clipped))) * _factorial_inverse(order)
    return kernels.where(contractive & (bound < fallback), bound, fallback)


def _cutoff_error(operand, h, links, magnitude, time, order):
    """Bound delayed growth after an unresolved link in a partial projection.

    Iterating variation of constants across the Hessenberg subdiagonal
    bounds the omitted action by ||b|| exp(|t| ||A||) ∏ |t| βⱼ / (m+k)!.
    For a tighter estimate, each interval spent in a leading compression
    costs at most exp(s ||H||) instead of exp(s ||A||). Extending the
    resulting simplex integral to the positive orthant gives gap^-(m+k).
    """
    bound = operand.norm_bound()
    if bound is None:
        return kernels.constant(value=float("inf"), dtype=magnitude.dtype)
    degree = int(links.shape[0]) + order
    entries = kernels.abs(h)
    projected = kernels.sqrt(kernels.max(kernels.sum(entries, axis=0))) * kernels.sqrt(
        kernels.max(kernels.sum(entries, axis=1))
    )
    gap = kernels.maximum(time * (bound - projected), 1)
    divisor = kernels.maximum(degree * kernels.log(gap), lgamma(degree + 1))
    log_product = kernels.sum(kernels.log(kernels.where(links > 0, links, 1)) + log(time))
    exponent = time * bound + log_product - divisor
    overflow = exponent >= log(np.finfo(magnitude.dtype).max)
    return magnitude * kernels.exp(kernels.where(overflow, float("inf"), exponent))


def _function(a, h, size):
    # Place inactive modes at 1 for log/root domains.
    h += kernels.eye(n=h.shape[0], dtype=h.dtype) * (kernels.arange(n=h.shape[0]) >= size)
    core, rotation, status = kernels.schur(
        kernels.astype(h, dtype=working_dtype(h.dtype, "complex"))
    )
    labels = cluster_labels(a.function, kernels.diagonal(core))
    core, change, labels = reorder(core, labels)
    nodes, mapped, allowed, finite = _map_nodes(a, kernels.diagonal(core), schur=True)
    rotation = rotation @ change
    # Exact breakdown pads the projected matrix. Only Schur vectors belonging
    # to the active leading block can contribute to the function or its domain.
    rows = kernels.arange(n=h.shape[0]) < size
    weights = kernels.abs(rotation)
    present = kernels.sum(kernels.where(rows[:, None], weights * weights, 0), axis=0) > 0.5
    mapped = kernels.where(present, mapped, kernels.where(allowed & finite, mapped, 0))
    f = parlett(core, atomic_blocks(a, core, nodes, mapped, labels), labels)
    return (
        rotation @ f @ rotation.conj().T,
        nodes,
        mapped,
        labels,
        present,
        kernels.eq(status, 0) & kernels.all(kernels.where(present, allowed & finite, True)),
    )


def _constant_action(timed, operand, vector):
    """Keep the operator dependency for failed VJPs even at a constant time."""
    zero = kernels.zeros(vector.shape, dtype=vector.dtype, like=vector)
    # Probe A·0 to propagate nonfinite inputs without forming A or a basis.
    probe = ask(apply(operand, zero), per_column=True)
    return vector * _factorial_inverse(timed.order) + probe


@reduction(Apply, batchable=False, method=ArnoldiFunction, proof=_PROOF, reference=_REFERENCE)
def apply_function_arnoldi(a: AppliedFunction, vector: Array, method: ArnoldiFunction):
    """Evaluate f on the small Hessenberg projection for each RHS."""
    timed = _timed(a)
    dtype = working_precision(a, vector)
    columns = _columns(as_original(vector, dtype))
    n, count = map(int, columns.shape)
    if not n or not count:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)
    if timed is not None and (not timed.time or not isfinite(timed.time)):
        result = _constant_action(timed, a.operand, as_original(vector, dtype))
        valid = kernels.all(kernels.isfinite(result), axis=0)
        if not isfinite(timed.time):
            valid &= kernels.constant(value=False, dtype=bool)
        return guard(result, require(valid, per_column=vector.ndim == 2))
    steps = min(n, method.num_steps)
    values, passes, domains, errors, residuals, iterations = [], [], [], [], [], []
    # CPU Schur is not batch-transformable on every backend. Each RHS has
    # independent Ritz data and status, including the zero column.
    for i in range(count):
        q, h, links, magnitude, size, valid = _basis(a.operand, columns[:, i], steps)
        hold(f"basis_{i}", q)
        hold(f"core_{i}", h)
        time = abs(timed.time) if timed is not None else 1.0
        zero = kernels.eq(size, 0)
        invariant = zero | ~kernels.all(links > 0) | (steps == n)
        if 1 < steps < n:
            threshold = checks.relation_tolerance(n, dtype, c=4) * checks.column_norm(h)
            small = ~kernels.all((links > threshold) | kernels.eq(links, 0))
            small &= kernels.all(links[:-1] > 0)
            # If the last step closes the subspace across a tiny internal
            # link, still require agreement with the preceding projection.
            invariant &= ~small | zero
        normal = _normal_projection(h)
        scale = kernels.where(normal, 1, _balance(h, links, time))
        balanced = kernels.where(zero, 0, h) * (scale[None, :] / scale[:, None])
        unavailable = kernels.constant(value=float("inf"), dtype=magnitude.dtype)
        error = unavailable
        if timed is not None:
            unit = kernels.eye(n=steps, dtype=dtype)[:, 0]
            hold(f"scale_{i}", scale)
            weights, discrepancy, safe = timed.checked_action(balanced, unit, scale, normal)
            defined = kernels.isfinite(kernels.constant(value=timed.time, dtype=magnitude.dtype))
            if steps > 1 and steps < n:
                prior_h = kernels.where(safe, balanced[:-1, :-1], 0)
                prior = scale[:-1] * timed.action(prior_h, unit[:-1])
                error = magnitude * _length(weights - kernels.pad(prior, after=1))
        else:
            f, nodes, mapped, labels, present, defined = _function(a, balanced, size)
            f *= scale[:, None] / scale[None, :]
            for name, item in (
                ("function", f),
                ("nodes", nodes),
                ("mapped", mapped),
                ("labels", labels),
                ("present", present),
                ("size", size),
            ):
                hold(f"{name}_{i}", item)
            weights = f[:, 0]
            if steps > 1 and steps < n:
                previous, _, _, _, _, prior_ok = _function(a, balanced[:-1, :-1], size)
                prior = scale[:-1] * previous[:, 0]
                error = magnitude * _length(weights - kernels.pad(prior, after=1))
                defined &= kernels.where(invariant, True, prior_ok)
        image = magnitude * (q @ weights)
        residual = magnitude * kernels.abs(weights[-1]) * (time * links[-1])
        if timed is not None:
            at_zero = invariant & kernels.all(kernels.eq(h, 0))
            image = kernels.where(at_zero, columns[:, i] * _factorial_inverse(timed.order), image)
            discrepancy = kernels.where(at_zero, 0, discrepancy)
        if 1 < steps < n:
            # Sine and cosine (ordinary and hyperbolic) combine exponentials
            # with unit total absolute coefficient. Other functions need
            # their own bound before we can accept an unresolved small link.
            bound = unavailable
            if (
                timed is not None
                or a.function.name == "expm"
                or a.function in (cosm, sinm, coshm, sinhm)
            ):
                order = timed.order if timed is not None else 0
                bound = _cutoff_error(a.operand, h, links, magnitude, time, order)
                if timed is not None or a.function.name == "expm":
                    signed_time = timed.time if timed is not None else 1.0
                    bound = _contractive_error(
                        a.operand, links, magnitude, signed_time, order, bound
                    )
            error = kernels.where(small & (links[-1] > 0), kernels.maximum(error, bound), error)
        error = kernels.where(invariant, 0, kernels.maximum(error, residual))
        if timed is not None:
            error = kernels.where(
                safe, kernels.maximum(error, magnitude * discrepancy), unavailable
            )
        norm = _length(image)
        passed = kernels.isfinite(norm) & kernels.isfinite(error)
        passed &= error <= iteration_tolerance(method, dtype) * norm
        values.append(as_original(image, dtype)[:, None])
        passes.append(passed[None])
        domains.append((valid & defined & kernels.all(kernels.isfinite(image)))[None])
        errors.append(error[None])
        residuals.append(residual[None])
        iterations.append(size[None])

    def per_rhs(items):
        return items[0][0] if vector.ndim == 1 else kernels.concatenate(tuple(items))

    measure("iterations", per_rhs(iterations))
    measure("error_indicator", per_rhs(errors))
    measure("residual_norm", per_rhs(residuals))
    return guard(
        values[0][:, 0] if vector.ndim == 1 else kernels.concatenate(tuple(values), axis=1),
        require(per_rhs(passes), Status.NOT_CONVERGED, per_column=vector.ndim == 2),
        require(per_rhs(domains), per_column=vector.ndim == 2),
    )


def _leja_order(nodes, labels):
    """Order clusters greedily by distance from the nodes already placed.

    Newton interpolation in an arbitrary order loses all accuracy on a few
    dozen nodes. Leja ordering keeps the basis and its divided differences
    balanced. Clusters stay contiguous, and padding (label m) comes last.
    """
    m = int(nodes.shape[0])
    active = labels < m
    count = kernels.maximum(kernels.sum(kernels.where(active, 1, 0)), 1)
    score = kernels.abs(nodes - kernels.sum(kernels.where(active, nodes, 0)) / count)
    spread = score * 0
    rank = kernels.where(active, m, m + 1)
    for k in range(m):
        waiting = kernels.eq(rank, m)
        pick = kernels.argsort(kernels.where(waiting, -score, float("inf")))[:1]
        chosen = waiting & kernels.eq(labels, kernels.gather(labels, pick))
        rank = kernels.where(chosen, k, rank)
        gap = kernels.abs(nodes - kernels.gather(nodes, pick))
        # Every root of the chosen cluster multiplies the Newton product.
        repeated = kernels.sum(kernels.where(chosen, 1, 0))
        spread += repeated * kernels.log(kernels.where(gap > 0, gap, 1))
        score = spread
    return kernels.argsort(rank)


def _interpolants(a, held, i):
    """Newton data at the held nodes, and the same data with every rounding error changed.

    Computed eigenvalues are exact only for a perturbation of H of size ε‖H‖.
    The second interpolant moves the nodes by that much, evaluates f there, and
    perturbs each divided difference. An ill-conditioned spectrum, a small gap
    or an underflow turns these changes into a large change of the derivative.
    No new Schur form is needed, so this also runs inside function transforms.
    """
    names = ("nodes", "mapped", "labels", "present")
    nodes, mapped, labels, present = (held[f"{name}_{i}"] for name in names)
    # Ignore artificial roots in the Newton polynomial. In particular,
    # they never increase the order of Taylor data needed from a callback.
    active = kernels.where(present, labels, int(nodes.shape[0]))
    order = _leja_order(nodes, active)
    # Roots of one cluster move together, and different clusters unevenly.
    rounding = float(np.finfo(nodes.dtype).eps) * _length(held[f"core_{i}"])
    shifts = rounding * kernels.cos(kernels.astype(labels, dtype=rounding.dtype))
    moved, image, allowed, _ = _map_nodes(a, nodes + shifts, schur=True)
    # A root within rounding of the domain boundary has no reliable derivative.
    image = kernels.where(allowed | ~present, image, float("nan"))
    first, second = (
        tuple(kernels.gather(x, order) for x in data)
        for data in ((nodes, mapped, active), (moved, image, active))
    )
    dtype = working_dtype(nodes.dtype, "complex")
    return tuple(
        (points, [kernels.astype(w, dtype=dtype) for w in weights])
        for points, weights in (hermite(a, *first), hermite(a, *second, perturbed=True))
    )


def _frechet(h, newton, size, change, rhs):
    """Apply L(H, E) to rhs, and sum the sizes of the terms added for it.

    The Newton basis ωⱼ on [[H, E], [0, H]] has an upper block Dⱼ, and
    L(H, E) is Σ cⱼ Dⱼ.
    """
    nodes, weights = newton
    product = rhs * (weights[0] * 0 + 1)
    variation = product * 0
    result, total = variation, kernels.abs(weights[0]) * 0
    for j in range(1, len(weights)):
        active = size * 2 > j
        node = nodes[j - 1]
        variation = h @ variation - node * variation + change @ product
        variation = kernels.where(active, variation, 0)
        product = kernels.where(active, h @ product - node * product, 0)
        term = kernels.where(active, weights[j], 0) * variation
        result += term
        total += _length(term)
    return result, total


def _power_of_two(x):
    """The p for which the largest component of x / 2ᵖ lies in [1/2, 1)."""
    peak = kernels.max(kernels.component_abs(x))
    usable = kernels.isfinite(peak) & (peak > 0)
    return kernels.frexp(kernels.where(usable, peak, 1))[1]


def _unit_scaled(x):
    power = _power_of_two(x)
    return times_power(x, -power), power


def _lifted(first, second, size):
    """Scale the coefficients of both interpolants by 2⁻ᵖ if all are small, and return p.

    A change near the underflow threshold would otherwise vanish again as soon
    as it multiplies a matrix below order one. Large coefficients stay as they
    are, since scaling them down could lose the small ones.
    """
    count = len(first)
    weights = kernels.stack((kernels.stack(tuple(first)), kernels.stack(tuple(second))))
    weights = kernels.where(kernels.arange(n=count) < 2 * size, weights, 0)
    power = -kernels.maximum(-_power_of_two(weights), 0)
    weights = times_power(weights, -power)
    first, second = ([row[j] for j in range(count)] for row in (weights[0], weights[1]))
    return first, second, power


def _checked_frechet(a, held, i, change, rhs, power, *, adjoint=False):
    """Return 2ᵖ L(H, E) rhs for p = power, or zero and a failed flag if it is not reliable.

    E and rhs must be scaled to order one, so that their product can neither
    underflow nor overflow before it meets f. Everything is compared before the
    powers of two are restored.

    The response to perturbed interpolation data and the cancellation in the
    sum may not exceed √ε of the output. Rounding the direction alone already
    changes the output by about ε min|f′| ‖E‖ ‖rhs‖, so an error below that level
    is accepted. At a node where f and f′ are both below tiny, the smallest normal
    number, so is an error below tiny / ε of the output. Nothing here scales with
    the largest slope: a remote eigenvalue cannot hide an error in the rest of
    the spectrum.
    """
    h, size = held[f"core_{i}"], held[f"size_{i}"]
    nodes, present = held[f"nodes_{i}"], held[f"present_{i}"]
    (points, first), (moved, second) = _interpolants(a, held, i)
    first, second, lift = _lifted(first, second, size)
    if adjoint:
        h = h.conj().T
        points, moved = kernels.conj(points), kernels.conj(moved)
        first, second = ([kernels.conj(w) for w in weights] for weights in (first, second))
    result, total = _frechet(h, (points, first), size, change, rhs)
    other, _ = _frechet(h, (moved, second), size, change, rhs)
    info = np.finfo(h.dtype)
    eps, tiny = float(info.eps), float(info.tiny)
    small = tiny / eps**0.5
    slopes = kernels.abs(a.function.slope(nodes))
    # A slope alone can also vanish at a stationary point or by cancellation.
    vanishing = present & (slopes < tiny) & (kernels.abs(held[f"mapped_{i}"]) < tiny)
    slopes = kernels.where(present & kernels.isfinite(slopes), slopes, float("inf"))
    slope = -kernels.max(-slopes)
    # With inputs of moderate size, this error stays below tiny / ε after scaling.
    underflow = ~kernels.all(~vanishing) & (power <= info.nmant // 2)
    floor = eps * times_power(kernels.where(kernels.isfinite(slope), slope, 0), -lift)
    small = times_power(kernels.constant(value=small, dtype=info.dtype), -lift)
    floor += kernels.where(underflow, small, 0)
    # The adjoint direction already includes the right-hand side.
    weight = _length(change) * (1 if adjoint else _length(rhs))
    error = _length(result - other) + eps * total
    passed = kernels.isfinite(error) & (error <= eps**0.5 * _length(result) + floor * weight)
    result = times_power(result, power + lift)
    finite = kernels.all(kernels.isfinite(result))
    # A zero direction has a zero derivative however the interpolation behaves.
    # The factors are scaled, so their product vanishes only if one of them does.
    passed = (passed & finite) | kernels.eq(weight, 0)
    # Keep a rejected column out of the sums shared with the healthy ones.
    usable = passed & finite
    return kernels.where(usable, result, 0), passed


def _accepted(value, passed, vector):
    each = vector.ndim == 2
    status = kernels.stack(tuple(passed)) if each else passed[0]
    return guard(value, require(status, per_column=each))


def _generic_tangent(query, d, held):
    """Differentiate the held compression, checking each column independently."""
    a = query.operator
    fixed, changes = _columns(query.vector), d(lambda q: _columns(q.vector))
    output, passed = [], []
    for i in range(int(fixed.shape[1])):
        q = held[f"basis_{i}"]
        change = d(lambda x, q=q: q.conj().T @ operator_variation(a.operand, x.operator.operand, q))
        change, power = _unit_scaled(change)
        rhs, shift = _unit_scaled(q.conj().T @ fixed[:, i])
        result, valid = _checked_frechet(a, held, i, change, rhs, power + shift)
        result += held[f"function_{i}"] @ (q.conj().T @ changes[:, i])
        output.append((q @ result)[:, None])
        passed.append(valid)
    each = query.vector.ndim == 2
    result = kernels.concatenate(tuple(output), axis=1) if each else output[0][:, 0]
    return _accepted(as_original(result, working_precision(a, query.vector)), passed, query.vector)


def _generic_gradient(query, cotangent, held):
    """Form the checked gradient on each compression, then pair it with Qᴴ dA Q."""
    a = query.operator
    fixed, bars = _columns(query.vector), _columns(cotangent)
    gradients, passed = [], []
    for i in range(int(fixed.shape[1])):
        q = held[f"basis_{i}"]
        rhs, power = _unit_scaled(q.conj().T @ fixed[:, i])
        bar, shift = _unit_scaled(q.conj().T @ bars[:, i])
        # Re⟨bar, L(H, E) rhs⟩ = Re⟨L(Hᴴ, bar rhsᴴ), E⟩ for every E.
        seed = bar[:, None] * rhs.conj()[None, :]
        identity = kernels.eye(n=int(rhs.shape[0]), dtype=seed.dtype)
        gradient, valid = _checked_frechet(a, held, i, seed, identity, power + shift, adjoint=True)
        gradients.append(gradient)
        passed.append(valid)

    def scalar(operator):
        terms = []
        for i, gradient in enumerate(gradients):
            q = held[f"basis_{i}"]
            change = q.conj().T @ operator_variation(a.operand, operator.operand, q)
            terms.append(kernels.real(kernels.sum(kernels.conj(gradient) * change)))
        return _accepted(sum(terms[1:], terms[0]), passed, query.vector)

    return scalar


def _generic_adjoint(query, cotangent, held):
    """Apply f(A)ᴴ on the held bases."""
    bars = _columns(cotangent)
    output = []
    for i in range(int(bars.shape[1])):
        q, f = held[f"basis_{i}"], held[f"function_{i}"]
        output.append((q @ (f.conj().T @ (q.conj().T @ bars[:, i])))[:, None])
    each = cotangent.ndim == 2
    result = kernels.concatenate(tuple(output), axis=1) if each else output[0][:, 0]
    return as_original(result, query.vector.dtype)


def _timed_projected(query, varied, vector, held, *, adjoint=False):
    timed = _timed(query.operator)
    if not timed.time or not isfinite(timed.time):
        if adjoint:
            return as_original(vector * _factorial_inverse(timed.order), query.vector.dtype)
        return _constant_action(timed, varied.operand, vector)
    columns = _columns(vector)
    output = []
    for i in range(int(columns.shape[1])):
        q, h = held[f"basis_{i}"], held[f"core_{i}"]
        coordinates = q.conj().T @ columns[:, i]
        # Differentiate only the small exponential with Q held fixed.
        core = (
            h.conj().T if adjoint else q.conj().T @ ask(apply(varied.operand, q), per_column=True)
        )
        scale = held[f"scale_{i}"]
        if adjoint:
            scale = 1 / scale
        balanced = core * (scale[None, :] / scale[:, None])
        output.append((q @ (scale * timed.action(balanced, coordinates / scale)))[:, None])
    result = output[0][:, 0] if vector.ndim == 1 else kernels.concatenate(tuple(output), axis=1)
    return as_original(
        result, query.vector.dtype if adjoint else working_precision(query.operator, vector)
    )


@tangent(
    Apply,
    specializes=matrix_function_tangent,
    producers=(apply_function_arnoldi,),
    proof="Structax.PhiDeriv.projected_frechet",
    derivative_kind="surrogate",
)
def arnoldi_function_tangent(query, value, d, *, held):
    """Apply the Fréchet derivative of the held compression."""
    if 0 in value.shape:
        return value * 0
    if _timed(query.operator) is None:
        return _generic_tangent(query, d, held)
    return d(lambda q: _timed_projected(query, q.operator, q.vector, held))


@pullback(
    Apply,
    specializes=matrix_function_pullback,
    producers=(apply_function_arnoldi,),
    proof="Structax.PhiDeriv.projected_frechet",
    derivative_kind="surrogate",
)
def arnoldi_function_pullback(query, value, cotangent, *, held):
    """Transpose the held compression in the real inner product."""
    if 0 in value.shape:
        return Pullback({"vector": value * 0}, lambda _: kernels.real(kernels.sum(value * 0)))
    if _timed(query.operator) is None:
        return Pullback(
            {"vector": _generic_adjoint(query, cotangent, held)},
            _generic_gradient(query, cotangent, held),
        )

    def scalar(operator):
        change = _timed_projected(query, operator, query.vector, held)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * change))

    return Pullback(
        {"vector": _timed_projected(query, None, cotangent, held, adjoint=True)}, scalar
    )


rules = (apply_function_arnoldi, arnoldi_function_tangent, arnoldi_function_pullback)
