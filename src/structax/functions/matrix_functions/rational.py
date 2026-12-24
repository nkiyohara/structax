"""Rational actions c b + Σⱼ wⱼ (A − σⱼ I)⁻¹ b with fixed simple poles.

A `PartialFraction` is either prescribed by its poles and weights or chosen for a
function on a spectral interval. The second kind carries a bound on |f − r| that is
separate from anything measured while the shifted systems are solved.
"""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, replace
from math import exp, expm1, frexp, hypot, inf, isfinite, isnan, log, pi, sin, sqrt, ulp
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

from ... import checks, kernels
from ...backends import canonical_dtype, working_dtype
from ...backends.table import CapabilityRefusal
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, guard, hold, measure, require
from ...ir.trace import current
from ...kernels.loops import shifted_gmres
from ...methods import CG, GMRES, Method, RationalKrylov, fixed_numbers, iteration_tolerance
from ...operators import Operator, identity
from ...planner.internal_queries import ResidualAction
from ...properties import assume, hermitian, positive_definite
from ...queries import Query, apply, shifted_solves, solve, working_precision
from ...result import Result, Status
from ...rules.core import Pullback, properties_of, pullback, reduction, tangent
from ...rules.forwarding import as_original
from ._common import Array, _square

_ZOLOTAREV = (
    "N. Hale, N. J. Higham and L. N. Trefethen, Computing A^α, log(A), and related matrix "
    "functions by contour integrals, SIAM J. Numer. Anal. 46 (2008), 2505–2523"
)
_RUHE = "A. Ruhe, Rational Krylov sequence methods for eigenvalue computation, LAA 58 (1984)"
_EPS = float(np.finfo(np.float64).eps)


class RationalErrorBounds(NamedTuple):
    """Two separate error statements about r(A) b, and the premises that are missing.

    `approximation` bounds ‖f(A) − r(A)‖₂ for exact poles and weights. `solve_error`
    bounds the distance, per column, from the exact r(A) b to the returned sum, apart
    from rounding in the measured residuals and in the sum. They are never added
    together here.
    """

    approximation: float | None
    pole_residuals: Array
    pole_errors: tuple[Array | None, ...]
    solve_error: Array | None
    missing: tuple[str, ...]


@dataclass(frozen=True)
class PartialFraction:
    """The rational function r(z) = c + Σⱼ wⱼ / (z − σⱼ) with fixed simple poles σⱼ.

    Give `poles` and `weights` to prescribe r itself. Use `inv_sqrt`, `power` or `log`
    to choose an approximant of a function f on a spectral interval. These set
    `function`, `branch` and `error_bound`, a bound on |f(z) − r(z)| over `interval`
    in exact arithmetic. It does not include the rounding of the float64 poles and
    weights, which dominates once the bound is near that precision.

    `interval` promises that A is Hermitian with its spectrum in [lower, upper].
    Endpoints may be infinite for a prescribed fraction. A solve refuses an operator
    that is not known to be Hermitian, and returns `VIOLATED` when a Rayleigh quotient
    or a Cholesky pivot refutes the interval. Passing these checks does not prove it.

    Poles, weights and interval are static numbers. Derivatives hold them fixed.

    Examples:
        The response (iω − A)⁻¹ b at one frequency is a fraction with a single pole:

        >>> A = stx.dense(np.array([[-1.0, 1.0], [0.0, -2.0]]))
        >>> response = stx.linalg.PartialFraction(poles=(2.0j,), weights=(-1.0,))
        >>> value = stx.compute(stx.linalg.rational_action(A, np.ones(2), response))
        >>> print(np.round(np.asarray(value, dtype=complex), 4))
        [0.15-0.55j 0.25-0.25j]
    """

    poles: tuple[complex, ...]
    weights: tuple[complex, ...]
    constant: complex = 0.0
    _: KW_ONLY
    interval: tuple[float, float] | None = None
    function: str | None = None
    branch: str | None = None
    error_bound: float | None = None

    def __post_init__(self):
        poles = fixed_numbers(self.poles, "poles")
        weights = fixed_numbers(self.weights, "weights")
        (constant,) = fixed_numbers((self.constant,), "constants")
        if not poles or len(poles) != len(weights):
            raise ValueError("a partial fraction needs one weight for each of its poles")
        if len(set(poles)) != len(poles):
            raise ValueError("the poles must be distinct; multiple poles are not supported")
        if 0 in weights:
            raise ValueError("the weights must be nonzero")
        for name, value in (("poles", poles), ("weights", weights), ("constant", constant)):
            object.__setattr__(self, name, value)
        chosen = (self.function, self.branch, self.error_bound)
        if any(x is None for x in chosen) != all(x is None for x in chosen):
            raise ValueError("give function, branch and error_bound together, or none of them")
        if self.function is not None:
            if self.interval is None:
                raise ValueError("an approximant needs the interval of its error bound")
            (bound,) = fixed_numbers((self.error_bound,), "error bounds")
            if isinstance(bound, complex) or bound < 0:
                raise ValueError("the error bound must be nonnegative")
            object.__setattr__(self, "error_bound", bound)
        if self.interval is not None:
            interval = _interval(self.interval)
            object.__setattr__(self, "interval", interval)
            if any(_distance(pole, interval) == 0 for pole in poles):
                raise ValueError("a pole lies in the spectral interval")

    @classmethod
    def inv_sqrt(cls, interval: tuple[float, float], num_poles: int) -> "PartialFraction":
        """Approximate z⁻¹ᐟ² on a positive interval [m, M] by negative simple poles.

        The midpoint rule in elliptic coordinates converges like exp(−2π² N / log(16 M/m)).
        All shifted systems A − σⱼ I are positive definite.

        Examples:
            >>> r = stx.linalg.PartialFraction.inv_sqrt((1.0, 100.0), num_poles=8)
            >>> A = stx.diag(np.array([1.0, 4.0, 100.0]), stx.positive_definite)
            >>> print(np.round(stx.compute(stx.linalg.rational_action(A, np.ones(3), r)), 6))
            [1.  0.5 0.1]
            >>> print(r.error_bound < 1e-8, max(r.poles) < 0)
            True True
        """
        lower, upper = interval = _positive_interval(interval)
        count = _pole_count(num_poles, 1)
        # Widening a narrow interval keeps the nome small and the bound valid.
        modulus = sqrt(lower / max(upper, 2 * lower))
        if not modulus:
            raise ValueError("the ratio of the interval endpoints is not representable")
        quarter = pi / (2 * _agm(1.0, sqrt((1 - modulus) * (1 + modulus))))
        conjugate = pi / (2 * _agm(1.0, modulus))
        tangents = [
            _elliptic_tangent((j + 0.5) * conjugate / count, modulus, quarter, conjugate)
            for j in range((count + 1) // 2)
        ]
        # sc(K′ − u) = 1 / (k sc(u)) gives the upper half without cancellation.
        tangents += [1 / (modulus * t) for t in reversed(tangents[: count // 2])]
        scale = 2 * conjugate * sqrt(lower) / (pi * count)
        poles = tuple(-lower * t * t for t in tangents)
        weights = tuple(scale * hypot(1, t) * hypot(1, modulus * t) for t in tangents)
        decay = -2 * pi * count * quarter / conjugate
        bound = _exp_bound(log(4) + decay - log(-expm1(decay)) - log(lower) / 2)
        return cls._chosen("inv_sqrt", poles, weights, 0.0, interval, bound)

    @classmethod
    def power(
        cls, interval: tuple[float, float], exponent: float, num_poles: int
    ) -> "PartialFraction":
        """Approximate zᵖ with −1 < p < 0 on a positive interval by negative simple poles.

        This is the trapezoid rule for the integral of A. V. Balakrishnan in logarithmic
        coordinates. For 0 < p < 1 the constant of the partial fraction would cancel most
        digits, so apply A to the result for p − 1 instead.
        """
        lower, upper = interval = _positive_interval(interval)
        (exponent,) = fixed_numbers((exponent,), "exponents")
        if isinstance(exponent, complex) or not -1 < exponent < 0:
            raise ValueError(
                "the exponent must lie strictly between −1 and 0. For 0 < p < 1, apply A "
                "to the action of the exponent p − 1"
            )
        if exponent == -0.5:
            return cls.inv_sqrt(interval, num_poles)
        count = _pole_count(num_poles, 2)
        p = -exponent
        span, curve = log(upper) - log(lower), 2 * pi**2 / (p * (1 - p))
        density = 2 * (count - 1) / (span + sqrt(span**2 + 4 * curve * (count - 1)))
        step, margin = 1 / density, 2 * pi**2 * density
        start = log(lower) - margin / (1 - p)
        nodes = tuple(start + j * step for j in range(count))
        factor = sin(pi * p) / pi * step
        try:
            poles = tuple(-exp(y) for y in nodes)
            weights = tuple(factor * exp((1 - p) * y) for y in nodes)
        except OverflowError:
            raise ValueError("the poles of this interval are not representable") from None
        terms = (
            log(2 * sin(pi * p)) + _log_alternating_tail(margin),
            log(factor) + _log_geometric(margin, (1 - p) * step),
            log(factor) + _log_geometric(p * (nodes[-1] - log(upper)), p * step),
        )
        bound = _exp_bound(_log_sum(terms) + exponent * log(lower))
        name = f"power({exponent!r})"
        return cls._chosen(name, poles, weights, 0.0, interval, bound)

    @classmethod
    def log(cls, interval: tuple[float, float], num_poles: int) -> "PartialFraction":
        """Approximate the principal logarithm on a positive interval.

        The trapezoid rule for ∫ 1/(1 + s) − 1/(s + z) ds in logarithmic coordinates,
        centred at the geometric mean of the interval, gives negative simple poles.
        """
        lower, upper = interval = _positive_interval(interval)
        count = _pole_count(num_poles, 2)
        half = (log(upper) - log(lower)) / 2
        density = 2 * (count - 1) / (2 * half + sqrt(4 * half**2 + 16 * pi**2 * (count - 1)))
        step, margin = 1 / density, 2 * pi**2 * density
        nodes = tuple(step * (j - (count - 1) / 2) for j in range(count))
        center = sqrt(lower) * sqrt(upper)
        try:
            poles = tuple(-center * exp(y) for y in nodes)
        except OverflowError:
            raise ValueError("the poles of this interval are not representable") from None
        weights = tuple(step * pole for pole in poles)
        constant = log(center) + step * sum(1 / (1 + exp(-y)) for y in nodes)
        terms = (
            log(4 * pi) + _log_alternating_tail(margin),
            log(2 * step) + _log_geometric(margin, step),
        )
        return cls._chosen("log", poles, weights, constant, interval, _exp_bound(_log_sum(terms)))

    @classmethod
    def _chosen(cls, function, poles, weights, constant, interval, bound):
        if not all(isfinite(x) for x in (*poles, *weights, bound)) or 0 in (*poles, *weights):
            raise ValueError("the poles of this interval are not representable")
        return cls(
            poles,
            weights,
            constant,
            interval=interval,
            function=function,
            branch="principal",
            error_bound=bound,
        )

    @property
    def prescribed(self) -> bool:
        """Whether r is the stated problem, so that no approximation error applies."""
        return self.function is None

    def resolvent_bounds(self) -> tuple[float, ...] | None:
        """‖(A − σⱼ I)⁻¹‖₂ ≤ 1 / dist(σⱼ, interval) under the promise of `interval`."""
        if self.interval is None:
            return None
        return tuple(1 / _distance(pole, self.interval) for pole in self.poles)

    def error_bounds(
        self, residuals: Result, *, resolvent_bounds: Sequence[Any] | None = None
    ) -> RationalErrorBounds:
        """Bound the approximation error and the accumulated solve error separately.

        Args:
            residuals: The result of `stx.linalg.rational_residuals` for this fraction.
            resolvent_bounds: An upper bound on ‖(A − σⱼ I)⁻¹‖₂ for every pole, or None
                where none is known. The default uses `interval`.

        Each residual norm is multiplied by its resolvent bound and by |wⱼ| before the
        terms are added. Each product is formed in binary exponents so that no partial
        product underflows, and a positive bound below the smallest normal number of the
        residuals is rounded up to it. Without all of these bounds, `solve_error` is None
        and `missing` names the gap. A failed column or an invalid bound gives NaN.
        """
        norms = residuals.value
        count = len(self.poles)
        if not norms.ndim or int(norms.shape[0]) != count:
            raise ValueError("the residuals must come from rational_residuals for this fraction")
        uppers = self.resolvent_bounds() if resolvent_bounds is None else tuple(resolvent_bounds)
        uppers = (None,) * count if uppers is None else uppers
        if len(uppers) != count:
            raise ValueError("give one resolvent bound, or None, for each pole")
        missing = [
            f"resolvent bound at pole {pole}"
            for pole, upper in zip(self.poles, uppers, strict=True)
            if upper is None
        ]
        passed = kernels.eq(residuals.status, 0)
        errors = tuple(
            None if upper is None else _product_bound(norms[j], passed, upper)
            for j, upper in enumerate(uppers)
        )
        total = None
        if not missing:
            first, *rest = (
                _product_bound(norms[j], passed, upper, abs(weight))
                for j, (upper, weight) in enumerate(zip(uppers, self.weights, strict=True))
            )
            total = sum(rest, first)
        if self.prescribed:
            missing.append("approximation error, since a prescribed fraction names no function")
        return RationalErrorBounds(self.error_bound, norms, errors, total, tuple(missing))


def _product_bound(norm, passed, *factors):
    """norm · Π factors, or NaN where a column failed or a factor is not positive and finite.

    The mantissas and the binary exponents are multiplied and added apart, so no partial
    product underflows, and a positive result is never rounded down below the smallest
    normal number, which a processor may flush to zero.
    """
    valid, mantissa, exponent = passed, 1.0, 0
    for factor in factors:
        if isinstance(factor, Real):
            number = float(factor)
            usable = isfinite(number) and number > 0
            valid = valid & usable
            fraction, power = frexp(number if usable else 1.0)
        else:
            usable = kernels.isfinite(factor) & (factor > 0)
            valid = valid & usable
            fraction, power = kernels.frexp(kernels.where(usable, factor, 1))
        mantissa, exponent = mantissa * fraction, exponent + power
    fraction, power = kernels.frexp(norm)
    value = kernels.ldexp(fraction * mantissa, power + exponent)
    smallest = float(np.finfo(canonical_dtype(norm.dtype)).tiny)
    value = kernels.where(norm > 0, kernels.maximum(value, smallest), value)
    return kernels.where(valid, value, float("nan"))


def _distance(pole, interval):
    lower, upper = interval
    pole = complex(pole)
    return hypot(max(lower - pole.real, 0.0, pole.real - upper), pole.imag)


def _interval(interval):
    values = tuple(interval)
    if len(values) != 2:
        raise ValueError("the spectral interval needs two endpoints")
    ends: list[float] = []
    for value in values:
        infinite = isinstance(value, float) and value in (-inf, inf)
        (end,) = (value,) if infinite else fixed_numbers((value,), "interval endpoints")
        if isinstance(end, complex) or isnan(end):
            raise ValueError("the spectral interval needs increasing real endpoints")
        ends.append(end)
    if not ends[0] <= ends[1]:
        raise ValueError("the spectral interval needs increasing real endpoints")
    if ends[0] == inf or ends[1] == -inf:
        raise ValueError("the spectral interval must contain a real number")
    return tuple(ends)


def _positive_interval(interval):
    lower, upper = _interval(interval)
    if not lower > 0 or upper == inf:
        raise ValueError(
            "the principal branch needs a finite spectral interval with a positive lower "
            f"endpoint, got [{lower}, {upper}]"
        )
    return lower, upper


def _pole_count(count, least):
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < least:
        raise ValueError(f"num_poles must be an integer of at least {least}")
    return int(count)


def _agm(a, b):
    while abs(a - b) > 2 * _EPS * a:
        a, b = (a + b) / 2, sqrt(a * b)
    return (a + b) / 2


def _elliptic_tangent(u, modulus, quarter, conjugate):
    """The Jacobi function sc(u | k′) for 0 < u ≤ K′/2, from its theta series in the
    nome of k. Every series is dominated by its first term there."""
    decay, y = pi * conjugate / quarter, pi * u / (2 * quarter)
    top = bottom = 0.0
    for n in range(5):
        # Each product of a nome power and a hyperbolic function is one exponential, since
        # the hyperbolic factor alone overflows for a wide interval.
        m, sign = 2 * n + 1, (-1) ** n
        top -= sign * exp(m * y - (n + 0.5) ** 2 * decay) * expm1(-2 * m * y) / 2
        bottom += sign * exp(2 * n * y - n * n * decay) * (1 + exp(-4 * n * y)) / (1 + (n == 0))
    return 2 * top / (bottom * sqrt(modulus))


def _log_alternating_tail(x):
    """The logarithm of an upper bound on Σ_{l ≥ 1} 1 / sinh(l x)."""
    return log(2) - x - log(-expm1(-x)) - log(-expm1(-2 * x))


def _log_geometric(margin, step):
    """The logarithm of e^{−margin} Σ_{i ≥ 1} e^{−i step}."""
    return -margin - step - log(-expm1(-step))


def _log_sum(logs):
    largest = max(logs)
    return largest + log(sum(exp(x - largest) for x in logs))


def _exp_bound(value):
    """e^value, never rounded down to zero. An overflow is left to `_chosen` to reject."""
    try:
        return max(exp(value), ulp(0.0))
    except OverflowError:
        return inf


@dataclass(frozen=True, repr=False, kw_only=True)
class _Rational(Query):
    """The fields shared by a rational action and its residuals."""

    vector: Array
    poles: tuple[complex, ...] = static()
    weights: tuple[complex, ...] = static()
    constant: complex = static(default=0.0)
    interval: tuple[float, float] | None = static(default=None)

    def _precision(self):
        """The working dtype of A and b, and whether both are real."""
        dtype = working_precision(self.operator, self.vector)
        return dtype, not (dtype == "complex" if isinstance(dtype, str) else dtype.kind == "c")

    def _partners(self):
        """For each pole, the index of its exact conjugate term, if there is one."""
        terms = list(zip(self.poles, self.weights, strict=True))
        index = {term: i for i, term in enumerate(terms)}
        return tuple(index.get((p.conjugate(), w.conjugate())) for p, w in terms)

    def _terms(self):
        """The (pole, weight, folded) systems to solve. Over the reals,
        (A − σ̄ I)⁻¹ b is the conjugate of (A − σI)⁻¹ b, so an exact pair needs one."""
        _, real = self._precision()
        partners = self._partners()
        return {
            i: (pole, weight, real and partner not in (None, i))
            for i, (pole, weight, partner) in enumerate(
                zip(self.poles, self.weights, partners, strict=True)
            )
            if not (real and partner is not None and partner < i)
        }


@dataclass(frozen=True, repr=False, kw_only=True)
class RationalAction(_Rational):
    """c b + Σⱼ wⱼ (A − σⱼ I)⁻¹ b."""

    _query_name = "rational_action"

    def output_spec(self, properties):
        dtype, real = self._precision()
        closed = self.constant.imag == 0 and None not in self._partners()
        return self.vector.shape, dtype if closed or not real else working_dtype(dtype, "complex")


@dataclass(frozen=True, repr=False, kw_only=True)
class RationalResiduals(_Rational):
    """‖b − (A − σⱼ I) xⱼ‖ for each pole, then for each column of b."""

    _query_name = "rational_residuals"

    def output_spec(self, properties):
        dtype, _ = self._precision()
        real = "real" if isinstance(dtype, str) else np.empty((), dtype=dtype).real.dtype
        return (len(self.poles), *self.vector.shape[1:]), real


def _rational_query(kind, a, b, fraction, method):
    _square(a)
    apply(a, b)  # Validate the action through the public query builder.
    if len(b.shape) not in (1, 2) or int(b.shape[0]) != int(a.shape[0]):
        raise ValueError(f"a rational action needs a vector or matrix with {a.shape[0]} rows")
    if not isinstance(fraction, PartialFraction):
        raise TypeError("a rational action needs a PartialFraction")
    query = kind(
        operator=a,
        vector=b,
        poles=fraction.poles,
        weights=fraction.weights,
        constant=fraction.constant,
        interval=fraction.interval,
        method=method,
    )
    if not (method is None or isinstance(method, RationalKrylov) or method._solves_system):
        raise TypeError(f"{type(method).__name__} does not solve shifted linear systems")
    return query


def rational_action(
    a: Operator, b: Array, fraction: PartialFraction, *, method: Method | None = None
) -> RationalAction:
    """`r(a) b` for a rational function with fixed simple poles.

    Args:
        a: A square operator.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        fraction: The poles and weights of r, prescribed or chosen for a function.
        method: By default each system (A − σⱼ I) xⱼ = b has its own exact plan. A
            solver such as `stx.methods.CG()` or `stx.methods.GMRES()` applies to every system. Its
            Krylov basis is shared between poles only for a single vector without a
            preconditioner or start, and for GMRES without a restart.
            `stx.methods.RationalKrylov()` projects all poles onto one rational Krylov space.

    Each system is checked against A by its own residual. An unresolved pole, such as
    one within rounding of an eigenvalue, fails the answer. A real problem solves one
    system for each exact conjugate pair of poles and weights.

    A pole at an eigenvalue makes its system singular. The default direct solves refuse
    it as `UNRESOLVED`. An iterative method, or `stx.methods.RationalKrylov` with poles of its own,
    holds each system to its residual tolerance, as `stx.solve` does with the same
    method. It can then accept a solution with the null-space part of a start `x0`, or a
    part of b along that eigenspace that is below the tolerance.

    Forward and reverse derivatives solve with the same fixed poles.

    Examples:
        >>> A = stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
        >>> r = stx.linalg.PartialFraction(poles=(-1.0, 0.0), weights=(4.0, 3.0))
        >>> print(np.round(stx.compute(stx.linalg.rational_action(A, np.array([1.0, 0.0]), r)), 4))
        [ 3.5 -1.5]
    """
    return _rational_query(RationalAction, a, b, fraction, method)


def rational_residuals(
    a: Operator, b: Array, fraction: PartialFraction, *, method: Method | None = None
) -> RationalResiduals:
    """The residual norm of every shifted system behind `rational_action`.

    The answer has one row per pole and one column per right-hand side. Plan it
    together with the action to measure the same solves.
    `PartialFraction.error_bounds` turns it into a bound on the solve error.

    Examples:
        >>> a = stx.diag(np.array([1., 3.]))
        >>> b = np.ones((2, 1))
        >>> r = stx.linalg.PartialFraction(poles=(-1., 0.), weights=(1., 1.))
        >>> queries = stx.linalg.rational_action(a, b, r), stx.linalg.rational_residuals(a, b, r)
        >>> with stx.use_backend("numpy"):
        ...     value, residuals = stx.compute(queries)
        >>> np.testing.assert_allclose(residuals, np.zeros((2, 1)), atol=1e-14)
    """
    return _rational_query(RationalResiduals, a, b, fraction, method)


def _shifted(a, pole, interval):
    """A − σI, positive definite by the promise when σ lies below the interval."""
    if pole == 0:
        coefficient = a
    else:
        coefficient = a + (-pole) * identity(a.shape[0])
    below = interval is not None and not isinstance(pole, complex) and pole < interval[0]
    if below and positive_definite not in properties_of(coefficient):
        return assume(coefficient, positive_definite)
    return coefficient


def _solve_systems(a, b, poles, query):
    """Solve (A − σⱼ I) xⱼ = b for each pole by the query's method."""
    method = query.method
    if isinstance(method, RationalKrylov):
        return _project_systems(a, b, poles, query)
    if type(method) is CG:
        if any(isinstance(pole, complex) for pole in poles):
            raise Unsupported(
                "CG needs real poles. A complex shift of a Hermitian operator is not Hermitian"
            )
        queries = shifted_solves(a, b, tuple(-pole for pole in poles), method=method)
    elif _shares_arnoldi(a, b, poles, method):
        return _share_arnoldi(a, b, poles, method)
    else:
        queries = tuple(
            solve(_shifted(a, pole, query.interval), b, method=method) for pole in poles
        )
    return tuple(ask(q, per_column=True) for q in queries)


def _gmres_budget(a, method):
    n = int(a.shape[0])
    return min(n, 10 * n if method.max_iterations is None else method.max_iterations)


def _shares_arnoldi(a, b, poles, method):
    """Whether one unrestarted Arnoldi basis of (A, b) serves GMRES on every system.

    The Krylov space of A − σI and b does not depend on σ. A preconditioner, a start or
    a restart gives each system its own residual and so its own space.
    """
    return (
        type(method) is GMRES
        and len(poles) > 1
        and b.ndim == 1
        and method.preconditioner is None
        and method.x0 is None
        and 0 < _gmres_budget(a, method) <= method.restart
    )


def _share_arnoldi(a, b, poles, method):
    real = current().dtype(working_precision(a, b))
    dtype = working_dtype(real, *poles)
    shifts = kernels.stack(tuple(kernels.constant(value=-pole, dtype=dtype) for pole in poles))
    budget, count = _gmres_budget(a, method), len(poles)
    values, steps, statuses = shifted_gmres(
        lambda v: ask(apply(a, v)),
        as_original(b, dtype),
        shifts,
        limits=(budget,) * count,
        tolerances=(iteration_tolerance(method, dtype),) * count,
        absolute=(method.atol,) * count,
        max_iterations=budget,
    )
    measure("iterations", kernels.max(steps))
    solutions = (guard(values[:, j], statuses[j]) for j in range(count))
    return tuple(
        x if isinstance(pole, complex) else as_original(x, real)
        for pole, x in zip(poles, solutions, strict=True)
    )


def _project_systems(a, b, poles, query):
    """Galerkin solutions from one rational Krylov basis per column, with full
    reorthogonalization. The residuals of these solutions are always checked."""
    method = query.method
    n, matrix = int(a.shape[0]), b.ndim == 2
    cycle = method.poles or poles
    steps = min(len(cycle) if method.num_steps is None else method.num_steps, n - 1)
    dtype = working_precision(a, b)
    if any(isinstance(pole, complex) for pole in cycle[:steps]):
        dtype = working_dtype(dtype, "complex")
    rhs = as_original(b if matrix else b[:, None], current().dtype(dtype))
    exponent, length = checks.scaled_length(rhs)
    start = kernels.ldexp(rhs, -exponent) / kernels.where(length > 0, length, 1)
    basis = [start]
    floor = checks.pivot_tolerance(n, rhs.dtype)
    for i in range(steps):
        coefficient = _shifted(a, cycle[i % len(cycle)], query.interval)
        image = ask(solve(coefficient, basis[-1]), per_column=True)
        size = checks.column_norm(image)
        image = image / kernels.where(size > 0, size, 1)
        stored = kernels.stack(tuple(basis))
        for _ in range(2):
            overlap = kernels.sum(kernels.conj(stored) * image[None], axis=1)
            image = image - kernels.sum(stored * overlap[:, None, :], axis=0)
        size = checks.column_norm(image)
        # A negligible remainder means that the space already contains the answer.
        resolved = size > floor
        basis.append(kernels.where(resolved, image / kernels.where(resolved, size, 1), 0))
    images = kernels.stack(tuple(ask(apply(a, v), per_column=True) for v in basis))
    stored = kernels.stack(tuple(basis))
    order, count = len(basis), int(rhs.shape[1])
    compressed = kernels.einsum(kernels.conj(stored), images, subscripts="pnk,qnk->kpq")
    active = kernels.sum(kernels.real(kernels.conj(stored) * stored), axis=1).T > 0.5
    field = working_dtype(rhs.dtype, *poles)

    def project(core, active):
        unit, rows = kernels.eye(n=order, dtype=field), []
        for pole in poles:
            # An inactive direction keeps a unit pivot and a zero coordinate.
            shift = kernels.where(active, kernels.constant(value=-pole, dtype=field), 1)
            system = as_original(core, field) + unit * shift
            packed, pivots = kernels.lu(system)
            start = kernels.gather(unit[0], kernels.pivots_to_permutation(pivots))
            lower = kernels.solve_triangular(packed, start, lower=True, unit=True)
            rows.append(kernels.solve_triangular(packed, lower, lower=False))
        return kernels.stack(tuple(rows))

    coordinates = kernels.map(project, (compressed, active), count=count)
    solutions = []
    for j in range(len(poles)):
        value = kernels.sum(stored * coordinates[:, j, :].T[:, None, :], axis=0)
        value = kernels.ldexp(value * length, exponent)
        if not isinstance(poles[j], complex):
            value = as_original(value, rhs.dtype)
        value = value if matrix else value[:, 0]
        _, holds = _residual(a, b, poles[j], value, query)
        solutions.append(guard(value, require(holds, Status.NOT_CONVERGED, per_column=matrix)))
    return tuple(solutions)


def _scaled(factor, x, exponent=0):
    """factor · 2^exponent · x, with the real and imaginary parts of the factor applied
    apart, so that neither is rounded to zero or infinity before it meets x.

    The exponent may be traced, as an integer for each column of x.
    """
    factor = complex(factor)
    if factor.imag == 0:
        return _scaled_part(factor.real, x, exponent)
    a, b = factor.real, factor.imag
    if np.dtype(x.dtype).kind != "c":
        return kernels.complex(_scaled_part(a, x, exponent), _scaled_part(b, x, exponent))
    u, v = kernels.real(x), kernels.imag(x)
    return kernels.complex(
        _scaled_part(a, u, exponent) - _scaled_part(b, v, exponent),
        _scaled_part(a, v, exponent) + _scaled_part(b, u, exponent),
    )


def _scaled_part(factor, x, exponent):
    """factor · 2^exponent · x for a real factor. A factor in the normal range of the
    dtype of x multiplies x directly. Otherwise x meets the mantissa first when the
    product is smaller than x, and last when it is larger, so every intermediate lies
    between x and the product."""
    if factor == 0:
        return x * 0.0
    if isinstance(exponent, int) and exponent == 0 and _normal(factor, x.dtype):
        return x * factor
    mantissa, power = frexp(factor)
    power = power + exponent
    growing = kernels.ldexp(x * (2 * mantissa), power - 1)
    if isinstance(power, int):
        return growing if power > 0 else kernels.ldexp(x * mantissa, power)
    return kernels.where(power > 0, growing, kernels.ldexp(x * mantissa, power))


def _normal(factor, dtype):
    """Whether each nonzero part of a factor is a normal number of the dtype."""
    info, factor = np.finfo(dtype), complex(factor)
    return all(
        float(info.tiny) <= abs(part) <= float(info.max)
        for part in (factor.real, factor.imag)
        if part
    )


def _extremes(x):
    """The smallest and the largest nonzero real or imaginary part in each column of x,
    in magnitude. A zero column gives the largest finite number and zero, so that it
    bounds no scaling."""
    biggest = float(np.finfo(x.dtype).max)
    parts = (kernels.real(x), kernels.imag(x)) if np.dtype(x.dtype).kind == "c" else (x,)
    sizes = [kernels.abs(part) for part in parts]
    # The negated smallest nonzero size, as max is the only reduction.
    lows = [kernels.max(-kernels.where(kernels.eq(s, 0), biggest, s), axis=0) for s in sizes]
    highs = [kernels.max(s, axis=0) for s in sizes]
    low, high = (s[0] if len(s) == 1 else kernels.maximum(*s) for s in (lows, highs))
    return -low, high


def _split(size, dtype, x, held):
    """The power t of two, per column, in Re ⟨x, A (q xⱼ)⟩ = Re ⟨2^t x, A (q 2^(−t) xⱼ)⟩
    for a real or imaginary part of size q. x and held give the _extremes of x and xⱼ.

    t = 0 wherever it keeps every nonzero part of both sides a normal number. Otherwise t
    is the middle of the powers that do, or, if none does, the largest parts of both
    sides at least stay finite."""
    info = np.finfo(dtype)
    mantissa, exponent = (2 * frexp(size)[0], frexp(size)[1] - 1) if size else (0.0, 0)
    (_, x_low), (_, x_high) = (kernels.frexp(end) for end in x)

    def binade(end):
        """The exponent of q times a part of xⱼ, with the carry of m times its mantissa,
        for q = m 2^exponent and 1 ≤ m < 2."""
        fraction, power = kernels.frexp(end)
        return power + exponent + kernels.where(kernels.ge(fraction * mantissa, 1), 1, 0)

    held_low, held_high = (binade(end) for end in held)
    # 2^t x spans the exponents [x_low + t, x_high + t], and q 2^(−t) xⱼ spans
    # [held_low − t, held_high − t].
    finite = held_high - info.maxexp, info.maxexp - x_high
    low = kernels.maximum(finite[0], info.minexp + 1 - x_low)
    high = -kernels.maximum(-finite[1], info.minexp + 1 - held_low)
    middle = kernels.astype(kernels.astype(low + high, dtype=info.dtype) * 0.5, dtype=low.dtype)
    keep = kernels.logical_and(kernels.le(low, 0), kernels.ge(high, 0))
    shift = kernels.where(keep, 0, middle)
    shift = kernels.where(kernels.lt(shift, finite[0]), finite[0], shift)
    return kernels.where(kernels.gt(shift, finite[1]), finite[1], shift)


def _image(a, x, pole):
    """(A − σI) x from the operator as written, and A x."""
    image = ask(ResidualAction(operator=a, vector=x), per_column=True)
    return image if pole == 0 else image - _scaled(pole, x), image


def _residual(a, b, pole, x, query):
    """The residual norm of one system and whether it meets the method's tolerance."""
    shifted, _ = _image(a, x, pole)
    norm = None
    if query.method is None:
        try:
            norm = _shifted(a, pole, None).norm_bounds().lower
        except CapabilityRefusal:
            pass
    error, residual, _ = checks.backward_error_metrics(shifted, x, b, norm)
    if query.method is None:
        return residual, error <= checks.solve_tolerance(int(a.shape[0]), x.dtype)
    rtol = iteration_tolerance(query.method, x.dtype)
    return residual, checks.within_tolerance(shifted, b, rtol, query.method.atol)


def _separated(b, pole, x):
    """Whether a relative rounding of σ leaves x determined.

    Since ‖x‖ / ‖b‖ is a lower bound on the resolvent norm, 8 ε |σ| ‖x‖ > ‖b‖ shows
    that the pole is within a few roundings of an eigenvalue. This test is invariant
    under scaling of b and joint scaling of A and σ, and needs no action of A.
    """
    if pole == 0:
        return kernels.all(kernels.isfinite(x), axis=0)
    power, length = checks.scaled_length(x)
    scale, reference = checks.scaled_length(b)
    amplification = length * (8 * float(np.finfo(x.dtype).eps)) * abs(pole)
    return kernels.ldexp(amplification, power - scale) <= reference


def _within(v, image, interval, n):
    """Whether the Rayleigh quotient of v leaves the promised interval standing."""
    exponent, length = checks.scaled_length(v)
    length = kernels.where(length > 0, length, 1)
    v = kernels.ldexp(v, -exponent) / length
    image = kernels.ldexp(image, -exponent) / length
    quotient = kernels.sum(kernels.real(kernels.conj(v) * image), axis=0)
    weight = kernels.sum(kernels.real(kernels.conj(v) * v), axis=0)
    # Each endpoint is held to the rounding of the quotient and of that endpoint alone, so a
    # wide interval does not widen the test at its other end.
    tolerance = checks.relation_tolerance(n, v.dtype)
    action = checks.column_norm(image)
    lower, upper = interval
    refuted = kernels.constant(value=False, dtype=bool)
    if isfinite(lower):
        refuted = refuted | (quotient < lower * weight - tolerance * (action + abs(lower)))
        if lower > 0:
            # A positive promise is refuted by any quotient of a nonzero vector that is not
            # positive, whatever the width of the interval.
            refuted = refuted | ((quotient <= 0) & (weight > 0))
    if isfinite(upper):
        refuted = refuted | (quotient > upper * weight + tolerance * (action + abs(upper)))
    return kernels.eq(refuted, False)


def _solved(query):
    """The checked solution and residual norm of each system in `query._terms()`."""
    a, b, interval = query.operator, query.vector, query.interval
    n, each = int(a.shape[0]), b.ndim == 2
    terms = query._terms()
    if interval is not None and hermitian not in properties_of(a):
        raise Unsupported(
            "the spectral interval of a partial fraction needs a Hermitian operator. Promise "
            "stx.hermitian, or use a PartialFraction without an interval"
        )
    verify = current().verify_residuals or isinstance(query, RationalResiduals)
    solutions = _solve_systems(a, b, tuple(pole for pole, *_ in terms.values()), query)
    region = []
    if interval is not None:
        _, image = _image(a, b, 0)
        region.append(_within(b, image, interval, n))
    results = {}
    for (i, (pole, *_)), x in zip(terms.items(), solutions, strict=True):
        residual = None
        statuses = [require(_separated(b, pole, x), per_column=each)]
        if verify:
            residual, holds = _residual(a, b, pole, x, query)
            failure = Status.UNRESOLVED if query.method is None else Status.NOT_CONVERGED
            statuses.append(require(holds, failure, per_column=each))
            if interval is not None:
                region.append(_within(x, _image(a, x, pole)[1], interval, n))
        results[i] = guard(x, *statuses), residual
    return results, tuple(require(holds, Status.VIOLATED, per_column=each) for holds in region)


def _accumulate(query, values, dtype):
    """Add the weighted terms, with twice the real part for each folded pair."""
    total = None
    for (_, weight, folded), value in zip(query._terms().values(), values, strict=True):
        term = _scaled(weight, value)
        term = 2 * kernels.real(term) if folded else term
        total = term if total is None else total + term
    return as_original(total, dtype)


def _answer(query):
    dtype = current().descriptions(query)[0][1]
    shape = query.output_spec(frozenset())[0]
    if query.vector.dtype.kind not in "fc":
        precision = current().dtype(query._precision()[0])
        query = replace(query, vector=as_original(query.vector, precision))
    if not all(map(int, query.vector.shape)):
        return kernels.zeros(shape, dtype=dtype)
    results, region = _solved(query)
    if isinstance(query, RationalResiduals):
        partners = query._partners()
        rows = [results[i if i in results else partners[i]] for i in range(len(query.poles))]
        value = kernels.stack(tuple(guard(norm, *x.guards) for x, norm in rows))
        return guard(as_original(value, dtype), *region)
    for i, (x, _) in results.items():
        hold(f"pole_{i}", x)
    value = _accumulate(query, [x for x, _ in results.values()], dtype)
    if query.constant:
        value = value + _scaled(query.constant, as_original(query.vector, dtype))
    return guard(value, *region)


@reduction(
    _Rational,
    method=Method,
    proof="Structax.KrylovSolvers.shifted_operator_identity",
    reference=_ZOLOTAREV,
)
def rational_by_solves(query: _Rational):
    """Add weighted solutions of the shifted systems, checking each on A itself."""
    if isinstance(query.method, RationalKrylov):
        raise Unsupported("RationalKrylov projects the shifted systems jointly")
    return _answer(query)


@reduction(
    _Rational,
    method=RationalKrylov,
    proof="Structax.SpectralExtra.shifted_projection",
    reference=_RUHE,
)
def rational_by_projection(query: _Rational):
    """Solve every shifted system in one rational Krylov space, checking each on A itself."""
    return _answer(query)


@tangent(RationalAction, proof="Structax.SpectralExtra.shifted_variation")
def rational_tangent(query, value, d, *, held):
    """Solve each shifted system against db − dA xⱼ with the poles held fixed."""
    if not all(map(int, value.shape)):
        return value * 0
    changes = []
    for i, (pole, *_) in query._terms().items():
        solution = held[f"pole_{i}"]
        residual = d(lambda q, x=solution: q.vector - ask(apply(q.operator, x), per_column=True))
        changes.extend(_solve_systems(query.operator, residual, (pole,), query))
    total = _accumulate(query, changes, value.dtype)
    if query.constant:
        total = total + d(lambda q: _scaled(query.constant, as_original(q.vector, value.dtype)))
    return total


@pullback(RationalAction, proof="Structax.SpectralExtra.shifted_variation")
def rational_pullback(query, value, cotangent, *, held):
    """Solve the adjoint systems for one cotangent and transpose each residual variation."""
    b = query.vector
    if not all(map(int, value.shape)):
        return Pullback({"vector": b * 0}, lambda _: kernels.real(kernels.sum(value * 0)))
    terms = query._terms()
    adjoint = query
    if isinstance(query.method, RationalKrylov):
        poles = tuple(pole.conjugate() for pole in query.method.poles)
        adjoint = replace(query, method=replace(query.method, poles=poles))
    responses = {}
    for group in (False, True):
        # The real part in a folded term annihilates the imaginary part of its cotangent.
        chosen = {i: term for i, term in terms.items() if term[2] is group}
        poles = tuple(pole.conjugate() for pole, *_ in chosen.values())
        target = kernels.real(cotangent) if group else cotangent
        if chosen:
            solved = _solve_systems(query.operator.H, target, poles, adjoint)
            for (i, (_, weight, _)), x in zip(chosen.items(), solved, strict=True):
                responses[i] = (2 if group else 1) * weight.conjugate(), x
    first, *others = (_scaled(c, x) for c, x in responses.values())
    vector = sum(others, first)
    if query.constant:
        vector = vector + _scaled(query.constant.conjugate(), cotangent)
    # A column with a zero cotangent leaves the gradient of A alone even where it failed.
    active = ~kernels.all(kernels.eq(cotangent, 0), axis=0)

    def pairing(a, i, coefficient, x):
        """Re ⟨c x, A xⱼ⟩ = Σ Re ⟨2^t x, A (q 2^(−t) xⱼ)⟩ over the real and the imaginary
        part q of c̄, with t per column from _split. Neither c x nor c̄ xⱼ needs to be
        representable, and no column is rescaled unless one of its nonzero parts would
        otherwise leave the normal range of the dtype."""
        solution = kernels.where(active, held[f"pole_{i}"], 0)
        bounds = _extremes(x), _extremes(solution)
        coefficient = coefficient.conjugate()
        parts = [part for part in (coefficient.real, 1j * coefficient.imag) if part] or [0.0]
        terms = []
        for part in parts:
            shift = _split(abs(part), x.dtype, *bounds)
            left = kernels.where(active, kernels.ldexp(x, shift), 0)
            right = _scaled(part, solution, -shift)
            terms.append(kernels.real(kernels.sum(kernels.conj(left) * ask(apply(a, right)))))
        return sum(terms[1:], terms[0])

    def scalar(a):
        pairings = [pairing(a, i, c, x) for i, (c, x) in responses.items()]
        return -sum(pairings[1:], pairings[0])

    return Pullback({"vector": as_original(vector, b.dtype)}, scalar)


rules = (
    rational_by_solves,
    rational_by_projection,
    rational_tangent,
    rational_pullback,
)
