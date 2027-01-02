"""Multivariate Student-t laws with a structured scale or inverse scale."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import log, pi
from numbers import Real
from operator import index
from typing import Any, Literal

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from .._domain import sample_key
from ..api.defaults import default_rules
from ..api.domain_functions import domain_function, validate_errors
from ..backends import array_dtype, backend_of, canonical_dtype, register_kinds
from ..fields import PyTreeNode, array_leaves, static
from ..kernels import streams
from ..limits import Limits, strict_bool
from ..methods import Method
from ..operators import Array, Operator, inv, selection
from ..operators.positive_scalars import positive_scalar
from ..queries import Query, apply, quadratic_form, working_precision
from ..result import Result, Status
from ..rules import Rules
from . import geometry
from ._common import (
    _array,
    _columns,
    _connect,
    _density_result,
    _positive_operator,
    _replace,
    _result,
    _unmeasured,
    _validate_method,
    _vector,
)
from .gaussian import Gaussian

# log Γ(v + 1/2) ~ v log v - v + log(2π)/2 + Σ c_j / v^(2j - 1), with
# c_j = B_2j(1/2) / (2j (2j - 1)). See https://dlmf.nist.gov/5.11#E8.
_STIRLING = (
    -1 / 24,
    7 / 2880,
    -31 / 40320,
    127 / 215040,
    -511 / 608256,
    1414477 / 738017280,
    -8191 / 1277952,
    118518239 / 4010803200,
)
# From df/2 = 8, eight terms leave a remainder below double precision.
_ASYMPTOTIC_DF = 16


def _polynomial(coefficients, x):
    value = coefficients[-1]
    for coefficient in coefficients[-2::-1]:
        value = coefficient + x * value
    return value


def _stirling_remainder(v):
    return _polynomial(_STIRLING, (1 / v) ** 2) / v


def _log_gamma_ratio(df, n):
    """Evaluate log(Γ((df + n)/2) / Γ(df/2)) - (n/2) log(df/2) without cancellation.

    Writing Γ(x) = Γ(x + 1)/x leaves a ratio with offset b = n/2 - 1, and terms
    that are O(n²/df) for large df. The ratio is identically one for n = 0 and 2.
    """
    if n in (0, 2):
        return kernels.zeros(df.shape, dtype=df.dtype, like=df)
    xp, gammaln = array_namespace(df), backend_of(df).gammaln
    b = n / 2 - 1
    large = df >= _ASYMPTOTIC_DF
    # Each branch receives an argument in its own domain, so the unused one has
    # a finite derivative.
    x = kernels.where(large, 1, df) / 2
    direct = gammaln(x + n / 2) - gammaln(x + 1) - b * kernels.log(x)

    # Expand about the midpoint of the arguments x + 1/2 and x + (n - 1)/2 of the
    # half-shifted Stirling series, at a relative distance r on either side.
    df = kernels.where(large, df, _ASYMPTOTIC_DF)
    lower, upper, middle = (df + 1) / 2, (df + (n - 1)) / 2, (df + n / 2) / 2
    r = b / (df + n / 2)
    near = kernels.abs(r) <= 1 / 8
    square = kernels.where(near, r, 0) ** 2
    series = -b * square * _polynomial([1 / (2 * j * (2 * j + 1)) for j in range(1, 9)], square)
    # The unused logarithms are finite here: both arguments are positive.
    closed = upper * xp.log(upper / middle) - lower * xp.log(lower / middle) - b
    asymptotic = b * xp.log1p(n / 2 / df) + kernels.where(near, series, closed)
    asymptotic = asymptotic + (_stirling_remainder(upper) - _stirling_remainder(lower))
    return kernels.where(large, asymptotic, direct)


def _scaled_form(gaussian, form, key):
    """Choose units from the squared Mahalanobis distance of each event."""
    # A large event can still be close to the center in units of the scale.
    # Only the exponent and status of this probe enter the differentiated form.
    with np.errstate(over="ignore", invalid="ignore"):
        probe = gaussian._compute(form, key=key)
    q = kernels.real(probe.value)
    _, exponent = kernels.frexp(q)
    power = kernels.maximum(exponent - 1, 0) // 2
    x = kernels.where(probe.status == int(Status.OK), form.vector, 0)
    scaled = replace(form, vector=kernels.ldexp(x, -power))
    # Pass the exact power of two as an inexact input to apply_jvp. A
    # captured tensor would escape its batch level under nested transforms.
    unit = kernels.ones(q.shape, dtype=q.dtype, like=q)
    return scaled, kernels.ldexp(unit, 2 * power), probe


def _log_tail(quadratic, df, n, scale):
    """Evaluate (df + n) log1p(scale * quadratic / df)."""

    def value(q, df, scale):
        q = q * scale
        ratio = q / df
        log = array_namespace(df).log1p(ratio)
        # Keep q where the ratio underflows. The terms in df and n stay apart,
        # since df + n can round to df.
        return (kernels.where(ratio <= 2**-60, q, df * log) + n * log,)

    def tangent(inputs, directions, _):
        # Differentiating the quotient would form q/df², which underflows. The
        # partial derivatives of df log1p(q/df) depend only on r = q/df.
        (q, df, scale), (dq, ddf, _) = inputs, directions
        ratio = q * scale / df
        # The checked density supplies NaN for active failures. Keep the
        # coefficients finite so a recovered event can send a zero cotangent.
        finite = kernels.isfinite(ratio)
        ratio = kernels.where(finite, ratio, 0)
        q = kernels.where(finite, q, 1)
        small = ratio <= 1 / 4
        # With s = r/(2 + r), log1p(r) - r/(1 + r) = 2 atanh(s) - 2s/(1 + s). Its
        # expansion has only positive terms.
        r = kernels.where(small, ratio, 0)
        s = r / (2 + r)
        series = _polynomial([1 / (2 * j + 3) for j in range(8)], s * s)
        series = 2 * s * s * (1 / (1 + s) + s * series)
        # The fraction r/(1 + r) is at most one. Dividing r by df first can overflow.
        fraction = r / (1 + r)
        r = kernels.where(small, 1, ratio)
        limit = 1 - 1 / (1 + r)
        excess = kernels.where(small, series, array_namespace(df).log1p(r) - limit)
        # For x = 2**power * z and q = zᵀ P z, absorb the square of the
        # scale into df. With unscaled x, d(by_q)/dx decays as 1/x³ and
        # can vanish before multiplication by x in the Hessian.
        by_q = (df + n) / (q + df / scale)
        by_df = excess - n / df * kernels.where(small, fraction, limit)
        return (by_q * dq + by_df * ddf,)

    quadratic = kernels.astype(quadratic, dtype=df.dtype)
    return backend_of(df).apply_jvp(value, tangent, quadratic, df, scale)[0]


def _connect_events(value, valid, x):
    """Fail only the event columns that receive a nonzero cotangent."""
    xp = array_namespace(value)

    def tangent(arguments, directions, result):
        change = directions[0] if directions[0] is not None else xp.zeros_like(result)
        return xp.where(arguments[1], change, float("nan"))

    def pullback(arguments, result, seed):
        if seed is None:
            return None, None, None
        _, ok, events = arguments
        # The density has its original batch shape, while _columns flattened
        # those axes in the input. Broadcast over coordinates within each event.
        failed = xp.reshape(~ok & (seed != 0), events.shape[1:])
        direct = xp.where(failed, xp.full_like(events, float("nan")), xp.zeros_like(events))
        return seed, None, direct

    def second(arguments, result, seeds, directions):
        return None, None, None

    return backend_of(value).implicit(
        lambda value, valid, x: value, jvp=tangent, vjp=pullback, second=second
    )(value, valid, x)


@dataclass(frozen=True, eq=False, init=False)
class StudentT(PyTreeNode):
    """A Student-t distribution with scalar degrees of freedom and an operator scale.

    The operator holds the scale matrix or its inverse, as named by `parameterization`, and is
    promised positive definite. Densities and draws use the input backend.
    Events occupy axis 0 by default. Use `event_axis=-1` for row-oriented inputs.
    Samples hold their events on the same axis, so `log_prob(sample(...))` reads
    each draw as one event.

    Examples:
        >>> from structax.distributions import StudentT
        >>> scale = stx.diag(np.ones(2), stx.positive_definite)
        >>> model = StudentT.from_scale(4.0, scale, loc=np.zeros(2))
        >>> print(f"{float(model.log_prob(np.zeros(2))):.4f}")
        -1.8379
    """

    # A model encapsulates its checked parameters across transformations.
    _result_tree_leaf = True
    # Parameter validation can require a numerical query, even inside a checked carry.
    _unevaluated_checks = True

    df: Any
    loc: Any
    operator: Operator
    parameterization: Literal["scale", "inverse_scale"] = static(kw_only=True, default="scale")
    method: Method | Mapping[type[Query], Method] | None = None
    event_axis: int = static(kw_only=True, default=0)
    rules: Rules | None = static(kw_only=True, default=None, repr=False)
    limits: Limits | None = static(kw_only=True, default=None)
    verify_residuals: bool = static(kw_only=True, default=True)
    errors: Literal["nan", "raise", "warn"] = static(default="nan", kw_only=True)

    def __init__(self):
        raise TypeError("construct a StudentT with from_scale() or from_inverse_scale()")

    @classmethod
    def _create(cls, df, loc, operator, **options):
        self = object.__new__(cls)
        for name, value in dict(df=df, loc=loc, operator=operator, **options).items():
            object.__setattr__(self, name, value)
        self.__post_init__()
        return self

    def __post_init__(self):
        validate_errors(self.errors)
        object.__setattr__(self, "verify_residuals", strict_bool(self.verify_residuals))
        if self.limits is None:
            object.__setattr__(self, "limits", Limits())
        object.__setattr__(self, "event_axis", index(self.event_axis))
        _validate_method(self.method)
        object.__setattr__(self, "rules", default_rules if self.rules is None else self.rules)
        if self.parameterization not in ("scale", "inverse_scale"):
            raise ValueError("parameterization must be 'scale' or 'inverse_scale'")
        object.__setattr__(self, "operator", _positive_operator(self.operator))
        dtype = working_precision(self.operator)
        if dtype == "complex" or getattr(dtype, "kind", None) == "c":
            raise TypeError("StudentT requires a real scale")
        if self.loc is not None:
            object.__setattr__(self, "loc", _vector(self.loc, self.operator.shape[0]))
        if isinstance(self.df, Real) and not (np.isfinite(self.df) and self.df > 0):
            raise ValueError("df must be positive and finite")
        arrays = array_leaves(self.operator)
        df = self.df
        if isinstance(df, Real):
            df = df * kernels.ones(
                (), dtype=working_precision(self.operator), like=arrays[0] if arrays else None
            )
        df = _array(df)
        if array_dtype(df).kind == "c":
            raise TypeError("StudentT requires real degrees of freedom")
        if df.ndim:
            raise ValueError("df must be a scalar")
        if self.loc is not None:
            location = self.loc.value if isinstance(self.loc, Result) else self.loc
            if array_dtype(location).kind == "c":
                raise TypeError("StudentT requires a real location")
        object.__setattr__(self, "df", df)

    def __repr__(self):
        return (
            f"StudentT({self.parameterization}={self.operator!r}, "
            f"event_axis={self.event_axis}, errors={self.errors!r})"
        )

    @classmethod
    def from_scale(
        cls,
        df,
        scale: Operator,
        *,
        loc=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "StudentT":
        """Construct from a scale matrix. The location defaults to zero."""
        verify_residuals = strict_bool(verify_residuals)
        limits = Limits() if limits is None else limits
        return cls._create(
            df,
            loc,
            scale,
            limits=limits,
            errors=errors,
            verify_residuals=verify_residuals,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    @classmethod
    def from_inverse_scale(
        cls,
        df,
        inverse_scale: Operator,
        *,
        loc=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "StudentT":
        """Construct from an inverse scale matrix. The location defaults to zero."""
        verify_residuals = strict_bool(verify_residuals)
        limits = Limits() if limits is None else limits
        return cls._create(
            df,
            loc,
            inverse_scale,
            parameterization="inverse_scale",
            limits=limits,
            errors=errors,
            verify_residuals=verify_residuals,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    def _gaussian(self):
        parameterization = "covariance" if self.parameterization == "scale" else "precision"
        return Gaussian._create(
            self.operator,
            self.loc,
            parameterization,
            self.limits,
            rules=self.rules,
            errors=self.errors,
            verify_residuals=self.verify_residuals,
            method=self.method,
            event_axis=self.event_axis,
        )

    def _degrees(self, minimum=0):
        valid = kernels.isfinite(self.df) & (self.df > minimum)
        status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
        return kernels.where(valid, self.df, minimum + 1), status

    def factor(
        self, *, for_queries=None, rules: Rules | None = None, limits: Limits | None = None
    ) -> "StudentT":
        """Retain factors of the supplied operator for later queries."""
        saved = self._gaussian().factor(for_queries=for_queries, rules=rules, limits=limits)
        return _replace(self, operator=saved.operator, limits=saved.limits, rules=saved._rules)

    @domain_function
    def mean(self) -> Result[Any]:
        """Return the mean, which exists when `df > 1`."""
        answer = self._gaussian().mean.results()
        _, status = self._degrees(1)
        value = kernels.astype(answer.value, dtype=working_precision(self.operator, answer.value))
        return _result(value, answer, status=status)

    @domain_function
    def variance(self, *, key=None) -> Result[Any]:
        """Return the marginal variances, which exist when `df > 2`."""
        answer = self._gaussian().variance.results(key=key)
        df, status = self._degrees(2)
        scale = df / (df - 2)
        result = _result(scale * answer.value, answer, status=status)
        error = answer.diagnostics.standard_error
        return replace(
            result,
            diagnostics=replace(
                result.diagnostics,
                standard_error=error if _unmeasured(error) else scale * error,
            ),
        )

    def log_prob_terms(self, x, *, event_axis: int | None = None, key=None) -> tuple[Query, ...]:
        """Build the centered quadratic and log determinant queries."""
        return self._gaussian().log_prob_terms(x, event_axis=event_axis, key=key)

    @domain_function
    def log_prob(self, x, *, event_axis: int | None = None, key=None) -> Result[Any]:
        """Return the multivariate Student-t log density of each event."""
        n = self.operator.shape[0]
        x, batch = _columns(x, n, self.event_axis if event_axis is None else event_axis)
        gaussian = self._gaussian()
        parameter = gaussian._parameter_result()
        form, determinant = gaussian._density_queries(x, parameter, batch)
        form, scale, probe = _scaled_form(gaussian, form, key)
        distance, volume = gaussian._compute((form, determinant), key=key)
        quadratic, magnitude = kernels.real(distance.value), kernels.real(volume.value)
        if self.parameterization == "inverse_scale":
            magnitude = -magnitude
        df, status = self._degrees()
        df = kernels.astype(df, dtype=working_precision(self.operator, df, quadratic))
        normalizer = _log_gamma_ratio(df, n) - n * log(2 * pi) / 2
        value = normalizer - (magnitude + _log_tail(quadratic, df, n, scale)) / 2
        parts = probe, distance, volume, parameter
        answer = _density_result(value, parts, batch, 0.5, status=status)
        # Substitution can remove the path to x. Restore the failed derivative
        # only for active unresolved events, preserving the invalid-df policy.
        valid = answer.status != int(Status.UNRESOLVED)
        shared = _connect(answer.value, valid, self)
        return replace(answer, value=_connect_events(shared, valid, x), _masked=True)

    @domain_function
    def whiten(self, x, *, event_axis: int | None = None) -> Result[Any]:
        """Map observations to a centered Student-t with identity scale."""
        _, status = self._degrees()
        return geometry._transform(self._gaussian(), x, event_axis, inverse=False, df_status=status)

    @domain_function
    def unwhiten(self, z, *, event_axis: int | None = None) -> Result[Any]:
        """Map identity-scale Student-t coordinates to observations."""
        _, status = self._degrees()
        return geometry._transform(self._gaussian(), z, event_axis, inverse=True, df_status=status)

    @domain_function
    def sample(self, key, *, num_samples: int | None = None) -> Result[Any]:
        """Draw independent normal/gamma mixtures on the selected backend.

        Draws have the layout of `Gaussian.sample`, with the events on `event_axis`.
        """
        gaussian = self._gaussian()
        like = gaussian._parameter_result().value
        key = kernels.fold_in(sample_key(key, like), tag=streams.STUDENT_T)
        normal, mixing = kernels.split_key(key, count=2)
        loc, draw, parts = gaussian._sample(normal, num_samples, None)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=canonical_dtype(draw.value))
        shape = draw.value.shape[1:]
        backend = backend_of(draw.value)
        chi_square = 2 * backend.random_gamma(mixing, df / 2, shape, df.dtype)
        scaled = _result(draw.value / kernels.sqrt(chi_square / df), draw, status=status)
        return gaussian._sample_result(loc, scaled, parts, num_samples, status)

    def marginal(self, indices) -> "StudentT":
        """Exact coordinate marginal, with unchanged degrees of freedom."""
        selected = self._gaussian().marginal(indices)
        return _replace(
            self, operator=selected.operator, loc=selected._parameter, parameterization="scale"
        )

    def condition_on_coordinates(self, indices: Sequence[int], values: Array) -> "StudentT":
        """The conditional law of the other coordinates given ``x[indices] = values``.

        The result is again Student-t, with ν + |B| degrees of freedom for |B|
        observed coordinates, and a scale inflated by (ν + δ) / (ν + |B|), where δ
        is the squared Mahalanobis distance of the observed residual.

        Args:
            indices: Static, distinct coordinates B, a nonempty proper subset.
            values: The observed values, a vector of length |B|. A single output is
                required, because different channels generally have different
                conditional scales.

        Returns:
            A `StudentT` over the remaining coordinates, in ascending order.
        """
        n = self.operator.shape[0]
        observed = tuple(int(i) for i in indices)
        if len(set(observed)) != len(observed) or any(i < 0 or i >= n for i in observed):
            raise ValueError("conditioning indices must be distinct and in range")
        remaining = tuple(i for i in range(n) if i not in observed)
        if not observed or not remaining:
            raise ValueError("conditioning needs a nonempty proper subset")
        gaussian = self._gaussian()
        location = gaussian._parameter_result()
        if location.value.ndim != 1 or getattr(values, "ndim", 0) != 1:
            raise ValueError("StudentT conditioning requires one output")
        A = selection(remaining, n, distinct=True, like=location.value)
        B = selection(observed, n, distinct=True, like=location.value)
        scale = gaussian._covariance
        aa, bb, ab = A @ scale @ A.H, _positive_operator(B @ scale @ B.H), A @ scale @ B.H
        loc_a, loc_b = gaussian._compute((apply(A, location.value), apply(B, location.value)))
        residual = _vector(values, len(observed)) - loc_b.value
        correction, delta = gaussian._compute(
            (apply(ab @ inv(bb), residual), quadratic_form(inv(bb), residual))
        )
        df, status = self._degrees()
        updated_loc = _result(
            loc_a.value + correction.value, location, loc_a, loc_b, correction, delta, status=status
        )
        multiplier = positive_scalar((df + kernels.real(delta.value)) / (df + len(observed)))
        schur = _positive_operator(aa - ab @ inv(bb) @ ab.H)
        # Keep invalid df in the resulting law so all subsequent queries inherit it.
        updated_df = kernels.where(status == int(Status.OK), df + len(observed), self.df)
        return _replace(
            self,
            df=updated_df,
            loc=updated_loc,
            operator=multiplier * schur,
            parameterization="scale",
        )


register_kinds(StudentT)
