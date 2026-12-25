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
    _density_result,
    _positive_operator,
    _replace,
    _result,
    _unmeasured,
    _validate_method,
    _vector,
)
from .gaussian import Gaussian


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
        quadratic, magnitude, parts, batch = self._gaussian()._density_terms(x, event_axis, key=key)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=working_precision(self.operator, df, quadratic))
        n = self.operator.shape[0]
        backend = backend_of(df)
        normalizer = backend.gammaln((df + n) / 2) - backend.gammaln(df / 2)
        value = normalizer - (magnitude + n * (kernels.log(df) + log(pi))) / 2
        value = value - ((df + n) / 2) * array_namespace(df).log1p(quadratic / df)
        return _density_result(value, parts, batch, 0.5, status=status)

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
