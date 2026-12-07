"""Real multivariate distributions built from Structax operators."""

from dataclasses import dataclass, fields, replace
from math import isnan, log, pi, prod
from numbers import Real
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from . import kernels
from .answers import Diagnostics, Result, Status
from .api import compute, factor
from .backends import backend_of, canonical_dtype, register_kinds, working_dtype
from .fields import Structured, array_leaves, static
from .limits import Limits
from .methods import Method
from .operators import Factored, Operator, diag, inv, operators_in
from .properties import assume, positive_definite
from .queries import Query, apply, diagonal, logdet, quad, sample, solve, working_precision
from .rules import Rules, default_rules, infer

__all__ = ["Gaussian", "StudentT"]

_EMPTY_DIAGNOSTICS = Diagnostics(float("nan"), float("nan"), float("nan"))


def _special(name, value):
    """Distribution-only scalar functions in the observation's native backend."""
    backend = backend_of(value).name
    if backend == "torch":
        import torch

        return (torch.special.gammaln if name == "gammaln" else torch.log1p)(value)
    if backend == "numpy":
        from scipy.special import gammaln

        return (gammaln if name == "gammaln" else np.log1p)(value)
    from jax.scipy.special import gammaln

    return (gammaln if name == "gammaln" else jnp.log1p)(value)


def _positive_operator(operator):
    rows, cols = operator.shape
    if rows != cols:
        raise ValueError(f"expected a square operator, got {operator.shape}")
    dtype = operator.dtype
    if dtype == "complex" or isinstance(dtype, np.dtype) and dtype.kind == "c":
        raise TypeError("distributions require real operators")
    if positive_definite in infer(operator, default_rules):
        return operator
    return assume(operator, positive_definite)


def _real_array(value):
    dtype = canonical_dtype(value)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf":
        raise TypeError("distributions require real numeric arrays")
    return kernels.astype(value, dtype=working_dtype(dtype)) if dtype.kind in "iu" else value


def _vector(value, size):
    if getattr(value, "shape", None) != (size,):
        raise ValueError(
            f"expected a vector of shape ({size},), got {getattr(value, 'shape', None)}"
        )
    return _real_array(value)


def _columns(x, size):
    """Use the event axis first. For two-dimensional inputs, prefer columns."""
    x = _real_array(x)
    shape = x.shape
    if len(shape) in (1, 2) and shape[0] == size:
        return x, shape[1:]
    if len(shape) > 1 and shape[-1] == size:
        flat = kernels.reshape(x, shape=(prod(shape[:-1]), size))
        return kernels.transpose(flat), shape[:-1]
    raise ValueError(f"expected observations with event size {size}, got {shape}")


def _shift_columns(vector, x):
    return vector if x.ndim == 1 else vector[:, None]


def _restore_batch(value, shape):
    if getattr(value, "ndim", 0) and value.shape != shape:
        return kernels.reshape(value, shape=shape)
    return value


def _merge_measurements(a, b):
    if type(a) is float and isnan(a):
        return b
    if type(b) is float and isnan(b):
        return a
    return kernels.where(
        kernels.ne(a, a), b, kernels.where(kernels.ne(b, b), a, kernels.maximum(a, b))
    )


def _result(value, *parts, status=None, batch=None):
    """Keep the worst status and the largest available diagnostic in each field."""
    if status is None:
        status = kernels.zeros((), dtype=np.int32, like=value)
    diagnostics = _EMPTY_DIAGNOSTICS
    for part in parts:
        status = kernels.maximum(status, part.status)
        diagnostics = Diagnostics(
            *(
                _merge_measurements(
                    getattr(diagnostics, field.name), getattr(part.diagnostics, field.name)
                )
                for field in fields(Diagnostics)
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
            )
        )
    return Result(value, status, diagnostics)


@dataclass(frozen=True, eq=False)
class Gaussian(Structured):
    """A Gaussian whose covariance or precision is promised positive definite.

    Use `from_covariance` or `from_precision` to state how it is parameterized.
    """

    operator: Operator
    _parameter: Any
    _form: Literal["covariance", "precision", "canonical"] = static()
    limits: Limits = static(default=Limits())
    _rules: Rules = static(default=default_rules)

    @classmethod
    def from_covariance(cls, mean, cov: Operator, *, limits: Limits = Limits()) -> "Gaussian":
        """Construct from a mean and covariance."""
        return cls(_positive_operator(cov), _vector(mean, cov.shape[0]), "covariance", limits)

    @classmethod
    def from_precision(
        cls, precision: Operator, linear=None, *, mean=None, limits: Limits = Limits()
    ) -> "Gaussian":
        """Construct from a precision and either a linear term or a mean."""
        if linear is not None and mean is not None:
            raise ValueError("pass at most one of linear and mean")
        parameter = mean if linear is None else linear
        if parameter is not None:
            parameter = _vector(parameter, precision.shape[0])
        return cls(
            _positive_operator(precision),
            parameter,
            "precision" if linear is None else "canonical",
            limits,
        )

    @property
    def _covariance(self):
        return self.operator if self._form == "covariance" else inv(self.operator)

    @property
    def _precision(self):
        return inv(self.operator) if self._form == "covariance" else self.operator

    def _compute(self, queries):
        return compute(queries, rules=self._rules, limits=self.limits)

    def factor(self, *, serve=None, rules: Rules = default_rules, limits=None) -> "Gaussian":
        """Retain factors for solves and determinants, or the queries in `serve`.

        Later queries can reuse the saved forms of the operator and of intermediate
        systems, such as the small system in a low-rank update.
        """
        limits = self.limits if limits is None else limits
        operator = self.operator
        if not isinstance(operator, Factored):
            queries = (solve, logdet) if serve is None else serve
            operator = factor(operator, serve=queries, rules=rules, limits=limits)
        return replace(self, operator=operator, limits=limits, _rules=rules)

    def _parameter_result(self):
        if isinstance(self._parameter, Result):
            return self._parameter
        value = self._parameter
        if value is None:
            arrays = array_leaves(self.operator)
            value = kernels.zeros(
                (self.operator.shape[0],),
                dtype=working_precision(self.operator),
                like=arrays[0] if arrays else None,
            )
        return _result(_real_array(value))

    def _mean_query(self, parameter):
        return solve(self.operator, parameter.value)

    def mean(self) -> Result[Any]:
        """Return the mean, solving against the precision for a linear term."""
        parameter = self._parameter_result()
        if self._form == "canonical":
            answer = self._compute(self._mean_query(parameter))
            return _result(answer.value, answer, parameter)
        status = parameter.status
        for operator in operators_in(self.operator):
            if isinstance(operator, Factored):
                status = kernels.maximum(status, operator.status)
        return _result(parameter.value, parameter, status=status)

    def variance(self) -> Result[Any]:
        """Return the marginal variances."""
        answer = self._compute(diagonal(self._covariance))
        # A positive definite covariance has positive marginal variances.
        finite = kernels.all(kernels.isfinite(answer.value))
        invalid = answer.ok & finite & ~kernels.all(answer.value > 0)
        status = kernels.where(invalid, int(Status.VIOLATED), int(Status.OK))
        parts = (self._parameter,) if isinstance(self._parameter, Result) else ()
        return _result(answer.value, answer, *parts, status=status)

    def _density_queries(self, x, parameter):
        determinant = logdet(self.operator)
        if self._form == "canonical":
            return self._mean_query(parameter), apply(self.operator, x), determinant
        centered = x - _shift_columns(parameter.value, x)
        return quad(self._precision, centered), determinant

    def log_prob_queries(self, x) -> tuple[Query, ...]:
        """Build the queries used by `log_prob` for inspection with `sx.plan`.

        An event is a vector. Multiple events can be columns or have trailing event
        axes `(..., n)`. For a matrix with `n` rows, columns take precedence.
        With a linear term the queries are the mean solve, precision action and
        log determinant. Otherwise they are the centered quadratic and log determinant.
        """
        x, _ = _columns(x, self.operator.shape[0])
        return self._density_queries(x, self._parameter_result())

    def _density_terms(self, x):
        x, batch = _columns(x, self.operator.shape[0])
        parameter = self._parameter_result()
        answers = self._compute(self._density_queries(x, parameter))
        if self._form == "canonical":
            mean, action, determinant = answers
            centered = x - _shift_columns(mean.value, x)
            # P(x − μ) = P x − h. The two queries can use the same plan as log det P.
            residual = action.value - _shift_columns(parameter.value, x)
            quadratic = kernels.sum(centered * residual, axis=0)
        else:
            quadratic, determinant = answers
            quadratic = quadratic.value
        magnitude = determinant.value if self._form == "covariance" else -determinant.value
        return quadratic, magnitude, (*answers, parameter), batch

    def log_prob(self, x) -> Result[Any]:
        """Return the log density of each event."""
        quadratic, magnitude, parts, batch = self._density_terms(x)
        value = -0.5 * (quadratic + magnitude + self.operator.shape[0] * log(2 * pi))
        return _result(value, *parts, batch=batch)

    def _sample(self, key, count, method):
        parameter = self._parameter_result()
        query = sample(self._covariance, key, count=count, method=method)
        if self._form == "canonical":
            mean, draw = self._compute((self._mean_query(parameter), query))
            return mean.value, draw, (mean, parameter)
        draw = self._compute(query)
        return parameter.value, draw, (parameter,)

    def sample(self, key, *, count: int | None = None, method: Method | None = None) -> Result[Any]:
        """Draw one event or `count` events as columns."""
        mean, draw, parts = self._sample(key, count, method)
        return _result(_shift_columns(mean, draw.value) + draw.value, draw, *parts)

    def condition(self, observation: Operator, y, *, noise: Operator | float) -> "Gaussian":
        """Condition on `y = observation @ x + ε` in information form.

        An operator `noise` is promised positive definite. A scalar is an isotropic
        noise variance. The posterior precision is an operator expression.
        """
        rows, cols = observation.shape
        if cols != self.operator.shape[0]:
            raise ValueError(f"observation must have {self.operator.shape[0]} columns")
        y = _vector(y, rows)
        status = None
        if isinstance(noise, Operator):
            if noise.shape != (rows, rows):
                raise ValueError(f"noise must have shape ({rows}, {rows}), got {noise.shape}")
            noise_precision = inv(_positive_operator(noise))
        else:
            if isinstance(noise, Real) and not (np.isfinite(noise) and noise > 0):
                raise ValueError("noise variance must be positive and finite")
            if getattr(noise, "shape", ()) != ():
                raise ValueError("noise must be an operator or a scalar variance")
            variance = _real_array(
                noise * kernels.ones((), dtype=working_precision(observation, y), like=y)
            )
            ones = kernels.ones((rows,), dtype=variance.dtype, like=y)
            valid = kernels.isfinite(variance) & (variance > 0)
            status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
            noise_precision = diag(
                ones / kernels.where(valid, variance, float("nan")), positive_definite
            )
        backproject = observation.H @ noise_precision
        precision = self._precision
        posterior = _positive_operator(precision + backproject @ observation)
        parameter = self._parameter_result()
        update = apply(backproject, y)
        if self._form == "canonical" or self._parameter is None:
            correction = self._compute(update)
            linear = _result(
                parameter.value + correction.value, parameter, correction, status=status
            )
        else:
            prior, correction = self._compute((apply(precision, parameter.value), update))
            linear = _result(
                prior.value + correction.value, parameter, prior, correction, status=status
            )
        return replace(self, operator=posterior, _parameter=linear, _form="canonical")


@dataclass(frozen=True, eq=False)
class StudentT(Structured):
    """A Student-t distribution with scalar degrees of freedom and an operator scale.

    The operator holds the scale matrix or its inverse, as named by `form`, and is
    promised positive definite. Densities use the input backend; random draws use JAX.
    """

    df: Any
    loc: Any
    operator: Operator
    form: Literal["scale", "inverse_scale"] = static(kw_only=True, default="scale")
    limits: Limits = static(kw_only=True, default=Limits())
    _rules: Rules = static(kw_only=True, default=default_rules, repr=False)

    def __post_init__(self):
        if self.form not in ("scale", "inverse_scale"):
            raise ValueError("form must be 'scale' or 'inverse_scale'")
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
        df = _real_array(df)
        if df.ndim:
            raise ValueError("df must be a scalar")
        object.__setattr__(self, "df", df)
        object.__setattr__(self, "operator", _positive_operator(self.operator))

    @classmethod
    def from_scale(cls, df, scale: Operator, *, loc=None, limits: Limits = Limits()) -> "StudentT":
        """Construct from a scale matrix. The location defaults to zero."""
        return cls(df, loc, scale, limits=limits)

    @classmethod
    def from_inverse_scale(
        cls, df, inverse_scale: Operator, *, loc=None, limits: Limits = Limits()
    ) -> "StudentT":
        """Construct from an inverse scale matrix. The location defaults to zero."""
        return cls(df, loc, inverse_scale, form="inverse_scale", limits=limits)

    def _gaussian(self):
        form = "covariance" if self.form == "scale" else "precision"
        return Gaussian(self.operator, self.loc, form, self.limits, self._rules)

    def _degrees(self, minimum=0):
        valid = kernels.isfinite(self.df) & (self.df > minimum)
        status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
        return kernels.where(valid, self.df, minimum + 1), status

    def factor(self, *, serve=None, rules: Rules = default_rules, limits=None) -> "StudentT":
        """Retain factors of the supplied operator for later queries."""
        saved = self._gaussian().factor(serve=serve, rules=rules, limits=limits)
        return replace(self, operator=saved.operator, limits=saved.limits, _rules=saved._rules)

    def mean(self) -> Result[Any]:
        """Return the mean, which exists when `df > 1`."""
        answer = self._gaussian().mean()
        _, status = self._degrees(1)
        value = kernels.astype(answer.value, dtype=working_precision(self.operator, answer.value))
        return _result(value, answer, status=status)

    def variance(self) -> Result[Any]:
        """Return the marginal variances, which exist when `df > 2`."""
        answer = self._gaussian().variance()
        df, status = self._degrees(2)
        return _result((df / (df - 2)) * answer.value, answer, status=status)

    def log_prob_queries(self, x) -> tuple[Query, ...]:
        """Build the centered quadratic and log determinant queries."""
        return self._gaussian().log_prob_queries(x)

    def log_prob(self, x) -> Result[Any]:
        """Return the multivariate Student-t log density of each event."""
        quadratic, magnitude, parts, batch = self._gaussian()._density_terms(x)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=working_precision(self.operator, df, quadratic))
        n = self.operator.shape[0]
        normalizer = _special("gammaln", (df + n) / 2) - _special("gammaln", df / 2)
        value = normalizer - (magnitude + n * (kernels.log(df) + log(pi))) / 2
        value = value - ((df + n) / 2) * _special("log1p", quadratic / df)
        return _result(value, *parts, status=status, batch=batch)

    def sample(self, key, *, count: int | None = None) -> Result[Any]:
        """Draw events using an independent chi-square variate for each column."""
        normal, mixing = jax.random.split(key)
        loc, draw, parts = self._gaussian()._sample(normal, count, None)
        df, status = self._degrees()
        df = df.astype(draw.value.dtype)
        chi_square = 2 * jax.random.gamma(
            mixing, df / 2, shape=draw.value.shape[1:], dtype=df.dtype
        )
        values = _shift_columns(loc, draw.value) + draw.value / jnp.sqrt(chi_square / df)
        return _result(values, draw, *parts, status=status)


register_kinds(Gaussian, StudentT)
