"""Multivariate Gaussian laws backed by structured operators."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import log, pi
from typing import Any, Literal

from .. import kernels
from ..api import compute, factor
from ..fields import Structured, array_leaves, static
from ..limits import Limits
from ..methods import Method
from ..operators import Factored, Inverse, Operator, Zero, dense, inv, operators_in, pinv
from ..properties import assume, positive_semidefinite
from ..queries import (
    Apply,
    Diag,
    Quad,
    Query,
    Sample,
    apply,
    diagonal,
    logdet,
    matrix,
    quad,
    sample,
    solve,
    working_precision,
)
from ..result import Result, Status
from ..rules import Rules, default_rules
from ._checks import (
    _STOCHASTIC,
    _array,
    _checked_stored,
    _columns,
    _density_result,
    _key,
    _method_kinds,
    _positive_operator,
    _replace,
    _result,
    _selection,
    _shift_columns,
    _validate_method,
    _vector,
    _worst,
)
from ._transforms import _sample, _sample_result, _transform
from .conditioning import GaussianConditioning
from .geometry import GaussianGeometry


@dataclass(frozen=True, eq=False, init=False)
class Gaussian(GaussianConditioning, GaussianGeometry, Structured):
    """A Gaussian with positive definite covariance or an explicit affine support.

    `from_covariance` and `from_precision` promise positive definiteness.
    `from_low_rank` specifies a covariance factor and its static rank.
    """

    operator: Operator
    _parameter: Any = field(init=False, default=None)
    _form: Literal["covariance", "precision", "canonical"] = static(
        init=False, default="covariance"
    )
    limits: Limits = static(default=Limits())
    _rules: Rules = static(init=False, default=default_rules)
    check: bool = static(default=True)
    method: Method | Mapping[type[Query], Method] | None = None
    event_axis: int | None = static(default=None)
    _support: Operator | None = None
    _rank: int | None = static(default=None)

    def __init__(self):
        raise TypeError(
            "construct a Gaussian with from_covariance(), from_precision(), or from_low_rank()"
        )

    @classmethod
    def _create(
        cls,
        operator,
        parameter,
        form,
        limits,
        *,
        rules=None,
        check=True,
        method=None,
        event_axis=None,
    ):
        _validate_method(method)
        result = object.__new__(cls)
        for name, value in {
            "operator": operator,
            "_parameter": parameter,
            "_form": form,
            "limits": limits,
            "_rules": default_rules if rules is None else rules,
            "check": check,
            "method": method,
            "event_axis": event_axis,
            "_support": None,
            "_rank": None,
        }.items():
            object.__setattr__(result, name, value)
        return result

    @classmethod
    def from_covariance(
        cls,
        cov: Operator,
        mean=None,
        *,
        limits: Limits = Limits(),
        check=True,
        working_dtype=None,
        method=None,
        event_axis=None,
        rules=None,
    ) -> "Gaussian":
        """Construct from a covariance; the mean defaults to zero."""
        if working_dtype is not None:
            limits = replace(limits, working_dtype=working_dtype)
        parameter = None if mean is None else _vector(mean, cov.shape[0])
        return cls._create(
            _positive_operator(cov),
            parameter,
            "covariance",
            limits,
            check=check,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    @classmethod
    def from_precision(
        cls,
        precision: Operator,
        linear=None,
        *,
        mean=None,
        limits: Limits = Limits(),
        check=True,
        working_dtype=None,
        method=None,
        event_axis=None,
        rules=None,
    ) -> "Gaussian":
        """Construct from a precision and either a linear term or a mean."""
        if linear is not None and mean is not None:
            raise ValueError("pass at most one of linear and mean")
        if working_dtype is not None:
            limits = replace(limits, working_dtype=working_dtype)
        parameter = mean if linear is None else linear
        if parameter is not None:
            parameter = _vector(parameter, precision.shape[0])
        return cls._create(
            _positive_operator(precision),
            parameter,
            "precision" if linear is None else "canonical",
            limits,
            check=check,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    @classmethod
    def from_low_rank(
        cls,
        mean,
        factor,
        *,
        rank: int | None = None,
        limits: Limits = Limits(),
        check=True,
        working_dtype=None,
        event_axis=None,
        rules=None,
    ) -> "Gaussian":
        """Construct the law of `mean + factor @ z` for standard normal `z`.

        The factor can be an array or an operator. `rank` promises its exact
        rank and defaults to the smaller factor dimension. An empty factor
        represents a point mass. `mean=None` uses the zero vector.
        """
        basis = factor if isinstance(factor, Operator) else dense(_array(factor))
        if working_dtype is not None:
            limits = replace(limits, working_dtype=working_dtype)
        parameter = None if mean is None else _vector(mean, basis.shape[0])
        model = cls._create(
            basis @ basis.H,
            parameter,
            "covariance",
            limits,
            check=check,
            event_axis=event_axis,
            rules=rules,
        )
        rank = min(basis.shape) if rank is None else rank
        parameter = model._parameter_result()
        validation = model._validate_support(basis, rank, parameter.value)
        return model._with_support(basis, _result(parameter.value, parameter, validation), rank)

    @property
    def rank(self) -> int:
        """Covariance rank, fixed across transformed evaluations."""
        return self.operator.shape[0] if self._rank is None else self._rank

    @property
    def support_factor(self) -> Operator | None:
        """The explicit affine-support factor, when the law was built in that form."""
        return self._support

    @property
    def status(self):
        """Status of the mean, including exact observation and support checks."""
        return self.mean(return_result=True).status

    @property
    def covariance(self) -> Operator:
        """The covariance operator, carrying affine-support failures into queries."""
        cov = self._covariance
        if self._support is None:
            return cov
        return Factored(cov, cov, _worst(self.status), properties=cov.properties)

    def _validate_support(self, basis, rank, like):
        inverse = pinv(basis, rank=rank)
        zero = kernels.zeros((basis.shape[0],), dtype=like.dtype, like=like)
        return self._compute(apply(inverse, zero))

    def _with_support(self, basis, location, rank):
        return _replace(
            self,
            operator=assume(basis @ basis.H, positive_semidefinite),
            _parameter=location,
            _form="covariance",
            _support=basis,
            _rank=int(rank),
            method=None,
        )

    @property
    def _covariance(self):
        return self.operator if self._form == "covariance" else inv(self.operator)

    @property
    def _precision(self):
        if self._support is not None:
            raise ValueError("an affine-support Gaussian has no ambient precision API")
        return inv(self.operator) if self._form == "covariance" else self.operator

    def _method(self, kind):
        if isinstance(self.method, Mapping):
            return self.method.get(kind, self.method.get(Apply) if kind is Quad else None)
        return self.method if kind in _method_kinds(self.method) else None

    def _configured(self, query, *, key=None):
        if isinstance(query, (tuple, list)):
            return tuple(self._configured(q, key=key) for q in query)
        method = query.method or self._method(type(query))
        if (
            query.method is None
            and method is not None
            and method._solves_system
            and not isinstance(query, Sample)
            and not any(isinstance(node, Inverse) for node in operators_in(query.operator))
        ):
            method = None
        supplied_key = query.key if query.key is not None else key
        if isinstance(method, _STOCHASTIC) and supplied_key is None:
            raise ValueError(f"{type(method).__name__} requires an explicit caller key=")
        if supplied_key is not None:
            arrays = array_leaves(self.operator)
            supplied_key = _key(
                supplied_key, arrays[0] if arrays else self._parameter_result().value
            )
        return replace(query, method=method, key=supplied_key)

    def _compute(self, queries, *, key=None):
        return compute(
            self._configured(queries, key=key),
            rules=self._rules,
            limits=self.limits,
            check=self.check,
            return_result=True,
        )

    def factor(self, *, serve=None, rules: Rules | None = None, limits=None) -> "Gaussian":
        """Retain factors for solves and determinants, or the queries in `serve`.

        Later queries can reuse the saved forms of the operator and of intermediate
        systems, such as the small system in a low-rank update.
        """
        rules = self._rules if rules is None else rules
        limits = self.limits if limits is None else limits
        if self._support is not None:
            if serve is not None:
                raise ValueError("an affine-support Gaussian already stores its covariance factor")
            return _replace(self, limits=limits, _rules=rules)
        operator = self.operator
        if not isinstance(operator, Factored):
            queries = (solve, logdet, sample) if serve is None else serve
            operator = factor(operator, serve=queries, rules=rules, limits=limits)
        return _replace(self, operator=operator, limits=limits, _rules=rules)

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
        return _result(_array(value))

    def _mean_query(self, parameter):
        return solve(self.operator, parameter.value)

    def mean(self, *, return_result: bool = False) -> Any:
        """Return the mean, solving against the precision for a linear term."""
        parameter = self._parameter_result()
        if self._form == "canonical":
            answer = self._compute(self._mean_query(parameter))
            answer = _result(answer.value, answer, parameter)
            return answer if return_result else answer.value
        status = parameter.status
        for operator in operators_in(self.operator):
            if isinstance(operator, Factored):
                status = kernels.maximum(status, operator.status)
        answer = _result(parameter.value, parameter, status=status)
        return answer if return_result else answer.value

    def variance(self, *, key=None, return_result: bool = False) -> Any:
        """Return the marginal variances."""
        model, stored_status = self._checked_prior()
        answer = model._compute(diagonal(model._covariance), key=key)
        finite = kernels.all(kernels.isfinite(answer.value))
        method = self._method(Diag)
        exact = method is None or method.exact
        entries = kernels.real(answer.value)
        valid = entries >= 0 if self._support is not None else entries > 0
        invalid = answer.ok & finite & ~kernels.all(valid) & exact
        status = kernels.where(invalid, int(Status.VIOLATED), int(Status.OK))
        if stored_status is not None:
            status = kernels.maximum(status, stored_status)
        parts = (self._parameter,) if isinstance(self._parameter, Result) else ()
        answer = _result(kernels.real(answer.value), answer, *parts, status=status)
        return answer if return_result else answer.value

    def _density_queries(self, x, parameter, batch):
        determinant = logdet(self.operator)
        if self._form == "canonical":
            return self._mean_query(parameter), apply(self.operator, x), determinant
        centered = x - _shift_columns(parameter.value, x, batch)
        return quad(self._precision, centered), determinant

    def log_prob_queries(self, x, *, event_axis=None, key=None) -> tuple[Query, ...]:
        """Queries for column events; an explicit event axis overrides the default."""
        x, batch = _columns(
            x, self.operator.shape[0], self.event_axis if event_axis is None else event_axis
        )
        return self._configured(self._density_queries(x, self._parameter_result(), batch), key=key)

    def _density_terms(self, x, event_axis=None, *, key=None):
        x, batch = _columns(
            x, self.operator.shape[0], self.event_axis if event_axis is None else event_axis
        )
        parameter = self._parameter_result()
        queries = self._density_queries(x, parameter, batch)
        answers = self._compute(queries, key=key)
        if self._form == "canonical":
            mean, action, determinant = answers
            centered = x - _shift_columns(mean.value, x, batch)
            residual = action.value - _shift_columns(parameter.value, x, batch)
            quadratic = kernels.sum(kernels.conj(centered) * residual, axis=0)
        else:
            quadratic, determinant = answers
            quadratic = quadratic.value
        magnitude = determinant.value if self._form == "covariance" else -determinant.value
        return kernels.real(quadratic), kernels.real(magnitude), (*answers, parameter), batch

    def _complex(self, *values):
        return working_precision(self.operator, self._parameter_result().value, *values).kind == "c"

    def log_prob(self, x, *, event_axis=None, key=None, return_result: bool = False) -> Any:
        """Return each event's real or circularly symmetric complex log density."""
        quadratic, magnitude, parts, batch = self._density_terms(x, event_axis, key=key)
        complex_ = self._complex(x)
        value = -(1 if complex_ else 0.5) * (
            quadratic + magnitude + self.operator.shape[0] * log(pi if complex_ else 2 * pi)
        )
        answer = _density_result(value, parts, batch, 1 if complex_ else 0.5)
        return answer if return_result else answer.value

    def sample(
        self,
        key,
        *,
        count: int | None = None,
        method: Method | None = None,
        return_result: bool = False,
    ) -> Any:
        """Draw (n,), (n, count), (n, D), or (n, D, count), respectively."""
        mean, draw, parts = _sample(self, key, count, method)
        answer = _sample_result(self, mean, draw, parts, count)
        return answer if return_result else answer.value

    def _checked_prior(self):
        if self._support is None:
            operator, status = _checked_stored(self.operator, self._compute)
            if status is not None:
                return _replace(self, operator=operator), status
        return self, None

    def _pushforward_mean(self, operator, offset):
        mean = self.mean(return_result=True)
        mapped = self._compute(apply(operator, mean.value))
        value = (
            mapped.value
            if offset is None
            else mapped.value + _shift_columns(_vector(offset, operator.shape[0]), mapped.value)
        )
        return _result(value, mean, mapped)

    def pushforward(
        self, operator: Operator, offset=None, *, rank: int | None = None
    ) -> "Gaussian":
        """The law of operator x + offset, with a structured covariance.

        For affine-support inputs the image rank defaults to the smaller of
        the prior rank and the output dimension. Pass `rank` for a map that
        reduces this further or to request an affine-support output.
        """
        location = self._pushforward_mean(operator, offset)
        if self._support is not None or rank is not None or operator.shape[0] > operator.shape[1]:
            basis, parts = self._geometry_root(location.value)
            rank = min(operator.shape[0], self.rank) if rank is None else rank
            if rank > self.rank:
                raise ValueError("image rank cannot exceed the prior rank")
            image = operator @ basis
            pinv(image, rank=rank)  # Validate rank even on the zero-column path.
            if rank == 0:
                if self.rank and image.shape[0]:
                    parts += self._check_zero_image(operator, basis, self._compute(matrix(image)))
                image = Zero((operator.shape[0], 0), image.dtype)
            else:
                parts += (self._validate_support(image, rank, location.value),)
            return self._with_support(image, _result(location.value, location, *parts), rank)
        return _replace(
            self,
            operator=_positive_operator(operator @ self._covariance @ operator.H),
            _parameter=location,
            _form="covariance",
        )

    def marginal(self, indices, *, rank: int | None = None) -> "Gaussian":
        """Select coordinates in the supplied order."""
        return self.pushforward(
            _selection(indices, self.operator.shape[0], self._parameter_result().value),
            rank=rank,
        )

    def predict(
        self,
        observation: Operator,
        *,
        noise=None,
        noise_precision=None,
        offset=None,
        rank: int | None = None,
    ) -> "Gaussian":
        """The observation law, optionally including independent additive noise."""
        if noise is None and noise_precision is None:
            return self.pushforward(observation, offset, rank=rank)
        if rank is None:
            location = self._pushforward_mean(observation, offset)
            covariance = observation @ self._covariance @ observation.H
        else:
            prediction = self.pushforward(observation, offset, rank=rank)
            location, covariance = prediction._parameter, prediction.operator
        weight, status = self._noise(observation.shape[0], location.value, noise, noise_precision)
        return _replace(
            self,
            operator=_positive_operator(covariance + inv(weight)),
            _parameter=_result(location.value, location, status=status),
            _form="covariance",
            _support=None,
            _rank=None,
        )

    def cross_covariance(self, left: Operator, right: Operator | None = None) -> Operator:
        """Return left Σ rightᴴ, or left Σ when right is omitted."""
        covariance = left @ self.covariance
        return covariance if right is None else covariance @ right.H

    def whiten(self, x, *, event_axis=None, return_result: bool = False) -> Any:
        """Map observations to unit covariance coordinates."""
        answer = _transform(self, x, event_axis, False)
        return answer if return_result else answer.value

    def unwhiten(self, z, *, event_axis=None, return_result: bool = False) -> Any:
        """Map unit covariance coordinates to observations."""
        answer = _transform(self, z, event_axis, True)
        return answer if return_result else answer.value
