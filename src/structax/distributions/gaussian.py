"""Multivariate Gaussian laws backed by structured operators."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import log, pi
from numbers import Real
from operator import index
from typing import Any, Literal, Self, cast

import numpy as np

from .. import kernels
from .._domain import sample_key, stop_gradient
from ..api import factor
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..api.domain_functions import domain_function, validate_errors
from ..backends import dynamo_compiling, register_kinds, run_domain_fullgraph
from ..fields import PyTreeNode, array_leaves, static
from ..functions.matrix_functions import fractional_matrix_power, sqrtm
from ..limits import Limits, strict_bool
from ..methods import SLQ, Hutchinson, HutchPP, Lanczos, LanczosFunction, Method, XDiag, XTrace
from ..operators import (
    Array,
    Dense,
    Diagonal,
    Factored,
    Inverse,
    Operator,
    dense,
    diag,
    guard_operator,
    identity,
    inv,
    operators_in,
)
from ..operators.positive_scalars import PositiveScalar
from ..properties import assume, positive_definite, positive_semidefinite
from ..queries import (
    Apply,
    DiagonalEntries,
    QuadraticForm,
    Query,
    Sample,
    apply,
    diagonal,
    logdet,
    quadratic_form,
    sample,
    solve,
    sqrt_factor,
    trace,
    working_precision,
)
from ..result import Result, Status
from ..rules import Rules, infer
from . import conditioning, geometry
from ._common import (
    _align_outputs,
    _array,
    _collapsed,
    _columns,
    _connect,
    _density_result,
    _hermitian_storage,
    _method_kinds,
    _place_events,
    _positive_operator,
    _replace,
    _result,
    _sample_axis,
    _shift_columns,
    _validate_method,
    _vector,
    _worst,
)
from ._support import AffineSupport
from .online import OnlineGaussian

_STOCHASTIC = (SLQ, Hutchinson, HutchPP, XTrace, XDiag)


def _checked_stored(operator, evaluate, *, semidefinite=False):
    """Validate stored parameters even when subsequent queries only read some entries."""
    if isinstance(operator, Diagonal):
        values, status = geometry._checked_entries(operator.values, semidefinite=semidefinite)
        return replace(operator, values=values), status
    if not isinstance(operator, Dense) or not operator.shape[0]:
        return operator, None
    operator, status, eye = _hermitian_storage(operator)
    values = operator.matrix
    # Cholesky reads just one triangle. Check storage before asking the planner
    # to verify definiteness at the model's working precision.
    safe = stop_gradient(values)
    if semidefinite:
        # Applying the PSD square root tests its domain, including zero modes.
        zero = kernels.zeros((values.shape[0],), dtype=values.dtype, like=values)
        query = apply(sqrtm(dense(safe, positive_semidefinite)), zero)
    else:
        query = sqrt_factor(dense(safe, positive_definite))
    status = kernels.maximum(status, evaluate(query).status)
    return replace(operator, matrix=kernels.where(status == int(Status.OK), values, eye)), status


@dataclass(frozen=True, eq=False, init=False)
class Gaussian(PyTreeNode):
    """A Gaussian with positive definite covariance or an explicit affine support.

    `from_covariance` and `from_precision` promise positive definiteness.
    `from_low_rank` gives a covariance factor B and its exact rank r. The law then
    lives on the affine support μ + range(B), and needs O(n r) storage.
    Events occupy axis 0 by default. Use `event_axis=-1` for row-oriented inputs.
    Samples hold their events on the same axis, so `log_prob(sample(...))` reads
    each draw as one event.

    Examples:
        >>> from structax.distributions import Gaussian
        >>> cov = stx.diag(np.array([1.0, 4.0]), stx.positive_definite)
        >>> model = Gaussian.from_covariance(cov, mean=np.zeros(2))
        >>> print(f"{float(model.log_prob(np.zeros(2))):.4f}")
        -2.5310

        Three events of dimension two, held in the columns:

        >>> print(model.log_prob.results(np.zeros((2, 3))))
        Result(value=(3,) float32, status=(3,) (worst OK))
    """

    # A model encapsulates its checked parameters across transformations.
    _result_tree_leaf = True
    # Parameter validation can require a numerical query, even inside a checked carry.
    _unevaluated_checks = True

    operator: Operator
    _parameter: Any = field(init=False, default=None)
    _form: Literal["covariance", "precision", "canonical"] = static(
        init=False, default="covariance"
    )
    limits: Limits = static(default=Limits())
    _rules: Rules = static(init=False, default=default_rules)
    errors: Literal["nan", "raise", "warn"] = static(default="nan", kw_only=True)
    verify_residuals: bool = static(default=True)
    method: Method | Mapping[type[Query], Method] | None = None
    event_axis: int = static(default=0)
    _support: AffineSupport | None = None

    def __init__(self):
        raise TypeError(
            "construct a Gaussian with from_covariance(), from_precision(), or from_low_rank()"
        )

    def __repr__(self):
        return (
            f"Gaussian({self._form}={self.operator!r}, "
            f"event_axis={self.event_axis}, errors={self.errors!r})"
        )

    @classmethod
    def _create(
        cls,
        operator,
        parameter,
        form,
        limits,
        *,
        rules: Rules | None = None,
        errors: Literal["nan", "raise", "warn"] = "nan",
        verify_residuals: bool = True,
        method=None,
        event_axis: int = 0,
    ):
        validate_errors(errors)
        _validate_method(method)
        result = object.__new__(cls)
        for name, value in {
            "operator": operator,
            "_parameter": parameter,
            "_form": form,
            "limits": limits,
            "_rules": default_rules if rules is None else rules,
            "errors": errors,
            "verify_residuals": verify_residuals,
            "method": method,
            "event_axis": index(event_axis),
            "_support": None,
        }.items():
            object.__setattr__(result, name, value)
        return result

    @staticmethod
    def _from_covariance_impl(
        cls,
        covariance: Operator,
        *,
        mean=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "Gaussian":
        verify_residuals = strict_bool(verify_residuals)
        limits = Limits() if limits is None else limits
        covariance = _positive_operator(covariance)
        parameter = None if mean is None else _vector(mean, covariance.shape[0])
        return cls._create(
            covariance,
            parameter,
            "covariance",
            limits,
            errors=errors,
            verify_residuals=verify_residuals,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    @classmethod
    def from_covariance(
        cls,
        covariance: Operator,
        *,
        mean=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "Gaussian":
        """Construct from a covariance; the mean defaults to zero."""
        if dynamo_compiling():
            return run_domain_fullgraph(
                cls._from_covariance_impl,
                (cls, covariance),
                {
                    "mean": mean,
                    "method": method,
                    "event_axis": event_axis,
                    "rules": rules,
                    "limits": limits,
                    "verify_residuals": verify_residuals,
                    "errors": errors,
                },
            )
        return cls._from_covariance_impl(
            cls,
            covariance,
            mean=mean,
            method=method,
            event_axis=event_axis,
            rules=rules,
            limits=limits,
            verify_residuals=verify_residuals,
            errors=errors,
        )

    @staticmethod
    def _from_precision_impl(
        cls,
        precision: Operator,
        *,
        linear=None,
        mean=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "Gaussian":
        verify_residuals = strict_bool(verify_residuals)
        if linear is not None and mean is not None:
            raise ValueError("pass at most one of linear and mean")
        limits = Limits() if limits is None else limits
        precision = _positive_operator(precision)
        parameter = mean if linear is None else linear
        if parameter is not None:
            parameter = _vector(parameter, precision.shape[0])
        return cls._create(
            precision,
            parameter,
            "precision" if linear is None else "canonical",
            limits,
            errors=errors,
            verify_residuals=verify_residuals,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    @classmethod
    def from_precision(
        cls,
        precision: Operator,
        *,
        linear=None,
        mean=None,
        method=None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "Gaussian":
        """Construct from a precision and either a linear term or a mean."""
        if dynamo_compiling():
            return run_domain_fullgraph(
                cls._from_precision_impl,
                (cls, precision),
                {
                    "linear": linear,
                    "mean": mean,
                    "method": method,
                    "event_axis": event_axis,
                    "rules": rules,
                    "limits": limits,
                    "verify_residuals": verify_residuals,
                    "errors": errors,
                },
            )
        return cls._from_precision_impl(
            cls,
            precision,
            linear=linear,
            mean=mean,
            method=method,
            event_axis=event_axis,
            rules=rules,
            limits=limits,
            verify_residuals=verify_residuals,
            errors=errors,
        )

    @classmethod
    def from_low_rank(
        cls,
        factor,
        *,
        mean=None,
        rank: int | None = None,
        event_axis: int = 0,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> "Gaussian":
        """The law of μ + B z for a standard normal z, which may be singular.

        Its covariance B Bᴴ is never formed or regularized. `log_prob` is the density
        on the affine support μ + range(B), and is `VIOLATED` at an event outside it.

        Args:
            factor (array or Operator): The n × k factor B. Its columns may be
                redundant. An empty factor gives a point mass.
            mean (array or None): The mean μ, of length n. Defaults to zero.
            rank: The exact rank of B. Defaults to min(n, k). A factor of any other
                numerical rank is `VIOLATED`, or `UNRESOLVED` when rounding hides it.
            limits: Resource limits for the plans of this law.
            errors (str): ``"nan"``, ``"raise"`` or ``"warn"``.
            verify_residuals (bool): Whether to measure residuals.
            event_axis: The axis that holds each event.
            rules (Rules or None): A rule library. Defaults to the built-in one.

        Returns:
            The `Gaussian`.

        Examples:
            >>> from structax.distributions import Gaussian
            >>> law = Gaussian.from_low_rank(np.array([[3.0], [4.0]]))
            >>> print(f"{float(law.log_prob(np.array([3.0, 4.0]))):.4f}")
            -3.0284
            >>> print(law.log_prob.results(np.array([4.0, -3.0])).status_name)
            VIOLATED
        """
        verify_residuals = strict_bool(verify_residuals)
        basis = factor if isinstance(factor, Operator) else dense(_array(factor))
        limits = Limits() if limits is None else limits
        support = AffineSupport(basis, min(basis.shape) if rank is None else rank)
        model = cls._create(
            support.covariance,
            None if mean is None else _vector(mean, basis.shape[0]),
            "covariance",
            limits,
            errors=errors,
            verify_residuals=verify_residuals,
            event_axis=event_axis,
            rules=rules,
        )
        location = model._parameter_result()
        validation = model._compute(support.rank_query(location.value))
        return model._with_support(support, _result(location.value, location, validation))

    @property
    def rank(self) -> int:
        """Covariance rank, fixed across transformed evaluations."""
        return self.operator.shape[0] if self._support is None else self._support.rank

    @property
    def support_factor(self) -> Operator | None:
        """The explicit affine-support factor, when the law was built in that form."""
        return None if self._support is None else self._support.factor

    @property
    def covariance(self) -> Operator:
        """The covariance operator, carrying affine-support failures into queries."""
        cov = self._covariance
        if self._support is None:
            return cov
        return guard_operator(
            cov, _worst(self.mean.results().status), origin="Gaussian affine support"
        )

    def _with_support(self, support, location):
        return _replace(
            self,
            operator=support.covariance,
            _parameter=location,
            _form="covariance",
            _support=support,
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
            return self.method.get(kind, self.method.get(Apply) if kind is QuadraticForm else None)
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
            supplied_key = sample_key(
                supplied_key, arrays[0] if arrays else self._parameter_result().value
            )
        return replace(query, method=method, key=supplied_key)

    def _compute(self, queries, *, key=None):
        return execute_results(
            self._configured(queries, key=key),
            rules=self._rules,
            limits=self.limits,
            verify_residuals=self.verify_residuals,
        )

    def factor(
        self, *, for_queries=None, rules: Rules | None = None, limits: Limits | None = None
    ) -> "Gaussian":
        """Retain factors for solves and determinants, or the queries in `for_queries`.

        Later queries can reuse the saved forms of the operator and of intermediate
        systems, such as the small system in a low-rank update.
        """
        rules = self._rules if rules is None else rules
        limits = self.limits if limits is None else limits
        if self._support is not None:
            if for_queries is not None:
                raise ValueError("an affine-support Gaussian already stores its covariance factor")
            return _replace(self, limits=limits, _rules=rules)
        operator = self.operator
        if not isinstance(operator, Factored):
            queries = (solve, logdet, sample) if for_queries is None else for_queries
            operator = factor(operator, for_queries=queries, rules=rules, limits=limits)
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

    @domain_function
    def mean(self) -> Result[Any]:
        """Return the mean, solving against the precision for a linear term."""
        parameter = self._parameter_result()
        if self._form == "canonical":
            answer = self._compute(self._mean_query(parameter))
            return self._connected(_result(answer.value, answer, parameter))
        status = parameter.status
        for operator in operators_in(self.operator):
            for code in operator.stored_statuses:
                status = kernels.maximum(status, _worst(code))
        return self._connected(
            _result(
                parameter.value,
                parameter,
                status=status,
                nan_derivatives=self._support is not None,
            )
        )

    def _connected(self, answer: Result, *inputs) -> Result:
        """Connect an answer that a stored status fails to every array of the law.

        A plan masks the answer of a failed operator after computing it, which leaves a
        zero derivative that reads as a stationary point. The connection gives the answer
        NaN derivatives instead, also with respect to `inputs` such as the events of a
        density. A stored status fails every channel together, as does a parameter status
        shared by all channels. A dense precision state keeps its status only there.
        """
        if self._support is not None:
            return answer
        codes = [
            _worst(code) for part in operators_in(self.operator) for code in part.stored_statuses
        ]
        if isinstance(self._parameter, Result) and not getattr(self._parameter.status, "shape", ()):
            codes.append(self._parameter.status)
        if not codes:
            return answer
        status = codes[0]
        for code in codes[1:]:
            status = kernels.maximum(status, code)
        ok = status == int(Status.OK)
        value = _connect(answer.value, ok, self.operator, self._parameter, inputs)
        return replace(answer, value=value, _masked=True)

    @domain_function
    def variance(self, *, key=None) -> Result[Any]:
        """Return the marginal variances."""
        model, stored_status = self._checked_prior()
        answer = model._compute(diagonal(model._covariance), key=key)
        finite = kernels.all(kernels.isfinite(answer.value))
        method = self._method(DiagonalEntries)
        exact = method is None or method.exact
        entries = kernels.real(answer.value)
        valid = entries >= 0 if self._support is not None else entries > 0
        invalid = answer.ok & finite & ~kernels.all(valid) & exact
        status = kernels.where(invalid, int(Status.VIOLATED), int(Status.OK))
        if stored_status is not None:
            status = kernels.maximum(status, stored_status)
        # The covariance belongs to all channels of the mean. A status for each channel must
        # not be read as one for each coordinate, even when there are equally many.
        parts = (_collapsed(self._parameter),) if isinstance(self._parameter, Result) else ()
        return self._connected(
            _result(
                kernels.real(answer.value),
                answer,
                *parts,
                status=status,
                nan_derivatives=self._support is not None,
            )
        )

    @domain_function
    def expected_quadratic_form(
        self,
        quadratic: Operator,
        *,
        linear: Operator | None = None,
        offset: Array | None = None,
        key: int | Array | None = None,
        method: Method | None = None,
    ) -> Result[Any]:
        """E[(A x − b)ᴴ Q (A x − b)] for x from this law, in one shared query bundle.

        The expectation is (A μ − b)ᴴ Q (A μ − b) + tr(Q A Σ Aᴴ). Multiple mean
        columns return one expectation per column. Complex values use conjugate
        inner products.

        Args:
            quadratic: The m × m operator Q.
            linear: The m × n operator A. Defaults to the identity.
            offset: The vector b, of length m. Defaults to zero.
            key: A random key, for a stochastic trace `method`.
            method: A `stx.methods.Method` for the trace term, such as `stx.methods.Hutchinson()`.
                By default the trace is exact.

        Returns:
            The expectation, or its checked `Result` with `.results(...)`.
        """
        if not isinstance(quadratic, Operator):
            raise TypeError("quadratic must be an operator")
        n = self.operator.shape[0]
        linear = identity(n, dtype=self.operator.dtype) if linear is None else linear
        if not isinstance(linear, Operator):
            raise TypeError("linear must be an operator")
        m = linear.shape[0]
        if linear.shape[1] != n or quadratic.shape != (m, m):
            raise ValueError("quadratic and linear shapes must match the Gaussian event size")
        parameter = self._parameter_result()
        location = linear @ self._covariance if self._form == "canonical" else linear
        spread = quadratic @ linear @ self._covariance @ linear.H
        if self._support is not None:
            image = linear @ self._support.factor
            spread = image.H @ quadratic @ image
        queries: tuple[Query, ...] = (
            apply(location, parameter.value),
            apply(quadratic @ location, parameter.value),
            trace(spread, key=key, method=method),
        )
        offset_result = None
        if offset is not None:
            offset = _vector(offset, m)
            offset_result = offset if isinstance(offset, Result) else _result(offset)
            queries += (apply(quadratic, offset_result.value),)
        if self._form == "canonical":
            # A root solve retains its original-coefficient residual diagnostics;
            # its factorization is shared with the projected actions and trace.
            queries += (self._mean_query(parameter),)
        answers = self._compute(queries)
        projected, weighted, spread = answers[:3]
        centered, image = projected.value, weighted.value
        parts = (*answers, parameter)
        if offset_result is not None:
            centered, shift = _align_outputs(centered, offset_result.value)
            image, weighted_shift = _align_outputs(image, answers[3].value)
            centered, image = centered - shift, image - weighted_shift
            parts += (offset_result,)
        value = kernels.sum(kernels.conj(centered) * image, axis=0) + spread.value
        return _result(value, *parts)

    def _density_queries(self, x, parameter, batch):
        if self._support is not None:
            return self._support.density_queries(x - _shift_columns(parameter.value, x, batch))
        determinant = logdet(self.operator)
        if self._form == "canonical":
            return self._mean_query(parameter), apply(self.operator, x), determinant
        centered = x - _shift_columns(parameter.value, x, batch)
        return quadratic_form(self._precision, centered), determinant

    def log_prob_terms(self, x, *, event_axis: int | None = None, key=None) -> tuple[Query, ...]:
        """The queries of `log_prob`, for column events, to plan with others.

        They are a quadratic form and a log determinant. On an affine support B they
        are B⁺ c, the part of c outside range(B), and log pdet(B Bᴴ), where c is the
        event less the mean. An explicit event axis overrides the default.
        """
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
        if self._support is not None:
            coordinates, outside = answers[:2]
            determinant = self._support.log_volume(answers)
            location = _shift_columns(parameter.value, x, batch)
            displacement = x - location
            member = self._support.membership(
                answers, displacement, x, location, origin="affine support membership"
            )
            quadratic = self._support.squared_distance(answers, displacement)
            answers = coordinates, outside, member, determinant
        elif self._form == "canonical":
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

    @domain_function
    def log_prob(
        self, x: Array, *, event_axis: int | None = None, key: int | Array | None = None
    ) -> Result[Any]:
        """The log density of each event: real, or circularly symmetric complex.

        On an affine support of rank r the density is taken with respect to Lebesgue
        measure on the support:
        −½ (‖B⁺ (x − μ)‖² + log pdet(B Bᴴ) + r log 2π). An event outside the support
        has density zero. Its value and its derivatives are NaN with status
        `VIOLATED`, or `UNRESOLVED` when rounding leaves the membership undecided.
        Rounding is measured against x − μ, so center events that lie far from zero
        compared with their spread before they are stored.

        Args:
            x: Events of length n on `event_axis`, with any other axes as batch
                axes, such as ``(n,)``, ``(n, k)`` or, with ``event_axis=-1``,
                ``(k, n)``.
            event_axis: The axis that holds each event. Defaults to the
                distribution's own `event_axis`, which is 0 unless set.
            key: A random key, for a plan that estimates a log determinant.

        Returns:
            One log density per event, with the event axis removed. Call
            `log_prob.results(...)` to keep the status.
        """
        quadratic, magnitude, parts, batch = self._density_terms(x, event_axis, key=key)
        complex_ = self._complex(x)
        value = -(1 if complex_ else 0.5) * (
            quadratic + magnitude + self.rank * log(pi if complex_ else 2 * pi)
        )
        scale = 1 if complex_ else 0.5
        return self._connected(
            _density_result(value, parts, batch, scale, nan_derivatives=self._support is not None),
            x,
        )

    @domain_function
    def sample(
        self, key: int | Array, *, num_samples: int | None = None, method: Method | None = None
    ) -> Result[Any]:
        """Draws μ + S z, with S the covariance root the plan chose.

        The draws hold their events on the distribution's `event_axis`, so
        `log_prob` reads them back as events. With the default ``event_axis=0``, a
        mean of shape ``(n,)`` gives one draw of shape ``(n,)`` or `num_samples`
        draws of shape ``(n, num_samples)``; a mean of shape ``(n, D)`` gives
        ``(n, D)`` or ``(n, D, num_samples)``. With ``event_axis=-1`` the n
        coordinates come last: ``(num_samples, n)``, ``(D, n)`` or
        ``(D, num_samples, n)``. The same key gives the same draws.

        Args:
            key: A random key.
            num_samples: The number of independent draws. By default, one draw
                without a sample axis.
            method: A `stx.methods.Method` for the covariance root, such as
                `stx.methods.QRCholesky()`.

        Returns:
            The draws.
        """
        mean, draw, parts = self._sample(key, num_samples, method)
        return self._connected(self._sample_result(mean, draw, parts, num_samples))

    def _checked_prior(self):
        if self._support is None:
            operator, status = _checked_stored(self.operator, self._compute)
            if status is not None:
                return _replace(self, operator=operator), status
        return self, None

    def _noise(self, rows, like, noise, noise_precision):
        if (noise is None) == (noise_precision is None):
            raise ValueError("pass exactly one of noise and noise_precision")
        value = noise if noise is not None else noise_precision
        if isinstance(value, Operator):
            if value.shape != (rows, rows):
                raise ValueError(f"noise must have shape ({rows}, {rows}), got {value.shape}")
            value, status = _checked_stored(value, self._compute, semidefinite=noise is None)
            if noise is not None:
                return inv(_positive_operator(value)), status
            if status is None and positive_semidefinite not in infer(value, self._rules):
                raise ValueError("noise_precision must have declared positive semidefiniteness")
            if isinstance(value, Factored):
                status = value.status
            return assume(value, positive_semidefinite), status
        strict = noise is not None or isinstance(value, PositiveScalar)
        if isinstance(value, PositiveScalar):
            value = value.value
        if isinstance(value, Real) and not hasattr(value, "dtype"):
            if not (np.isfinite(value) and (value > 0 if strict else value >= 0)):
                if strict:
                    raise ValueError("noise must be positive and finite")
                raise ValueError("noise_precision must be nonnegative and finite")
        if getattr(value, "shape", ()) != ():
            raise ValueError("noise must be an operator or a scalar")
        value = value * kernels.ones((), dtype=working_precision(self.operator, like), like=like)
        value, status = geometry._checked_entries(value, semidefinite=not strict)
        weight = 1 / value if noise is not None else value
        promise = positive_definite if strict else positive_semidefinite
        return diag(weight * kernels.ones((rows,), dtype=value.dtype, like=like), promise), status

    def online(
        self, *, observation_like: Operator | None = None, max_observations: int | None = None
    ) -> OnlineGaussian:
        """Start a fixed-shape stream of noisy observations from this full-rank law.

        The default state stores a dense square root of the covariance. Pass a
        representative selection or local observation to preserve a diagonal
        prior or banded precision. Only its structure is inspected.

        Set `max_observations` to a positive integer to retain that many rows
        in reusable slots. This keeps the prior operator and uses Woodbury
        conditioning. The slot layout takes precedence over `observation_like`.
        """
        if max_observations is not None and (
            isinstance(max_observations, bool)
            or not isinstance(max_observations, int)
            or max_observations < 1
        ):
            raise ValueError("max_observations must be a positive integer")
        return OnlineGaussian._from_prior(self, observation_like, max_observations)

    def _lanczos_method(self, policy):
        if isinstance(policy, LanczosFunction):
            return policy
        return LanczosFunction(
            num_steps=policy.num_steps or min(30, self.operator.shape[0]), rtol=policy.rtol
        )

    def _sample(self, key, num_samples, method):
        parameter = self._parameter_result()
        # Refuse an event axis the draws cannot hold before any numerical work.
        _sample_axis(parameter.value.ndim + (num_samples is not None), self.event_axis)
        key = sample_key(key, parameter.value)
        channels = parameter.value.shape[1] if parameter.value.ndim == 2 else None
        draws = (
            num_samples
            if channels is None
            else channels * (1 if num_samples is None else num_samples)
        )
        if self._support is not None:
            if method is not None:
                raise ValueError("affine-support sampling uses the covariance factor directly")
            if num_samples is not None and num_samples < 0:
                raise ValueError("num_samples must be nonnegative")
            width = self._support.factor.shape[1]
            shape = (width,) if draws is None else (width, draws)
            noise = kernels.normal(
                key, shape=shape, dtype=working_precision(self.operator, parameter.value)
            )
            draw = self._compute(apply(self._support.factor, noise))
            return parameter.value, draw, (parameter,)
        covariance = self._covariance
        # A complex mean on a real covariance still denotes a circular complex law.
        extra_complex = self._complex() and working_precision(covariance).kind != "c"
        if extra_complex:
            key, second = kernels.split_key(key, count=2)
        policy = method or self._method(Sample)
        if isinstance(policy, (Lanczos, LanczosFunction)):
            if num_samples is not None and num_samples < 0:
                raise ValueError("num_samples must be nonnegative")
            action_method = self._lanczos_method(policy)
            shape = (self.operator.shape[0],) if draws is None else (self.operator.shape[0], draws)
            noise = kernels.normal(
                key, shape=shape, dtype=working_precision(self.operator, parameter.value)
            )
            transform = fractional_matrix_power(
                self.operator, 0.5 if self._form == "covariance" else -0.5
            )
            draw = self._compute(apply(transform, noise, method=action_method))
            mean = self.mean.results()
            return mean.value, draw, (mean, parameter)
        query = sample(covariance, key, num_samples=draws, method=method)
        if self._form == "canonical":
            mean, draw = self._compute((self._mean_query(parameter), query))
            parts = (mean, parameter)
        else:
            mean, draw, parts = parameter, self._compute(query), (parameter,)
        if extra_complex:
            imaginary = self._compute(sample(covariance, second, num_samples=draws, method=method))
            draw = _result((draw.value + 1j * imaginary.value) / 2**0.5, draw, imaginary)
        return mean.value, draw, parts

    def _sample_result(self, mean, draw, parts, num_samples, status=None):
        batch = (mean.shape[1],) if mean.ndim == 2 else ()
        if num_samples is not None:
            batch += (num_samples,)
        value = kernels.reshape(draw.value, shape=(self.operator.shape[0], *batch))
        shifted = mean if num_samples is None else mean[..., None]
        # Collapse per-column status before restoring the output layout.
        collapsed = tuple(
            replace(part, status=_worst(part.status), status_axes=()) for part in (draw, *parts)
        )
        answer = _result(draw.value, *collapsed, status=status)
        final = _result(shifted + value, status=kernels.max(answer.status))
        placed = _place_events(final.value, self.event_axis)
        # The value is already masked. Masking it again with a where would zero its derivative.
        return Result(placed, final.status, answer.diagnostics, _masked=True)

    def condition(
        self,
        observation: Operator,
        y: Array,
        *,
        noise: Operator | float | Array | None = None,
        noise_precision: Operator | float | Array | None = None,
        rank: int | None = None,
    ) -> Self:
        """Condition on a linear observation y = H x + ε.

        With noise, the posterior keeps the rank and the support of the prior.
        With neither `noise` nor `noise_precision`, the observation is exact: the
        posterior lies on the affine support H x = y. That path forms the
        rectangular observation design within the model's limits and checks
        consistency for each observation column.

        Args:
            observation: The m × n operator H.
            y: The observation, of length m.
            noise: The covariance of ε, a positive definite operator or a positive
                scalar. Exclusive with `noise_precision`. With neither, the
                observation is exact.
            noise_precision: The precision of ε, a nonnegative scalar or positive
                semidefinite operator. A zero eigenvalue ignores that direction of y.
            rank: For exact conditioning, the rank of H on the prior support.
                Defaults to the smaller dimension; supply the exact rank for
                redundant observations.

        Returns:
            The posterior `Gaussian`.

        Raises:
            ValueError: If shapes disagree, or `rank` is given with noise.
        """
        return run_domain_fullgraph(
            conditioning.condition,
            (self, observation, y),
            {"noise": noise, "noise_precision": noise_precision, "rank": rank},
        )

    def pushforward(
        self, operator: Operator, offset=None, *, rank: int | None = None
    ) -> "Gaussian":
        """The law of operator x + offset, with a structured covariance.

        For affine-support inputs the image rank defaults to the smaller of
        the prior rank and the output dimension. Pass `rank` for a map that
        reduces this further or to request an affine-support output.
        """
        return conditioning.pushforward(self, operator, offset, rank=rank)

    def marginal(self, indices, *, rank: int | None = None) -> "Gaussian":
        """Select coordinates in the supplied order."""
        return conditioning.marginal(self, indices, rank=rank)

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
        return run_domain_fullgraph(
            conditioning.predict,
            (self, observation),
            {"noise": noise, "noise_precision": noise_precision, "offset": offset, "rank": rank},
        )

    def cross_covariance(self, left: Operator, right: Operator | None = None) -> Operator:
        """Return left Σ rightᴴ, or left Σ when right is omitted."""
        return conditioning.cross_covariance(self, left, right)

    @domain_function
    def density_product(self, other: Self, *, key=None) -> Result[tuple[Self, Any]]:
        """Fuse two densities and return their log normalization constant."""
        return cast(Result[tuple[Self, Any]], conditioning.density_product(self, other, key=key))

    @domain_function
    def whiten(self, x, *, event_axis: int | None = None) -> Result[Any]:
        """Map observations to unit covariance coordinates."""
        return geometry.whiten(self, x, event_axis=event_axis)

    @domain_function
    def unwhiten(self, z, *, event_axis: int | None = None) -> Result[Any]:
        """Map unit covariance coordinates to observations."""
        return geometry.unwhiten(self, z, event_axis=event_axis)

    @domain_function
    def kl_divergence(self, other: Self, *, key=None) -> Result[Any]:
        """KL(self || other), per channel for multi-output means."""
        return geometry.kl_divergence(self, other, key=key)

    @domain_function
    def renyi_divergence(self, other: Self, alpha: float) -> Result[Any]:
        """Rényi divergence D_alpha(self || other), per output channel.

        The order is a finite positive real scalar fixed during tracing. Order
        one gives KL. Both laws must have positive definite covariance and
        matching event dimensions and fields. Affine-support laws are refused.
        A failed integrability check returns a non-OK status and NaN.
        """
        return geometry.renyi_divergence(self, other, alpha)

    @domain_function
    def wasserstein2_squared(self, other: Self) -> Result[Any]:
        """The squared 2-Wasserstein (Bures–Wasserstein) distance to another Gaussian.

        For real laws N(μ₁, Σ₁) and N(μ₂, Σ₂) this is
        ‖μ₁ − μ₂‖² + tr Σ₁ + tr Σ₂ − 2 tr (Σ₁^½ Σ₂ Σ₁^½)^½. The covariance term is
        computed as the squared residual of square-root factors aligned by
        orthogonal Procrustes, which avoids the nested square root.

        Args:
            other: A real, positive definite `Gaussian` with the same event size.

        Returns:
            One distance per mean column, or its checked `Result` with `.results(...)`.

        Raises:
            ValueError: If either law is complex or has an affine support, or the
                event sizes differ.
        """
        return geometry.wasserstein2_squared(self, other)


register_kinds(Gaussian)
