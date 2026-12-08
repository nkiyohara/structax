"""Multivariate distributions built from Structax operators."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field, fields, replace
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
from .methods import SLQ, Hutchinson, HutchPP, Lanczos, LanczosFunction, Method, XDiag, XTrace
from .operators import (
    Diagonal,
    Factored,
    Inverse,
    Operator,
    block,
    dense,
    diag,
    identity,
    inv,
    operators_in,
    power,
    select,
    sqrt,
)
from .operators.positive import PositiveScalar, positive
from .properties import assume, positive_definite, positive_semidefinite
from .queries import (
    Apply,
    Diag,
    LogDet,
    Quad,
    Query,
    Sample,
    Trace,
    apply,
    diagonal,
    logdet,
    matrix,
    quad,
    root,
    sample,
    solve,
    trace,
    working_precision,
)
from .rules import Rules, default_rules, infer, shapes

__all__ = ["Gaussian", "StudentT"]

_EMPTY_DIAGNOSTICS = Diagnostics(float("nan"), float("nan"), float("nan"))


_STOCHASTIC = (SLQ, Hutchinson, HutchPP, XTrace, XDiag)


def _method_kinds(method):
    if method is None:
        return ()
    if not isinstance(method, Method):
        raise TypeError("distribution method must be a supported Method or a query-type mapping")
    if method._solves_system:
        return (Apply, Quad, Sample)
    if isinstance(method, SLQ):
        return (LogDet,)
    if isinstance(method, XDiag):
        return (Diag,)
    if isinstance(method, Hutchinson):
        return (Trace, Diag)
    if isinstance(method, (HutchPP, XTrace)):
        return (Trace,)
    if isinstance(method, (Lanczos, LanczosFunction)):
        return (Sample,)
    raise ValueError(f"unsupported distribution method {type(method).__name__}")


def _validate_method(method):
    if isinstance(method, Mapping):
        for kind, policy in method.items():
            if policy is None:
                if kind not in (Apply, Quad, Sample, LogDet, Diag, Trace):
                    raise ValueError(f"unsupported distribution query type {kind!r}")
            elif kind not in _method_kinds(policy):
                raise ValueError(
                    f"{type(policy).__name__} does not support distribution query {kind!r}"
                )
    else:
        _method_kinds(method)


def _replace(model, **changes):
    result = copy(model)
    for name, value in changes.items():
        object.__setattr__(result, name, value)
    return result


def _unmeasured(value):
    return value is None or type(value) is float and isnan(value)


def _density_result(value, parts, batch, scale, *, status=None):
    answer = _result(value, *parts, batch=batch, status=status)
    # The determinant is the last numerical query, followed by the parameter.
    determinant = parts[-2].diagnostics.standard_error
    others = (*parts[:-2], parts[-1])
    error = (
        None
        if any(not _unmeasured(p.diagnostics.standard_error) for p in others)
        else (determinant if _unmeasured(determinant) else abs(scale) * determinant)
    )
    return replace(answer, diagnostics=replace(answer.diagnostics, standard_error=error))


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
    if positive_definite in infer(operator, default_rules):
        return operator
    return assume(operator, positive_definite)


def _array(value):
    dtype = canonical_dtype(value)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iufc":
        raise TypeError("distributions require numeric arrays")
    return kernels.astype(value, dtype=working_dtype(dtype)) if dtype.kind in "iu" else value


def _vector(value, size):
    if isinstance(value, Result):
        _vector(value.value, size)
        return value
    shape = getattr(value, "shape", ())
    if len(shape) not in (1, 2) or shape[0] != size:
        raise ValueError(f"expected a vector of shape ({size},) or ({size}, D), got {shape}")
    return _array(value)


def _event_axis(x, size, event_axis):
    if not x.ndim:
        raise ValueError(f"expected observations with event size {size}, got {x.shape}")
    if event_axis is None:
        event_axis = 0 if x.shape[0] == size else x.ndim - 1
    if not -x.ndim <= event_axis < x.ndim or x.shape[event_axis] != size:
        raise ValueError(f"expected observations with event size {size}, got {x.shape}")
    return event_axis % x.ndim


def _columns(x, size, event_axis=None):
    """Move the selected event axis first and flatten the remaining batch axes."""
    x = _array(x)
    axis = _event_axis(x, size, event_axis)
    x = kernels.moveaxis(x, source=axis, destination=0)
    batch = x.shape[1:]
    return kernels.reshape(x, shape=(size, prod(batch))) if batch else x, batch


def _shift_columns(vector, x, batch=None):
    if vector.ndim == 1:
        return vector if x.ndim == 1 else vector[:, None]
    if x.ndim == 1:
        raise ValueError("multi-output observations must include the channel axis")
    if batch is None or len(batch) <= 1:
        if x.shape[1] != vector.shape[1]:
            raise ValueError("the first batch axis must match the number of channels")
        return vector
    if batch[0] != vector.shape[1]:
        raise ValueError("the first batch axis must match the number of channels")
    expanded = kernels.reshape(vector, shape=(*vector.shape, *((1,) * (len(batch) - 1))))
    return kernels.reshape(
        expanded + kernels.zeros((1, *batch), dtype=vector.dtype, like=vector), shape=x.shape
    )


def _align_outputs(left, right):
    """Broadcast a shared vector across a second argument's output channels."""
    if left.ndim == 1 and right.ndim == 2:
        left = left[:, None]
    if right.ndim == 1 and left.ndim == 2:
        right = right[:, None]
    return left, right


def _key(key, like):
    """Normalize native generators to the scalar keys consumed by core sampling."""
    backend = backend_of(like).name
    if backend == "numpy":
        if isinstance(key, np.random.Generator):
            key = key.integers(0, 2**63 - 1)
        return np.asarray(key, dtype=np.int64)
    if backend == "torch":
        import torch

        if isinstance(key, torch.Generator):
            return torch.randint(2**63 - 1, (), generator=key, device=like.device)
        return torch.as_tensor(key, dtype=torch.int64, device=like.device)
    return jax.random.key(key) if isinstance(key, int) else key


def _noise_root(weight):
    """A zero-safe diagonal noise root, retaining the positivity check."""
    if not isinstance(weight, Diagonal):
        return sqrt(weight), None
    values = weight.oriented(weight.values)
    real = kernels.real(values)
    valid = kernels.all(kernels.isfinite(values) & (real >= 0) & (kernels.imag(values) == 0))
    status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
    nonzero = real > 0
    roots = kernels.where(nonzero, kernels.sqrt(kernels.where(nonzero, real, 1)), 0)
    roots = kernels.where(valid, roots, float("nan"))
    return diag(roots, positive_semidefinite), status


def _selection(indices, n, like):
    if backend_of(like).name == "torch":
        import torch

        if isinstance(indices, slice):
            indices = range(*indices.indices(n))
        if isinstance(indices, range):
            indices = list(indices)
        indices = torch.as_tensor(indices, dtype=torch.int64, device=like.device)
    return select(indices, n, distinct=True)


def _restore_batch(value, shape):
    if getattr(value, "ndim", 0) and value.shape != shape:
        if prod(value.shape) != prod(shape):
            return kernels.max(value)
        return kernels.reshape(value, shape=shape)
    return value


def _merge_measurements(a, b):
    if _unmeasured(a):
        return b
    if _unmeasured(b):
        return a
    if getattr(a, "shape", ()) and getattr(b, "shape", ()) and a.shape != b.shape:
        a, b = kernels.max(a), kernels.max(b)
    return kernels.where(
        kernels.ne(a, a), b, kernels.where(kernels.ne(b, b), a, kernels.maximum(a, b))
    )


def _result(value, *parts, status=None, batch=None):
    """Keep the worst status and the largest available diagnostic in each field."""
    if status is None:
        status = kernels.zeros((), dtype=np.int32, like=value)
    diagnostics = _EMPTY_DIAGNOSTICS
    origins = []
    uncertain = 0
    for part in parts:
        if part.diagnostics.origin and part.diagnostics.origin not in origins:
            origins.append(part.diagnostics.origin)
        uncertain += not _unmeasured(part.diagnostics.standard_error)
        part_status = part.status
        if getattr(part_status, "shape", ()) not in ((), value.shape, value.shape[1:]):
            part_status = kernels.max(part_status)
        if status.shape and part_status.shape and status.shape != part_status.shape:
            status = kernels.max(status)
            part_status = kernels.max(part_status)
        status = kernels.maximum(status, part_status)
        diagnostics = Diagnostics(
            *(
                _merge_measurements(
                    getattr(diagnostics, field.name), getattr(part.diagnostics, field.name)
                )
                for field in fields(Diagnostics)
                if not field.metadata.get("static")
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
                if not field.metadata.get("static")
            )
        )
    diagnostics = replace(diagnostics, origin="; ".join(origins) or None)
    if uncertain > 1:
        diagnostics = replace(diagnostics, standard_error=None)
    return Result(value, status, diagnostics)


@dataclass(frozen=True, eq=False, init=False)
class Gaussian(Structured):
    """A Gaussian whose covariance or precision is promised positive definite.

    Use `from_covariance` or `from_precision` to state how it is parameterized.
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

    def __init__(self):
        raise TypeError("construct a Gaussian with from_covariance() or from_precision()")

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

    @property
    def _covariance(self):
        return self.operator if self._form == "covariance" else inv(self.operator)

    @property
    def _precision(self):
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
        )

    def factor(self, *, serve=None, rules: Rules | None = None, limits=None) -> "Gaussian":
        """Retain factors for solves and determinants, or the queries in `serve`.

        Later queries can reuse the saved forms of the operator and of intermediate
        systems, such as the small system in a low-rank update.
        """
        rules = self._rules if rules is None else rules
        limits = self.limits if limits is None else limits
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

    def variance(self, *, key=None) -> Result[Any]:
        """Return the marginal variances."""
        answer = self._compute(diagonal(self._covariance), key=key)
        # A positive definite covariance has positive marginal variances.
        finite = kernels.all(kernels.isfinite(answer.value))
        method = self._method(Diag)
        exact = method is None or method.exact
        invalid = answer.ok & finite & ~kernels.all(kernels.real(answer.value) > 0) & exact
        status = kernels.where(invalid, int(Status.VIOLATED), int(Status.OK))
        parts = (self._parameter,) if isinstance(self._parameter, Result) else ()
        return _result(kernels.real(answer.value), answer, *parts, status=status)

    def expected_quad(self, quadratic, linear=None, offset=None) -> Result[Any]:
        """Return E[(A x - b)ᴴ Q (A x - b)] in one shared query bundle.

        ``quadratic`` is Q, ``linear`` is A (identity by default), and
        ``offset`` is b (zero by default). Multiple mean columns return one
        expectation per column. Complex values use conjugate inner products.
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
        queries = (
            apply(location, parameter.value),
            apply(quadratic @ location, parameter.value),
            trace(quadratic @ linear @ self._covariance @ linear.H),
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

    def log_prob(self, x, *, event_axis=None, key=None) -> Result[Any]:
        """Return each event's real or circularly symmetric complex log density."""
        quadratic, magnitude, parts, batch = self._density_terms(x, event_axis, key=key)
        complex_ = self._complex(x)
        value = -(1 if complex_ else 0.5) * (
            quadratic + magnitude + self.operator.shape[0] * log(pi if complex_ else 2 * pi)
        )
        return _density_result(value, parts, batch, 1 if complex_ else 0.5)

    def _lanczos_method(self, policy):
        if isinstance(policy, LanczosFunction):
            return policy
        return LanczosFunction(
            steps=policy.max_iterations or min(30, self.operator.shape[0]), rtol=policy.rtol
        )

    def _sample(self, key, count, method):
        parameter = self._parameter_result()
        key = _key(key, parameter.value)
        channels = parameter.value.shape[1] if parameter.value.ndim == 2 else None
        draws = count if channels is None else channels * (1 if count is None else count)
        covariance = self._covariance
        # A complex mean on a real covariance still denotes a circular complex law.
        extra_complex = self._complex() and working_precision(covariance).kind != "c"
        if extra_complex:
            key, second = kernels.split_key(key, count=2)
        policy = method or self._method(Sample)
        if isinstance(policy, (Lanczos, LanczosFunction)):
            if count is not None and count < 0:
                raise ValueError("count must be nonnegative")
            action_method = self._lanczos_method(policy)
            shape = (self.operator.shape[0],) if draws is None else (self.operator.shape[0], draws)
            noise = kernels.normal(
                key, shape=shape, dtype=working_precision(self.operator, parameter.value)
            )
            transform = power(self.operator, 0.5 if self._form == "covariance" else -0.5)
            draw = self._compute(apply(transform, noise, method=action_method))
            mean = self.mean()
            return mean.value, draw, (mean, parameter)
        query = sample(covariance, key, count=draws, method=method)
        if self._form == "canonical":
            mean, draw = self._compute((self._mean_query(parameter), query))
            parts = (mean, parameter)
        else:
            mean, draw, parts = parameter, self._compute(query), (parameter,)
        if extra_complex:
            imaginary = self._compute(sample(covariance, second, count=draws, method=method))
            draw = _result((draw.value + 1j * imaginary.value) / 2**0.5, draw, imaginary)
        return mean.value, draw, parts

    def _sample_result(self, mean, draw, parts, count, status=None):
        batch = (mean.shape[1],) if mean.ndim == 2 else ()
        if count is not None:
            batch += (count,)
        value = kernels.reshape(draw.value, shape=(self.operator.shape[0], *batch))
        shifted = mean if count is None else mean[..., None]
        # Collapse per-column status before restoring the output layout.
        answer = _result(draw.value, draw, *parts, status=status)
        value = shifted + value
        final = _result(value, status=kernels.max(answer.status))
        return Result(final.value, final.status, answer.diagnostics)

    def sample(self, key, *, count: int | None = None, method: Method | None = None) -> Result[Any]:
        """Draw (n,), (n, count), (n, D), or (n, D, count), respectively."""
        mean, draw, parts = self._sample(key, count, method)
        return self._sample_result(mean, draw, parts, count)

    def _noise(self, rows, like, noise, noise_precision):
        if (noise is None) == (noise_precision is None):
            raise ValueError("pass exactly one of noise and noise_precision")
        value = noise if noise is not None else noise_precision
        if isinstance(value, Operator):
            if value.shape != (rows, rows):
                raise ValueError(f"noise must have shape ({rows}, {rows}), got {value.shape}")
            # Precision may be positive semidefinite, including zero-masked rows.
            return (
                inv(_positive_operator(value))
                if noise is not None
                else assume(value, positive_semidefinite)
            ), None
        if isinstance(value, PositiveScalar):
            value = value.value
        if isinstance(value, Real) and not (np.isfinite(value) and value > 0):
            raise ValueError("noise must be positive and finite")
        if getattr(value, "shape", ()) != ():
            raise ValueError("noise must be an operator or a scalar")
        value = value * kernels.ones((), dtype=working_precision(self.operator, like), like=like)
        valid = kernels.isfinite(value) & (kernels.real(value) > 0)
        status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
        value = kernels.where(valid, value, float("nan"))
        weight = 1 / value if noise is not None else value
        return diag(
            weight * kernels.ones((rows,), dtype=value.dtype, like=like), positive_definite
        ), status

    def condition(
        self, observation: Operator, y, *, noise=None, noise_precision=None
    ) -> "Gaussian":
        """Condition on a linear observation, retaining structured precision algebra."""
        rows, cols = observation.shape
        if cols != self.operator.shape[0]:
            raise ValueError(f"observation must have {self.operator.shape[0]} columns")
        y = _vector(y, rows)
        weight, status = self._noise(rows, y, noise, noise_precision)
        parameter = self._parameter_result()
        # A saved square root gives a whitened update, without ever inverting K.
        root_parts = (
            shapes.root.parts(
                self.operator.form if isinstance(self.operator, Factored) else self.operator
            )
            if self._form == "covariance"
            else None
        )
        if root_parts:
            L = root_parts[0]
            mean = self.mean()
            projected = self._compute(apply(observation, mean.value))
            observed, predicted = _align_outputs(y, projected.value)
            residual = observed - predicted
            B = observation @ L
            if rows < cols:
                # Keep the narrow weighted map as a block through normalization.
                # A Gram with identity center also avoids inversion of masked W.
                noise_root, root_status = _noise_root(weight)
                if root_status is not None:
                    status = root_status if status is None else kernels.maximum(status, root_status)
                B = block(((noise_root @ B,),))
                update = B.H @ noise_root
                inner = identity(cols, dtype=L.dtype) + B.H @ B
            else:
                update = B.H @ weight
                inner = identity(cols, dtype=L.dtype) + update @ B
            inner = _positive_operator(inner)
            correction_operator = L @ inv(inner) @ update
            covariance = _positive_operator(L @ inv(inner) @ L.H)
            if isinstance(self.operator, Factored):
                # The retained root can have a wider dtype than the public operator.
                # Keep the whitened expressions as equal forms of the original
                # update, so the planner owns both precision and status boundaries.
                posterior = _positive_operator(
                    inv(self._precision + observation.H @ weight @ observation)
                )
                covariance = Factored(
                    posterior, covariance, self.operator.status, properties=posterior.properties
                )
                correction_operator = Factored(
                    posterior @ observation.H @ weight,
                    correction_operator,
                    self.operator.status,
                )
            correction = self._compute(apply(correction_operator, residual))
            prior_mean, delta_mean = _align_outputs(mean.value, correction.value)
            location = _result(prior_mean + delta_mean, mean, projected, correction, status=status)
            return _replace(self, operator=covariance, _parameter=location, _form="covariance")
        backproject = observation.H @ weight
        precision = self._precision
        posterior = _positive_operator(precision + backproject @ observation)
        update = apply(backproject, y)
        if self._form == "canonical" or self._parameter is None:
            correction = self._compute(update)
            prior = parameter
        else:
            prior, correction = self._compute((apply(precision, parameter.value), update))
        prior_value, correction_value = _align_outputs(prior.value, correction.value)
        linear = _result(
            prior_value + correction_value, parameter, prior, correction, status=status
        )
        return _replace(self, operator=posterior, _parameter=linear, _form="canonical")

    def to_precision_dense(self) -> "Gaussian":
        """Materialize a fixed precision state, subject to this model's form limit.

        Call once before a scan; condition_step retains its exact PyTree structure.
        """
        parameter = self._parameter_result()
        precision = self._compute(matrix(self._precision))
        linear = (
            parameter
            if self._form == "canonical"
            else self._compute(apply(self._precision, parameter.value))
        )
        linear = _result(linear.value, parameter, linear, status=kernels.max(precision.status))
        return _replace(
            self,
            operator=dense(precision.value, positive_definite),
            _parameter=Result(linear.value, kernels.max(linear.status), _EMPTY_DIAGNOSTICS),
            _form="canonical",
        )

    def condition_step(
        self, observation: Operator, y, *, noise=None, noise_precision=None
    ) -> "Gaussian":
        """Update a state produced by to_precision_dense, preserving array shapes."""
        if self._form != "canonical" or not hasattr(self.operator, "matrix"):
            raise ValueError("call to_precision_dense before condition_step")
        return self.condition(
            observation, y, noise=noise, noise_precision=noise_precision
        ).to_precision_dense()

    def pushforward(self, operator: Operator, offset=None) -> "Gaussian":
        """The law of operator x + offset, with a structured covariance."""
        mean = self.mean()
        mapped = self._compute(apply(operator, mean.value))
        value = (
            mapped.value
            if offset is None
            else mapped.value + _shift_columns(_vector(offset, operator.shape[0]), mapped.value)
        )
        return _replace(
            self,
            operator=_positive_operator(operator @ self._covariance @ operator.H),
            _parameter=_result(value, mean, mapped),
            _form="covariance",
        )

    def marginal(self, indices) -> "Gaussian":
        """Select coordinates in the supplied order."""
        return self.pushforward(
            _selection(indices, self.operator.shape[0], self._parameter_result().value)
        )

    def predict(
        self, observation: Operator, *, noise=None, noise_precision=None, offset=None
    ) -> "Gaussian":
        """The observation law, optionally including independent additive noise."""
        prediction = self.pushforward(observation, offset)
        if noise is None and noise_precision is None:
            return prediction
        weight, status = self._noise(
            observation.shape[0], prediction._parameter.value, noise, noise_precision
        )
        return _replace(
            prediction,
            operator=_positive_operator(prediction.operator + inv(weight)),
            _parameter=_result(prediction._parameter.value, prediction._parameter, status=status),
        )

    def cross_covariance(self, left: Operator, right: Operator | None = None) -> Operator:
        """Return left Σ rightᴴ, or left Σ when right is omitted."""
        covariance = left @ self._covariance
        return covariance if right is None else covariance @ right.H

    def _root_operator(self):
        saved = self.factor()
        parts = shapes.root.parts(saved.operator.form)
        if parts is not None:
            return parts[0], saved.operator.status
        answer = self._compute(root(self.operator))
        return dense(answer.value), answer.status

    def _transform(self, x, event_axis, inverse):
        axis = _event_axis(
            x, self.operator.shape[0], self.event_axis if event_axis is None else event_axis
        )
        columns, batch = _columns(x, self.operator.shape[0], axis)
        mean = self.mean()
        policy = self._method(Sample)
        action_method = None
        if isinstance(policy, (Lanczos, LanczosFunction)):
            status = mean.status
            exponent = 0.5 if self._form == "covariance" else -0.5
            transform = power(self.operator, exponent if inverse else -exponent)
            action_method = self._lanczos_method(policy)
        else:
            L, status = self._root_operator()
            transform = L if self._form == "covariance" else inv(L.H)
        if inverse:
            answer = self._compute(apply(transform, columns, method=action_method))
            value = answer.value + _shift_columns(mean.value, columns, batch)
        else:
            centered = columns - _shift_columns(mean.value, columns, batch)
            query = (
                apply(transform, centered, method=action_method)
                if action_method
                else solve(transform, centered)
            )
            answer = self._compute(query)
            value = answer.value
        # A retained root works in its saved precision; only the final public
        # coordinates adopt the dtype of the distribution and observations.
        value = kernels.astype(value, dtype=working_precision(self.operator, x, mean.value))
        answer = _result(value, mean, answer, status=status)
        value = kernels.moveaxis(
            kernels.reshape(answer.value, shape=(self.operator.shape[0], *batch)),
            source=0,
            destination=axis,
        )
        return Result(value, answer.status, answer.diagnostics)

    def whiten(self, x, *, event_axis=None) -> Result:
        """Map observations to unit covariance coordinates."""
        return self._transform(x, event_axis, False)

    def unwhiten(self, z, *, event_axis=None) -> Result:
        """Map unit covariance coordinates to observations."""
        return self._transform(z, event_axis, True)

    def kl_divergence(self, other: "Gaussian", *, key=None) -> Result:
        """KL(self || other), per channel for multi-output means."""
        if self.operator.shape != other.operator.shape or self._complex() != other._complex():
            raise ValueError("KL requires equal dimensions and matching real/complex laws")
        first, second = self.mean(), other.mean()
        first_mean, second_mean = _align_outputs(first.value, second.value)
        difference = second_mean - first_mean
        tr, quadratic, ld1 = self._compute(
            (
                trace(other._precision @ self._covariance),
                quad(other._precision, difference),
                logdet(self._covariance),
            ),
            key=key,
        )
        ld2 = other._compute(logdet(other._covariance), key=key)
        value = kernels.real(
            tr.value + quadratic.value - self.operator.shape[0] + ld2.value - ld1.value
        )
        scale = 1 if self._complex() else 0.5
        answer = _result(value * scale, first, second, tr, quadratic, ld1, ld2)
        error = answer.diagnostics.standard_error
        return replace(
            answer,
            diagnostics=replace(
                answer.diagnostics,
                standard_error=error if _unmeasured(error) else scale * error,
            ),
        )

    def multiply(self, other: "Gaussian", *, key=None) -> tuple["Gaussian", Result]:
        """Fuse two densities and return their log normalization constant."""
        if self.operator.shape != other.operator.shape or self._complex() != other._complex():
            raise ValueError("multiply requires matching dimensions and real/complex laws")
        first, second = self.mean(), other.mean()
        h1 = self._compute(apply(self._precision, first.value))
        h2 = other._compute(apply(other._precision, second.value))
        first_linear, second_linear = _align_outputs(h1.value, h2.value)
        fused = _replace(
            self,
            operator=_positive_operator(self._precision + other._precision),
            _parameter=_result(first_linear + second_linear, first, second, h1, h2),
            _form="canonical",
        )
        first_mean, second_mean = _align_outputs(first.value, second.value)
        # Expand singleton channel axes before evaluating the overlap density.
        difference = second_mean - first_mean
        overlap = _replace(
            self,
            operator=_positive_operator(self._covariance + other._covariance),
            _parameter=None,
            _form="covariance",
        )
        normalization = overlap.log_prob(difference, event_axis=0, key=key)
        return fused, _result(normalization.value, normalization, first, second)


@dataclass(frozen=True, eq=False)
class StudentT(Structured):
    """A Student-t distribution with scalar degrees of freedom and an operator scale.

    The operator holds the scale matrix or its inverse, as named by `form`, and is
    promised positive definite. Densities and draws use the input backend.
    """

    df: Any
    loc: Any
    operator: Operator
    form: Literal["scale", "inverse_scale"] = static(kw_only=True, default="scale")
    limits: Limits = static(kw_only=True, default=Limits())
    rules: Rules | None = static(kw_only=True, default=None, repr=False)
    check: bool = static(kw_only=True, default=True)
    method: Method | Mapping[type[Query], Method] | None = None
    event_axis: int | None = static(kw_only=True, default=None)

    def __post_init__(self):
        _validate_method(self.method)
        object.__setattr__(self, "rules", default_rules if self.rules is None else self.rules)
        if self.form not in ("scale", "inverse_scale"):
            raise ValueError("form must be 'scale' or 'inverse_scale'")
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
        if canonical_dtype(df).kind == "c":
            raise TypeError("StudentT requires real degrees of freedom")
        if df.ndim:
            raise ValueError("df must be a scalar")
        if self.loc is not None:
            location = self.loc.value if isinstance(self.loc, Result) else self.loc
            if canonical_dtype(location).kind == "c":
                raise TypeError("StudentT requires a real location")
        object.__setattr__(self, "df", df)
        object.__setattr__(self, "operator", _positive_operator(self.operator))

    @classmethod
    def from_scale(
        cls,
        df,
        scale: Operator,
        *,
        loc=None,
        limits: Limits = Limits(),
        check=True,
        working_dtype=None,
        method=None,
        event_axis=None,
        rules=None,
    ) -> "StudentT":
        """Construct from a scale matrix. The location defaults to zero."""
        if working_dtype is not None:
            limits = replace(limits, working_dtype=working_dtype)
        return cls(
            df,
            loc,
            scale,
            limits=limits,
            check=check,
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
        limits: Limits = Limits(),
        check=True,
        working_dtype=None,
        method=None,
        event_axis=None,
        rules=None,
    ) -> "StudentT":
        """Construct from an inverse scale matrix. The location defaults to zero."""
        if working_dtype is not None:
            limits = replace(limits, working_dtype=working_dtype)
        return cls(
            df,
            loc,
            inverse_scale,
            form="inverse_scale",
            limits=limits,
            check=check,
            method=method,
            event_axis=event_axis,
            rules=rules,
        )

    def _gaussian(self):
        form = "covariance" if self.form == "scale" else "precision"
        return Gaussian._create(
            self.operator,
            self.loc,
            form,
            self.limits,
            rules=self.rules,
            check=self.check,
            method=self.method,
            event_axis=self.event_axis,
        )

    def _degrees(self, minimum=0):
        valid = kernels.isfinite(self.df) & (self.df > minimum)
        status = kernels.where(valid, int(Status.OK), int(Status.VIOLATED))
        return kernels.where(valid, self.df, minimum + 1), status

    def factor(self, *, serve=None, rules: Rules | None = None, limits=None) -> "StudentT":
        """Retain factors of the supplied operator for later queries."""
        saved = self._gaussian().factor(serve=serve, rules=rules, limits=limits)
        return replace(self, operator=saved.operator, limits=saved.limits, rules=saved._rules)

    def mean(self) -> Result[Any]:
        """Return the mean, which exists when `df > 1`."""
        answer = self._gaussian().mean()
        _, status = self._degrees(1)
        value = kernels.astype(answer.value, dtype=working_precision(self.operator, answer.value))
        return _result(value, answer, status=status)

    def variance(self, *, key=None) -> Result[Any]:
        """Return the marginal variances, which exist when `df > 2`."""
        answer = self._gaussian().variance(key=key)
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

    def log_prob_queries(self, x, *, event_axis=None, key=None) -> tuple[Query, ...]:
        """Build the centered quadratic and log determinant queries."""
        return self._gaussian().log_prob_queries(x, event_axis=event_axis, key=key)

    def log_prob(self, x, *, event_axis=None, key=None) -> Result[Any]:
        """Return the multivariate Student-t log density of each event."""
        quadratic, magnitude, parts, batch = self._gaussian()._density_terms(x, event_axis, key=key)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=working_precision(self.operator, df, quadratic))
        n = self.operator.shape[0]
        normalizer = _special("gammaln", (df + n) / 2) - _special("gammaln", df / 2)
        value = normalizer - (magnitude + n * (kernels.log(df) + log(pi))) / 2
        value = value - ((df + n) / 2) * _special("log1p", quadratic / df)
        return _density_result(value, parts, batch, 0.5, status=status)

    def sample(self, key, *, count: int | None = None) -> Result[Any]:
        """Draw independent normal/gamma mixtures on the selected backend."""
        gaussian = self._gaussian()
        like = gaussian._parameter_result().value
        key = _key(key, like)
        normal, mixing = kernels.split_key(key, count=2)
        loc, draw, parts = gaussian._sample(normal, count, None)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=canonical_dtype(draw.value))
        shape = draw.value.shape[1:]
        backend = backend_of(draw.value).name
        if backend == "numpy":
            chi_square = np.asarray(
                2 * np.random.default_rng(int(mixing)).gamma(df / 2, size=shape),
                dtype=draw.value.dtype,
            )
        elif backend == "torch":
            import torch

            generator = torch.Generator(device=draw.value.device).manual_seed(int(mixing))
            chi_square = 2 * torch._standard_gamma((df / 2).expand(shape), generator=generator)
        else:
            chi_square = 2 * jax.random.gamma(mixing, df / 2, shape=shape, dtype=df.dtype)
        scaled = _result(draw.value / kernels.sqrt(chi_square / df), draw, status=status)
        return gaussian._sample_result(loc, scaled, parts, count, status)

    def marginal(self, indices) -> "StudentT":
        """Exact coordinate marginal, with unchanged degrees of freedom."""
        selected = self._gaussian().marginal(indices)
        return replace(self, operator=selected.operator, loc=selected._parameter, form="scale")

    def condition(self, indices, values) -> "StudentT":
        """Condition on coordinates B; return remaining coordinates in ascending order.

        Indices are static. A single output is required because different channels
        generally have different conditional scales.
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
        A, B = _selection(remaining, n, location.value), _selection(observed, n, location.value)
        scale = gaussian._covariance
        aa, bb, ab = A @ scale @ A.H, _positive_operator(B @ scale @ B.H), A @ scale @ B.H
        loc_a, loc_b = gaussian._compute((apply(A, location.value), apply(B, location.value)))
        residual = _vector(values, len(observed)) - loc_b.value
        correction, delta = gaussian._compute(
            (apply(ab @ inv(bb), residual), quad(inv(bb), residual))
        )
        df, status = self._degrees()
        updated_loc = _result(
            loc_a.value + correction.value, location, loc_a, loc_b, correction, delta, status=status
        )
        multiplier = positive((df + kernels.real(delta.value)) / (df + len(observed)))
        schur = _positive_operator(aa - ab @ inv(bb) @ ab.H)
        # Keep invalid df in the resulting law so all subsequent queries inherit it.
        updated_df = kernels.where(status == Status.OK, df + len(observed), self.df)
        return replace(
            self, df=updated_df, loc=updated_loc, operator=multiplier * schur, form="scale"
        )


register_kinds(Gaussian, StudentT)
