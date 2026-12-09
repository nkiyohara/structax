"""Multivariate distributions built from Structax operators.

`Gaussian` holds a mean and a covariance or precision operator, or an explicit
affine support, and answers densities, draws, conditioning, marginals,
pushforwards, KL divergences and squared 2-Wasserstein distances through planned
queries. `StudentT` does the same for a scale or inverse-scale operator. Pass
`return_result=True` to a computation to retain its status and diagnostics.

    import structax.distributions as dist

    prior = dist.Gaussian.from_covariance(stx.diag(d, stx.positive_definite))
    posterior = prior.condition(stx.dense(H), y, noise=stx.diag(r, stx.positive_definite))
    log_p = posterior.log_prob(x)
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from functools import reduce
from math import isnan, log, pi, prod
from numbers import Real
from operator import matmul
from typing import Any, Literal

import numpy as np
from array_api_compat import array_namespace

from . import kernels
from .api import compute, factor
from .backends import backend_of, canonical_dtype, register_kinds, working_dtype
from .checks import backward_error_metrics, column_norm, tolerance
from .fields import Structured, array_leaves, copy_structure, static
from .functions.matrix_functions.scalar import psd_eigenvalue_floor
from .limits import Limits
from .methods import SLQ, Hutchinson, HutchPP, Lanczos, LanczosFunction, Method, XDiag, XTrace
from .operators import (
    Banded,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    NullSpace,
    Operator,
    Product,
    Sum,
    Zero,
    block,
    dense,
    diag,
    identity,
    inv,
    kron,
    null_space,
    operators_in,
    pinv,
    power,
    select,
    sqrt,
)
from .operators.positive_scalar import PositiveScalar, positive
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
from .result import Diagnostics, Result, Status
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
    result = copy_structure(model)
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
    import jax.numpy as jnp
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
        data = _vector(value.value, size)
        xp = array_namespace(data)
        code = xp.asarray(value.status, dtype=xp.int32, device=getattr(data, "device", None))
        return replace(value, value=data, status=code)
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


def _adjoint(x):
    return kernels.conj(kernels.transpose(x))


def _stop_gradient(x):
    backend = backend_of(x).name
    if backend == "torch":
        return x.detach()
    if backend == "jax":
        from jax.lax import stop_gradient

        return stop_gradient(x)
    return x


def _scaled_identity(operator):
    if isinstance(operator, Identity):
        return 1
    if isinstance(operator, Sum) and len(operator.terms) == 1:
        if isinstance(operator.terms[0], Identity):
            (weight,) = operator.weights
            return weight.value if isinstance(weight, PositiveScalar) else weight
    return None


def _promise_status(finite, holds):
    return kernels.where(
        finite, kernels.where(holds, int(Status.OK), int(Status.VIOLATED)), int(Status.UNRESOLVED)
    )


def _hermitian_storage(operator):
    values = _array(operator.matrix)
    finite = kernels.all(kernels.isfinite(values))
    indices = kernels.arange(values, n=values.shape[0])
    eye = kernels.astype(indices[:, None] == indices, dtype=canonical_dtype(values))
    safe = kernels.where(finite, values, eye)
    rounding = tolerance(values.shape[0], canonical_dtype(values)) * kernels.max(kernels.abs(safe))
    symmetric = kernels.all(kernels.abs(safe - _adjoint(safe)) <= rounding)
    status = _promise_status(finite, symmetric)
    return replace(operator, matrix=kernels.where(status == Status.OK, values, eye)), status, eye


def _checked_stored(operator, limits, *, semidefinite=False):
    """Check stored entries and use a finite placeholder for failed numerical paths."""
    if isinstance(operator, Diagonal):
        values = operator.values
        real = kernels.real(values)
        sign = real >= 0 if semidefinite else real > 0
        status = _promise_status(
            kernels.all(kernels.isfinite(values)), kernels.all(sign & (kernels.imag(values) == 0))
        )
        return replace(operator, values=kernels.where(status == Status.OK, values, 1)), status
    if not isinstance(operator, Dense) or not operator.shape[0]:
        return operator, None
    operator, status, eye = _hermitian_storage(operator)
    values = operator.matrix
    dtype = working_dtype(canonical_dtype(values), limits.working_dtype)
    safe = _stop_gradient(kernels.astype(values, dtype=dtype))
    if semidefinite:
        spectrum, _ = kernels.eigh(safe)
        positive = kernels.all(spectrum >= psd_eigenvalue_floor(spectrum))
    else:
        positive = kernels.all(kernels.isfinite(kernels.cholesky(safe)))
    status = kernels.where(positive, status, int(Status.VIOLATED))
    return replace(operator, matrix=kernels.where(positive, values, eye)), status


def _positive_root(values, *, inverse=False):
    real = kernels.real(values)
    valid = kernels.isfinite(values) & (real > 0) & (kernels.imag(values) == 0)
    safe = kernels.sqrt(kernels.where(valid, real, 1))
    status = _promise_status(kernels.all(kernels.isfinite(values)), kernels.all(valid))
    return _result(1 / safe if inverse else safe, status=status)


def _polar_alignment(left, right):
    """Align L₂ to L₁ using the polar factor of L₂ᵀ L₁."""

    # The optimum is stationary in the orthogonal factor. Freezing it gives the
    # derivative of the minimized scalar, even at repeated singular values.
    def normalized(x):
        scale = kernels.max(kernels.abs(x))
        return x / kernels.where(scale > 0, scale, 1)

    cross = _adjoint(normalized(_stop_gradient(right))) @ normalized(_stop_gradient(left))
    u, sigma, vh = kernels.svd(cross)
    # Positivity is exact for SPD roots. Use the pair's working precision to
    # decide whether the polar factor is numerically resolved.
    cutoff = tolerance(left.shape[0], sigma.dtype) * kernels.max(sigma)
    valid = kernels.all(kernels.isfinite(sigma) & (sigma > cutoff))
    status = kernels.where(valid, int(Status.OK), int(Status.UNRESOLVED))
    return _result(right @ (u @ vh), status=status)


def _tensor_residual(pairs):
    """Squared norm of the difference of aligned Kronecker products."""
    if len(pairs) == 1:
        left, right = pairs[0]
        return kernels.sum((left - right) ** 2)
    # The cross term on each axis is the nuclear norm of L₂ᵀ L₁. For unit
    # roots, telescope 1 − prod(cosines) using squared residuals on each axis.
    left_length = right_length = cosine = 1
    difference = angular = 0
    for left, right in pairs:
        a, b = column_norm(left.reshape(-1)), column_norm(right.reshape(-1))
        unit_left, unit_right = left / a, right / b
        angular = angular + cosine * kernels.sum((unit_left - unit_right) ** 2)
        cosine = cosine * kernels.sum(unit_left * unit_right)
        # Evaluate a − b through the aligned residual to retain small changes.
        scale = kernels.maximum(a, b)
        length_difference = kernels.sum((left - right) * (left / scale + right / scale))
        length_difference = length_difference / (a / scale + b / scale)
        difference = difference * a + right_length * length_difference
        left_length, right_length = left_length * a, right_length * b
    return difference**2 + angular * left_length * right_length


def _residual_result(error, residual, rhs, rtol, *, origin, outside):
    finite = kernels.isfinite(error)
    status = kernels.where(
        finite, kernels.where(error <= rtol, int(Status.OK), int(outside)), int(Status.UNRESOLVED)
    )
    diagnostics = Diagnostics(error, residual_norm=residual, rhs_norm=rhs, origin=origin)
    return _result(error, Result(error, status, diagnostics))


def _worst(value):
    if prod(value.shape):
        return kernels.max(value)
    return kernels.zeros((), dtype=value.dtype, like=value)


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
    from jax import random

    return random.key(key) if isinstance(key, int) else key


def _noise_whitener(weight):
    """Return a whitening map R such that Rᴴ R is the observation precision."""
    saved = isinstance(weight, Factored)
    gram = shapes.gram_factor(weight.factorization if saved else weight)
    if gram is not None:
        return gram.H, weight.status if saved else None
    if not isinstance(weight, Diagonal):
        return sqrt(weight), None
    values = weight.oriented(weight.values)
    real = kernels.real(values)
    valid = kernels.all(kernels.isfinite(values) & (real >= 0) & (kernels.imag(values) == 0))
    status = _promise_status(kernels.all(kernels.isfinite(values)), valid)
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
    if not prod(getattr(a, "shape", ())):
        return b
    if not prod(getattr(b, "shape", ())):
        return a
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
        if not prod(getattr(part_status, "shape", ())):
            continue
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

    def _check_zero_image(self, observation, basis, image):
        observed_bound, basis_bound = observation.norm_bound(), basis.norm_bound()
        dtype = image.value.dtype
        values = image.value
        parts = (image,)
        if observed_bound is not None and basis_bound is not None:
            reference = basis_bound * kernels.ones((1, basis.shape[1]), dtype=dtype, like=values)
        elif isinstance(basis, Product) and isinstance(basis.factors[-1], NullSpace):
            # For a solved root the coefficient may not give a norm bound.
            # The unprojected design still gives a scale for this contraction.
            root = reduce(matmul, basis.factors[:-1])
            unprojected = self._compute(matrix(observation @ root))
            parts += (unprojected,)
            values, reference = values.reshape(-1), unprojected.value.reshape(-1)
            observed_bound = 1
        else:
            # With no norm bound the zero-rank promise requires a resolved zero.
            reference = values
            observed_bound = 0
        zero = kernels.zeros(values.shape, dtype=dtype, like=values)
        metrics = backward_error_metrics(values, reference, zero, observed_bound)
        check = _residual_result(
            *map(_worst, metrics),
            tolerance(max(1, *image.value.shape), canonical_dtype(image.value)),
            origin="zero-rank image",
            outside=Status.VIOLATED,
        )
        return (*parts, check)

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

    def expected_quad(
        self,
        quadratic,
        *,
        linear=None,
        offset=None,
        key=None,
        method=None,
        return_result: bool = False,
    ) -> Any:
        """E[(A x − b)ᴴ Q (A x − b)] for x from this law, in one shared query bundle.

        The expectation is (A μ − b)ᴴ Q (A μ − b) + tr(Q A Σ Aᴴ). Multiple mean
        columns return one expectation per column. Complex values use conjugate
        inner products.

        Args:
            quadratic: The m × m operator Q.
            linear: The m × n operator A. Defaults to the identity.
            offset: The vector b, of length m. Defaults to zero.
            key: A random key, for a stochastic trace `method`.
            method: A `stx.Method` for the trace term, such as `stx.Hutchinson()`.
                By default the trace is exact.

        Returns:
            The expectation, or its checked `Result` with `return_result=True`.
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
            image = linear @ self._support
            spread = image.H @ quadratic @ image
        queries = (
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
        answer = _result(value, *parts)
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
        if self._support is not None:
            if method is not None:
                raise ValueError("affine-support sampling uses the covariance factor directly")
            if count is not None and count < 0:
                raise ValueError("count must be nonnegative")
            width = self._support.shape[1]
            shape = (width,) if draws is None else (width, draws)
            noise = kernels.normal(
                key, shape=shape, dtype=working_precision(self.operator, parameter.value)
            )
            draw = self._compute(apply(self._support, noise))
            return parameter.value, draw, (parameter,)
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
            mean = self.mean(return_result=True)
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
        collapsed = tuple(replace(part, status=_worst(part.status)) for part in (draw, *parts))
        answer = _result(draw.value, *collapsed, status=status)
        final = _result(shifted + value, status=kernels.max(answer.status))
        return Result(final.value, final.status, answer.diagnostics)

    def sample(
        self,
        key,
        *,
        count: int | None = None,
        method: Method | None = None,
        return_result: bool = False,
    ) -> Any:
        """Draw (n,), (n, count), (n, D), or (n, D, count), respectively."""
        mean, draw, parts = self._sample(key, count, method)
        answer = self._sample_result(mean, draw, parts, count)
        return answer if return_result else answer.value

    def _checked_prior(self):
        if self._support is None:
            operator, status = _checked_stored(self.operator, self.limits)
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
            if noise is not None:
                value, status = _checked_stored(value, self.limits)
                return inv(_positive_operator(value)), status
            value, status = _checked_stored(value, self.limits, semidefinite=True)
            if status is None and positive_semidefinite not in infer(value, self._rules):
                raise ValueError("noise_precision must have declared positive semidefiniteness")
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
        real = kernels.real(value)
        sign = real > 0 if strict else real >= 0
        status = _promise_status(kernels.isfinite(value), sign & (kernels.imag(value) == 0))
        value = kernels.where(status == Status.OK, value, 1)
        weight = 1 / value if noise is not None else value
        promise = positive_definite if strict else positive_semidefinite
        return diag(weight * kernels.ones((rows,), dtype=value.dtype, like=like), promise), status

    def condition(
        self, observation: Operator, y, *, noise=None, noise_precision=None, rank: int | None = None
    ) -> "Gaussian":
        """Condition on a linear observation y = H x + ε.

        With noise, the prior must be positive definite and the posterior is too.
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
        if not isinstance(observation, Operator):
            raise TypeError("observation must be an operator")
        rows, cols = observation.shape
        if cols != self.operator.shape[0]:
            raise ValueError(f"observation must have {self.operator.shape[0]} columns")
        y = _vector(y, rows)
        if noise is None and noise_precision is None:
            # The geometry root checks the covariance. Only a canonical mean
            # needs a checked solve before that root is used.
            prior, status = self._checked_prior() if self._form == "canonical" else (self, None)
            posterior = prior._condition_noiseless(observation, y, rank)
        else:
            if rank is not None:
                raise ValueError("rank applies only to noiseless conditioning")
            if self._support is not None:
                raise ValueError("noisy conditioning requires a positive definite prior")
            prior, status = self._checked_prior()
            posterior = prior._condition_noisy(observation, y, noise, noise_precision)
        if status is None:
            return posterior
        parameter = posterior._parameter_result()
        return _replace(posterior, _parameter=_result(parameter.value, parameter, status=status))

    def _condition_noisy(self, observation, y, noise, noise_precision):
        rows, cols = observation.shape
        weight, status = self._noise(rows, y, noise, noise_precision)
        parameter = self._parameter_result()
        # A saved square root gives a whitened update, without ever inverting K.
        root_parts = (
            shapes.root.parts(
                self.operator.factorization
                if isinstance(self.operator, Factored)
                else self.operator
            )
            if self._form == "covariance"
            else None
        )
        if root_parts:
            L = root_parts[0]
            mean = self.mean(return_result=True)
            projected = self._compute(apply(observation, mean.value))
            observed, predicted = _align_outputs(y, projected.value)
            residual = observed - predicted
            B = observation @ L
            if rows < cols:
                # Keep the narrow weighted map as a block through normalization.
                # A Gram with identity center also avoids inversion of masked W.
                whitener, root_status = _noise_whitener(weight)
                if root_status is not None:
                    status = root_status if status is None else kernels.maximum(status, root_status)
                B = block(((whitener @ B,),))
                update = B.H @ whitener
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

    def _center_exact_prior(self, observation, basis, design, prior, rank):
        """Choose an equivalent prior location by eliminating its observed directions.

        Translating the prior by Σ Hᴴ u leaves the conditional mean unchanged.
        Pivot on independent columns of Σ Hᴴ and zero one prior coordinate at
        each step. This keeps a large, fully observed component out of the final
        update without subtracting a shift computed from rounded singular vectors.
        """
        # Pivoted Gram-Schmidt on the rows of H L selects independent observations.
        # Only the discrete pivot choices depend on these residuals.
        rows = _stop_gradient(design)
        scale = kernels.max(kernels.abs(rows))
        rows = rows / kernels.where(scale > 0, scale, 1)
        indices = kernels.arange(rows, n=rows.shape[0])
        # A stored observation and covariance can supply their original entries.
        # Otherwise use L (H L)ᴴ, which needs only the prior factor's forward action.
        stored = (
            self._form == "covariance"
            and isinstance(self.operator, (Dense, Diagonal))
            and isinstance(observation, Dense)
        )
        cross = self.operator @ observation.H if stored else basis @ dense(design).H
        dtype = working_precision(cross, prior)
        # Accumulate the affine shift with guard digits when the backend supports
        # them, then return to the model's public precision for the rank checks.
        wider = working_dtype(dtype, np.float64)
        backend = backend_of(prior).name
        if backend == "jax":
            from jax.dtypes import canonicalize_dtype

            wider = canonicalize_dtype(wider)
        elif backend == "torch" and prior.device.type == "mps":
            wider = dtype
        prior = kernels.astype(prior, dtype=wider)
        columns = []
        parts = []
        for _ in range(rank):
            norms = kernels.sum(kernels.abs(rows) ** 2, axis=1)
            index = kernels.argsort(norms)[-1]
            row = kernels.gather(rows, index)
            norm = kernels.gather(norms, index)
            unit = row / kernels.sqrt(kernels.where(norm > 0, norm, 1))
            rows = rows - (rows @ kernels.conj(unit))[:, None] * unit

            select_column = kernels.astype(indices == index, dtype=wider if stored else dtype)
            column = self._compute(apply(cross, select_column))
            parts.append(column)
            direction = kernels.astype(column.value, dtype=wider)
            for pivot, previous, entry in columns:
                direction = direction - previous * (kernels.gather(direction, pivot) / entry)
            pivot = kernels.argsort(kernels.abs(direction))[-1]
            # Scale by an exact power of two. Dividing the entire column by its
            # pivot would round its direction before multiplying by the large mean.
            _, exponent = kernels.frexp(kernels.component_abs(kernels.gather(direction, pivot)))
            direction = kernels.ldexp(direction, 1 - exponent)
            entry = kernels.gather(direction, pivot)
            entry = kernels.where(kernels.abs(entry) > 0, entry, 1)
            columns.append((pivot, direction, entry))
            multiplier = kernels.gather(prior, pivot) / entry
            direction, _ = _align_outputs(direction, prior)
            prior = prior - direction * multiplier
        return kernels.astype(prior, dtype=dtype), parts

    def _condition_noiseless(self, observation, value, rank):
        rows, cols = observation.shape
        observed = value if isinstance(value, Result) else _result(value)
        mean = self.mean(return_result=True)
        basis, root_parts = self._geometry_root(mean.value)
        design = observation @ basis
        limit = min(rows, self.rank)
        rank = limit if rank is None else rank
        if rank > limit:
            raise ValueError(f"rank must be between 0 and {limit}")
        pinv(design, rank=rank)  # Validate the static rank before evaluating the observation.
        if rows == 0:
            prior, empty = _align_outputs(mean.value, observed.value)
            zero = kernels.sum(empty, axis=0)
            location = _result(prior + zero, mean, observed, *root_parts)
            return self._with_support(basis, location, self.rank)
        buffer = self._compute(matrix(design))
        materialized = dense(buffer.value)
        if rank == 0 and basis.shape[1]:
            root_parts += self._check_zero_image(observation, basis, buffer)
            materialized = Zero(design.shape, design.dtype)
        inverse = pinv(materialized, rank=rank)
        centered = mean.value
        parts = (mean, observed, *root_parts, buffer)
        if rank == cols:
            # The observation fixes the point regardless of its prior location.
            centered = kernels.zeros(centered.shape, dtype=centered.dtype, like=centered)
        elif rank and self._parameter is not None:
            centered, shifts = self._center_exact_prior(
                observation, basis, buffer.value, centered, rank
            )
            # Remove the remaining homogeneous correction before introducing y.
            # Its observed coordinates can still be large when the prior also has
            # a large component in the posterior support.
            offset = self._compute(apply(observation, centered))
            shift = self._compute(apply(basis @ inverse, offset.value))
            centered = centered - shift.value
            parts += (*shifts, offset, shift)
        projected = self._compute(apply(observation, centered))
        target, previous = _align_outputs(observed.value, projected.value)
        innovation = target - previous
        correction, unfit = self._compute(
            (
                apply(basis @ inverse, innovation),
                apply(null_space(materialized.H, rank=rank), innovation),
            )
        )
        rtol = tolerance(max(1, *design.shape), canonical_dtype(unfit.value))
        zero = kernels.zeros(innovation.shape, dtype=innovation.dtype, like=innovation)
        scale = kernels.maximum(kernels.abs(innovation), kernels.abs(target))
        scale = kernels.maximum(scale, kernels.abs(previous))
        error, residual, _ = backward_error_metrics(unfit.value, scale, zero, 1)
        consistent = _residual_result(
            error,
            residual,
            column_norm(innovation),
            rtol,
            origin="exact observation consistency",
            outside=Status.VIOLATED,
        )
        centered, delta = _align_outputs(centered, correction.value)
        updated = centered + delta
        parts += (projected, correction, unfit, consistent)
        remaining = self.rank - rank
        if self.check:
            image = self._compute(apply(observation, updated))
            verification = _residual_result(
                *backward_error_metrics(image.value, updated, target, observation.norm_bound()),
                rtol,
                origin="exact observation mean",
                outside=Status.UNRESOLVED,
            )
            parts += (image, verification)
        if not remaining:
            support = Zero((cols, 0), basis.dtype)
        elif not rank:
            support = basis
        else:
            projector = null_space(materialized, rank=rank)
            support = basis @ projector
        if self.check and remaining and rank:
            # Evaluate (H L')ᴴ without forming the square projector or L'.
            adjoint = _adjoint(buffer.value)
            support_image = self._compute(apply(projector.H, adjoint))
            zero = kernels.zeros(adjoint.shape, dtype=adjoint.dtype, like=adjoint)
            metrics = backward_error_metrics(support_image.value, adjoint, zero, 1)
            support_check = _residual_result(
                *map(_worst, metrics),
                rtol,
                origin="exact observation support",
                outside=Status.UNRESOLVED,
            )
            parts += (replace(support_image, status=_worst(support_image.status)), support_check)
        return self._with_support(support, _result(updated, *parts), remaining)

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

    def _root_operator(self):
        saved = self.factor()
        parts = shapes.root.parts(saved.operator.factorization)
        if parts is not None:
            return parts[0], saved.operator.status
        answer = self._compute(root(self.operator))
        return dense(answer.value), answer.status

    def _geometry_axes(self):
        operator = self.operator.operator if isinstance(self.operator, Factored) else self.operator
        if not isinstance(operator, Kronecker):
            return ()
        axes = []
        sign = 1
        # A real definite diagonal has the sign of its first entry. Move all
        # such signs to one axis, preserving the product even for invalid data.
        first_diagonal = None
        for axis in operator.factors:
            if (
                isinstance(axis, Diagonal)
                and axis.shape[0]
                and canonical_dtype(axis.values).kind != "c"
            ):
                values = _array(axis.values)
                axis_sign = kernels.where(values[0] < 0, -1, 1)
                sign = sign * axis_sign
                axis = replace(axis, values=values * axis_sign)
                if first_diagonal is None:
                    first_diagonal = len(axes)
            elif positive_definite not in infer(axis, self._rules):
                return ()
            axes.append(axis)
        if first_diagonal is not None:
            axis = axes[first_diagonal]
            axes[first_diagonal] = replace(axis, values=axis.values * sign)
        return tuple(_replace(self, operator=axis) for axis in axes)

    def _geometry_diagonal(self, like, *, scalar_dtype=None):
        operator = self.operator.operator if isinstance(self.operator, Factored) else self.operator
        scalar = _scaled_identity(operator)
        if scalar is None:
            if not isinstance(operator, Diagonal):
                return None
            values = _array(operator.oriented(operator.values))
        else:
            dtype = scalar_dtype or working_precision(operator, like)
            scalar = scalar * kernels.ones((), dtype=dtype, like=like)
            values = scalar
        if self.limits.working_dtype is not None:
            dtype = working_dtype(canonical_dtype(values), np.dtype(self.limits.working_dtype))
            values = kernels.astype(values, dtype=dtype)
        return _positive_root(values, inverse=self._form != "covariance")

    def _geometry_root(self, like):
        if self._support is not None:
            return self._support, ()
        diagonal = self._geometry_diagonal(like)
        if diagonal is not None:
            value = kernels.where(diagonal.ok, diagonal.value, 1)
            if value.ndim:
                return diag(value), (diagonal,)
            basis = value * identity(self.operator.shape[0], dtype=canonical_dtype(diagonal.value))
            return basis, (diagonal,)
        operator = self.operator
        if isinstance(operator, Banded):
            operator = factor(operator, serve=sample, rules=self._rules, limits=self.limits)
        if isinstance(operator, Factored):
            parts = shapes.root.parts(operator.factorization)
            if parts is not None:
                basis = parts[0]
                saved = _result(kernels.real(like), status=_worst(operator.status))
                return (basis if self._form == "covariance" else inv(basis.H)), (saved,)
        axes = self._geometry_axes()
        if axes:
            bases, parts = zip(*(axis._geometry_root(like) for axis in axes), strict=True)
            return kron(*bases), sum(parts, ())
        checks = ()
        if isinstance(operator, Kronecker):
            # Root the product itself when no factorwise PD decomposition is known.
            formed = self._compute(matrix(operator))
            operator = dense(formed.value, positive_definite)
            checks = (formed,)
        if isinstance(operator, Dense) and operator.shape[0]:
            operator, status, _ = _hermitian_storage(operator)
            checks += (_result(kernels.real(like), status=status),)
        answer = self._compute(root(operator))
        basis = dense(answer.value)
        return (basis if self._form == "covariance" else inv(basis.H)), (*checks, answer)

    def _geometry_matrix_root(self, like):
        basis, parts = self._geometry_root(like)
        answer = self._compute(matrix(basis))
        return answer.value, (*parts, answer)

    def _transport_pairs(self, other, left_like, right_like):
        left_axes, right_axes = self._geometry_axes(), other._geometry_axes()
        dtype = working_dtype(
            working_precision(self.operator, left_like),
            working_precision(other.operator, right_like),
        )
        left_diagonal = self._geometry_diagonal(left_like, scalar_dtype=dtype)
        right_diagonal = other._geometry_diagonal(right_like, scalar_dtype=dtype)
        left_scalar = left_diagonal is not None and not left_diagonal.value.ndim
        right_scalar = right_diagonal is not None and not right_diagonal.value.ndim

        # A scalar covariance is isotropic on any tensor grid. Put its scale
        # on the first axis, keeping every other factor as an identity.
        def isotropic_axes(model, axes):
            operator = model.operator
            if isinstance(operator, Factored):
                operator = operator.operator
            scale = _scaled_identity(operator)
            return tuple(
                _replace(
                    model,
                    operator=(scale if i == 0 else 1)
                    * identity(axis.operator.shape[0], dtype=operator.dtype),
                )
                for i, axis in enumerate(axes)
            )

        if left_scalar and right_axes:
            left_axes = isotropic_axes(self, right_axes)
        if right_scalar and left_axes:
            right_axes = isotropic_axes(other, left_axes)
        if left_axes and tuple(a.operator.shape for a in left_axes) == tuple(
            a.operator.shape for a in right_axes
        ):
            pairs, parts = [], []
            for left, right in zip(left_axes, right_axes, strict=True):
                pair, results = left._transport_pairs(right, left_like, right_like)
                pairs.extend(pair)
                parts.extend(results)
            return pairs, parts

        if left_diagonal is not None and right_diagonal is not None:
            n = self.operator.shape[0]
            left = kernels.broadcast_to(left_diagonal.value, shape=(n,))
            right = kernels.broadcast_to(right_diagonal.value, shape=(n,))
            return [(left, right)], (left_diagonal, right_diagonal)

        if left_scalar or right_scalar:
            isotropic = left_diagonal if left_scalar else right_diagonal
            general, like = (other, right_like) if left_scalar else (self, left_like)
            basis, parts = general._geometry_matrix_root(like)
            u, singular, vh = kernels.svd(_stop_gradient(basis))
            # The spectral loss gives equal weights to repeated singular values.
            # Attach its derivative in a fixed singular basis.
            delta = basis - _stop_gradient(basis)
            singular = singular + kernels.sum(u * (delta @ _adjoint(vh)), axis=0)
            spectrum = _result(singular)
            scalar = kernels.broadcast_to(isotropic.value, shape=spectrum.value.shape)
            pair = (scalar, spectrum.value) if left_scalar else (spectrum.value, scalar)
            return [pair], (*parts, isotropic, spectrum)

        left, left_parts = self._geometry_matrix_root(left_like)
        right, right_parts = other._geometry_matrix_root(right_like)
        dtype = working_dtype(canonical_dtype(left), canonical_dtype(right))
        left, right = (kernels.astype(x, dtype=dtype) for x in (left, right))
        aligned = _polar_alignment(left, right)
        return [(left, aligned.value)], (*left_parts, *right_parts, aligned)

    def wasserstein2_squared(self, other: "Gaussian", *, return_result: bool = False) -> Any:
        """The squared 2-Wasserstein (Bures–Wasserstein) distance to another Gaussian.

        For real laws N(μ₁, Σ₁) and N(μ₂, Σ₂) this is
        ‖μ₁ − μ₂‖² + tr Σ₁ + tr Σ₂ − 2 tr (Σ₁^½ Σ₂ Σ₁^½)^½. The covariance term is
        computed as the squared residual of square-root factors aligned by
        orthogonal Procrustes, which avoids the nested square root.

        Args:
            other: A real, positive definite `Gaussian` with the same event size.

        Returns:
            One distance per mean column, or its checked `Result` with `return_result=True`.

        Raises:
            ValueError: If either law is complex or has an affine support, or the
                event sizes differ.
        """
        if self.operator.shape != other.operator.shape or self._complex() or other._complex():
            raise ValueError("Wasserstein distance requires real laws with equal event dimensions")
        if self._support is not None or other._support is not None:
            raise ValueError("Wasserstein distance requires positive definite Gaussian laws")

        def location(model):
            if model._form != "canonical":
                return model.mean(return_result=True)
            checked, status = model._checked_prior()
            mean = checked.mean(return_result=True)
            return _result(mean.value, mean, status=status)

        first, second = location(self), location(other)
        left, right = _align_outputs(first.value, second.value)
        translation = kernels.sum((left - right) ** 2, axis=0)
        n = self.operator.shape[0]
        if not n:
            answer = _result(translation, first, second)
            return answer if return_result else answer.value
        form = Limits().form_limit(array_leaves((self.operator, other.operator)), dimension=n)

        def with_joint_default(model):
            if model.limits.form is not None:
                return model
            return _replace(model, limits=replace(model.limits, form=form))

        pairs, parts = with_joint_default(self)._transport_pairs(
            with_joint_default(other), first.value, second.value
        )
        residual = _tensor_residual(pairs)
        status = kernels.where(residual < 0, int(Status.UNRESOLVED), int(Status.OK))
        answer = _result(translation + residual, first, second, *parts, status=status)
        return answer if return_result else answer.value

    def _transform(self, x, event_axis, inverse):
        if self._support is not None:
            raise ValueError("ambient whitening requires a positive definite covariance")
        axis = _event_axis(
            x, self.operator.shape[0], self.event_axis if event_axis is None else event_axis
        )
        columns, batch = _columns(x, self.operator.shape[0], axis)
        mean = self.mean(return_result=True)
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

    def whiten(self, x, *, event_axis=None, return_result: bool = False) -> Any:
        """Map observations to unit covariance coordinates."""
        answer = self._transform(x, event_axis, False)
        return answer if return_result else answer.value

    def unwhiten(self, z, *, event_axis=None, return_result: bool = False) -> Any:
        """Map unit covariance coordinates to observations."""
        answer = self._transform(z, event_axis, True)
        return answer if return_result else answer.value

    def kl_divergence(self, other: "Gaussian", *, key=None, return_result: bool = False) -> Any:
        """KL(self || other), per channel for multi-output means."""
        if self.operator.shape != other.operator.shape or self._complex() != other._complex():
            raise ValueError("KL requires equal dimensions and matching real/complex laws")
        first, second = self.mean(return_result=True), other.mean(return_result=True)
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
        answer = replace(
            answer,
            diagnostics=replace(
                answer.diagnostics,
                standard_error=error if _unmeasured(error) else scale * error,
            ),
        )
        return answer if return_result else answer.value

    def multiply(
        self, other: "Gaussian", *, key=None, return_result: bool = False
    ) -> tuple["Gaussian", Any]:
        """Fuse two densities and return their log normalization constant."""
        if self.operator.shape != other.operator.shape or self._complex() != other._complex():
            raise ValueError("multiply requires matching dimensions and real/complex laws")
        first, second = self.mean(return_result=True), other.mean(return_result=True)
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
        normalization = overlap.log_prob(difference, event_axis=0, key=key, return_result=True)
        answer = _result(normalization.value, normalization, first, second)
        return fused, answer if return_result else answer.value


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

    def mean(self, *, return_result: bool = False) -> Any:
        """Return the mean, which exists when `df > 1`."""
        answer = self._gaussian().mean(return_result=True)
        _, status = self._degrees(1)
        value = kernels.astype(answer.value, dtype=working_precision(self.operator, answer.value))
        answer = _result(value, answer, status=status)
        return answer if return_result else answer.value

    def variance(self, *, key=None, return_result: bool = False) -> Any:
        """Return the marginal variances, which exist when `df > 2`."""
        answer = self._gaussian().variance(key=key, return_result=True)
        df, status = self._degrees(2)
        scale = df / (df - 2)
        result = _result(scale * answer.value, answer, status=status)
        error = answer.diagnostics.standard_error
        answer = replace(
            result,
            diagnostics=replace(
                result.diagnostics,
                standard_error=error if _unmeasured(error) else scale * error,
            ),
        )
        return answer if return_result else answer.value

    def log_prob_queries(self, x, *, event_axis=None, key=None) -> tuple[Query, ...]:
        """Build the centered quadratic and log determinant queries."""
        return self._gaussian().log_prob_queries(x, event_axis=event_axis, key=key)

    def log_prob(self, x, *, event_axis=None, key=None, return_result: bool = False) -> Any:
        """Return the multivariate Student-t log density of each event."""
        quadratic, magnitude, parts, batch = self._gaussian()._density_terms(x, event_axis, key=key)
        df, status = self._degrees()
        df = kernels.astype(df, dtype=working_precision(self.operator, df, quadratic))
        n = self.operator.shape[0]
        normalizer = _special("gammaln", (df + n) / 2) - _special("gammaln", df / 2)
        value = normalizer - (magnitude + n * (kernels.log(df) + log(pi))) / 2
        value = value - ((df + n) / 2) * _special("log1p", quadratic / df)
        answer = _density_result(value, parts, batch, 0.5, status=status)
        return answer if return_result else answer.value

    def sample(self, key, *, count: int | None = None, return_result: bool = False) -> Any:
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
            from jax import random

            chi_square = 2 * random.gamma(mixing, df / 2, shape=shape, dtype=df.dtype)
        scaled = _result(draw.value / kernels.sqrt(chi_square / df), draw, status=status)
        answer = gaussian._sample_result(loc, scaled, parts, count, status)
        return answer if return_result else answer.value

    def marginal(self, indices) -> "StudentT":
        """Exact coordinate marginal, with unchanged degrees of freedom."""
        selected = self._gaussian().marginal(indices)
        return replace(self, operator=selected.operator, loc=selected._parameter, form="scale")

    def condition_on(self, indices, values) -> "StudentT":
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
