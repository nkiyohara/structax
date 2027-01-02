"""Whitening and distances between Gaussian laws."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from .._domain import default_rtol, eye_like, guard_derivatives, pd_status, stop_gradient
from ..api import factor
from ..backends import array_dtype, canonical_dtype, working_dtype
from ..checks import column_norm, pivot_tolerance
from ..fields import array_leaves
from ..functions.matrix_functions import fractional_matrix_power
from ..limits import Limits
from ..methods import Lanczos, LanczosFunction
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Kronecker,
    Operator,
    Sum,
    dense,
    diag,
    identity,
    inv,
    kron,
)
from ..operators.positive_scalars import PositiveScalar
from ..properties import positive_definite
from ..queries import (
    Sample,
    apply,
    dense_entries,
    log_pdet,
    logdet,
    quadratic_form,
    sample,
    solve,
    sqrt_factor,
    trace,
    working_precision,
)
from ..result import Result, Status
from ..rules import forms, infer
from ._common import (
    _adjoint,
    _align_outputs,
    _array,
    _collapsed,
    _columns,
    _event_axis,
    _hermitian_storage,
    _promise_status,
    _replace,
    _result,
    _shift_columns,
    _unmeasured,
    _worst,
)
from ._support import AffineSupport, equal_supports, squared_length

if TYPE_CHECKING:
    from .gaussian import Gaussian


def _root_operator(model, like):
    diagonal = _geometry_diagonal(model, like)
    if diagonal is not None:
        entries = kernels.broadcast_to(diagonal.value, shape=(model.operator.shape[0],))
        return diag(entries), diagonal.status

    saved = model.factor()
    parts = forms.sqrt_factor.parts(saved.operator.factorization)
    if parts is not None:
        root, status = parts[0], saved.operator.status
    else:
        answer = model._compute(sqrt_factor(model.operator))
        root, status = dense(answer.value), answer.status
    return (root if model._form == "covariance" else inv(root.H)), status


def _transform(model, x, event_axis, inverse, *, df_status=None):
    if model._support is not None:
        raise ValueError("ambient whitening requires a positive definite covariance")
    axis = _event_axis(
        x, model.operator.shape[0], model.event_axis if event_axis is None else event_axis
    )
    columns, batch = _columns(x, model.operator.shape[0], axis)
    mean = model.mean.results()
    policy = model._method(Sample)
    action_method = None
    if isinstance(policy, (Lanczos, LanczosFunction)):
        status = mean.status
        exponent = 0.5 if model._form == "covariance" else -0.5
        transform = fractional_matrix_power(model.operator, exponent if inverse else -exponent)
        action_method = model._lanczos_method(policy)
    else:
        transform, status = _root_operator(model, mean.value)
    if inverse:
        answer = model._compute(apply(transform, columns, method=action_method))
        value = answer.value + _shift_columns(mean.value, columns, batch)
    else:
        centered = columns - _shift_columns(mean.value, columns, batch)
        query = (
            apply(transform, centered, method=action_method)
            if action_method
            else solve(transform, centered)
        )
        answer = model._compute(query)
        value = answer.value
    # A retained root works in its saved precision; only the final public
    # coordinates adopt the dtype of the distribution and observations.
    value = kernels.astype(value, dtype=working_precision(model.operator, x, mean.value))
    if df_status is not None:
        status = kernels.maximum(status, df_status)
    answer = _result(
        value, mean, answer, status=status, batch=batch, event_shape=(columns.shape[0],)
    )
    value = kernels.moveaxis(answer.value, source=0, destination=axis)
    trailing = len(batch) - axis
    roles, event = answer.status_axes, None
    if answer.status.shape:
        if trailing < 2:
            roles = ("batch",) * axis + ("column",) * trailing
        else:
            # Two batch axes follow the events, so no role can place them.
            roles, event = ("batch",) * len(batch), -trailing - 1
    return replace(answer, value=value, _masked=True, status_axes=roles, _event_axis=event)


def _checked_entries(values, *, semidefinite=False):
    """Check scalar or diagonal entries and substitute a safe value on failure."""
    real = kernels.real(values)
    sign = real >= 0 if semidefinite else real > 0
    status = _promise_status(
        kernels.all(kernels.isfinite(values)), kernels.all(sign & (kernels.imag(values) == 0))
    )
    return kernels.where(status == int(Status.OK), values, 1), status


def _scaled_identity(operator):
    if isinstance(operator, Identity):
        return 1
    if isinstance(operator, Sum) and len(operator.terms) == 1:
        if isinstance(operator.terms[0], Identity):
            (weight,) = operator.weights
            return weight.value if isinstance(weight, PositiveScalar) else weight
    return None


def _positive_root(values, *, inverse=False):
    values, status = _checked_entries(values)
    safe = kernels.sqrt(kernels.real(values))
    return _result(1 / safe if inverse else safe, status=status)


def _polar_alignment(left, right):
    """Align L₂ to L₁ using the polar factor of L₂ᵀ L₁."""

    # The optimum is stationary in the orthogonal factor. Freezing it gives the
    # derivative of the minimized scalar, even at repeated singular values.
    def normalized(x):
        scale = kernels.max(kernels.abs(x))
        return x / kernels.where(scale > 0, scale, 1)

    cross = _adjoint(normalized(stop_gradient(right))) @ normalized(stop_gradient(left))
    u, sigma, vh = kernels.svd(cross)
    # Positivity is exact for SPD roots. Use the pair's working precision to
    # decide whether the polar factor is numerically resolved.
    cutoff = pivot_tolerance(left.shape[0], sigma.dtype) * kernels.max(sigma)
    valid = kernels.all(kernels.isfinite(sigma) & (sigma > cutoff))
    status = kernels.where(valid, int(Status.OK), int(Status.UNRESOLVED))
    return _result(right @ (u @ vh), status=status)


def _tensor_residual(pairs):
    """Squared distance of aligned covariance roots, evaluated axis by axis."""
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


def _geometry_axes(model: Gaussian):
    operator = model.operator.operator if isinstance(model.operator, Factored) else model.operator
    if not isinstance(operator, Kronecker):
        return ()
    axes: list[Operator] = []
    sign = 1
    # A real definite diagonal has the sign of its first entry. Move all
    # such signs to one axis, preserving the product even for invalid data.
    first_diagonal = None
    for axis in operator.factors:
        if isinstance(axis, Diagonal) and axis.shape[0] and array_dtype(axis.values).kind != "c":
            values = _array(axis.values)
            axis_sign = kernels.where(values[0] < 0, -1, 1)
            sign = sign * axis_sign
            axis = replace(axis, values=values * axis_sign)
            if first_diagonal is None:
                first_diagonal = len(axes)
        elif positive_definite not in infer(axis, model._rules):
            return ()
        axes.append(axis)
    if first_diagonal is not None:
        axis = axes[first_diagonal]
        assert isinstance(axis, Diagonal)
        axes[first_diagonal] = replace(axis, values=axis.values * sign)
    return tuple(_replace(model, operator=axis) for axis in axes)


def _geometry_diagonal(model: Gaussian, like, *, scalar_dtype=None):
    operator = model.operator.operator if isinstance(model.operator, Factored) else model.operator
    scalar = _scaled_identity(operator)
    if scalar is None:
        if not isinstance(operator, Diagonal):
            return None
        values = _array(operator.in_orientation(operator.values))
    else:
        dtype = scalar_dtype or working_precision(operator, like)
        scalar = scalar * kernels.ones((), dtype=dtype, like=like)
        values = scalar
    if model.limits.working_dtype is not None:
        dtype = working_dtype(canonical_dtype(values), np.dtype(model.limits.working_dtype))
        values = kernels.astype(values, dtype=dtype)
    return _positive_root(values, inverse=model._form != "covariance")


def _geometry_root(model: Gaussian, like):
    if model._support is not None:
        return model._support.factor, ()
    diagonal = _geometry_diagonal(model, like)
    if diagonal is not None:
        value = kernels.where(diagonal.ok, diagonal.value, 1)
        if value.ndim:
            return diag(value), (diagonal,)
        basis = value * identity(model.operator.shape[0], dtype=canonical_dtype(diagonal.value))
        return basis, (diagonal,)
    operator = model.operator
    if isinstance(operator, Banded):
        operator = factor(operator, for_queries=sample, rules=model._rules, limits=model.limits)
    if isinstance(operator, Factored):
        parts = forms.sqrt_factor.parts(operator.factorization)
        if parts is not None:
            basis = parts[0]
            saved = _result(kernels.real(like), status=_worst(operator.status))
            return (basis if model._form == "covariance" else inv(basis.H)), (saved,)
    axes = _geometry_axes(model)
    if axes:
        bases, parts = zip(*(_geometry_root(axis, like) for axis in axes), strict=True)
        return kron(*bases), sum(parts, ())
    checks: tuple[Any, ...] = ()
    if isinstance(operator, Kronecker):
        # Take the square root of the product itself when no factorwise PD decomposition is known.
        formed = model._compute(dense_entries(operator))
        operator = dense(formed.value, positive_definite)
        checks = (formed,)
    if isinstance(operator, Dense) and operator.shape[0]:
        operator, status, _ = _hermitian_storage(operator)
        checks += (_result(kernels.real(like), status=status),)
    answer = model._compute(sqrt_factor(operator))
    basis = dense(answer.value)
    return (basis if model._form == "covariance" else inv(basis.H)), (*checks, answer)


def _geometry_matrix_root(model: Gaussian, like):
    basis, parts = _geometry_root(model, like)
    answer = model._compute(dense_entries(basis))
    return answer.value, (*parts, answer)


def _transport_pairs(model: Gaussian, other, left_like, right_like):
    left_axes, right_axes = _geometry_axes(model), _geometry_axes(other)
    dtype = working_dtype(
        working_precision(model.operator, left_like),
        working_precision(other.operator, right_like),
    )
    left_diagonal = _geometry_diagonal(model, left_like, scalar_dtype=dtype)
    right_diagonal = _geometry_diagonal(other, right_like, scalar_dtype=dtype)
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
        left_axes = isotropic_axes(model, right_axes)
    if right_scalar and left_axes:
        right_axes = isotropic_axes(other, left_axes)
    if left_axes and tuple(a.operator.shape for a in left_axes) == tuple(
        a.operator.shape for a in right_axes
    ):
        pairs, parts = [], []
        for left, right in zip(left_axes, right_axes, strict=True):
            pair, results = _transport_pairs(left, right, left_like, right_like)
            pairs.extend(pair)
            parts.extend(results)
        return pairs, parts

    if left_diagonal is not None and right_diagonal is not None:
        n = model.operator.shape[0]
        left = kernels.broadcast_to(left_diagonal.value, shape=(n,))
        right = kernels.broadcast_to(right_diagonal.value, shape=(n,))
        return [(left, right)], (left_diagonal, right_diagonal)

    if left_scalar or right_scalar:
        isotropic = left_diagonal if left_scalar else right_diagonal
        general, like = (other, right_like) if left_scalar else (model, left_like)
        basis, parts = _geometry_matrix_root(general, like)
        u, singular, vh = kernels.svd(stop_gradient(basis))
        # The spectral loss gives equal weights to repeated singular values.
        # Attach its derivative in a fixed singular basis.
        delta = basis - stop_gradient(basis)
        singular = singular + kernels.sum(u * (delta @ _adjoint(vh)), axis=0)
        spectrum = _result(singular)
        scalar = kernels.broadcast_to(isotropic.value, shape=spectrum.value.shape)
        pair = (scalar, spectrum.value) if left_scalar else (spectrum.value, scalar)
        return [pair], (*parts, isotropic, spectrum)

    left, left_parts = _geometry_matrix_root(model, left_like)
    right, right_parts = _geometry_matrix_root(other, right_like)
    dtype = working_dtype(canonical_dtype(left), canonical_dtype(right))
    left, right = (kernels.astype(x, dtype=dtype) for x in (left, right))
    aligned = _polar_alignment(left, right)
    return [(left, aligned.value)], (*left_parts, *right_parts, aligned)


def whiten(model: Gaussian, x, *, event_axis: int | None = None) -> Result[Any]:
    return _transform(model, x, event_axis, False)


def unwhiten(model: Gaussian, z, *, event_axis: int | None = None) -> Result[Any]:
    return _transform(model, z, event_axis, True)


def kl_divergence(model: Gaussian, other: Gaussian, *, key=None) -> Any:
    if model.operator.shape != other.operator.shape or model._complex() != other._complex():
        raise ValueError("KL requires equal dimensions and matching real/complex laws")
    first, second = model.mean.results(), other.mean.results()
    first_mean, second_mean = _align_outputs(first.value, second.value)
    difference = second_mean - first_mean
    if model._support is not None or other._support is not None:
        return _support_divergence(model, other, first, second, difference)
    tr, quadratic, ld1 = model._compute(
        (
            trace(other._precision @ model._covariance),
            quadratic_form(other._precision, difference),
            logdet(model._covariance),
        ),
        key=key,
    )
    ld2 = other._compute(logdet(other._covariance), key=key)
    value = kernels.real(
        tr.value + quadratic.value - model.operator.shape[0] + ld2.value - ld1.value
    )
    scale = 1 if model._complex() else 0.5
    answer = _result(value * scale, first, second, tr, quadratic, ld1, ld2)
    error = answer.diagnostics.standard_error
    return replace(
        answer,
        diagnostics=replace(
            answer.diagnostics,
            standard_error=error if _unmeasured(error) else scale * error,
        ),
    )


def _support_divergence(model: Gaussian, other: Gaussian, first, second, difference):
    """KL on a common affine support, from the two covariance factors.

    It is ½ (‖B₂⁺ B₁‖² + ‖B₂⁺ (μ₂ − μ₁)‖² − r + log pdet Σ₂ − log pdet Σ₁), with the
    Frobenius norm. Laws on different supports have infinite divergence.
    """
    if model.rank != other.rank:
        raise ValueError(
            "KL requires equal affine supports, but the covariance ranks are "
            f"{model.rank} and {other.rank}; the divergence is infinite"
        )
    rank = model.rank
    left, left_parts = _geometry_root(model, first.value)
    right, right_parts = _geometry_root(other, second.value)
    source, target = AffineSupport(left, rank), AffineSupport(right, rank)
    queries = target.density_queries(difference)
    if rank:
        queries += (
            log_pdet(source.factor, rank=rank),
            dense_entries(target.inverse @ source.factor),
        )
    answers = model._compute(queries)
    coordinates, outside = answers[:2]
    member = target.membership(
        answers,
        difference,
        *_align_outputs(first.value, second.value),
        origin="mean in the affine support",
    )
    quadratic = target.squared_distance(answers, difference)
    value = quadratic
    if rank:
        second_volume, first_volume, ratio = answers[2:]
        spread = squared_length(ratio.value)
        value = spread + quadratic - rank + second_volume.value - first_volume.value
    parts = (
        replace(part, status=_worst(part.status), status_axes=())
        for part in (*answers[2:], *equal_supports(model._compute, source, target))
    )
    return _result(
        value * (1 if model._complex() else 0.5),
        *(first, second, *left_parts, *right_parts, coordinates, outside, member, *parts),
        nan_derivatives=True,
    )


def wasserstein2_squared(model: Gaussian, other: Gaussian) -> Any:
    if model.operator.shape != other.operator.shape or model._complex() or other._complex():
        raise ValueError("Wasserstein distance requires real laws with equal event dimensions")
    if model._support is not None or other._support is not None:
        raise ValueError("Wasserstein distance requires positive definite Gaussian laws")

    def location(model):
        if model._form != "canonical":
            return model.mean.results()
        checked, status = model._checked_prior()
        mean = checked.mean.results()
        return _result(mean.value, mean, status=status)

    first, second = location(model), location(other)
    left, right = _align_outputs(first.value, second.value)
    translation = kernels.sum((left - right) ** 2, axis=0)
    n = model.operator.shape[0]
    if not n:
        return _result(translation, first, second)
    form = Limits().dense_entry_limit(array_leaves((model.operator, other.operator)), dimension=n)

    def with_joint_default(model):
        if model.limits.max_dense_entries is not None:
            return model
        return _replace(model, limits=replace(model.limits, max_dense_entries=form))

    pairs, parts = _transport_pairs(
        with_joint_default(model), with_joint_default(other), first.value, second.value
    )
    residual = _tensor_residual(pairs)
    status = kernels.where(residual < 0, int(Status.UNRESOLVED), int(Status.OK))
    return _result(translation + residual, first, second, *parts, status=status)


def _renyi_mean(model):
    """Keep independent status axes for raw multi-output locations and linear terms."""
    parameter = model._parameter
    if not isinstance(parameter, Result) and getattr(parameter, "ndim", 0) == 2:
        status = kernels.zeros((parameter.shape[1],), dtype=np.int32, like=parameter)
        model = _replace(model, _parameter=_result(parameter, status=status))
    return model.mean.results()


def _renyi_covariance(model):
    """Form only under this law's budget, checking precision before inversion."""
    code = None
    if model._form != "covariance":
        model, code = model._checked_prior()
    answer = model._compute(dense_entries(model._covariance))
    matrix = answer.value
    status = pd_status(matrix)
    xp = array_namespace(matrix)
    if code is not None:
        status = xp.maximum(status, code)
    safe = xp.where(status == 0, matrix, eye_like(matrix.shape[0], matrix))
    return safe, status, _collapsed(answer)


def _renyi_volume(ratios, alpha):
    """Log determinant term from the eigenvalues of Q^(-1/2) P Q^(-1/2)."""
    xp = array_namespace(ratios)
    beta = 1 - alpha
    valid = xp.all(xp.isfinite(ratios) & (ratios > 0))
    ratios = xp.where(valid, ratios, 1)
    change = beta * (ratios - 1)
    # A vanishing scalar mixture also needs a relative cancellation check.
    tolerance = default_rtol(ratios.dtype, ratios.shape[0]) * (1 + abs(beta) * ratios + alpha)
    gap = 1 + change if alpha >= 1 else beta * ratios + alpha
    status = xp.where(xp.all(gap > tolerance), 0, int(Status.UNRESOLVED))
    status = xp.where(xp.any(gap < -tolerance), int(Status.VIOLATED), status)
    status = xp.maximum(status, xp.where(valid, 0, int(Status.UNRESOLVED)))
    if alpha == 1:
        terms = ratios - 1 - xp.log(ratios)
    elif alpha < 0.5:
        terms = (xp.log1p(alpha * (1 / ratios - 1)) + alpha * xp.log(ratios)) / beta
    else:
        terms = xp.log1p(xp.where(gap > tolerance, change, 0)) / beta - xp.log(ratios)
    return xp.sum(terms), status


def _dense_renyi_volume(p, q, mixture, alpha):
    """Use separate log determinants when whitening loses small eigenvalues."""
    xp = array_namespace(q)
    root = xp.linalg.cholesky(q)
    relative = xp.linalg.solve(root, p)
    relative = xp.linalg.solve(root, _adjoint(relative))
    finite = xp.all(xp.isfinite(relative))
    ratios = xp.linalg.eigvalsh(xp.where(finite, relative, eye_like(q.shape[0], q)))
    largest = xp.max(ratios)
    wide = xp.min(ratios) <= np.sqrt(np.finfo(array_dtype(ratios)).eps) * largest
    # For alpha > 1 only the largest ratio controls integrability. Preserve
    # its cancellation check even when small modes are numerically lost.
    volume, status = _renyi_volume(xp.where(wide, largest, ratios), alpha)
    status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))

    def logdet_from_root(root):
        return 2 * xp.sum(xp.log(xp.real(xp.linalg.diagonal(root))))

    lp = logdet_from_root(xp.linalg.cholesky(p))
    lq = logdet_from_root(root)
    beta = 1 - alpha
    # Compare the order directly so both endpoints stay in the log1p branch.
    if alpha < 0.99 or alpha > 1.01:
        lm = logdet_from_root(xp.linalg.cholesky(mixture))
        alternate = (lm - beta * lp - alpha * lq) / beta
    elif beta == 0:
        alternate = xp.sum(ratios - 1) + lq - lp
    else:
        # logdet(M)-logdet(Q) loses precision near KL. Only the log1p
        # term needs the spectrum, never log of a poorly resolved ratio.
        change = beta * (ratios - 1)
        safe = xp.where((status == 0) & wide, change, 0)
        alternate = xp.sum(xp.log1p(safe)) / beta + lq - lp
    return xp.where(wide, alternate, volume), status


def renyi_divergence(model: Gaussian, other: Gaussian, alpha: float) -> Any:
    try:
        valid_order = (
            isinstance(alpha, Real)
            and not isinstance(alpha, bool)
            and isfinite(alpha)
            and alpha > 0
        )
    except OverflowError:
        valid_order = False
    if not valid_order:
        raise ValueError("alpha must be a finite positive real order")
    if model.operator.shape != other.operator.shape or model._complex() != other._complex():
        raise ValueError(
            "Rényi divergence requires equal dimensions and matching real/complex laws"
        )
    if model._support is not None or other._support is not None:
        raise ValueError("Rényi divergence requires positive definite Gaussian laws")
    alpha = float(alpha)
    first, second = _renyi_mean(model), _renyi_mean(other)
    left, right = _align_outputs(first.value, second.value)
    difference = left - right
    xp = array_namespace(difference)
    # A failed column carries its status through first/second. Keep its NaNs
    # out of shared covariance derivatives when only a good channel is used.
    difference = xp.where((first.status == 0) & (second.status == 0), difference, 0)
    n = model.operator.shape[0]
    if not n:
        return _result(xp.sum(xp.real(difference), axis=0), first, second)
    a = _geometry_diagonal(model, first.value)
    b = _geometry_diagonal(other, second.value)
    if a is not None and b is not None:
        # Scalar identities contribute once per event coordinate.
        unit = kernels.ones((n,), dtype=xp.real(difference).dtype, like=difference)
        p = unit * xp.where(a.ok, a.value, 1) ** 2
        q = unit * xp.where(b.ok, b.value, 1) ** 2
        volume, status = _renyi_volume(p / q, alpha)
        mixture = (1 - alpha) * p + alpha * q if alpha < 1 else q + (1 - alpha) * (p - q)
        valid = xp.all((mixture > 0) & xp.isfinite(mixture))
        status = xp.maximum(status, xp.where(valid, 0, int(Status.UNRESOLVED)))
        safe = xp.where(valid, mixture, 1)
        solved = difference / (safe if difference.ndim == 1 else safe[:, None])
        parts = [a, b]
    else:
        p, sp, left_part = _renyi_covariance(model)
        q, sq, right_part = _renyi_covariance(other)
        dtype = xp.result_type(p.dtype, q.dtype, difference.dtype)
        p, q = xp.astype(p, dtype), xp.astype(q, dtype)
        mixture = (1 - alpha) * p + alpha * q if alpha < 1 else q + (1 - alpha) * (p - q)
        status = xp.maximum(pd_status(mixture), xp.maximum(sp, sq))
        safe = xp.where(status == 0, mixture, eye_like(n, q))
        volume, code = _dense_renyi_volume(p, q, safe, alpha)
        status = xp.maximum(status, code)
        answer = model._compute(solve(dense(safe, positive_definite), difference))
        solved = answer.value
        parts = [left_part, right_part, answer]
    quadratic = xp.real(xp.sum(xp.conj(difference) * solved, axis=0))
    scale = 1 if model._complex() else 0.5
    result = _result(
        scale * (volume + alpha * quadratic),
        first,
        second,
        *parts,
        status=status,
        nan_derivatives=True,
    )
    inputs = (model.operator, model._parameter, other.operator, other._parameter)
    sources = tuple(a for a in array_leaves(inputs) if array_dtype(a).kind in "fc")
    value = guard_derivatives(result.value, result.status == 0, sources)
    return replace(result, value=value, _masked=True)
