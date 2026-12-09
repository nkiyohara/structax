"""Quadratic expectations, Gaussian products, and distances between Gaussian laws."""

from dataclasses import replace
from typing import Any, Self

import numpy as np

from .. import kernels
from ..api import factor
from ..backends import canonical_dtype, working_dtype
from ..checks import column_norm, tolerance
from ..fields import array_leaves
from ..limits import Limits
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
from ..operators.positive_scalar import PositiveScalar
from ..properties import positive_definite
from ..queries import apply, logdet, matrix, quad, root, sample, trace, working_precision
from ..result import Result, Status
from ..rules import infer, shapes
from ._checks import (
    _adjoint,
    _align_outputs,
    _array,
    _checked_entries,
    _hermitian_storage,
    _positive_operator,
    _replace,
    _result,
    _stop_gradient,
    _unmeasured,
    _vector,
    _worst,
)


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

    cross = _adjoint(normalized(_stop_gradient(right))) @ normalized(_stop_gradient(left))
    u, sigma, vh = kernels.svd(cross)
    # Positivity is exact for SPD roots. Use the pair's working precision to
    # decide whether the polar factor is numerically resolved.
    cutoff = tolerance(left.shape[0], sigma.dtype) * kernels.max(sigma)
    valid = kernels.all(kernels.isfinite(sigma) & (sigma > cutoff))
    status = kernels.where(valid, int(Status.OK), int(Status.UNRESOLVED))
    return _result(right @ (u @ vh), status=status)


def _bures_covariance_term(pairs):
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


class GaussianGeometry:
    """Geometry of a Gaussian in covariance, precision, or affine-support form."""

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

    def wasserstein2_squared(self, other: Self, *, return_result: bool = False) -> Any:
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
        residual = _bures_covariance_term(pairs)
        status = kernels.where(residual < 0, int(Status.UNRESOLVED), int(Status.OK))
        answer = _result(translation + residual, first, second, *parts, status=status)
        return answer if return_result else answer.value

    def kl_divergence(self, other: Self, *, key=None, return_result: bool = False) -> Any:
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

    def multiply(self, other: Self, *, key=None, return_result: bool = False) -> tuple[Self, Any]:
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
