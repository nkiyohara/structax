"""Linear observations of Gaussian laws and fixed-structure precision updates."""

from dataclasses import replace
from functools import reduce
from numbers import Real
from operator import matmul
from typing import Self

import numpy as np

from .. import kernels
from ..backends import backend_of, canonical_dtype, working_dtype
from ..checks import column_norm, tolerance
from ..operators import (
    Dense,
    Diagonal,
    Factored,
    NullSpace,
    Operator,
    Product,
    Zero,
    block,
    dense,
    diag,
    identity,
    inv,
    null_space,
    pinv,
    sqrt,
)
from ..operators.positive_scalar import PositiveScalar
from ..properties import assume, positive_definite, positive_semidefinite
from ..queries import apply, matrix, working_precision
from ..result import Result, Status
from ..rules import infer, shapes
from ._checks import (
    _EMPTY_DIAGNOSTICS,
    _adjoint,
    _align_outputs,
    _checked_entries,
    _checked_stored,
    _positive_operator,
    _replace,
    _residual_result,
    _result,
    _stop_gradient,
    _vector,
    _worst,
)


def _weighted_update(design, weight):
    """Return Dᴴ W D and Dᴴ W for the prior-whitened design D = H L.

    A supplied Gram factor of W can be rectangular. Group the whitened design
    so the planner can match that common factor after product normalization.
    Other implicit weights only need to provide their action.
    """
    gram = shapes.gram_factor(weight.factorization if isinstance(weight, Factored) else weight)
    if gram is not None or isinstance(weight, (Diagonal, Dense)):
        whitener = gram.H if gram is not None else sqrt(weight)
        weighted = block(((whitener @ design,),))
        return weighted.H @ weighted, weighted.H @ whitener
    design = block(((design,),))
    update = design.H @ weight
    return update @ design, update


class GaussianConditioning:
    """Conditioning on noisy or exact linear observations."""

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
        check = _residual_result(
            values,
            reference,
            None,
            observed_bound,
            tolerance(max(1, *image.value.shape), canonical_dtype(image.value)),
            origin="zero-rank image",
            outside=Status.VIOLATED,
            whole=True,
        )
        return (*parts, check)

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
        value, status = _checked_entries(value, semidefinite=not strict)
        weight = 1 / value if noise is not None else value
        promise = positive_definite if strict else positive_semidefinite
        return diag(weight * kernels.ones((rows,), dtype=value.dtype, like=like), promise), status

    def condition(
        self, observation: Operator, y, *, noise=None, noise_precision=None, rank: int | None = None
    ) -> Self:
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
        backproject = observation.H @ weight
        precision = self._precision
        posterior = precision + backproject @ observation
        saved = isinstance(self.operator, Factored)
        source = self.operator.factorization if saved else self.operator
        root_parts = shapes.root.parts(source) if self._form == "covariance" else None
        if root_parts:
            L = root_parts[0]
            mean = self.mean(return_result=True)
            projected = self._compute(apply(observation, mean.value))
            observed, predicted = _align_outputs(y, projected.value)
            residual = observed - predicted
            gram, update = _weighted_update(observation @ L, weight)
            inner = _positive_operator(identity(cols, dtype=L.dtype) + gram)
            # Retain W in the defining expression for derivatives at masked zeros.
            # The Gram form can use the precision of L before the planner returns
            # the public dtype.
            public_cov = _positive_operator(inv(posterior))
            form_status = kernels.zeros((), dtype=np.int32, like=y) if status is None else status
            if saved:
                form_status = kernels.maximum(form_status, self.operator.status)
            covariance = Factored(
                public_cov,
                _positive_operator(L @ inv(inner) @ L.H),
                form_status,
                properties=public_cov.properties,
            )
            gain = Factored(public_cov @ backproject, L @ inv(inner) @ update, form_status)
            correction = self._compute(apply(gain, residual))
            prior_mean, delta_mean = _align_outputs(mean.value, correction.value)
            location = _result(prior_mean + delta_mean, mean, projected, correction)
            return _replace(self, operator=covariance, _parameter=location, _form="covariance")
        parameter = self._parameter_result()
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
        return _replace(
            self, operator=_positive_operator(posterior), _parameter=linear, _form="canonical"
        )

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
        scale = kernels.maximum(kernels.abs(innovation), kernels.abs(target))
        scale = kernels.maximum(scale, kernels.abs(previous))
        # A target outside the observed support defines no conditional law, even
        # when optional verification of the posterior mean and support is off.
        consistent = _residual_result(
            unfit.value,
            scale,
            None,
            1,
            rtol,
            origin="exact observation consistency",
            outside=Status.VIOLATED,
            rhs_norm=column_norm(innovation),
        )
        centered, delta = _align_outputs(centered, correction.value)
        updated = centered + delta
        parts += (projected, correction, unfit, consistent)
        remaining = self.rank - rank
        projector = None
        if not remaining:
            support = Zero((cols, 0), basis.dtype)
        elif not rank:
            support = basis
        else:
            projector = null_space(materialized, rank=rank)
            support = basis @ projector
        if self.check:
            parts += self._verify_exact(observation, updated, target, buffer.value, projector, rtol)
        return self._with_support(support, _result(updated, *parts), remaining)

    def _verify_exact(self, observation, updated, target, design, projector, rtol):
        """Verify the posterior mean and free directions against the original observation."""
        queries = (apply(observation, updated),)
        if projector is not None:
            # Evaluate (H L')ᴴ without forming the square projector or L'.
            adjoint = _adjoint(design)
            queries += (apply(projector.H, adjoint),)
        image, *projected = self._compute(queries)
        parts = (
            image,
            _residual_result(
                image.value,
                updated,
                target,
                observation.norm_bound(),
                rtol,
                origin="exact observation mean",
            ),
        )
        if projected:
            (support_image,) = projected
            parts += (
                replace(support_image, status=_worst(support_image.status)),
                _residual_result(
                    support_image.value,
                    adjoint,
                    None,
                    1,
                    rtol,
                    origin="exact observation support",
                    whole=True,
                ),
            )
        return parts

    def to_precision_dense(self) -> Self:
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

    def condition_step(self, observation: Operator, y, *, noise=None, noise_precision=None) -> Self:
        """Update a state produced by to_precision_dense, preserving array shapes."""
        if self._form != "canonical" or not hasattr(self.operator, "matrix"):
            raise ValueError("call to_precision_dense before condition_step")
        return self.condition(
            observation, y, noise=noise, noise_precision=noise_precision
        ).to_precision_dense()
