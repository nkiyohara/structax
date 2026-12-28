"""Shared array operations and Lanczos recurrence."""

from collections.abc import Callable
from typing import Any, NamedTuple

from ..accuracy import Accuracy


class _LanczosBasis(NamedTuple):
    length: Any
    vectors: Any
    diagonal: Any
    beta: Any  # Includes the norm of the final residual.
    next_vector: Any
    start_scale: Any
    status: Any


class Recurrence:
    """Array operations supplied by the concrete Krylov backend."""

    xp: Any
    asarray: Callable[..., Any]
    accuracy: Accuracy
    while_loop: Callable[..., Any]
    map: Callable[..., Any]
    sequential_map: Callable[..., Any] | None
    set_at: Callable[..., Any]
    cond: Callable[..., Any]

    def zeros(self, shape, like, dtype=None):
        return self.xp.zeros(
            shape,
            dtype=like.dtype if dtype is None else dtype,
            device=getattr(like, "device", None),
        )

    def row(self, array, index):
        return self.xp.take(array, index[None], axis=0)[0]

    def unit(self, number):
        return self.xp.where(number == 0, 1, number)

    def norm(self, vector):
        xp = self.xp
        if not vector.shape[0]:
            return self.zeros((), xp.real(vector))
        scale = xp.max(xp.abs(vector))
        return scale * xp.sqrt(xp.sum(xp.abs(vector / self.unit(scale)) ** 2))

    def columns(self, solve, rhs, domain, *, vector_outputs=1):
        rhs = self.asarray(rhs)
        if rhs.ndim == 1:
            return solve(rhs)
        if rhs.ndim != 2:
            raise ValueError("Expected a vector or matrix of right-hand sides")
        if rhs.shape[1] == 0:
            index = self.zeros((0,), rhs, self.xp.int32)
            empty = self.zeros((domain, 0), rhs)
            return (empty,) * vector_outputs + (self.zeros((0,), rhs, self.xp.bool), index, index)
        mapper = self.sequential_map or self.map
        outputs = mapper(solve, rhs.T, count=rhs.shape[1])
        return (*(v.T for v in outputs[:vector_outputs]), *outputs[vector_outputs:])

    def _lanczos_orthogonal(self, basis, vector, active=None):
        xp = self.xp
        for _ in range(2):
            overlaps = (xp.conj(basis) @ vector[..., None])[..., 0]
            if active is not None:
                overlaps = xp.where(active, overlaps, 0)
            vector = vector - (xp.matrix_transpose(basis) @ overlaps[..., None])[..., 0]
        return vector

    def _lanczos_projection(self, basis, vector, image):
        xp = self.xp
        alpha = xp.real(xp.sum(xp.conj(vector) * image, axis=-1))
        rest = self._lanczos_orthogonal(basis, image)
        beta = self.lengths(rest, axis=-1)
        threshold = vector.shape[-1] * xp.finfo(xp.real(vector).dtype).eps
        return alpha, rest, beta, beta > threshold * self.lengths(image, axis=-1)

    def block_action(self, action, vectors):
        images, statuses = self.map(action, vectors.T, count=vectors.shape[1])
        return images.T, self.xp.max(statuses)

    def lengths(self, vectors, *, axis=0):
        xp = self.xp
        if not vectors.shape[axis]:
            axis = axis % vectors.ndim
            shape = vectors.shape[:axis] + vectors.shape[axis + 1 :]
            return self.zeros(shape, xp.real(vectors))
        scales = xp.max(xp.abs(vectors), axis=axis, keepdims=True)
        return xp.squeeze(scales, axis=axis) * xp.sqrt(
            xp.sum(xp.abs(vectors / self.unit(scales)) ** 2, axis=axis)
        )

    def eigenpairs(self, projected, k, largest):
        xp = self.xp
        finite = xp.all(xp.isfinite(projected))
        values, coordinates = xp.linalg.eigh(xp.where(finite, projected, 0))
        if largest:
            values = xp.flip(values, axis=0)
            coordinates = xp.flip(coordinates, axis=1)
        return xp.where(finite, values[:k], float("nan")), coordinates[:, :k]

    def ritz_residual(self, values, vectors, images, rtol):
        xp = self.xp
        residual = images - vectors * values
        lengths = self.lengths(residual)
        return residual, xp.isfinite(lengths) & (lengths <= rtol * xp.max(xp.abs(values)))

    def _lanczos_basis(self, action, start, size, *, restart_at_breakdown):
        xp = self.xp
        n = start.shape[0]
        ok = self.zeros((), start, xp.int32)
        real = xp.real(start)
        scale = xp.max(xp.abs(real))
        complex_start = xp.isdtype(start.dtype, "complex floating")
        if complex_start:
            scale = xp.maximum(scale, xp.max(xp.abs(xp.imag(start))))
        # Rescale by an exact power of two: the norm of a finite start can overflow.
        _, exponent = xp.frexp(scale)
        scaled = xp.ldexp(real, -exponent)
        if complex_start:
            scaled = scaled + 1j * xp.ldexp(xp.imag(start), -exponent)
        norm = xp.sqrt(xp.sum(xp.abs(scaled) ** 2))
        valid = (scale > 0) & xp.isfinite(scale)

        def extend(state):
            j, v, basis, diag, off, status, _ = state
            basis = self.set_at(basis, j, v)
            image, new_status = action(v)
            alpha, rest, beta, resolved = self._lanczos_projection(basis, v, image)

            def complement():
                rows = xp.arange(n, device=getattr(start, "device", None))
                least = xp.argmin(xp.sum(xp.abs(basis) ** 2, axis=0))
                fresh = self._lanczos_orthogonal(basis, xp.astype(rows == least, start.dtype))
                return fresh / self.unit(self.norm(fresh))

            # Ritz pairs may need a new invariant subspace. A quadrature measure has
            # zero weight there and is already complete when this block ends.
            direction = rest / self.unit(beta)
            if restart_at_breakdown:
                v = self.cond(resolved, lambda: direction, complement)
            else:
                v = direction
            diag = self.set_at(diag, j, xp.where(xp.isfinite(beta), alpha, float("nan")))
            off = self.set_at(off, j, xp.where(resolved, beta, 0))
            active = resolved | restart_at_breakdown
            return j + 1, v, basis, diag, off, xp.maximum(status, new_status), active

        initial = (
            ok,
            scaled / self.unit(norm),
            self.zeros((size, n), start),
            self.zeros((size,), real),
            self.zeros((size,), real),
            ok,
            valid | restart_at_breakdown,
        )
        steps, direction, basis, diag, off, status, _ = self.while_loop(
            lambda s: (s[0] < size) & s[-1], extend, initial
        )
        return _LanczosBasis(steps, basis, diag, off, direction, scale, status)

    def _jacobi_matrix(self, diagonal, off_diagonal):
        xp = self.xp
        lower = xp.diag(off_diagonal, -1)
        return xp.diag(diagonal) + lower + xp.conj(lower.T)
