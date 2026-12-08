"""Krylov quadrature and matrix function actions."""

from .base import Recurrence


class Functions(Recurrence):
    def _quadrature_basis(self, action, start, steps):
        xp = self.xp
        basis = self._lanczos_basis(action, start, steps, restart_at_breakdown=False)
        rows = xp.arange(steps, device=getattr(start, "device", None))
        fill = xp.where(basis.start_scale == 0, 1, basis.diagonal[0])
        diagonal = xp.where(rows < basis.length, basis.diagonal, fill)
        finite = xp.isfinite(basis.start_scale)
        return basis._replace(
            diagonal=xp.where(finite, diagonal, float("nan")),
            beta=xp.where(finite, basis.beta, float("nan")),
        )

    def lanczos_tridiagonal(self, action, starts, *, steps):
        xp = self.xp
        steps = int(steps)
        count = starts.shape[1]
        if count == 0:
            real = xp.real(starts)
            return (
                self.zeros((steps, 0), real),
                self.zeros((steps - 1, 0), real),
                self.zeros((), real, xp.int32),
            )

        def column(start):
            basis = self._quadrature_basis(action, start, steps)
            return basis.diagonal, basis.beta[:-1], basis.status

        mapper = self.sequential_map or self.map
        diagonal, off, statuses = mapper(column, starts.T, count=count)
        return diagonal.T, off.T, xp.max(statuses)

    def gauss_quadrature(self, diagonal, off_diagonal):
        xp = self.xp
        steps, count = diagonal.shape
        if steps < 1 or off_diagonal.shape != (steps - 1, count):
            raise ValueError("Gauss quadrature needs columns of lengths steps and steps − 1")
        dtype = xp.result_type(diagonal, off_diagonal)
        if not xp.isdtype(dtype, ("real floating", "complex floating")):
            dtype = xp.asarray(0.0).dtype
        diagonal, off_diagonal = xp.astype(diagonal, dtype), xp.astype(off_diagonal, dtype)
        if count == 0:
            empty = xp.real(diagonal)
            return empty, empty

        def column(d, e):
            nodes, vectors = self.eigenpairs(self._jacobi_matrix(d, e), steps, largest=False)
            weights = xp.abs(vectors[0]) ** 2
            return nodes, xp.where(xp.isfinite(nodes), weights, float("nan"))

        mapper = self.sequential_map or self.map
        nodes, weights = mapper(column, diagonal.T, off_diagonal.T, count=count)
        return nodes.T, weights.T

    def _log_projection_gradient(self, diagonal, off):
        # L_log(T; e1 e1ᵀ) by the spectral divided differences of log.
        xp = self.xp
        nodes, vectors = self.eigenpairs(self._jacobi_matrix(diagonal, off), len(diagonal), False)
        valid = xp.all((nodes > 0) & xp.isfinite(nodes))
        nodes = xp.where(valid, nodes, 1)
        low = xp.minimum(nodes[:, None], nodes)
        high = xp.maximum(nodes[:, None], nodes)
        gap = high - low
        close = gap < low
        numerator = xp.where(
            close, xp.log1p(xp.where(close, gap, 0) / low), xp.log(high) - xp.log(low)
        )
        slope = xp.where(gap == 0, 1 / low, numerator / self.unit(gap))
        weighted = vectors * vectors[0]
        return weighted @ slope @ weighted.T, valid

    def _log_basis_correction(self, action, projection, gradient, left):
        # Write Q for the Krylov basis with columns q_j, and G = L_log(T;e₁e₁ᵀ).
        # Varying the projected quadratic form gives ⟨QG, dA Q⟩ plus
        # 2 Re ∑ G[last,j] rᴴ dq_j, since AQ − QT = r e_lastᵀ.
        # Expand dq_j by the three-term polynomials with their coefficients
        # held fixed; this backward sweep collects the coefficients of dA q_i.
        xp = self.xp
        basis, diagonal, off = projection.vectors, projection.diagonal, projection.beta
        steps, n = basis.shape
        rows = xp.arange(steps, device=getattr(basis, "device", None))
        residual = projection.next_vector * off[-1]
        first = residual * (gradient[-1, -1] / off[-2])
        initial = self.set_at(left, steps - 2, left[-2] + 2 * first)

        def step(state):
            i, following, later, accumulated, outcome = state
            image, action_status = action(following)
            current = (
                self.row(gradient[-1], i + 1) * residual
                + (image - self.row(diagonal, i + 1) * following)
                - self.row(off, i + 1) * later
            )
            # A^p r is orthogonal to the first steps-p basis vectors.
            # Remove roundoff there before dividing by a small subdiagonal.
            current = self._lanczos_orthogonal(basis, current, rows <= i + 1) / self.row(off, i)
            accumulated = self.set_at(accumulated, i, self.row(accumulated, i) + 2 * current)
            return (
                i - 1,
                current,
                following,
                accumulated,
                xp.maximum(outcome, action_status),
            )

        i = self.zeros((), basis, xp.int32) + (steps - 3)
        _, _, _, result, outcome = self.while_loop(
            lambda s: s[0] >= 0,
            step,
            (i, first, self.zeros((n,), basis), initial, projection.status),
        )
        return result, outcome

    def log_quadrature_factors(self, action, starts, *, steps):
        xp = self.xp
        steps = int(steps)
        n, count = starts.shape
        if not count:
            return starts, starts, self.zeros((), starts, xp.int32)

        def column(start):
            projection = self._quadrature_basis(action, start, steps)
            basis, diagonal, off = projection.vectors, projection.diagonal, projection.beta
            status = projection.status
            gradient, valid = self._log_projection_gradient(diagonal, off[:-1])
            gradient = xp.astype(gradient, start.dtype)
            left = gradient @ basis

            if 1 < steps < n:
                left, status = self.cond(
                    valid & (off[-1] > 0),
                    lambda: self._log_basis_correction(action, projection, gradient, left),
                    lambda: (left, status),
                )
            # Split the starting mass between the two factors; its square may overflow.
            scale = projection.start_scale
            relative_norm = self.norm(start / self.unit(scale))
            left = (relative_norm * left) * scale
            right = (relative_norm * basis) * scale
            valid = valid & xp.all(xp.isfinite(left)) & xp.all(xp.isfinite(right))
            return (
                xp.where(valid, left, float("nan")),
                right,
                xp.maximum(status, xp.where(valid, status, 2)),
            )

        mapper = self.sequential_map or self.map
        left, right, statuses = mapper(column, starts.T, count=count)
        return (
            left.reshape((count * steps, n)).T,
            right.reshape((count * steps, n)).T,
            xp.max(statuses),
        )

    def taylor_exp_action(self, action, rhs, bound, *, rtol, max_terms, scale):
        xp = self.xp
        rhs = self.asarray(rhs)
        ok = self.zeros((), rhs, xp.int32)
        good = self.zeros((rhs.shape[1],), rhs, xp.bool) | True
        alpha = bound / scale

        def stage(state):
            j, value, iterations, passed, status = state
            initial = (ok, value, value, self.lengths(value), self.lengths(value) == 0, status)

            def term_step(inner):
                degree, total, term, previous, converged, status = inner
                image, outcome = action(term)
                degree = degree + 1
                term = image / (scale * degree)
                length = self.lengths(term)
                total = total + term
                ratio = alpha / (degree + 1)
                # Bound the omitted terms by the geometric majorant where available.
                tail = xp.where(
                    ratio < 1, ratio * length / xp.where(ratio < 1, 1 - ratio, 1), float("inf")
                )
                error = xp.where(xp.isfinite(alpha), tail, previous + length)
                error = xp.where(length == 0, 0, error)
                size = self.lengths(total)
                done = (error <= rtol / scale * size) & xp.isfinite(size)
                return degree, total, term, length, done, xp.maximum(status, outcome)

            degree, value, _, _, converged, status = self.while_loop(
                lambda s: (s[0] < max_terms) & ~xp.all(s[-2]) & (s[-1] == 0),
                term_step,
                initial,
            )
            return j + 1, value, iterations + degree, passed & converged, status

        _, value, iterations, passed, status = self.while_loop(
            lambda s: (s[0] < scale) & (s[-1] == 0),
            stage,
            (ok, rhs, ok, good, ok),
        )
        return value, passed, iterations, status

    def chebyshev_stream(self, action, vector, *, coefficients):
        """Accumulate all series while retaining only two recurrence vectors."""
        xp = self.xp
        vector = self.asarray(vector)
        degree = len(coefficients) - 1
        count = len(coefficients[0])
        data = xp.asarray(coefficients, dtype=vector.dtype, device=getattr(vector, "device", None))
        shape = (count,) + (1,) * vector.ndim
        total = xp.reshape(data[0], shape) * vector
        zero = self.zeros((), vector, xp.int32)

        def advance(state):
            j, previous, current, total, status = state
            image, outcome = action(current)
            following = xp.where(j == 0, image, 2 * image - previous)
            weights = xp.reshape(data[j + 1], shape)
            total = total + weights * xp.where(weights != 0, following, 0)
            return j + 1, current, following, total, xp.maximum(status, outcome)

        _, _, _, total, status = self.while_loop(
            lambda s: (s[0] < degree) & (s[-1] == 0),
            advance,
            (zero, vector, vector, total, zero),
        )
        return total, status
