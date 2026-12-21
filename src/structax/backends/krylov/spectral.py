"""Krylov eigenproblems and low-rank factorizations."""

from collections.abc import Callable
from typing import Any

from .base import Recurrence


class Spectral(Recurrence):
    # Backend operations supplied by Krylov.
    xp: Any
    asarray: Callable
    cond: Callable
    set_at: Callable
    while_loop: Callable

    def pivoted_cholesky(self, action, diagonal, *, rank):
        xp = self.xp
        diagonal = self.asarray(diagonal)
        if (
            diagonal.ndim != 1
            or not 1 <= rank < diagonal.shape[0]
            or not xp.isdtype(diagonal.dtype, ("real floating", "complex floating"))
        ):
            raise ValueError("Pivoted Cholesky needs a floating diagonal and a smaller rank")
        n = diagonal.shape[0]
        rows = xp.arange(n, device=getattr(diagonal, "device", None))
        real = xp.real(diagonal)
        ok = self.zeros((), diagonal, xp.int32)
        scale = xp.max(xp.abs(diagonal))
        eps = xp.finfo(real.dtype).eps
        cutoff = (8 * n * eps) * scale
        finite = xp.all(xp.isfinite(diagonal))
        consistent = xp.all(real >= -cutoff)
        if xp.isdtype(diagonal.dtype, "complex floating"):
            consistent = consistent & xp.all(xp.abs(xp.imag(diagonal)) <= cutoff)

        def next_column(state):
            j, remaining, used, factor, consistent, finite, status = state
            pivot = xp.argmax(xp.where(used, -1, remaining))
            unit = xp.astype(rows == pivot, diagonal.dtype)
            (column, adjoint_column), action_status = action(unit)
            pivot_value = xp.sum(unit * remaining)
            pivot_value = xp.real(pivot_value)
            previous = xp.conj(factor @ unit)
            residual = column - previous @ factor
            active = pivot_value > cutoff
            root = xp.sqrt(xp.where(active, pivot_value, 1))
            new = xp.where(active & ~used, residual / root, 0)
            updated = remaining - xp.abs(new) ** 2
            column_scale = xp.maximum(scale, xp.max(xp.abs(column)))
            symmetric = xp.all(xp.abs(column - adjoint_column) <= (8 * n * eps) * column_scale)
            # A vanishing Schur pivot of a PSD matrix has a vanishing column.
            possible = xp.all(updated >= -cutoff) & (active | xp.all(xp.abs(residual) <= cutoff))
            finite = finite & xp.all(xp.isfinite(column) & xp.isfinite(adjoint_column))
            used = used | (rows == pivot)
            remaining = xp.where(used, 0, xp.maximum(updated, 0))
            factor = self.set_at(factor, j, new)
            return (
                j + 1,
                remaining,
                used,
                factor,
                consistent & symmetric & possible,
                finite,
                (xp.maximum(status, action_status)),
            )

        initial = (
            ok,
            xp.maximum(real, 0),
            self.zeros((n,), diagonal, xp.bool),
            self.zeros((rank, n), diagonal),
            consistent,
            finite,
            ok,
        )
        _, remaining, _, factor, consistent, finite, status = self.while_loop(
            lambda s: (s[0] < rank) & s[4] & s[5] & (s[6] == 0), next_column, initial
        )
        return (
            factor.T,
            xp.where(finite, xp.max(remaining), float("nan")),
            (consistent | ~finite),
            status,
        )

    def lanczos(self, action, start, *, k, largest, rtol, max_iterations):
        xp = self.xp
        start = self.asarray(start)
        if start.ndim != 1 or not 1 <= k <= start.shape[0] or min(max_iterations, rtol) < 0:
            raise ValueError(
                "Lanczos needs a vector, 1 ≤ k ≤ n, and nonnegative tolerance and limit"
            )
        n, size = start.shape[0], min(start.shape[0], max_iterations)
        real = xp.real(start)
        if size == 0:
            ok = self.zeros((), start, xp.int32)
            return (
                self.zeros((k,), real) + float("nan"),
                self.zeros((n, k), start),
                self.zeros((k,), real, xp.bool),
                ok,
                ok,
            )
        basis = self._lanczos_basis(action, start, size, restart_at_breakdown=True)
        projection = self._jacobi_matrix(basis.diagonal, basis.beta[:-1])
        count = min(k, size)
        values, rotations = self.eigenpairs(projection, count, largest)
        vectors = basis.vectors.T @ xp.astype(rotations, start.dtype)
        images, final_status = self.block_action(action, vectors)
        _, passed = self.ritz_residual(values, vectors, images, rtol)
        status = xp.maximum(basis.status, final_status)
        passed = passed & (basis.start_scale > 0) & xp.isfinite(basis.start_scale) & (status == 0)
        if size < k:
            missing = k - size
            values = xp.concat((values, self.zeros((missing,), real) + float("nan")))
            passed = xp.concat((passed, self.zeros((missing,), real, xp.bool)))
            vectors = xp.concat((vectors, self.zeros((n, missing), start)), axis=1)
        return values, vectors, passed, basis.length, status

    def lobpcg(self, action, start, precondition=None, *, largest, rtol, max_iterations):
        xp = self.xp
        start = self.asarray(start)
        if (
            start.ndim != 2
            or not 1 <= start.shape[1] <= start.shape[0]
            or min(rtol, max_iterations) < 0
        ):
            raise ValueError(
                "LOBPCG needs 1 ≤ k ≤ n starting columns and nonnegative tolerance and limit"
            )
        n, k = start.shape
        eps = xp.finfo(xp.real(start).dtype).eps
        ok = self.zeros((), start, xp.int32)
        valid = xp.all(xp.isfinite(start))
        normalized = start / self.unit(self.lengths(start))
        x, triangular = xp.linalg.qr(xp.where(valid, normalized, 0), mode="reduced")
        valid = valid & xp.all(xp.abs(xp.linalg.diagonal(triangular)) > eps * n)
        ax, status = self.block_action(action, x)
        values, rotation = self.eigenpairs(xp.conj(x.T) @ ax, k, largest)
        x, ax = x @ rotation, ax @ rotation
        residual, passed = self.ritz_residual(values, x, ax, rtol)

        def active(s):
            steps, _, _, _, _, _, passed, valid, status = s
            return (steps < max_iterations) & ~xp.all(passed) & valid & (status == 0)

        def improve(s):
            steps, _, x, ax, previous, residual, passed, _, status = s
            residual = xp.where(passed, 0, residual)
            w, m_status = (
                self.block_action(precondition, residual) if precondition else (residual, ok)
            )
            # Use the nonredundant part of span{M r, P} orthogonal to X. The SVD
            # only concerns this thin trial block, including when 3k exceeds n.
            extra = xp.concat(
                (w / self.unit(self.lengths(w)), previous / self.unit(self.lengths(previous))),
                axis=1,
            )
            extra = extra - x @ (xp.conj(x.T) @ extra)
            extra = extra - x @ (xp.conj(x.T) @ extra)
            finite = xp.all(xp.isfinite(extra))
            u, singular, _ = xp.linalg.svd(xp.where(finite, extra, 0), full_matrices=False)
            keep = singular > (eps**0.5) * xp.maximum(singular[0], xp.ones_like(singular[0]))
            u = xp.where(keep, u, 0)
            u = u - x @ (xp.conj(x.T) @ u)
            u = xp.where(keep, u / self.unit(self.lengths(u)), 0)
            au, a_status = self.block_action(action, u)
            basis, images = xp.concat((x, u), axis=1), xp.concat((ax, au), axis=1)
            projected = xp.conj(basis.T) @ images
            # Inactive columns have no basis vector. Put them beyond the spectrum
            # of the normalized local Rayleigh quotient to keep static array shapes.
            scale = self.unit(xp.max(xp.abs(projected)))
            active_columns = xp.concat((xp.ones_like(passed), keep))
            i = xp.arange(active_columns.shape[0], device=getattr(start, "device", None))
            bound = active_columns.shape[0] + 1
            outside = xp.where((i[:, None] == i) & ~active_columns, -bound if largest else bound, 0)
            values, coordinates = self.eigenpairs(
                projected / scale + xp.astype(outside, projected.dtype), k, largest
            )
            values = values * scale
            x, ax = basis @ coordinates, images @ coordinates
            direction = u @ coordinates[k:, :]
            residual, passed = self.ritz_residual(values, x, ax, rtol)
            return (
                steps + 1,
                values,
                x,
                ax,
                direction,
                residual,
                passed,
                finite & xp.all(xp.isfinite(values)),
                xp.maximum(status, xp.maximum(m_status, a_status)),
            )

        initial = (ok, values, x, ax, xp.zeros_like(x), residual, passed, valid, status)
        steps, values, x, _, _, _, _, valid, status = self.while_loop(active, improve, initial)
        images, final_status = self.block_action(action, x)
        _, passed = self.ritz_residual(values, x, images, rtol)
        status = xp.maximum(status, final_status)
        return values, x, passed & valid & (status == 0), steps, status

    def _arnoldi_expand(
        self, action, basis, images, seed, first, *, complete, function_action=False
    ):
        xp = self.xp
        width, n = basis.shape
        eps = xp.finfo(xp.real(seed).dtype).eps
        ok = self.zeros((), seed, xp.int32)
        links = self.zeros((width if function_action else 0,), xp.real(seed))
        initial = (first, basis, images, seed, xp.isfinite(self.norm(seed)), ok, links)

        def extend(state):
            j, basis, images, seed, _, status, links = state
            basis = self.set_at(basis, j, seed)
            image, outcome = action(seed)
            images = self.set_at(images, j, image)

            def orthogonal(vector):
                for _ in range(2):
                    vector = vector - (xp.conj(basis) @ vector) @ basis
                return vector

            residual = orthogonal(image)
            length = self.norm(residual)
            resolved = length > 4 * eps * n * self.norm(image)
            direction = residual / self.unit(length)
            if function_action:
                # Iterate reorthogonalization if normalization exposes
                # cancellation along Q. The norm ratio triggers another
                # pass, never truncation of a small nonzero link.
                def refine(state):
                    vector, size, _ = state
                    fresh = orthogonal(vector)
                    ratio = self.norm(fresh)
                    size = size * ratio
                    return fresh / self.unit(ratio), size, (size > 0) & (ratio < 0.5)

                refine_next = ~resolved & (length > 0) & (j + 1 < width)
                direction, length, _ = self.while_loop(
                    lambda state: state[2], refine, (direction, length, refine_next)
                )
                resolved = length > 0
                links = self.set_at(links, j, length)
            if complete:

                def complement():
                    leverage = xp.sum(xp.abs(basis) ** 2, axis=0)
                    rows = xp.arange(n, device=getattr(seed, "device", None))
                    fresh = orthogonal(xp.astype(rows == xp.argmin(leverage), seed.dtype))
                    return fresh / self.unit(self.norm(fresh))

                direction = self.cond(resolved | (j + 1 == width), lambda: direction, complement)
            seed = xp.where(j + 1 == width, residual, direction)
            return (
                j + 1,
                basis,
                images,
                seed,
                resolved | complete,
                xp.maximum(status, outcome),
                links,
            )

        return self.while_loop(
            lambda state: (state[0] < width) & state[4] & (state[5] == 0), extend, initial
        )

    def arnoldi_projection(self, action, start, *, width, function_action=False):
        xp = self.xp
        basis = self.zeros((width, start.shape[0]), start)
        ok = self.zeros((), start, xp.int32)
        norm = self.norm(start)
        seed = xp.where(norm > 0, start / self.unit(norm), float("nan"))
        count, basis, images, _, _, status, links = self._arnoldi_expand(
            action,
            basis,
            self.zeros(basis.shape, basis),
            seed,
            ok,
            complete=function_action,
            function_action=function_action,
        )
        return basis.T, images.T, links if function_action else count, status

    def _schur_order(self, values, largest):
        xp = self.xp
        magnitude = xp.abs(values)
        tol = 64 * max(1, values.shape[0]) * xp.finfo(magnitude.dtype).eps * xp.max(magnitude)
        mag_diff = magnitude[:, None] - magnitude[None, :]
        re_diff = xp.real(values)[:, None] - xp.real(values)[None, :]
        im_diff = xp.imag(values)[:, None] - xp.imag(values)[None, :]
        mag_before = (mag_diff > tol) if largest else (mag_diff < -tol)
        mag_tie = xp.abs(mag_diff) <= tol
        re_before = re_diff > tol
        re_tie = xp.abs(re_diff) <= tol
        im_before = im_diff > 0
        precedes = mag_before | (mag_tie & (re_before | (re_tie & im_before)))
        rank = xp.sum(xp.astype(precedes, xp.int32), axis=0)
        return xp.argsort(rank, stable=True)

    def _reorder_schur(self, core, rotation, order):
        """Move the selected invariant subspace by adjacent unitary swaps."""
        xp = self.xp
        n = core.shape[0]
        rows = xp.arange(n, device=getattr(core, "device", None))
        ranks = xp.argsort(order)
        zero = self.zeros((), order)

        def sweep(state):
            stage, core, rotation, ranks = state
            following = xp.roll(ranks, -1, axis=0)
            starts = (rows < n - 1) & (rows % 2 == stage % 2) & (ranks > following)
            ends = xp.roll(starts, 1, axis=0)
            diagonal = xp.linalg.diagonal(core)
            x = xp.concat((xp.linalg.diagonal(core[:, 1:]), xp.zeros_like(diagonal[:1])))
            y = xp.roll(diagonal, -1, axis=0) - diagonal
            scale = self.unit(xp.maximum(xp.abs(x), xp.abs(y)))
            x, y = x / scale, y / scale
            length = xp.sqrt(xp.abs(x) ** 2 + xp.abs(y) ** 2)
            x, y = x / self.unit(length), y / self.unit(length)
            x = xp.where(length > 0, x, 1)
            partner = rows + xp.where(starts, 1, xp.where(ends, -1, 0))
            direct = xp.where(starts, x, xp.where(ends, xp.conj(xp.roll(x, 1, axis=0)), 1))
            off = xp.where(starts, y, xp.where(ends, -xp.conj(xp.roll(y, 1, axis=0)), 0))

            def rotate(value):
                return value * direct + value[:, partner] * off

            core = xp.conj(rotate(xp.conj(rotate(core).T)).T)
            return stage + 1, xp.triu(core), rotate(rotation), ranks[partner]

        return self.while_loop(lambda s: s[0] < n, sweep, (zero, core, rotation, ranks))[2]

    def _schur_eigenvectors(self, core, indices):
        """Back-substitute selected right eigenvectors of a complex Schur core."""
        xp = self.xp
        width = core.shape[0]
        count = indices.shape[0]
        diagonal = xp.linalg.diagonal(core)
        values = diagonal[indices]
        coordinates = self.zeros((width, count), core)
        row = self.zeros((), core, xp.int32) + width
        eps = xp.finfo(xp.real(core).dtype).eps
        valid = xp.isfinite(values)

        def solve(state):
            row, coordinates, valid = state
            row = row - 1
            terms = core[row] @ coordinates
            gap = values - diagonal[row]
            separated = xp.abs(gap) > 8 * width * eps
            resolved = xp.abs(terms) <= 8 * width * eps * xp.maximum(1, self.lengths(coordinates))
            valid = valid & ((row >= indices) | separated | resolved)
            entry = terms / xp.where(separated, gap, 1)
            entry = xp.where((row < indices) & separated, entry, row == indices)
            coordinates = self.set_at(coordinates, row, entry)
            return row, coordinates / xp.maximum(1, xp.abs(entry)), valid

        _, coordinates, valid = self.while_loop(
            lambda s: s[0] > 0, solve, (row, coordinates, valid)
        )
        return values, coordinates, valid

    def restarted_arnoldi(
        self, action, start, *, width, count, retain, cycles, largest, rtol, schur
    ):
        xp = self.xp
        basis = self.zeros((width, start.shape[0]), start)
        images = self.zeros(basis.shape, basis)
        zero = self.zeros((), start, xp.int32)
        first = start / self.unit(self.norm(start))
        empty = self.zeros((width, width), start)
        scale = self.zeros((), xp.real(start)) + 1

        def cycle(state):
            j, steps, basis, images, seed, _, _, _, status = state
            begin = xp.where(j == 0, zero, retain)
            length, basis, images, residual, _, outcome, _ = self._arnoldi_expand(
                action, basis, images, seed, begin, complete=True
            )
            projected = xp.conj(basis) @ images.T
            scale = self.unit(xp.max(xp.abs(projected)))
            core, rotation, schur_status = schur(projected / scale)
            status = xp.maximum(status, xp.maximum(outcome, schur_status))

            def restart():
                order = self._schur_order(xp.linalg.diagonal(core), largest)
                retained = self._reorder_schur(core, rotation, order)[:, :retain].T
                # An invariant subspace needs a fresh direction rather than a zero seed.
                norm = self.norm(residual)
                leverage = xp.sum(xp.abs(basis) ** 2, axis=0)
                rows = xp.arange(start.shape[0], device=getattr(start, "device", None))
                fresh = xp.astype(rows == xp.argmin(leverage), seed.dtype)
                residual_direction = xp.where(norm > 0, residual / self.unit(norm), fresh)
                q, aq = retained @ basis, retained @ images
                for _ in range(2):
                    residual_direction = residual_direction - (xp.conj(q) @ residual_direction) @ q
                q = xp.concat((q, xp.zeros_like(basis[retain:])), axis=0)
                aq = xp.concat((aq, xp.zeros_like(images[retain:])), axis=0)
                return q, aq, residual_direction / self.unit(self.norm(residual_direction))

            basis, images, seed = self.cond(
                (j + 1 < cycles) & (status == 0), restart, lambda: (basis, images, seed)
            )
            return j + 1, steps + length - begin, basis, images, seed, core, rotation, scale, status

        initial = (zero, zero, basis, images, first, empty, empty, scale, zero)
        _, steps, basis, _, _, core, rotation, scale, status = self.while_loop(
            lambda s: (s[0] < cycles) & (s[-1] == 0), cycle, initial
        )
        diagonal = xp.linalg.diagonal(core)
        indices = self._schur_order(diagonal, largest)[:count]
        values, coordinates, resolved = self._schur_eigenvectors(core, indices)
        vectors = basis.T @ (rotation @ coordinates)
        vectors = vectors / self.unit(self.lengths(vectors))
        images, outcome = self.block_action(action, vectors)
        residual = self.lengths(images / scale - vectors * values)
        actual_values = values * scale
        eps = xp.finfo(xp.real(start).dtype).eps
        unit = xp.abs(self.lengths(vectors) - 1) <= 8 * start.shape[0] * eps
        valid = xp.all(
            resolved
            & unit
            & xp.isfinite(actual_values)
            & (residual <= rtol * xp.max(xp.abs(diagonal)))
        )
        status = xp.maximum(xp.maximum(status, outcome), xp.where(valid, zero, 1))
        return actual_values, vectors, steps, status

    def generalized_lobpcg(
        self, action, metric, start, precondition=None, *, largest, rtol, max_iterations
    ):
        xp = self.xp
        n, k = start.shape
        eps = xp.finfo(xp.real(start).dtype).eps
        ok = self.zeros((), start, xp.int32)
        real = xp.real(start)
        zero = self.zeros(start.shape, start)

        def gram(left, right):
            return xp.conj(left.T) @ right

        def symmetric(projected):
            scale = xp.max(xp.abs(projected))
            return xp.all(xp.abs(projected - xp.conj(projected.T)) <= 32 * n * eps * scale)

        def metric_basis(v, mv):
            projected = gram(v, mv)
            scale = self.unit(xp.max(xp.abs(projected)))
            finite = xp.all(xp.isfinite(projected))
            nodes, rotation = xp.linalg.eigh(xp.where(finite, projected / scale, 0))
            threshold = 16 * n * eps
            keep = nodes > threshold
            factor = xp.where(keep, 1 / xp.sqrt(xp.where(keep, nodes, 1) * scale), 0)
            transform = rotation * factor
            # A resolvably negative metric Rayleigh quotient refutes the promise.
            positive = symmetric(projected) & ~xp.any(nodes < -threshold)
            status = xp.where(finite & ~positive, 3, ok)
            return v @ transform, mv @ transform, keep, status

        def ritz(q, aq, active):
            projected = gram(q, aq)
            scale = self.unit(xp.max(xp.abs(projected)))
            rows = xp.arange(q.shape[1], device=getattr(q, "device", None))
            edge = q.shape[1] + 1
            outside = xp.where((rows[:, None] == rows) & ~active, -edge if largest else edge, 0)
            values, coordinates = self.eigenpairs(projected / scale + outside, k, largest)
            status = xp.where(symmetric(projected), ok, 3)
            return values * scale, coordinates, status

        def residuals(values, ax, mx):
            target = mx * values
            residual = ax - target
            scale = self.lengths(ax) + self.lengths(target)
            passed = self.lengths(residual) <= rtol * scale
            return residual, passed & xp.isfinite(scale)

        q, _ = xp.linalg.qr(start, mode="reduced")
        mq, ms = self.block_action(metric, q)
        q, mq, active, promise = metric_basis(q, mq)
        aq, ks = self.block_action(action, q)
        values, coordinates, symmetry = ritz(q, aq, active)
        x, ax, mx = q @ coordinates, aq @ coordinates, mq @ coordinates
        status = xp.maximum(xp.maximum(ms, ks), xp.maximum(promise, symmetry))
        status = xp.maximum(status, xp.where(xp.all(active), ok, 2))
        residual, passed = residuals(values, ax, mx)

        def step(state):
            j, _, x, ax, mx, previous, residual, passed, status = state
            residual = xp.where(passed, 0, residual)
            w, ps = self.block_action(precondition, residual) if precondition else (residual, ok)
            extra = xp.concat(
                (w / self.unit(self.lengths(w)), previous / self.unit(self.lengths(previous))),
                axis=1,
            )
            me, ms = self.block_action(metric, extra)
            for _ in range(2):
                coordinates = gram(x, me)
                extra, me = extra - x @ coordinates, me - mx @ coordinates
            u, mu, keep, promise = metric_basis(extra, me)
            au, ks = self.block_action(action, u)
            q, aq, mq = (
                xp.concat((x, u), axis=1),
                xp.concat((ax, au), axis=1),
                xp.concat((mx, mu), axis=1),
            )
            active = xp.concat((xp.ones_like(passed), keep))
            values, coordinates, symmetry = ritz(q, aq, active)
            x, ax, mx = q @ coordinates, aq @ coordinates, mq @ coordinates
            residual, passed = residuals(values, ax, mx)
            for outcome in (ps, ms, ks, promise, symmetry):
                status = xp.maximum(status, outcome)
            return j + 1, values, x, ax, mx, u @ coordinates[k:], residual, passed, status

        initial = (ok, values, x, ax, mx, zero, residual, passed, status)
        steps, values, x, _, _, _, _, passed, status = self.while_loop(
            lambda s: (s[0] < max_iterations) & ~xp.all(s[-2]) & (s[-1] == 0),
            step,
            initial,
        )
        return xp.astype(values, real.dtype), x, steps, status
