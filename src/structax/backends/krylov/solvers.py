"""Krylov linear solvers."""

from typing import Any, NamedTuple

from .base import Recurrence
from .sizing import krylov_width


class _BatchedCG(NamedTuple):
    step: Any
    value: Any
    residual: Any
    direction: Any
    rho: Any
    initial_rho: Any
    m_scale: Any
    inverse_alpha: Any
    active: Any
    solving: Any
    iterations: Any
    diagonal: Any
    off_diagonal: Any
    status: Any


class _BiCGSTAB(NamedTuple):
    step: Any
    value: Any
    residual: Any
    direction: Any
    image: Any
    rho: Any
    alpha: Any
    omega: Any
    error: Any
    status: Any


class _BlockSolve(NamedTuple):
    step: Any
    value: Any
    residual: Any
    directions: Any
    images: Any
    used: Any
    done: Any
    iterations: Any
    status: Any
    frontier: Any


class _CGColumns(NamedTuple):
    value: Any
    residual: Any
    direction: Any
    rho: Any
    m_scale: Any
    iterations: Any
    active: Any
    status: Any


class _LanczosColumns(NamedTuple):
    vector: Any
    basis: Any
    diagonal: Any
    off_diagonal: Any
    active: Any
    status: Any


class _LSMR(NamedTuple):
    steps: Any
    u: Any
    v: Any
    alpha: Any
    alpha_bar: Any
    zeta_bar: Any
    rho: Any
    rho_bar: Any
    cosine_bar: Any
    sine_bar: Any
    h: Any
    h_bar: Any
    x: Any
    h_coefficient: Any
    ah_previous: Any
    ah_bar: Any
    residual: Any
    bound: Any
    norm_direction: Any
    done: Any
    status: Any


class _MINRES(NamedTuple):
    steps: Any
    value: Any
    image: Any
    previous: Any
    residual: Any
    preconditioned: Any
    beta: Any
    previous_beta: Any
    previous_direction: Any
    direction: Any
    previous_image: Any
    direction_image: Any
    cosine: Any
    sine: Any
    next_diagonal: Any
    second_diagonal: Any
    tail: Any
    error: Any
    status: Any


class _ShiftedGMRES(NamedTuple):
    step: Any
    basis: Any
    rotations: Any
    directions: Any
    tail: Any
    value: Any
    iterations: Any
    active: Any
    status: Any


class Solvers(Recurrence):
    def code(self, mask, ok, bad):
        """A status code chosen by `mask`, in the dtype every status carries.

        Two Python integers would take the backend's default integer dtype, which
        a compiled loop or branch refuses to mix with int32 state.
        """
        xp = self.xp
        return xp.astype(xp.where(mask, ok, bad), xp.int32)

    def accepted(self, image, rhs, rtol, atol, status):
        """Accept ‖b − A x‖ ≤ rtol ‖b‖ + atol per column, from the original action.

        A recurrence may run on b / max |b| and stop on a scaled threshold. Rows far
        below the largest one and the scaled tolerance can both vanish there, so that
        threshold only ends the iteration. It never decides convergence.
        """
        return self.accuracy.within_tolerance(image, rhs, rtol, atol) & (status == 0)

    def stationary(self, image, rhs, adjoint, bound, rtol, atol, primal):
        """Whether ‖r‖ ≤ atol + `primal` or ‖Aᴴ r‖ ≤ atol + rtol ‖A‖ ‖r‖ for r = b − A x.

        `bound` holds the factors of a lower bound on ‖A‖. The adjoint acts on two scaled
        parts of r, because the physical Aᴴ r can underflow while its tolerance does not.
        """
        accuracy = self.accuracy
        residual = accuracy.residual(image, rhs, (bound,))
        norm = residual.norm
        (upper, status), (lower, last) = (adjoint(vector) for _, vector in residual.parts)
        status = self.xp.maximum(status, last)
        (power, normal), unresolved = accuracy.combine(residual, (upper, lower))
        normal_power, normal_length = accuracy.scaled_length(normal)
        compatible = accuracy.at_most(norm, (atol,), *primal)
        terms = (atol,), (rtol, *bound, norm)
        optimal = accuracy.at_most((power + normal_power, normal_length), *terms)
        optimal = optimal & accuracy.at_most(unresolved, *terms)
        finite = self.xp.isfinite(norm[1]) & self.xp.isfinite(normal_length)
        return (compatible | optimal) & finite, status

    def batched_conjugate_gradient(
        self,
        action,
        b,
        precondition=None,
        *,
        rtol,
        atol,
        max_iterations,
        steps=0,
        probe_columns=None,
    ):
        xp = self.xp
        b = self.asarray(b)
        if b.ndim != 2 or not xp.isdtype(b.dtype, ("real floating", "complex floating")):
            raise ValueError("Batched CG needs a real or complex matrix of right-hand sides")
        n, width = b.shape
        tracked = width if probe_columns is None else probe_columns
        if min(rtol, atol, max_iterations, steps, tracked) < 0 or tracked > width:
            raise ValueError("Invalid batched CG tolerance, iteration limit or probe count")
        start = width - tracked
        real = xp.real(b)
        ok = self.zeros((), b, xp.int32)
        iterations = self.zeros((width,), b, xp.int32)
        diagonal = self.zeros((steps, tracked), real)
        off_diagonal = self.zeros((max(0, steps - 1), tracked), real)
        if not n or not width:
            return b, iterations == 0, iterations, diagonal + 1, off_diagonal, ok

        indices = xp.arange(width, device=getattr(b, "device", None))
        probes = (indices >= start) & (steps > 0)
        solves = (indices < start) | (probe_columns is None)
        scale = self.unit(xp.max(xp.abs(b), axis=0))
        rhs = b / scale
        rhs_norm = self.lengths(rhs)
        threshold = rtol * rhs_norm + atol / scale
        breakdown = n * xp.finfo(real.dtype).eps

        def probing(step, length):
            return (step < steps) & probes & (length > 0)

        def extend(s):
            masked = xp.where(s.active, s.residual, 0)
            z, m_status = precondition(masked) if precondition else (masked, ok)
            direction, rho, beta, m_scale, ready = self._cg_direction(
                masked, z, s.direction, s.rho, s.m_scale, s.step == 0, s.active & (m_status == 0)
            )
            initial_rho = xp.where(s.step == 0, rho, s.initial_rho)
            exhausted = (s.step > 0) & (rho >= 0) & (rho <= breakdown**2 * initial_rho)
            ready = ready & (s.solving | ~exhausted)
            direction = xp.where(ready, direction, 0)
            image, a_status = action(direction)
            alpha, valid = self._cg_step_size(direction, image, rho, ready & (a_status == 0))
            advance = valid & (s.solving | ~solves)
            value = xp.where(advance, s.value + alpha * direction, s.value)
            residual = xp.where(valid, s.residual - alpha * image, s.residual)
            inverse_alpha = xp.where(valid, m_scale / self.unit(alpha), 0)
            diagonal, off = s.diagonal, s.off_diagonal
            if steps and tracked:
                # Write the current diagonal and the preceding off-diagonal. Unused
                # rows are disconnected positive pivots and carry zero quadrature weight.
                entry = xp.where(
                    valid,
                    inverse_alpha + beta * s.inverse_alpha,
                    xp.where(s.active & ~exhausted, float("nan"), 1),
                )[start:]

                def record():
                    return self.set_at(diagonal, s.step, entry)

                diagonal = self.cond(s.step < steps, record, lambda: diagonal)
                if steps > 1:
                    edge = xp.where(valid, xp.sqrt(beta) * s.inverse_alpha, 0)[start:]
                    off = self.cond(
                        (s.step > 0) & (s.step < steps),
                        lambda: self.set_at(off, s.step - 1, edge),
                        lambda: off,
                    )
            length = self.lengths(residual)
            solving = valid & s.solving & (s.step + 1 < max_iterations) & (length > threshold)
            active = valid & (solving | probing(s.step + 1, length))
            return _BatchedCG(
                s.step + 1,
                value,
                residual,
                direction,
                rho,
                initial_rho,
                m_scale,
                inverse_alpha,
                active,
                solving,
                s.iterations + xp.astype(advance, xp.int32),
                diagonal,
                off,
                xp.maximum(s.status, xp.maximum(m_status, a_status)),
            )

        zeros = xp.zeros_like(b)
        empty = self.zeros((width,), real)
        solving = (max_iterations > 0) & solves & (rhs_norm > threshold)
        if steps and tracked:
            diagonal = xp.where(xp.isfinite(rhs_norm[start:]), diagonal, float("nan"))
        initial = _BatchedCG(
            ok,
            zeros,
            rhs,
            zeros,
            empty,
            empty,
            empty + 1,
            empty,
            solving | probing(ok, rhs_norm),
            solving,
            iterations,
            diagonal + 1,
            off_diagonal,
            ok,
        )
        s = self.while_loop(
            lambda state: xp.any(state.active) & (state.status == 0), extend, initial
        )
        x = s.value * scale
        image, final_status = action(x)
        status = xp.maximum(s.status, final_status)
        converged = self.accepted(image, b, rtol, atol, status)
        return x, converged, s.iterations, s.diagonal, s.off_diagonal, status

    def cg_lanczos(
        self,
        rhs,
        starts,
        initial_status,
        action,
        solve_action,
        precondition,
        probe_action=None,
        *,
        rtol,
        atol,
        max_iterations,
        steps,
    ):
        """Batch PCG and Lanczos while both need A, then finish the longer recurrence."""
        xp = self.xp
        n, solves = rhs.shape
        probes = starts.shape[1]
        ok = self.zeros((), rhs, xp.int32)
        counts = self.zeros((solves,), rhs, xp.int32)
        scale = self.unit(xp.max(xp.abs(rhs), axis=0))
        residual = rhs / scale
        lengths = self.lengths(residual)
        tolerance = rtol * lengths + atol / scale
        zeros = xp.zeros_like(rhs)

        def direction(cg):
            masked = xp.where(cg.active, cg.residual, 0)

            def apply_m():
                z, failure = precondition(masked)
                return z, xp.broadcast_to(failure, (solves,))

            z, failure = self.cond(xp.any(cg.active), apply_m, lambda: (zeros, counts))
            status = xp.maximum(cg.status, xp.where(cg.active, failure, 0))
            p, next_rho, _, m_scale, ready = self._cg_direction(
                masked,
                z,
                cg.direction,
                cg.rho,
                cg.m_scale,
                cg.iterations == 0,
                cg.active & (status == 0),
            )
            return cg._replace(
                direction=p, rho=next_rho, m_scale=m_scale, active=ready, status=status
            )

        def advance(cg, image, failure):
            alpha, valid = self._cg_step_size(
                cg.direction, image, cg.rho, cg.active & (failure == 0)
            )
            x = xp.where(valid, cg.value + alpha * cg.direction, cg.value)
            r = xp.where(valid, cg.residual - alpha * image, cg.residual)
            count = cg.iterations + xp.astype(cg.active, xp.int32)
            status = xp.maximum(cg.status, xp.where(cg.active, failure, 0))
            active = valid & (count < max_iterations) & (self.lengths(r) > tolerance)
            return cg._replace(value=x, residual=r, iterations=count, active=active, status=status)

        def project(j, lanczos, image, failure):
            q, basis, diagonal, off, active, status = lanczos
            vectors = self.set_at(basis, (slice(None), j), xp.where(active[:, None], q, 0))
            alpha, rest, beta, resolved = self._lanczos_projection(vectors, q, image.T)
            entry = xp.where((failure == 0) & xp.isfinite(beta), alpha, float("nan"))
            diagonal = self.set_at(diagonal, j, xp.where(active, entry, diagonal[0]))
            resolved = active & (failure == 0) & resolved
            off = self.set_at(off, j, xp.where(resolved, beta, 0))
            status = xp.maximum(status, xp.where(active, failure, 0))
            return _LanczosColumns(
                rest / self.unit(beta)[:, None],
                vectors,
                diagonal,
                off,
                resolved & (j + 1 < steps),
                status,
            )

        cg = _CGColumns(
            zeros,
            residual,
            zeros,
            xp.ones_like(lengths),
            xp.ones_like(lengths),
            counts,
            (max_iterations > 0) & (lengths > tolerance) & (initial_status == 0),
            xp.broadcast_to(initial_status, (solves,)),
        )
        norms = self.lengths(starts)
        # Each probe keeps contiguous basis vectors for its two projection passes.
        basis = self.zeros((probes, steps, n), starts)
        diagonal = self.zeros((steps, probes), xp.real(starts)) + 1
        diagonal = xp.where(xp.isfinite(norms), diagonal, float("nan"))
        lanczos = _LanczosColumns(
            (starts / self.unit(norms)).T,
            basis,
            diagonal,
            xp.zeros_like(diagonal),
            (norms > 0) & xp.isfinite(norms),
            self.zeros((probes,), starts, xp.int32),
        )
        overlap = min(steps, max_iterations)

        def together(state):
            j, cg, lanczos = state
            cg = direction(cg)
            q = xp.where(lanczos.active, lanczos.vector.T, 0)
            image, failure = action(xp.concat((cg.direction, q), axis=1))
            failure = xp.broadcast_to(failure, (solves + probes,))
            cg = advance(cg, image[:, :solves], failure[:solves])
            lanczos = self.cond(
                xp.any(lanczos.active),
                lambda: project(j, lanczos, image[:, solves:], failure[solves:]),
                lambda: lanczos,
            )
            return j + 1, cg, lanczos

        def active(state):
            j, cg, lanczos = state
            return (j < overlap) & (xp.any(cg.active) | xp.any(lanczos.active))

        j, cg, lanczos = self.while_loop(active, together, (ok, cg, lanczos))
        if max_iterations > steps:

            def remaining_solve(cg):
                cg = direction(cg)
                image, failure = solve_action(cg.direction)
                return advance(cg, image, failure)

            cg = self.while_loop(lambda cg: xp.any(cg.active), remaining_solve, cg)
        if steps > max_iterations:

            def remaining_probe(state):
                j, lanczos = state
                image, failure = probe_action(xp.where(lanczos.active, lanczos.vector.T, 0))
                return j + 1, project(j, lanczos, image, failure)

            _, lanczos = self.while_loop(
                lambda s: xp.any(s[1].active), remaining_probe, (j, lanczos)
            )

        x = cg.value * scale
        image, failure = solve_action(x)
        status = xp.maximum(cg.status, failure)
        converged = self.accepted(image, rhs, rtol, atol, status)
        return (
            x,
            converged,
            cg.iterations,
            lanczos.diagonal,
            lanczos.off_diagonal[:-1],
            status,
            xp.max(lanczos.status),
            ok,
        )

    def _cg_direction(self, residual, z, previous, rho, m_scale, first, active):
        xp = self.xp
        m_scale = xp.where(first, self.unit(xp.max(xp.abs(z), axis=0)), m_scale)
        z = z / m_scale
        next_rho = xp.real(xp.sum(xp.conj(residual) * z, axis=0))
        ready = active & (next_rho > 0) & xp.isfinite(next_rho)
        beta = xp.where(ready & ~first, next_rho / self.unit(rho), 0)
        return xp.where(ready, z + beta * previous, 0), next_rho, beta, m_scale, ready

    def _cg_step_size(self, direction, image, rho, active):
        xp = self.xp
        curvature = xp.real(xp.sum(xp.conj(direction) * image, axis=0))
        valid = active & (curvature > 0) & xp.isfinite(curvature)
        return xp.where(valid, rho / xp.where(valid, curvature, 1), 0), valid

    def minres(self, action, b, precondition=None, *, rtol, atol, max_iterations, x0=None):
        """Lanczos with plane rotations and three solution directions (Paige–Saunders)."""
        if x0 is not None:
            return self.iterative_solve(
                action,
                b,
                x0,
                1.0,
                1.0,
                precondition,
                solver="minres",
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
            )
        xp = self.xp
        if max_iterations < 0 or any(isinstance(t, (int, float)) and t < 0 for t in (rtol, atol)):
            raise ValueError("MINRES needs nonnegative tolerances and iteration limit")

        def solve(rhs):
            ok = self.zeros((), rhs, xp.int32)
            zero = self.zeros((), xp.real(rhs))
            empty = xp.zeros_like(rhs)
            if not rhs.shape[0]:
                return rhs, ok == 0, ok, ok
            scale = self.unit(xp.max(xp.abs(rhs)))
            r = rhs / scale
            threshold = rtol * self.norm(r) + atol / scale

            def preconditioned(vector):
                z, status = precondition(vector) if precondition else (vector, ok)
                inner = xp.sum(xp.conj(vector) * z)
                valid = xp.isfinite(inner) & (xp.real(inner) >= 0)
                # A nonzero vector cannot have zero HPD energy. A zero Lanczos
                # remainder, however, is a legitimate invariant-subspace termination.
                valid = valid & ((xp.real(inner) > 0) | (self.norm(vector) == 0))
                status = xp.maximum(status, xp.where(valid, ok, ok + 3))
                beta = xp.sqrt(xp.where(valid, xp.real(inner), 0))
                return z, beta, status

            z, beta, status = preconditioned(r)
            # State holds consecutive unpreconditioned Lanczos remainders, their
            # preconditioned image, and the two previous rotated solution and image directions.
            initial = _MINRES(
                ok,
                empty,
                empty,
                empty,
                r,
                z,
                beta,
                zero,
                empty,
                empty,
                empty,
                empty,
                zero - 1,
                zero,
                zero,
                zero,
                beta,
                self.norm(r),
                status,
            )

            def active(s):
                return (
                    (s.steps < max_iterations)
                    & (s.beta > 0)
                    & (s.error > threshold)
                    & (s.status == 0)
                )

            def step(s):
                (
                    j,
                    x,
                    ax,
                    previous,
                    residual,
                    z,
                    beta,
                    old_beta,
                    w_old,
                    w,
                    aw_old,
                    aw,
                    c,
                    sn,
                    dbar,
                    eps,
                    tail,
                    _,
                    status,
                ) = s
                v = z / self.unit(beta)
                av, a_status = action(v)
                remainder = av - (beta / self.unit(old_beta)) * previous
                alpha = xp.real(xp.sum(xp.conj(v) * remainder))
                remainder = remainder - (alpha / self.unit(beta)) * residual
                z, next_beta, m_status = preconditioned(remainder)
                delta = c * dbar + sn * alpha
                gbar = sn * dbar - c * alpha
                next_eps = sn * next_beta
                next_dbar = -c * next_beta
                gamma = self.norm(xp.stack((gbar, next_beta)))
                denom = self.unit(gamma)
                next_c, next_sn = gbar / denom, next_beta / denom
                direction = (v - eps * w_old - delta * w) / denom
                a_direction = (av - eps * aw_old - delta * aw) / denom
                weight = next_c * tail
                x = x + weight * direction
                ax = ax + weight * a_direction
                tail = next_sn * tail
                error = self.norm(r - ax)
                status = xp.maximum(status, xp.maximum(a_status, m_status))
                return _MINRES(
                    j + 1,
                    x,
                    ax,
                    residual,
                    remainder,
                    z,
                    next_beta,
                    beta,
                    w,
                    direction,
                    aw,
                    a_direction,
                    next_c,
                    next_sn,
                    next_dbar,
                    next_eps,
                    tail,
                    error,
                    status,
                )

            s = self.while_loop(active, step, initial)
            value = s.value * scale
            image, final_status = action(value)
            status = xp.maximum(s.status, final_status)
            converged = self.accepted(image, rhs, rtol, atol, status)
            return value, converged, s.steps, status

        return self.columns(solve, b, b.shape[0])

    def _gmres_rotation(self, h, rotations, j):
        """Update the projected QR for one system or a vector of shifts."""
        xp = self.xp
        zero = self.zeros((), h, xp.int32)

        def rotate(state):
            i, column = state
            c, s = self.row(rotations, i)
            a, b = self.row(column, i), self.row(column, i + 1)
            column = self.set_at(column, i, c * a + s * b)
            column = self.set_at(column, i + 1, -xp.conj(s) * a + xp.conj(c) * b)
            return i + 1, column

        _, h = self.while_loop(lambda state: state[0] < j, rotate, (zero, h))
        head, sub = self.row(h, j), self.row(h, j + 1)
        pivot = xp.hypot(xp.abs(head), xp.abs(sub))
        divisor = self.unit(pivot)
        c, s = xp.conj(head) / divisor, xp.conj(sub) / divisor
        return h, self.set_at(rotations, j, xp.stack((c, s))), pivot, c, s

    def gmres(self, action, b, precondition=None, *, rtol, atol, max_iterations, restart, x0=None):
        if x0 is not None:
            return self.iterative_solve(
                action,
                b,
                x0,
                1.0,
                1.0,
                precondition,
                solver="gmres",
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
                restart=restart,
            )
        xp = self.xp
        if (
            max_iterations < 0
            or restart < 1
            or any(isinstance(t, (int, float)) and t < 0 for t in (rtol, atol))
        ):
            raise ValueError("GMRES needs nonnegative tolerances and limit and a positive restart")
        width = krylov_width(
            b.shape, solver="gmres", restart=restart, max_iterations=max_iterations
        )

        def solve(rhs):
            ok = self.zeros((), rhs, xp.int32)
            scale = self.unit(xp.max(xp.abs(rhs))) if rhs.shape[0] else 1
            rhs_unit = rhs / scale
            beta = self.norm(rhs_unit)
            threshold = rtol * beta + atol / scale

            def active(state):
                steps, _, _, error, usable, status = state
                return (steps < max_iterations) & (error > threshold) & usable & (status == 0)

            def cycle(state):
                start, x, residual, error, _, status = state
                first = residual / self.unit(error)
                basis = self.set_at(self.zeros((width + 1, rhs.shape[0]), rhs), 0, first)
                directions = self.zeros((width, rhs.shape[0]), rhs)
                rotations = self.zeros((width, 2), rhs)

                def another(inner):
                    j, _, _, _, _, _, tail, usable, status = inner
                    return (
                        (j < width)
                        & (start + j < max_iterations)
                        & (xp.abs(tail) > threshold)
                        & usable
                        & (status == 0)
                    )

                def arnoldi(inner):
                    j, x, basis, directions, rotations, last, tail, _, status = inner
                    vector = self.row(basis, j)
                    z, m_status = precondition(vector) if precondition else (vector, ok)
                    z = z / self.unit(xp.max(xp.abs(z)))
                    image, a_status = action(z)
                    # Two projection passes keep the active Arnoldi basis orthonormal.
                    h = xp.conj(basis) @ image
                    w = image - h @ basis
                    correction = xp.conj(basis) @ w
                    w = w - correction @ basis
                    length = self.norm(w)
                    h = self.set_at(h + correction, j + 1, length)
                    v = w / self.unit(length)
                    basis = self.set_at(basis, j + 1, v)

                    h, rotations, pivot, c, s = self._gmres_rotation(h, rotations, j)
                    divisor = self.unit(pivot)
                    direction = (z - h[:width] @ directions) / divisor
                    directions = self.set_at(directions, j, direction)
                    x = x + (c * tail) * direction
                    # The last column of Q G₀ᴴ … Gⱼᴴ gives the residual at restart.
                    last = -s * last + c * v
                    tail = -xp.conj(s) * tail
                    usable = (pivot > 0) & (length > 0) & xp.isfinite(xp.abs(tail))
                    status = xp.maximum(status, xp.maximum(a_status, m_status))
                    return j + 1, x, basis, directions, rotations, last, tail, usable, status

                initial = (
                    ok,
                    x,
                    basis,
                    directions,
                    rotations,
                    first,
                    xp.astype(error, rhs.dtype),
                    error >= 0,
                    status,
                )
                j, x, _, _, _, last, tail, usable, status = self.while_loop(
                    another, arnoldi, initial
                )
                return start + j, x, last * tail, xp.abs(tail), usable, status

            initial = (ok, xp.zeros_like(rhs), rhs_unit, beta, beta >= 0, ok)
            steps, x, _, _, _, status = (
                self.while_loop(active, cycle, initial) if width else initial
            )
            x = x * scale
            image, final_status = action(x)
            status = xp.maximum(status, final_status)
            return x, self.accepted(image, rhs, rtol, atol, status), steps, status

        return self.columns(solve, b, b.shape[0])

    def lsmr(self, action, adjoint, b, *, columns, rtol, atol, max_iterations, x0=None):
        if x0 is not None:
            return self.warm_lsmr(
                action,
                adjoint,
                b,
                x0,
                columns=columns,
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
            )
        xp = self.xp
        if min(rtol, atol, max_iterations, columns) < 0:
            raise ValueError("LSMR needs nonnegative tolerances, domain size and iteration limit")

        def solve(rhs):
            zero = self.zeros((), rhs, xp.int32)
            rhs_scale = self.unit(xp.max(xp.abs(rhs))) if rhs.shape[0] else 1
            rhs_unit = rhs / rhs_scale
            beta = self.norm(rhs_unit)
            u = rhs_unit / self.unit(beta)
            v, status = adjoint(u)
            if v.shape != (columns,):
                raise ValueError("The adjoint of the LSMR action has the wrong domain size")
            op_scale = self.unit(self.norm(v))
            v = v / op_scale
            alpha = self.norm(v)
            v = v / self.unit(alpha)
            one = xp.ones_like(alpha)
            domain_zero, range_zero = xp.zeros_like(v), xp.zeros_like(u)

            def passed(primal, normal, bound, x):
                return (primal <= atol / rhs_scale + rtol * (beta + bound * self.norm(x))) | (
                    normal <= (atol / rhs_scale) / op_scale + rtol * bound * primal
                )

            def active(s):
                return (
                    (s.steps < max_iterations)
                    & ~s.done
                    & (s.alpha > 0)
                    & xp.isfinite(s.alpha)
                    & (s.status == 0)
                )

            def step(s):
                av, a_status = action(s.v)
                av = av / op_scale
                ratio = self.norm(av) / self.unit(self.norm(s.v))
                direction = xp.where(ratio > s.bound, s.v, s.norm_direction)
                bound = xp.maximum(s.bound, ratio)
                u = av - s.alpha * s.u
                beta_new = self.norm(u)
                u = u / self.unit(beta_new)
                ahu, h_status = adjoint(u)
                v = ahu / op_scale - beta_new * s.v
                alpha = self.norm(v)
                v = v / self.unit(alpha)

                # The two plane rotations triangularize the bidiagonal projection
                # and then its transpose (Fong and Saunders, algorithm LSMR).
                rho = xp.hypot(s.alpha_bar, beta_new)
                cosine, sine = s.alpha_bar / self.unit(rho), beta_new / self.unit(rho)
                theta = sine * alpha
                base = s.cosine_bar * rho
                rho_bar = xp.hypot(base, theta)
                cosine_bar, sine_bar = base / self.unit(rho_bar), theta / self.unit(rho_bar)
                coefficient = (s.sine_bar * rho / self.unit(s.rho_bar)) * (rho / self.unit(s.rho))
                h_bar = s.h - coefficient * s.h_bar
                step_size = (cosine_bar * s.zeta_bar / self.unit(rho)) / self.unit(rho_bar)
                x = s.x + step_size * h_bar
                # Carry A times the two directions to update the primal residual
                # without another operator call. |zeta_bar| estimates the dual residual.
                ah = av + s.h_coefficient * s.ah_previous
                ah_bar = ah - coefficient * s.ah_bar
                residual = s.residual - step_size * ah_bar
                zeta_bar = -sine_bar * s.zeta_bar
                h_coefficient = -theta / self.unit(rho)
                return _LSMR(
                    s.steps + 1,
                    u,
                    v,
                    alpha,
                    cosine * alpha,
                    zeta_bar,
                    rho,
                    rho_bar,
                    cosine_bar,
                    sine_bar,
                    v + h_coefficient * s.h,
                    h_bar,
                    x,
                    h_coefficient,
                    ah,
                    ah_bar,
                    residual,
                    bound,
                    direction,
                    passed(self.norm(residual), xp.abs(zeta_bar), bound, x),
                    xp.maximum(s.status, xp.maximum(a_status, h_status)),
                )

            s = _LSMR(
                zero,
                u,
                v,
                alpha,
                alpha,
                alpha * beta,
                one,
                one,
                one,
                0 * one,
                v,
                domain_zero,
                domain_zero,
                0 * one,
                range_zero,
                range_zero,
                rhs_unit,
                alpha,
                v,
                passed(beta, alpha * beta, alpha, domain_zero),
                status,
            )
            s = self.while_loop(active, step, s)
            # Choose the multiplication order so an extreme common scale cancels first.
            x = s.x * (rhs_scale / op_scale)
            image, a_status = action(x)
            lengths = self.accuracy.scaled_length
            bound = s.bound, op_scale
            primal = (rtol, lengths(rhs)), (rtol, *bound, lengths(x))
            holds, h_status = self.stationary(image, rhs, adjoint, bound, rtol, atol, primal)
            status = xp.maximum(s.status, xp.maximum(a_status, h_status))
            return x, s.norm_direction, holds & (status == 0), s.steps, status

        return self.columns(solve, b, columns, vector_outputs=2)

    def shifted_lanczos(self, action, b, *, shifts, limits, tolerances, absolute, max_iterations):
        """Solve projected systems with simultaneous scalar LDLᵀ recurrences."""
        xp = self.xp
        b = self.asarray(b)
        real = xp.real(b)
        device = getattr(b, "device", None)
        shifts = xp.asarray(shifts, dtype=real.dtype, device=device)
        limits = xp.asarray(limits, dtype=xp.int32, device=device)
        target = xp.asarray(tolerances, dtype=real.dtype, device=device) * self.norm(b)
        target = target + xp.asarray(absolute, dtype=real.dtype, device=device)
        k = shifts.shape[0]
        zeros = self.zeros((b.shape[0], k), b)
        scalars = self.zeros((k,), real)
        counts = self.zeros((k,), b, xp.int32)
        ok = self.zeros((), b, xp.int32)
        norm = self.norm(b)
        q = b / self.unit(norm)
        eps = xp.finfo(real.dtype).eps

        def active(state):
            step, _, _, _, _, _, _, _, _, _, done, positive, advancing, status = state
            unresolved = (step < limits) & ~done & positive
            return (step < max_iterations) & advancing & xp.any(unresolved) & (status == 0)

        def advance(state):
            (
                j,
                q,
                previous,
                beta,
                pivot,
                coefficient,
                direction,
                ad,
                x,
                ax,
                done,
                positive,
                _,
                status,
            ) = state
            image, outcome = action(q)
            diagonal = xp.sum(xp.conj(q) * image)
            rest = image - xp.real(diagonal) * q - beta * previous
            next_beta = self.norm(rest)
            multiplier = beta / self.unit(pivot)
            pivot = xp.real(diagonal) + shifts - beta * multiplier
            coefficient = xp.where(j == 0, norm, -multiplier * coefficient)
            direction = q[:, None] - multiplier * direction
            ad = image[:, None] - multiplier * ad
            advancing = (j < limits) & ~done & positive
            margin = (
                8
                * eps
                * b.shape[0]
                * (xp.abs(diagonal) + xp.abs(shifts) + xp.abs(beta * multiplier))
            )
            positive = positive & (~advancing | (pivot >= -margin))
            update = advancing & positive & (pivot > 0)
            step = xp.where(update, coefficient / self.unit(pivot), 0)
            x = xp.where(update, x + step * direction, x)
            ax = xp.where(update, ax + step * ad, ax)
            residual = self.lengths(b[:, None] - (ax + shifts * x))
            done = done | (update & (residual <= target))
            scale = self.norm(image) + beta
            symmetric = xp.abs(xp.imag(diagonal)) <= 8 * eps * b.shape[0] * scale
            status = xp.maximum(xp.maximum(status, outcome), xp.where(symmetric, ok, 3))
            advancing = next_beta > 8 * eps * b.shape[0] * scale
            return (
                j + 1,
                rest / self.unit(next_beta),
                q,
                next_beta,
                pivot,
                coefficient,
                direction,
                ad,
                x,
                ax,
                done,
                positive,
                advancing,
                status,
            )

        initial = (
            ok,
            q,
            xp.zeros_like(b),
            self.zeros((), real),
            scalars + 1,
            scalars,
            zeros,
            zeros,
            zeros,
            zeros,
            norm <= target,
            counts == 0,
            xp.isfinite(norm),
            ok,
        )
        state = initial

        # Carry each shift's iteration count independently of its shared recurrence.
        def counted_step(pair):
            state, counts = pair
            advancing = (state[0] < limits) & ~state[10] & state[11]
            return advance(state), counts + xp.astype(advancing, counts.dtype)

        state, counts = self.while_loop(lambda pair: active(pair[0]), counted_step, (state, counts))
        return state[8], counts, state[11], state[-1]

    def iterative_solve(
        self,
        action,
        b,
        x0,
        low,
        high,
        precondition=None,
        *,
        solver,
        rtol,
        atol,
        max_iterations,
        restart=30,
        history_size=30,
    ):
        """Residual shift with the tolerance measured against the original RHS."""
        xp = self.xp
        b = self.asarray(b)
        x0 = self.asarray(x0)
        low, high = self.asarray(low), self.asarray(high)
        if xp.isdtype(low.dtype, "complex floating"):
            low = xp.where(xp.imag(low) == 0, xp.real(low), float("nan"))
        if xp.isdtype(high.dtype, "complex floating"):
            high = xp.where(xp.imag(high) == 0, xp.real(high), float("nan"))
        if solver in ("block_cg", "block_gmres") and b.ndim == 2:
            return self.block_solve(
                action,
                b,
                x0,
                precondition,
                solver=solver,
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
                restart=restart,
            )

        def column(rhs, initial):
            image, status = action(initial)
            residual = rhs - image
            threshold = rtol * self.norm(rhs) + atol
            options = dict(rtol=0.0, atol=threshold, max_iterations=max_iterations)
            if solver in ("gmres", "flexible_gmres", "block_gmres"):
                result = self.gmres(action, residual, precondition, restart=restart, **options)
            elif solver == "minres":
                result = self.minres(action, residual, precondition, **options)
            elif solver in ("cg", "flexible_cg", "block_cg"):
                result = self.flexible_cg(
                    action,
                    residual,
                    precondition,
                    history_size=history_size if solver == "flexible_cg" else 1,
                    **options,
                )
            elif solver == "bicgstab":
                result = self.bicgstab(action, residual, precondition, **options)
            elif solver == "chebyshev":
                result = self.chebyshev(
                    action, residual, precondition, low=low, high=high, **options
                )
            else:
                raise ValueError(f"Unknown iterative solver {solver}")
            delta, _, steps, failure = result
            x = initial + delta
            image, last = action(x)
            error = self.norm(rhs - image)
            status = xp.maximum(status, xp.maximum(failure, last))
            status = xp.maximum(status, self.code(xp.isfinite(error), 0, 2))
            done = self.accepted(image, rhs, rtol, atol, status)
            status = xp.maximum(status, xp.astype(~done, xp.int32))
            return xp.where(done, x, float("nan")), done, steps, status

        if b.ndim == 1:
            return column(b, x0)
        if b.shape[1] == 0:
            return self.columns(lambda rhs: column(rhs, rhs), b, b.shape[0])
        mapper = self.sequential_map or self.map
        values, *info = mapper(column, b.T, x0.T, count=b.shape[1])
        return values.T, *info

    def _column_input(self, rhs, rtol, atol):
        xp = self.xp
        finite = xp.all(xp.isfinite(rhs))
        rhs = xp.where(finite, rhs, 0)
        threshold = rtol * self.norm(rhs) + atol
        return rhs, threshold, self.code(finite & xp.isfinite(threshold), 0, 2)

    def _finish_iterate(self, x, image, rhs, rtol, atol, steps, status):
        finite = self.xp.isfinite(self.norm(rhs - image))
        status = self.xp.maximum(status, self.code(finite, 0, 2))
        return x, self.accepted(image, rhs, rtol, atol, status), steps, status

    def _checked_iterate(self, action, rhs, x, rtol, atol, steps, status):
        """Use the recurrence to stop and the original equation to accept."""
        image, failure = action(x)
        status = self.xp.maximum(status, failure)
        return self._finish_iterate(x, image, rhs, rtol, atol, steps, status)

    def bicgstab(self, action, b, precondition=None, *, rtol, atol, max_iterations):
        """Van der Vorst's right-preconditioned recurrence with true residual checks."""
        xp = self.xp

        def column(rhs):
            zero = self.zeros((), rhs, xp.int32)
            rhs, threshold, initial_status = self._column_input(rhs, rtol, atol)
            shadow = rhs
            one = xp.ones_like(xp.sum(rhs))

            def dot(u, v):
                return xp.sum(xp.conj(u) * v)

            def step(s):
                rho = dot(shadow, s.residual)
                beta = (rho / self.unit(s.rho)) * (s.alpha / self.unit(s.omega))
                p = s.residual + beta * (s.direction - s.omega * s.image)
                z, ms = precondition(p) if precondition else (p, zero)
                v, vs = action(z)
                denominator = dot(shadow, v)
                alpha = rho / self.unit(denominator)
                small = s.residual - alpha * v
                half = s.value + alpha * z
                half_done = self.norm(small) <= threshold

                def finish():
                    return half, small, one, zero

                def stabilize():
                    q, qs = precondition(small) if precondition else (small, zero)
                    t, ts = action(q)
                    omega = dot(t, small) / self.unit(dot(t, t))
                    x = half + omega * q
                    failure = self.code((xp.abs(omega) > 0) & xp.isfinite(xp.abs(omega)), 0, 2)
                    return (
                        x,
                        small - omega * t,
                        omega,
                        xp.maximum(failure, xp.maximum(qs, ts)),
                    )

                x, r, omega, extra = self.cond(half_done, finish, stabilize)
                usable = (xp.abs(rho) > 0) & (xp.abs(denominator) > 0)
                usable = usable & xp.isfinite(xp.abs(rho)) & xp.isfinite(xp.abs(denominator))
                status = xp.maximum(s.status, xp.maximum(ms, vs))
                status = xp.maximum(status, xp.maximum(extra, self.code(usable, 0, 2)))
                return _BiCGSTAB(
                    step=s.step + 1,
                    value=x,
                    residual=r,
                    direction=p,
                    image=v,
                    rho=rho,
                    alpha=alpha,
                    omega=omega,
                    error=self.norm(r),
                    status=status,
                )

            initial = _BiCGSTAB(
                step=zero,
                value=xp.zeros_like(rhs),
                residual=rhs,
                direction=xp.zeros_like(rhs),
                image=xp.zeros_like(rhs),
                rho=one,
                alpha=one,
                omega=one,
                error=self.norm(rhs),
                status=initial_status,
            )
            s = self.while_loop(
                lambda s: (s.step < max_iterations) & (s.error > threshold) & (s.status == 0),
                step,
                initial,
            )
            return self._checked_iterate(action, rhs, s.value, rtol, atol, s.step, s.status)

        return self.columns(column, b, b.shape[0])

    def chebyshev(self, action, b, precondition=None, *, low, high, rtol, atol, max_iterations):
        xp = self.xp

        def column(rhs):
            zero = self.zeros((), rhs, xp.int32)
            valid = (low > 0) & (high >= low) & xp.isfinite(low) & xp.isfinite(high)
            status = xp.astype(xp.where(valid, 0, 3), xp.int32)
            radius = (high - low) / 2
            center = low + radius
            center = xp.where(valid, center, 1)
            rhs, threshold, initial_status = self._column_input(rhs, rtol, atol)

            def step(s):
                k, x, image, p, alpha, _, status = s
                r = rhs - image
                z, ms = precondition(r) if precondition else (r, zero)
                beta = xp.where(k == 1, 0.5, 0.25) * (radius * alpha) ** 2
                beta = xp.where(k == 0, 0, beta)
                previous_alpha = alpha
                alpha = 1 / (center - beta / self.unit(previous_alpha))
                p = alpha * z + (alpha * beta / self.unit(previous_alpha)) * p
                x = x + p
                image, astatus = action(x)
                return (
                    k + 1,
                    x,
                    image,
                    p,
                    alpha,
                    self.norm(rhs - image),
                    xp.maximum(status, xp.maximum(ms, astatus)),
                )

            initial = (
                zero,
                xp.zeros_like(rhs),
                xp.zeros_like(rhs),
                xp.zeros_like(rhs),
                xp.ones_like(self.norm(rhs)) / center,
                self.norm(rhs),
                xp.maximum(status, initial_status),
            )
            s = self.while_loop(
                lambda s: (
                    (s[0] < max_iterations)
                    & (s[-2] > threshold)
                    & xp.isfinite(s[-2])
                    & (s[-1] == 0)
                ),
                step,
                initial,
            )
            return self._finish_iterate(s[1], s[2], rhs, rtol, atol, s[0], s[-1])

        return self.columns(column, b, b.shape[0])

    def flexible_cg(
        self, action, b, precondition=None, *, rtol, atol, max_iterations, history_size
    ):
        """Truncated flexible conjugate directions; saved directions have unit A norm."""
        xp = self.xp
        width = krylov_width(
            b.shape, solver="flexible_cg", history_size=history_size, max_iterations=max_iterations
        )

        def column(rhs):
            zero = self.zeros((), rhs, xp.int32)
            rhs, threshold, initial_status = self._column_input(rhs, rtol, atol)
            storage = self.zeros((width, rhs.shape[0]), rhs)

            def step(s):
                k, x, r, directions, images, _, status = s
                z, ms = precondition(r) if precondition else (r, zero)
                p = z
                for _ in range(2):
                    p = p - (xp.conj(images) @ p) @ directions
                ap, ast = action(p)
                curvature = xp.real(xp.sum(xp.conj(p) * ap))
                valid = (curvature > 0) & xp.isfinite(curvature)
                divisor = xp.sqrt(xp.where(valid, curvature, 1))
                p, ap = p / divisor, ap / divisor
                alpha = xp.sum(xp.conj(p) * r)
                x = x + alpha * p
                r = r - alpha * ap
                directions = self.set_at(directions, k % width, p)
                images = self.set_at(images, k % width, ap)
                status = xp.maximum(status, xp.maximum(ms, ast))
                status = xp.maximum(status, self.code(valid, 0, 2))
                return k + 1, x, r, directions, images, self.norm(r), status

            initial = (
                zero,
                xp.zeros_like(rhs),
                rhs,
                storage,
                xp.zeros_like(storage),
                self.norm(rhs),
                initial_status,
            )
            s = self.while_loop(
                lambda s: (s[0] < max_iterations) & (s[-2] > threshold) & (s[-1] == 0),
                step,
                initial,
            )
            return self._checked_iterate(action, rhs, s[1], rtol, atol, s[0], s[-1])

        return self.columns(column, b, b.shape[0])

    def warm_lsmr(self, action, adjoint, b, x0, *, columns, rtol, atol, max_iterations):
        xp = self.xp

        def column(rhs, initial):
            image, status = action(initial)
            zero = self.zeros((), rhs, xp.int32)
            early = self.accuracy.within_tolerance(image, rhs, rtol, atol)

            def already_done():
                witness, failure = adjoint(rhs)
                return xp.zeros_like(initial), witness, early, zero, failure

            def iterate():
                return self.lsmr(
                    action,
                    adjoint,
                    rhs - image,
                    columns=columns,
                    rtol=rtol,
                    atol=atol,
                    max_iterations=max_iterations,
                )

            delta, witness, _, steps, failure = self.cond(early, already_done, iterate)
            x = initial + delta
            image, last = action(x)
            aw, ws = action(witness)
            bound = (self.accuracy.quotient(aw, witness),)
            primal = ((rtol, self.accuracy.scaled_length(rhs)),)
            done, ns = self.stationary(image, rhs, adjoint, bound, rtol, atol, primal)
            status = xp.maximum(status, xp.maximum(failure, xp.maximum(last, xp.maximum(ns, ws))))
            done = done & (status == 0)
            status = xp.maximum(status, xp.astype(~done, xp.int32))
            return xp.where(done, x, float("nan")), witness, done, steps, status

        if b.ndim == 1:
            return column(b, x0)
        if b.shape[1] == 0:
            return self.columns(lambda rhs: column(rhs, x0[:, 0]), b, columns, vector_outputs=2)
        mapper = self.sequential_map or self.map
        x, witness, *info = mapper(column, b.T, x0.T, count=b.shape[1])
        return x.T, witness.T, *info

    def block_solve(
        self, action, b, x0, precondition=None, *, solver, rtol, atol, max_iterations, restart
    ):
        """Block conjugate directions / block GCR, with dependent directions deflated.

        Orthogonalized images realize the GMRES minimum-residual projection. For CG
        the A inner product realizes its Galerkin projection. Both retain the joint
        space generated by all RHS columns, including linearly dependent blocks.
        """
        xp = self.xp
        n, count = b.shape
        if not count:
            return self.columns(lambda rhs: (rhs, True, 0, 0), b, n)
        width = krylov_width(b.shape, solver=solver, restart=restart, max_iterations=max_iterations)
        zero = self.zeros((), b, xp.int32)
        threshold = rtol * self.lengths(b) + atol
        storage = self.zeros((width, n), b)
        original_b = b
        valid_columns = xp.all(xp.isfinite(b) & xp.isfinite(x0), axis=0)
        b = xp.where(valid_columns[None, :], b, 0)
        x0 = xp.where(valid_columns[None, :], x0, 0)
        ax, status = self.block_action(action, x0)
        residual = b - ax
        errors = self.lengths(residual)
        steps = self.zeros((count,), b, xp.int32)
        done = (errors <= threshold) | ~valid_columns
        eps = xp.finfo(xp.real(b).dtype).eps

        def outer(s):
            directions, images, used = s.directions, s.images, s.used
            done = s.done
            if solver == "block_gmres":
                reset = used == width
                directions = xp.where(reset, 0, directions)
                images = xp.where(reset, 0, images)
                used = xp.where(reset, zero, used)
                # Start each cycle from the residual. Store frontier vectors as rows
                # so set_at preserves the loop state strides during graph capture.
                seeds = xp.where(used == zero, s.residual.T, s.frontier)
            else:
                seeds = s.residual.T

            def extend(inner):
                j, x, r, directions, images, used, status, next_frontier = inner
                seed = self.row(seeds, j)
                z, ms = precondition(seed) if precondition else (seed, zero)
                az, ast = action(z)
                p, ap = z, az
                if solver == "block_cg":
                    for _ in range(2):
                        coefficients = xp.conj(directions) @ ap
                        p, ap = p - coefficients @ directions, ap - coefficients @ images
                    curvature = xp.real(xp.sum(xp.conj(p) * ap))
                    length = xp.sqrt(xp.maximum(curvature, xp.zeros_like(curvature)))
                    resolved = (length > n * eps * self.norm(z)) & (curvature > 0)
                    overlaps = xp.conj(p) @ r
                else:
                    for _ in range(2):
                        coefficients = xp.conj(images) @ ap
                        p, ap = p - coefficients @ directions, ap - coefficients @ images
                    length = self.norm(ap)
                    resolved = length > n * eps * self.norm(az)
                    overlaps = xp.conj(ap) @ r
                resolved = resolved & (used < width) & xp.isfinite(length)
                factor = xp.where(resolved, 1 / self.unit(length), 0)
                p, ap = p * factor, ap * factor
                coefficients = overlaps * factor
                coefficients = xp.where(done, 0, coefficients)
                x = x + p[:, None] * coefficients
                r = r - ap[:, None] * coefficients

                def store():
                    return (
                        self.set_at(directions, used, p),
                        self.set_at(images, used, ap),
                        used + 1,
                    )

                directions, images, used = self.cond(
                    resolved, store, lambda: (directions, images, used)
                )
                status = xp.maximum(status, xp.maximum(ms, ast))
                next_frontier = self.set_at(next_frontier, j, ap)
                return j + 1, x, r, directions, images, used, status, next_frontier

            before = used
            _, x, r, directions, images, used, status, next_frontier = self.while_loop(
                lambda s: s[0] < count,
                extend,
                (
                    zero,
                    s.value,
                    s.residual,
                    directions,
                    images,
                    used,
                    s.status,
                    self.zeros((count, n), s.residual),
                ),
            )
            ax, ast = self.block_action(action, x)
            r = b - ax
            errors = self.lengths(r)
            steps = s.iterations + xp.astype(~done, xp.int32)
            done = done | (errors <= threshold)
            status = xp.maximum(status, ast)
            status = xp.maximum(status, self.code((used == before) & ~xp.all(done), 2, 0))
            return _BlockSolve(
                step=s.step + 1,
                value=x,
                residual=r,
                directions=directions,
                images=images,
                used=used,
                done=done,
                iterations=steps,
                status=status,
                frontier=next_frontier,
            )

        initial = _BlockSolve(
            step=zero,
            value=x0,
            residual=residual,
            directions=storage,
            images=xp.zeros_like(storage),
            used=zero,
            done=done,
            iterations=steps,
            status=status,
            frontier=self.zeros((count, n), residual),
        )
        s = (
            self.while_loop(
                lambda s: (s.step < max_iterations) & ~xp.all(s.done) & (s.status == 0),
                outer,
                initial,
            )
            if width
            else initial
        )
        # Finished columns remain independent even if a later block breaks down.
        mapper = self.sequential_map or self.map
        final_images, final_status = mapper(action, s.value.T, count=count)
        done = self.accepted(final_images.T, original_b, rtol, atol, final_status)
        failure = xp.maximum(s.status, xp.ones_like(s.status))
        statuses = xp.maximum(final_status, xp.where(done, 0, failure))
        statuses = xp.maximum(statuses, self.code(valid_columns, 0, 2))
        return xp.where(done[None, :], s.value, float("nan")), done, s.iterations, statuses

    def shifted_gmres(self, action, b, shifts, *, limits, tolerances, absolute, max_iterations):
        """One Arnoldi basis, one incremental Givens QR per shifted system.

        A shift only changes the diagonal of the projected Hessenberg matrix.
        Keep the transformed directions so the solution and residual estimate
        update without a fresh least-squares factorization at every step.
        """
        xp = self.xp
        b, shifts = self.asarray(b), self.asarray(shifts)
        n, count = b.shape[0], shifts.shape[0]
        width = min(n, max_iterations)
        zero = self.zeros((), b, xp.int32)
        beta = self.norm(b)
        basis = self.set_at(self.zeros((width + 1, n), b), 0, b / self.unit(beta))
        thresholds = xp.stack(
            tuple(r * beta + a for r, a in zip(tolerances, absolute, strict=True))
        )
        budgets = xp.stack(tuple(zero + limit for limit in limits))
        eps = xp.finfo(xp.real(b).dtype).eps
        initial = _ShiftedGMRES(
            zero,
            basis,
            self.zeros((width, 2, count), b),
            self.zeros((width, count, n), b),
            self.zeros((count,), b) + beta,
            self.zeros((n, count), b),
            self.zeros((count,), b, xp.int32),
            (beta > thresholds) & (budgets > 0) & xp.isfinite(thresholds),
            self.zeros((count,), b, xp.int32),
        )

        def step(state):
            k = state.step
            vector = self.row(state.basis, k)
            image, status = action(vector)
            h = xp.conj(state.basis) @ image
            w = image - h @ state.basis
            correction = xp.conj(state.basis) @ w
            w = w - correction @ state.basis
            length = self.norm(w)
            basis = self.set_at(state.basis, k + 1, w / self.unit(length))
            h = self.set_at(h + correction, k + 1, length)
            columns = h[:, None] + xp.zeros_like(shifts)
            columns = self.set_at(columns, k, self.row(h, k) + shifts)
            columns, rotations, pivot, c, s = self._gmres_rotation(columns, state.rotations, k)
            previous = xp.sum(columns[:width, :, None] * state.directions, axis=0)
            direction = (vector - previous) / self.unit(pivot)[:, None]
            valid = (pivot > 0) & xp.isfinite(pivot) & (status == 0)
            update = state.active & valid
            direction = xp.where(update[:, None], direction, 0)
            tail = -xp.conj(s) * state.tail
            candidate = state.value + direction.T * (c * state.tail)
            active = update & (k + 1 < budgets) & (xp.abs(tail) > thresholds)
            return _ShiftedGMRES(
                k + 1,
                basis,
                rotations,
                self.set_at(state.directions, k, direction),
                xp.where(update, tail, state.tail),
                xp.where(update, candidate, state.value),
                xp.where(state.active, k + 1, state.iterations),
                active & (length > eps * n * self.norm(image)),
                xp.where(state.active, status, state.status),
            )

        state = self.while_loop(lambda s: xp.any(s.active), step, initial) if width else initial
        statuses = []
        for j in range(count):
            x = state.value[:, j]
            ax, status = action(x)
            image = ax + shifts[j] * x
            finite = xp.isfinite(self.norm(b - image)) & xp.isfinite(thresholds[j])
            accurate = self.accuracy.within_tolerance(image, b, tolerances[j], absolute[j])
            outcome = self.code(accurate, 0, 1)
            outcome = xp.where(finite, outcome, self.code(finite, 0, 2))
            statuses.append(xp.maximum(state.status[j], xp.maximum(status, outcome)))
        return state.value, state.iterations, xp.stack(statuses), zero
