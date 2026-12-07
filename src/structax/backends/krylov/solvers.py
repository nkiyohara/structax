"""Krylov linear solvers."""

from typing import Any, NamedTuple

from .base import Recurrence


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
    offdiagonal: Any
    status: Any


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
    offdiagonal: Any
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


class Solvers(Recurrence):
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
        offdiagonal = self.zeros((max(0, steps - 1), tracked), real)
        if not n or not width:
            return b, iterations == 0, iterations, diagonal + 1, offdiagonal, ok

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
            diagonal, off = s.diagonal, s.offdiagonal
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
            offdiagonal,
            ok,
        )
        s = self.while_loop(
            lambda state: xp.any(state.active) & (state.status == 0), extend, initial
        )
        x = s.value * scale
        image, final_status = action(x)
        status = xp.maximum(s.status, final_status)
        error = self.lengths((b - image) / scale)
        converged = xp.isfinite(error) & (error <= threshold) & (status == 0)
        return x, converged, s.iterations, s.diagonal, s.offdiagonal, status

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
        error = self.lengths((rhs - image) / scale)
        converged = xp.isfinite(error) & (error <= tolerance) & (status == 0)
        return (
            x,
            converged,
            cg.iterations,
            lanczos.diagonal,
            lanczos.offdiagonal[:-1],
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

    def minres(self, action, b, precondition=None, *, rtol, atol, max_iterations):
        """Lanczos with plane rotations and three solution directions (Paige–Saunders)."""
        xp = self.xp
        if min(rtol, atol, max_iterations) < 0:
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
            error = self.norm((rhs - image) / scale)
            converged = xp.isfinite(error) & (error <= threshold) & (status == 0)
            return value, converged, s.steps, status

        return self.columns(solve, b, b.shape[0])

    def gmres(self, action, b, precondition=None, *, rtol, atol, max_iterations, restart):
        xp = self.xp
        if min(rtol, atol, max_iterations) < 0 or restart < 1:
            raise ValueError("GMRES needs nonnegative tolerances and limit and a positive restart")
        width = min(restart, max_iterations, b.shape[0])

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

                    def rotate(state):
                        i, column = state
                        c, s = self.row(rotations, i)
                        a, b = self.row(column, i), self.row(column, i + 1)
                        column = self.set_at(column, i, c * a + s * b)
                        column = self.set_at(column, i + 1, -xp.conj(s) * a + xp.conj(c) * b)
                        return i + 1, column

                    _, h = self.while_loop(lambda state: state[0] < j, rotate, (ok, h))
                    head = self.row(h, j)
                    pivot = xp.hypot(xp.abs(head), length)
                    divisor = self.unit(pivot)
                    c, s = xp.conj(head) / divisor, xp.conj(self.row(h, j + 1)) / divisor
                    rotations = self.set_at(rotations, j, xp.stack((c, s)))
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
            error = self.norm((rhs - image) / scale)
            return x, (error <= threshold) & xp.isfinite(error) & (status == 0), steps, status

        return self.columns(solve, b, b.shape[0])

    def lsmr(self, action, adjoint, b, *, columns, rtol, atol, max_iterations):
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
            residual = (rhs - image) / rhs_scale
            normal, h_status = adjoint(residual)
            primal_error = self.norm(residual)
            normal_error = self.norm(normal) / op_scale
            status = xp.maximum(s.status, xp.maximum(a_status, h_status))
            converged = (
                passed(primal_error, normal_error, s.bound, s.x)
                & xp.isfinite(primal_error)
                & xp.isfinite(normal_error)
                & (status == 0)
            )
            return x, s.norm_direction, converged, s.steps, status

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
