"""Streaming Cholesky and QR modifications shared by the array backends."""

import numpy as np

from .operations import Operations


def _eager_scan(step, state, inputs, *, reverse=False):
    """Small tree scan for NumPy; JAX and PyTorch supply their own scans."""

    def at(tree, i):
        return tuple(at(x, i) for x in tree) if isinstance(tree, tuple) else tree[i]

    def stack(items):
        if isinstance(items[0], tuple):
            return tuple(stack([x[i] for x in items]) for i in range(len(items[0])))
        return np.stack(items)

    count = len(inputs[0]) if isinstance(inputs, tuple) else len(inputs)
    result = []
    for i in range(count - 1, -1, -1) if reverse else range(count):
        state, output = step(state, at(inputs, i))
        result.append(output)
    return state, stack(result[::-1] if reverse else result)


def register_factor_updates(backend, dtype_of):
    """Install rank-k factor modifications; safe to call more than once.

    Status codes use the public ordering OK=0, UNRESOLVED=2, VIOLATED=3.
    No failed pivot is clamped or regularized: safe arithmetic is only used on
    inactive branches, and a failed result is always replaced with NaNs.
    """
    k = Operations(backend.kernels)
    if backend.name == "jax":
        from jax.lax import scan
    elif backend.name == "torch":
        from .torch_loops import scan
    else:
        scan = _eager_scan

    def adjoint(a):
        return k.conj(k.transpose(a))

    def status(like):
        return k.zeros((), dtype=np.int32, like=like)

    def cast(a, dtype):
        return k.astype(a, dtype=dtype)

    def common(*arrays):
        dtype = np.result_type(*(dtype_of(a.dtype) for a in arrays))
        if dtype.kind not in "fc":
            dtype = np.dtype("float64")
        return tuple(cast(a, dtype) for a in arrays)

    def norm(a):
        # Scaling avoids overflow in the sum of squares. Safe zero branches also
        # keep reverse mode finite for zero update columns.
        scale = k.max(k.abs(a)) if a.shape[0] else k.sum(k.abs(a))
        scale = k.where(scale > 0, scale, 1)
        square = k.sum(k.abs(a / scale) ** 2)
        return scale * k.where(square > 0, k.sqrt(k.where(square > 0, square, 1)), 0)

    def cholesky(lower, u, weights, *, bandwidth=None, rtol=None):
        if dtype_of(weights.dtype).kind == "c":
            raise TypeError("Cholesky weights must be real")
        lower, u, weights = common(lower, u, weights)
        weights = k.real(weights)
        n, rank = u.shape
        band = bandwidth is not None
        width = bandwidth if band else n - 1
        expected = (width + 1, n) if band else (n, n)
        if lower.shape != expected or weights.shape != (rank,):
            raise ValueError("Incompatible Cholesky factor, update, or weight shapes")
        if band and not 0 <= width < max(n, 1):
            raise ValueError("The bandwidth must lie between zero and n - 1")
        eps = np.finfo(dtype_of(k.real(lower).dtype)).eps
        cutoff = 8 * eps if rtol is None else rtol
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("rtol must be finite and nonnegative")
        indices = k.arange(u, n=n)
        if band:
            offsets = k.arange(lower, n=width + 1)
            lower = k.where(offsets[:, None] + indices[None, :] < n, lower, 0)
        else:
            lower = k.tril(lower)
        valid = k.all(k.isfinite(lower)) & k.all(k.isfinite(u)) & k.all(k.isfinite(weights))
        code = k.where(valid, status(lower), 2)
        diagonal = lower[0] if band else k.diagonal(lower)
        refuted = k.isfinite(diagonal) & ((k.real(diagonal) <= 0) | ~k.eq(k.imag(diagonal), 0))
        code = k.maximum(code, k.where(k.all(~refuted), 0, 3))
        # Failed inputs cannot escape the final NaN guard. Keep inactive
        # arithmetic finite so NumPy does not warn and AD does not see 0/0.
        lower = k.where(k.isfinite(lower), lower, 1)
        u = k.where(k.isfinite(u), u, 0)
        weights = k.where(k.isfinite(weights), weights, 0)
        # A support interval of length at most b+1 guarantees that U Uᴴ fits
        # the envelope. Never truncate an update that violates this contract.
        if band and n:
            first = -k.max(k.where(k.abs(u) > 0, -indices[:, None], -n), axis=0)
            last = k.max(k.where(k.abs(u) > 0, indices[:, None], -1), axis=0)
            code = k.maximum(code, k.where(k.all(last - first <= width), 0, 3))
        columns = k.transpose(lower) if band else k.transpose(k.tril(lower))

        def rank_one(state, data):
            columns, code = state
            vector, weight = data
            # Keep the weight in the metric rather than taking sqrt(abs(w)).
            # This is differentiable through a zero signed weight as well.
            x, sign = vector, weight
            if band:
                front = k.pad(x, after=width + 1)[: width + 1]
                incoming = k.pad(x, after=width + 1)[width + 1 : width + 1 + n]
            else:
                front, incoming = x, indices

            def pivot(state, data):
                x, code = state
                i, column, incoming = data
                d = k.real(column[0] if band else k.gather(column, i))
                original = column[0] if band else k.gather(column, i)
                xi = x[0] if band else k.gather(x, i)
                magnitude = k.abs(sign)
                weight_root = k.where(
                    magnitude > 0, k.sqrt(k.where(magnitude > 0, magnitude, 1)), 0
                )
                scale = k.maximum(k.abs(d), k.abs(xi) * weight_root)
                safe_scale = k.where(scale > 0, scale, 1)
                radicand = (d / safe_scale) ** 2 + sign * k.abs(xi / safe_scale) ** 2
                finite = k.isfinite(radicand) & k.isfinite(d) & k.isfinite(xi)
                positive = (d > 0) & (radicand > 0) & k.eq(k.imag(original), 0)
                resolved = finite & positive & (radicand > cutoff)
                failure = k.where(finite & ~positive, 3, 2)
                code = k.maximum(code, k.where(resolved, 0, failure))
                r = k.where(resolved, safe_scale * k.sqrt(k.where(resolved, radicand, 1)), 1)
                den = k.where(resolved, d, 1)
                c, s = r / den, xi / den
                updated = (column + sign * k.conj(s) * x) / c
                tail = c * x - s * updated
                if band:
                    updated = k.concatenate((cast(r[None], lower.dtype), updated[1:]))
                    updated = k.where(offsets + i < n, updated, 0)
                    tail = k.concatenate((tail[1:], incoming[None]))
                else:
                    updated = k.where(indices > i, updated, k.where(k.eq(indices, i), r, 0))
                    tail = k.where(indices > i, tail, 0)
                return (tail, code), updated

            (_, code), columns = scan(pivot, (front, code), (indices, columns, incoming))
            return (columns, code), weight

        if n and rank:
            (columns, code), _ = scan(rank_one, (columns, code), (k.transpose(u), weights))
        result = k.transpose(columns)
        code = k.maximum(code, k.where(k.all(k.isfinite(result)), 0, 2))
        return k.where(k.eq(code, 0), result, float("nan")), cast(code, np.int32)

    def givens(f, g):
        af, ag = k.abs(f), k.abs(g)
        scale = k.maximum(af, ag)
        safe = k.where(scale > 0, scale, 1)
        square = (af / safe) ** 2 + (ag / safe) ** 2
        length = safe * k.sqrt(k.where(square > 0, square, 1))
        alpha = k.where(af > 0, f / k.where(af > 0, af, 1), 1)
        c = k.where(scale > 0, af / length, 1)
        s = k.where(scale > 0, alpha * k.conj(g) / length, 0)
        return c, s, k.where(scale > 0, alpha * length, 0)

    def qr(q, r, u, v, *, rtol=None):
        q, r, u, v = common(q, r, u, v)
        m, n = q.shape
        if m < n or r.shape != (n, n) or u.shape[0] != m or v.shape != (n, u.shape[1]):
            raise ValueError("QR updates need thin Q, square R, and compatible U and V")
        eps = np.finfo(dtype_of(k.real(q).dtype)).eps
        cutoff = 8 * max(m, n, 1) * eps if rtol is None else rtol
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("rtol must be finite and nonnegative")
        code = status(q)
        r = k.triu(r)

        def rank_one(state, data):
            q, r, code = state
            u, v = data
            w = k.matmul(adjoint(q), u)
            if m > n:
                residual = u - k.matmul(q, w)
                correction = k.matmul(adjoint(q), residual)
                residual = residual - k.matmul(q, correction)
                w = w + correction
                length = norm(residual)
                active = length > cutoff * norm(u)
                extra = residual / k.where(active, length, 1)
                extra = k.where(active, extra, 0)
                q = k.concatenate((q, extra[:, None]), axis=1)
                r = k.concatenate((r, k.zeros((1, n), dtype=r.dtype, like=r)))
                w = k.concatenate((w, cast(k.where(active, length, 0)[None], w.dtype)))
            count = q.shape[1]

            # Bottom-up reduction: each rotation finalizes one right column of Q
            # and one bottom row of R. Only O(m+n) values are carried by the scan.
            def reduce_w(state, data):
                qr, rr, wr = state
                ql, rl, wl = data
                c, s, value = givens(wl, wr)
                left, right = c * ql + k.conj(s) * qr, -s * ql + c * qr
                top, bottom = c * rl + s * rr, -k.conj(s) * rl + c * rr
                return (left, top, value), (right, bottom)

            if count > 1:
                (left, top, value), (right, bottom) = scan(
                    reduce_w,
                    (q[:, -1], r[-1], w[-1]),
                    (k.transpose(q[:, :-1]), r[:-1], w[:-1]),
                    reverse=True,
                )
                q = k.concatenate((left[:, None], k.transpose(right)), axis=1)
                r = k.concatenate(((top + value * k.conj(v))[None], bottom))
            else:
                r = r + w[0] * k.conj(v)[None]

            def restore(state, data):
                ql, top = state
                qr, bottom, i = data
                c, s, _ = givens(k.gather(top, i), k.gather(bottom, i))
                left, right = c * ql + k.conj(s) * qr, -s * ql + c * qr
                row, rest = c * top + s * bottom, -k.conj(s) * top + c * bottom
                return (right, rest), (left, row)

            if count > 1:
                (last, tail), (cols, rows) = scan(
                    restore,
                    (q[:, 0], r[0]),
                    (k.transpose(q[:, 1:]), r[1:], k.arange(r, n=count - 1)),
                )
                q = k.concatenate((k.transpose(cols), last[:, None]), axis=1)[:, :n]
                r = k.triu(k.concatenate((rows, tail[None]))[:n])
            finite = k.all(k.isfinite(q)) & k.all(k.isfinite(r))
            resolved = k.all(k.abs(k.diagonal(r)) > cutoff * k.max(k.abs(r)))
            code = k.maximum(code, k.where(finite & resolved, 0, 2))
            return (q, r, code), code

        if n and u.shape[1]:
            (q, r, code), _ = scan(rank_one, (q, r, code), (k.transpose(u), k.transpose(v)))
        code = k.maximum(code, k.where(k.all(k.isfinite(q)) & k.all(k.isfinite(r)), 0, 2))
        # Fix the phase gauge so the factor derivative is uniquely defined.
        diagonal = k.diagonal(r)
        phase = diagonal / k.where(k.abs(diagonal) > 0, k.abs(diagonal), 1)
        phase = k.where(k.abs(diagonal) > 0, phase, 1)
        q, r = q * phase[None, :], k.conj(phase)[:, None] * r
        return (
            k.where(k.eq(code, 0), q, float("nan")),
            k.where(k.eq(code, 0), r, float("nan")),
            cast(code, np.int32),
        )

    def qr_tangent(q, r, da):
        # Differentiate the defining QR equations, not the normalization of the
        # extra residual column. The latter is singular at zero/span updates.
        # This also gives derivatives at zero update vectors without rerunning QR.
        projected = k.matmul(adjoint(q), da)
        m = k.transpose(k.solve_triangular(k.transpose(r), k.transpose(projected), lower=True))
        below = k.tril(m, k=-1)
        omega = below - adjoint(below)
        if dtype_of(q.dtype).kind == "c":
            diagonal = k.diagonal(m)
            omega = omega + k.eye(n=q.shape[1], dtype=q.dtype) * (1j * k.imag(diagonal))[None, :]
        perpendicular = da - k.matmul(q, projected)
        dq = k.transpose(
            k.solve_triangular(k.transpose(r), k.transpose(perpendicular), lower=True)
        ) + k.matmul(q, omega)
        dr = projected - k.matmul(omega, r)
        return dq, k.triu(dr)

    if backend.name == "jax":
        import jax
        import jax.numpy as jnp

        def primal(q, r, u, v, rtol):
            return qr(q, r, u, v, rtol=rtol)

        differentiated = jax.custom_jvp(primal, nondiff_argnums=(4,))

        @differentiated.defjvp
        def derivative(rtol, primals, tangents):
            q, r, u, v = primals
            dq, dr, du, dv = tangents
            new_q, new_r, code = differentiated(*primals, rtol)
            da = (
                k.matmul(dq, r)
                + k.matmul(q, dr)
                + k.matmul(du, adjoint(v))
                + k.matmul(u, adjoint(dv))
            )
            out_q, out_r = qr_tangent(new_q, new_r, da)
            return (new_q, new_r, code), (
                out_q,
                out_r,
                jnp.zeros(code.shape, dtype=jax.dtypes.float0),
            )

        def differentiable_qr(q, r, u, v, *, rtol=None):
            return differentiated(q, r, u, v, rtol)

    elif backend.name == "torch":
        import torch

        class QRUpdate(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, r, u, v, rtol):
                new_q, new_r, code = qr(q, r, u, v, rtol=rtol)
                ctx.save_for_backward(q, r, u, v, new_q, new_r)
                ctx.mark_non_differentiable(code)
                return new_q, new_r, code

            @staticmethod
            def backward(ctx, grad_q, grad_r, grad_code):
                q, r, u, v, new_q, new_r = ctx.saved_tensors
                higher_order = torch.is_grad_enabled()
                with torch.enable_grad():
                    da = torch.zeros_like(new_q, requires_grad=True)
                    dq, dr = qr_tangent(new_q, new_r, da)
                    (gradient,) = torch.autograd.grad(
                        (dq, dr), da, (grad_q, grad_r), create_graph=higher_order
                    )
                gradients = (
                    gradient @ r.to(new_q.dtype).mH,
                    q.to(new_q.dtype).mH @ gradient,
                    gradient @ v.to(new_q.dtype),
                    gradient.mH @ u.to(new_q.dtype),
                )
                return (
                    *(
                        (g if a.is_complex() else g.real).to(a.dtype)
                        for g, a in zip(gradients, (q, r, u, v), strict=True)
                    ),
                    None,
                )

        def differentiable_qr(q, r, u, v, *, rtol=None):
            return QRUpdate.apply(q, r, u, v, rtol)

    else:
        differentiable_qr = qr

    backend.kernels["cholesky_update"] = cholesky
    backend.kernels["qr_update"] = differentiable_qr
