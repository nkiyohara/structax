"""Backend implementations for banded QR and vector state recurrences."""

import numpy as np

from .operations import Operations


def register_semisep_mimo(backend, dtype_of):
    """Install the semiseparable MIMO kernel family on an initialized backend."""
    k = Operations(backend.kernels)
    is_jax = backend.name == "jax"
    is_torch = backend.name == "torch"
    if is_jax:
        import jax.numpy as xp
        from jax import lax
        from jax.scipy.linalg import expm
    elif is_torch:
        import torch as xp

        expm = xp.matrix_exp
    else:
        xp = np
        from scipy.linalg import expm

    def zeros(shape, like, *, real=False):
        dtype = dtype_of(like.dtype)
        if real:
            dtype = np.empty((), dtype=dtype).real.dtype
        return k.zeros(shape, dtype=dtype, like=like)

    def set_at(array, index, value):
        if is_jax:
            return array.at[index].set(value)
        array[index] = value
        return array

    def loop(count, body, initial):
        if is_jax:
            return lax.fori_loop(0, count, body, initial)
        for i in range(count):
            initial = body(i, initial)
        return initial

    def qr(band):
        n, width = band.shape
        half = (width - 1) // 2
        # Each row stores offsets [-half, 2*half].
        rows = k.concatenate((band, zeros((n, half), band)), axis=1)
        cosine = zeros((n, half), band, real=True)
        sine = zeros((n, half), band)
        offsets = k.arange(band, n=2 * half + 1)

        def column(i, data):
            def eliminate(jj, data):
                rows, cosine, sine = data
                delta = jj + 1
                j = xp.minimum(i + delta, n - 1) if not is_torch else min(i + delta, n - 1)
                first = rows[i, half + offsets]
                second = rows[j, half + offsets - delta]
                a, b = first[0], second[0]
                aa, bb = k.abs(a), k.abs(b)
                scale = k.maximum(aa, bb)
                safe = k.where(scale == 0, 1, scale)
                norm = safe * k.sqrt((aa / safe) ** 2 + (bb / safe) ** 2)
                norm = k.where(norm == 0, 1, norm)
                phase = a / k.where(aa == 0, 1, aa)
                phase = k.where(aa == 0, 1, phase)
                active = i + delta < n
                if is_jax:
                    c = k.where(active, aa / norm, 1)
                    s = k.where(active, phase * k.conj(b) / norm, 0)
                else:
                    c = aa / norm if active else aa * 0 + 1
                    s = phase * k.conj(b) / norm if active else b * 0
                c = k.where((aa == 0) & (bb == 0), 1, c)
                updated = c * first + s * second
                other = -k.conj(s) * first + c * second
                rows = set_at(rows, (i, half + offsets), updated)
                # The inactive last-row rotation is the identity; do not write it twice.
                if is_jax:
                    rows = lax.cond(
                        active,
                        lambda x: set_at(x, (j, half + offsets - delta), other),
                        lambda x: x,
                        rows,
                    )
                elif active:
                    rows = set_at(rows, (j, half + offsets - delta), other)
                cosine = set_at(cosine, (i, jj), c)
                sine = set_at(sine, (i, jj), s)
                return rows, cosine, sine

            return loop(half, eliminate, data)

        rows, cosine, sine = loop(n, column, (rows, cosine, sine))
        upper = rows[:, half:]
        scale = k.max(k.abs(band)) if n else k.sum(k.abs(band))
        # Relative to the original band, not to individual (possibly zero) pivots.
        threshold = np.finfo(dtype_of(band.dtype)).eps * max(1, width) * scale
        valid = k.all(k.isfinite(upper)) & k.all(k.abs(upper[:, 0]) > threshold)
        return upper, cosine, sine, valid

    def substitute(upper, cosine, sine, rhs, *, transposed=False):
        n, width = upper.shape
        half = (width - 1) // 2
        if not n:
            return rhs

        if transposed:
            # M = Q* R, so M^T x = b first solves R^T z = b and then
            # applies the transposes of the rotations in reverse order.
            offsets = k.arange(upper, n=width - 1) + 1

            def forward(i, values):
                index = i - offsets
                clipped = k.maximum(index, 0)
                coeff = k.where(index >= 0, upper[clipped, offsets], 0)
                tail = k.sum(coeff[:, None] * values[clipped], axis=0)
                return set_at(values, i, (values[i] - tail) / upper[i, 0])

            values = rhs if is_jax else (rhs.clone() if is_torch else rhs.copy())
            values = loop(n, forward, values)

            def reverse_column(ii, values):
                i = n - 1 - ii

                def rotate(jj, values):
                    delta = half - jj
                    j = xp.minimum(i + delta, n - 1) if not is_torch else min(i + delta, n - 1)
                    a, b = values[i], values[j]
                    if is_torch:
                        a, b = a.clone(), b.clone()
                    elif not is_jax:
                        a, b = a.copy(), b.copy()
                    c, s = cosine[i, delta - 1], sine[i, delta - 1]
                    values = set_at(values, i, c * a - k.conj(s) * b)
                    other = s * a + c * b
                    if is_jax:
                        return lax.cond(
                            i + delta < n, lambda x: set_at(x, j, other), lambda x: x, values
                        )
                    return set_at(values, j, other) if i + delta < n else values

                return loop(half, rotate, values)

            return loop(n, reverse_column, values)

        def column(i, values):
            def rotate(jj, values):
                delta = jj + 1
                j = xp.minimum(i + delta, n - 1) if not is_torch else min(i + delta, n - 1)
                a, b = values[i], values[j]
                if is_torch:
                    a, b = a.clone(), b.clone()
                elif not is_jax:
                    a, b = a.copy(), b.copy()
                c, s = cosine[i, jj], sine[i, jj]
                values = set_at(values, i, c * a + s * b)
                other = -k.conj(s) * a + c * b
                if is_jax:
                    return lax.cond(
                        i + delta < n, lambda x: set_at(x, j, other), lambda x: x, values
                    )
                return set_at(values, j, other) if i + delta < n else values

            return loop(half, rotate, values)

        values = loop(n, column, rhs if is_jax else (rhs.clone() if is_torch else rhs.copy()))
        offsets = k.arange(upper, n=width - 1) + 1

        def back(j, values):
            i = n - 1 - j
            index = i + offsets
            clipped = xp.minimum(index, n - 1) if not is_torch else xp.clamp(index, max=n - 1)
            coeff = k.where(index < n, upper[i, 1:], 0)
            tail = k.sum(coeff[:, None] * values[clipped], axis=0)
            return set_at(values, i, (values[i] - tail) / upper[i, 0])

        return loop(n, back, values)

    def prefix(transfer, source):
        n = source.shape[0]
        if not n:
            return source
        if is_jax:

            def compose(left, right):
                a, b = left
                c, d = right
                return c @ a, c @ b + d

            _, ends = lax.associative_scan(compose, (transfer, source))
        else:
            # Hillis-Steele: each level is one batched matrix multiplication.
            # There is no loop over time steps on either eager backend.
            maps, ends = transfer, source
            stride = 1
            while stride < n:
                tail = maps[stride:] @ ends[:-stride] + ends[stride:]
                products = maps[stride:] @ maps[:-stride]
                ends = k.concatenate((ends[:stride], tail))
                maps = k.concatenate((maps[:stride], products))
                stride *= 2
        return k.concatenate((zeros((1, *source.shape[1:]), source), ends[:-1]))

    def block_solve(matrix, rhs):
        if not matrix.shape[-1]:
            return rhs, k.all(k.isfinite(rhs))
        if is_torch:
            value, info = xp.linalg.solve_ex(matrix, rhs)
            valid = k.all(info == 0)
        elif is_jax:
            value = xp.linalg.solve(matrix, rhs)
            valid = k.all(k.isfinite(value))
        else:
            try:
                value = np.linalg.solve(matrix, rhs)
                valid = np.asarray(True)
            except np.linalg.LinAlgError:
                value = np.full_like(rhs, np.nan)
                valid = np.asarray(False)
        return value, valid & k.all(k.isfinite(matrix)) & k.all(k.isfinite(value))

    def block_slogdet(matrix):
        sign, log = xp.linalg.slogdet(matrix)
        valid = k.all(k.isfinite(log)) & k.all(sign != 0)
        return sign, log, valid

    backend.kernels.update(
        semisep_banded_qr=qr,
        semisep_qr_substitute=substitute,
        matrix_affine_prefix=prefix,
        mimo_block_solve=block_solve,
        mimo_block_slogdet=block_slogdet,
        semisep_matrix_exponential=expm,
    )
