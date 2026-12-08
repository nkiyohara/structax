"""Backend implementations for multilevel convolution and innovations recurrences."""

from math import prod

import numpy as np

from .operations import Operations


def register_toeplitz(backend, dtype_of):
    """Install Toeplitz kernels; call once for each enabled backend at registration."""
    k = Operations(backend.kernels)
    if backend.name == "jax":
        import jax.numpy as xp
    elif backend.name == "torch":
        import torch as xp
    else:
        xp = np
    torch = backend.name == "torch"

    def transpose(x, axes):
        return x.permute(axes) if torch else xp.transpose(x, axes)

    def swap(x):
        axes = list(range(x.ndim))
        axes[-2:] = axes[-2:][::-1]
        return transpose(x, tuple(axes))

    def flip(x, axis):
        return xp.flip(x, (axis,)) if torch else xp.flip(x, axis=axis)

    def cat(xs, axis=0):
        return k.concatenate(tuple(xs), axis=axis)

    def fft(x, grid, inverse=False):
        for axis in range(len(grid)):
            x = k.fft(x, axis=axis, inverse=inverse)
        return x

    def orient(h, grid, orientation, periodic):
        if orientation in ("transpose", "adjoint"):
            for axis, n in enumerate(grid):
                if periodic:
                    indices = (-np.arange(n)) % n
                    parts = [h.take(indices, axis=axis)] if not torch else None
                    if torch:
                        ix = xp.as_tensor(indices, device=h.device)
                        h = xp.index_select(h, axis, ix)
                    else:
                        h = parts[0]
                else:
                    h = flip(h, axis)
            h = swap(h)
        return k.conj(h) if orientation in ("conjugate", "adjoint") else h

    def pad_axis(x, axis, before, after):
        shape = list(x.shape)
        shape[axis] = before
        left = k.zeros(tuple(shape), dtype=dtype_of(x.dtype), like=x)
        shape[axis] = after
        right = k.zeros(tuple(shape), dtype=dtype_of(x.dtype), like=x)
        return cat((left, x, right), axis)

    def spectrum(h, *, grid, orientation):
        return fft(orient(h, grid, orientation, True), grid) * prod(grid) ** 0.5

    def action(h, rhs, *, grid, orientation, periodic):
        h = orient(h, grid, orientation, periodic)
        rows, cols = h.shape[-2:]
        vector = rhs.ndim == 1
        width = 1 if vector else rhs.shape[1]
        x = rhs.reshape((*grid, cols, width))
        if periodic:
            sizes = grid
        else:
            sizes = tuple(2 * n for n in grid)
            for axis, n in enumerate(grid):
                # Signed lags are stored in increasing order, with zero at n-1.
                h = pad_axis(h, axis, 0, 1)
                h = xp.roll(h, -(n - 1), dims=axis) if torch else xp.roll(h, -(n - 1), axis)
                x = pad_axis(x, axis, 0, n)
        values = fft(h, sizes) * prod(sizes) ** 0.5
        out = fft(values @ fft(x, sizes), sizes, inverse=True)
        out = out[tuple(slice(0, n) for n in grid)].reshape((prod(grid) * rows, width))
        if dtype_of(h.dtype).kind != "c" and dtype_of(rhs.dtype).kind != "c":
            out = k.real(out)
        return out[:, 0] if vector else out

    def inverse_blocks(values):
        b = values.shape[-1]
        eye = (
            xp.eye(b, dtype=values.dtype, device=values.device)
            if torch
            else xp.eye(b, dtype=values.dtype)
        )
        eye = k.broadcast_to(eye, shape=tuple(values.shape))
        if torch:
            inverse, info = xp.linalg.solve_ex(values, eye)
            valid = k.all(k.eq(info, 0))
        elif backend.name == "numpy":
            try:
                inverse = xp.linalg.solve(values, eye)
                valid = xp.asarray(True)
            except xp.linalg.LinAlgError:
                inverse = xp.full_like(values, float("nan"))
                valid = xp.asarray(False)
        else:
            inverse = xp.linalg.solve(values, eye)
            valid = k.all(k.isfinite(inverse))
        return inverse, valid & k.all(k.isfinite(inverse))

    def solve(h, rhs, *, grid, orientation):
        values = spectrum(h, grid=grid, orientation=orientation)
        inverse, valid = inverse_blocks(values)
        vector = rhs.ndim == 1
        x = rhs.reshape((*grid, values.shape[-1], 1 if vector else rhs.shape[1]))
        out = fft(inverse @ fft(x, grid), grid, inverse=True).reshape(rhs.shape)
        if dtype_of(h.dtype).kind != "c" and dtype_of(rhs.dtype).kind != "c":
            out = k.real(out)
        return out, valid & k.all(k.isfinite(out))

    def inverse_diagonal(h, *, grid, orientation):
        values, valid = inverse_blocks(spectrum(h, grid=grid, orientation=orientation))
        b = values.shape[-1]
        values = values.reshape((prod(grid), b, b))
        diagonal = cat(tuple(k.sum(values[:, j, j])[None] / prod(grid) for j in range(b)))
        result = cat((diagonal,) * prod(grid))
        return (k.real(result) if dtype_of(h.dtype).kind != "c" else result), valid

    def determinant(h, *, grid, orientation):
        values = spectrum(h, grid=grid, orientation=orientation)
        phase, magnitude = xp.linalg.slogdet(values)
        phase = k.prod(phase.reshape((-1,)))
        if dtype_of(h.dtype).kind != "c":
            phase = k.real(phase)
        return phase, k.sum(magnitude)

    def spectral_values(h, *, grid, orientation, singular, hermitian):
        values = spectrum(h, grid=grid, orientation=orientation)
        valid = k.all(k.isfinite(values))
        if singular:
            result = xp.linalg.svdvals(values) if torch else xp.linalg.svd(values, compute_uv=False)
            result = flip(k.sort(result.reshape((-1,))), 0)
        elif hermitian:
            scale = k.maximum(k.max(k.abs(values)), 1)
            valid = valid & k.all(
                k.abs(values - swap(k.conj(values))) <= 32 * np.finfo(dtype_of(h.dtype)).eps * scale
            )
            result = k.sort(xp.linalg.eigvalsh(values).reshape((-1,)))
        else:
            result = xp.linalg.eigvals(values).reshape((-1,))
            # Query order: descending magnitude, then descending real and imaginary parts.
            if torch:
                for key in (k.imag, k.real, k.abs):
                    order = xp.argsort(key(result), descending=True, stable=True)
                    result = result[order]
            else:
                order = xp.lexsort((-k.imag(result), -k.real(result), -k.abs(result)))
                result = result[order]
        return result, valid

    def sample_blocks(h, noise, *, grid, orientation, inverse):
        values = spectrum(h, grid=grid, orientation=orientation)
        scale = k.maximum(k.max(k.abs(values)), 1)
        herm = k.all(
            k.abs(values - swap(k.conj(values))) <= 32 * np.finfo(dtype_of(h.dtype)).eps * scale
        )
        eigenvalues, basis = xp.linalg.eigh(values)
        refuted = xp.any(k.isfinite(eigenvalues) & (eigenvalues <= 0))
        resolved = k.all(k.isfinite(eigenvalues))
        safe = k.where(eigenvalues > 0, eigenvalues, 1)
        roots = 1 / k.sqrt(safe) if inverse else k.sqrt(safe)
        root = (basis * roots[..., None, :]) @ swap(k.conj(basis))
        x = noise.reshape((*grid, h.shape[-1], 1 if noise.ndim == 1 else noise.shape[1]))
        out = fft(root @ fft(x, grid), grid, inverse=True).reshape(noise.shape)
        if dtype_of(h.dtype).kind != "c":
            out = k.real(out)
        return out, herm, refuted, resolved & k.all(k.isfinite(out))

    def entries(h, *, grid, orientation, periodic, offset):
        h = orient(h, grid, orientation, periodic)
        r, c = h.shape[-2:]
        start_i, start_j = max(0, -offset), max(0, offset)
        length = max(0, min(prod(grid) * r - start_i, prod(grid) * c - start_j))
        i, j = np.arange(length) + start_i, np.arange(length) + start_j
        ic, jc = np.unravel_index(i // r, grid), np.unravel_index(j // c, grid)
        lag = tuple(
            (a - b) % n if periodic else a - b + n - 1 for a, b, n in zip(ic, jc, grid, strict=True)
        )
        indices = (*lag, i % r, j % c)
        if torch:
            indices = tuple(xp.as_tensor(x, device=h.device) for x in indices)
        return h[indices]

    def frobenius(h, *, grid, periodic):
        weight = np.ones(h.shape[:-2])
        if not periodic:
            for axis, n in enumerate(grid):
                shape = [1] * len(grid)
                shape[axis] = 2 * n - 1
                weight = weight * (n - np.abs(np.arange(2 * n - 1) - n + 1)).reshape(shape)
        else:
            weight = weight * prod(grid)
        weight = (
            xp.as_tensor(weight, dtype=k.real(h).dtype, device=h.device)
            if torch
            else xp.asarray(weight, dtype=k.real(h).dtype)
        )
        # Scale before squaring so a representable Frobenius norm survives in float32.
        if not all(h.shape):
            return k.sum(k.abs(h))
        _, exponent = k.frexp(k.max(k.component_abs(h)))
        unit = k.ldexp(h, -exponent)
        return k.ldexp(k.sqrt(k.sum(weight[..., None, None] * k.abs(unit) ** 2)), exponent)

    def precondition(h, *, grid, method):
        # Separable averaging of all signed representatives of each periodic lag.
        for axis, n in enumerate(grid):
            pieces = []
            for j in range(n):

                def at(index):
                    idx = [slice(None)] * h.ndim
                    idx[axis] = slice(index, index + 1)
                    return h[tuple(idx)]

                if j == 0:
                    value = at(n - 1)
                elif method == "chan":
                    value = ((n - j) * at(n - 1 + j) + j * at(j - 1)) / n
                elif 2 * j == n:
                    value = (at(n - 1 + j) + at(j - 1)) / 2
                else:
                    value = at(n - 1 + j if 2 * j < n else j - 1)
                pieces.append(value)
            h = cat(pieces, axis)
        return h

    def gs_diagonal(first, last):
        finite = k.all(k.isfinite(first)) & k.all(k.isfinite(last))
        # The formula is homogeneous of degree one. Normalize both inverse
        # columns before their quadratic products, then restore that scale.
        scale = k.maximum(k.max(k.abs(first)), k.max(k.abs(last)))
        scale = k.where(scale > 0, scale, 1)
        first, last = first / scale, last / scale
        products = first * flip(last, 0)
        shifted = cat((first[:1] * 0, last[:-1] * flip(first[1:], 0)))
        cumulative = (
            xp.cumsum(products - shifted, dim=0) if torch else xp.cumsum(products - shifted)
        )
        # A zero endpoint can acquire roundoff in a Fourier-based solve. Refuse an
        # endpoint indistinguishable from zero relative to its inverse column.
        threshold = 8 * first.shape[0] * np.finfo(dtype_of(first.dtype)).eps * k.max(k.abs(first))
        pivot = k.abs(first[0]) > threshold
        valid = pivot & finite
        result = (cumulative / k.where(pivot, first[0], 1)) * scale
        return result, valid & k.all(k.isfinite(result))

    def innovations(column, noise, *, inverse):
        n = column.shape[0]
        vector = noise.ndim == 1
        z = noise[:, None] if vector else noise
        prediction = column[:1] * 0 + 1
        variance = k.real(column[0])
        output = k.zeros(z.shape, dtype=dtype_of(z.dtype), like=z)
        refuted = k.isfinite(variance) & (variance <= 0)
        resolved = k.isfinite(variance)
        for i in range(n):
            if i:
                safe = k.where(variance > 0, variance, 1)
                gamma = -k.sum(column[1 : i + 1] * flip(prediction, 0)) / safe
                prediction = cat((prediction, prediction[:1] * 0)) + gamma * cat(
                    (prediction[:1] * 0, k.conj(flip(prediction, 0)))
                )
                variance = variance * (1 - k.abs(gamma) ** 2)
                refuted = refuted | (k.isfinite(variance) & (variance <= 0))
                resolved = resolved & k.isfinite(variance)
            root = k.sqrt(k.where(variance > 0, variance, 1))
            if inverse:
                contribution = k.conj(flip(prediction, 0))[:, None] * (z[i] / root)[None, :]
                output = cat((output[: i + 1] + contribution, output[i + 1 :]))
            else:
                value = root * z[i] - k.sum(prediction[1:, None] * flip(output[:i], 0), axis=0)
                output = cat((output[:i], value[None, :], output[i + 1 :]))
        out = output[:, 0] if vector else output
        return out, refuted, resolved & k.all(k.isfinite(out))

    routines = dict(
        toeplitz_grid_apply=action,
        toeplitz_grid_spectrum=spectrum,
        toeplitz_grid_solve=solve,
        toeplitz_grid_inverse_diagonal=inverse_diagonal,
        toeplitz_grid_slogdet=determinant,
        toeplitz_grid_values=spectral_values,
        toeplitz_grid_sample=sample_blocks,
        toeplitz_grid_diagonal=entries,
        toeplitz_grid_frobenius=frobenius,
        toeplitz_grid_precondition=precondition,
        toeplitz_gs_diagonal=gs_diagonal,
        toeplitz_innovations=innovations,
    )

    def concrete(function):
        def run(*args, **kwargs):
            if "grid" in kwargs:
                kwargs["grid"] = tuple(map(int, kwargs["grid"]))
            return function(*args, **kwargs)

        return run

    backend.kernels.update({name: concrete(function) for name, function in routines.items()})
