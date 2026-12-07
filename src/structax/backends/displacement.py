"""Generalized Schur and GKO routines, installed with each backend."""

from math import sqrt

import numpy as np

from .operations import Operations


def _numpy_scan(step, state, inputs, *, reverse=False):
    def first_length(tree):
        if isinstance(tree, (tuple, list)):
            for part in tree:
                length = first_length(part)
                if length is not None:
                    return length
            return None
        return len(tree)

    def slice_at(tree, index):
        if isinstance(tree, tuple):
            return tuple(slice_at(part, index) for part in tree)
        if isinstance(tree, list):
            return [slice_at(part, index) for part in tree]
        return tree[index]

    def stack_trees(items):
        sample = items[0]
        if isinstance(sample, tuple):
            return tuple(stack_trees([item[j] for item in items]) for j in range(len(sample)))
        if isinstance(sample, list):
            return [stack_trees([item[j] for item in items]) for j in range(len(sample))]
        return np.stack(items, axis=0)

    n = first_length(inputs) or 0
    order = range(n - 1, -1, -1) if reverse else range(n)
    outputs = []
    for i in order:
        state, item = step(state, slice_at(inputs, i))
        outputs.append(item)
    if reverse:
        outputs.reverse()
    return state, (stack_trees(outputs) if outputs else ())


def register_displacement(backend, dtype_of):
    """Bind displacement recurrences to this backend once at initialization."""
    name = backend.name
    k = Operations(backend.kernels)

    def canonical_dtype(value):
        return dtype_of(getattr(value, "dtype", value))

    def tolerance(n, dtype):
        return 8 * int(n) * np.finfo(dtype_of(dtype)).eps

    def _fft_size(count):
        return 1 << (count - 1).bit_length()

    def _polynomial_fft(polynomials, length):
        columns = tuple(k.pad(x, after=length - x.shape[0])[:, None] for x in polynomials)
        return k.fft(k.concatenate(columns, axis=1))

    def _reflect(polynomial):
        return k.pad(k.conj(k.flip(polynomial)), before=1)

    def _schur_tail(alpha, beta, left_x, left_y):
        count, half = alpha.shape[0], left_x.shape[0]
        length = _fft_size(count)
        spectrum = _polynomial_fft((left_x, left_y, _reflect(left_x), _reflect(left_y)), length)
        x, y, reflected_x, reflected_y = k.transpose(spectrum)
        a, b = k.transpose(_polynomial_fft((alpha, beta), length))
        # Only degrees [half, count) are needed. Aliasing in the cyclic convolution
        # can affect degrees below half, which are discarded.
        tail = k.fft(
            k.concatenate(
                ((a * y - b * x)[:, None], (b * reflected_y - a * reflected_x)[:, None]), axis=1
            ),
            inverse=True,
        )[half:count] * sqrt(length)
        if canonical_dtype(alpha).kind != "c":
            tail = k.real(tail)
        # The common scale cancels in α/β and keeps long sequences away from underflow.
        scale = k.abs(tail[0, 1])
        tail = tail / k.where(scale > 0, scale, 1)
        return (tail[:, 0], tail[:, 1]), spectrum

    def _schur_pair(alpha, beta, *, recurse, scan, cond):
        count = int(alpha.shape[0])
        if count == 1:
            gamma = alpha / beta
            return gamma, k.ones((1,), dtype=alpha.dtype, like=alpha), k.abs(gamma)
        half = count // 2
        length = _fft_size(count)
        first = alpha[:half], beta[:half]
        if cond is not None and count % 2 == 0:
            # Both children have the same size. Trace the child once and call it
            # in order on the original prefix and on the tail it defines.
            zero = k.zeros((half,), dtype=alpha.dtype, like=alpha)
            dtype = np.promote_types(canonical_dtype(alpha), np.complex64)
            empty_spectrum = k.zeros((length, 4), dtype=dtype, like=alpha)

            def step(left, second):
                inputs, spectrum = cond(
                    second, lambda: _schur_tail(alpha, beta, *left), lambda: (first, empty_spectrum)
                )
                x, y, moduli = recurse(*inputs)
                return (x, y), (spectrum, moduli)

            steps = k.eq(k.arange(alpha, n=2), 1)
            (right_x, right_y), (spectra, moduli) = scan(step, (zero, zero), steps)
            spectrum = spectra[1]
            moduli = k.reshape(moduli, shape=(count,))
        else:
            left_x, left_y, left_moduli = recurse(*first)
            inputs, spectrum = _schur_tail(alpha, beta, left_x, left_y)
            right_x, right_y, right_moduli = recurse(*inputs)
            moduli = k.concatenate((left_moduli, right_moduli))

        x, y, reflected_x, reflected_y = k.transpose(spectrum)
        c, d = k.transpose(_polynomial_fft((right_x, right_y), length))
        composed = k.fft(
            k.concatenate(
                ((reflected_y * c + x * d)[:, None], (reflected_x * c + y * d)[:, None]), axis=1
            ),
            inverse=True,
        )[:count] * sqrt(length)
        if canonical_dtype(alpha).kind != "c":
            composed = k.real(composed)
        return composed[:, 0], composed[:, 1], moduli

    def _prefix_products(values):
        n = values.shape[0]
        if n < 2:
            return values
        pairs = n // 2
        odd, even = values[1 : 2 * pairs : 2], values[::2]
        right = _prefix_products(even[:pairs] * odd)
        before = k.concatenate((k.ones((1,), dtype=values.dtype, like=values), right))
        left = even * before[: even.shape[0]]
        interleaved = k.concatenate((left[:pairs, None], right[:, None]), axis=1)
        result = k.reshape(interleaved, shape=(2 * pairs,))
        return k.concatenate((result, left[pairs:])) if n % 2 else result

    def _run_schur(column, *, recurse):
        variance = k.real(column[:1])
        finite_variance = k.isfinite(variance[0])
        nonpositive = finite_variance & (variance[0] <= 0)
        if column.shape[0] == 1:
            return k.ones((1,), dtype=column.dtype, like=column), variance, nonpositive
        scale = k.abs(variance)
        column = column / k.where((scale > 0) & k.isfinite(scale), scale, 1)
        x, y, moduli = recurse(-column[1:], column[:-1])
        last = _reflect(y) + k.pad(k.conj(k.flip(x)), after=1)
        variances = variance * _prefix_products((1 - moduli) * (1 + moduli))
        # A nonfinite coefficient is a numerical breakdown. A finite first
        # failure of the Schur test refutes positive definiteness.
        count = moduli.shape[0]
        indices = k.arange(moduli, n=count)
        finite = k.isfinite(moduli)
        first_bad = -k.max(k.where(finite & (moduli < 1), -count, -indices))
        bad = first_bad < count
        finite_failure = bad & k.gather(finite, k.where(bad, first_bad, 0))
        refuted = nonpositive | (finite_variance & finite_failure)
        return last, k.concatenate((variance, variances)), refuted

    def _swap_indices(indices, i, j):
        return k.where(k.eq(indices, i), j, k.where(k.eq(indices, j), i, indices))

    def _maximum_abs(values):
        magnitude = k.abs(values)
        return k.max(magnitude) if all(values.shape) else k.sum(magnitude)

    def _run_gko(omega, lam, u, v, *, scan):
        n = int(omega.shape[0])
        indices = k.arange(omega, n=n)
        peak = _maximum_abs(u)
        usable = k.all(k.isfinite(omega)) & k.all(k.isfinite(lam)) & k.isfinite(peak)
        usable = usable & k.isfinite(_maximum_abs(v))
        if n == 0:
            return indices, u, v, omega, usable
        real_dtype = canonical_dtype(k.real(omega))
        cutoff = tolerance(n, real_dtype)
        zero = k.zeros((), dtype=real_dtype, like=omega)

        def eliminate(state, i):
            nodes, left, right, order, scale, valid = state
            column_node, vk = k.gather(lam, i), k.gather(right, i)
            active = indices >= i
            den = k.where(active, nodes - column_node, 1)
            column = k.where(active, k.matmul(left, vk) / den, 0)
            magnitude = k.abs(column)
            largest = k.max(magnitude)
            # Break ties by the first active index.
            first = -k.max(k.where(active & k.eq(magnitude, largest), -indices, -n))
            selected = k.where(first < n, first, i)
            swaps = _swap_indices(indices, i, selected)
            nodes, left, order = (k.gather(x, swaps) for x in (nodes, left, order))
            uk, row_node = k.gather(left, i), k.gather(nodes, i)
            pivot = k.gather(column, selected)
            scale = k.maximum(scale, largest)
            resolved = (k.abs(pivot) > cutoff * scale) & k.isfinite(pivot)
            safe = k.where(resolved, pivot, 1)
            below = indices > i
            multipliers = k.where(below, k.gather(column, swaps) / safe, 0)
            row_den = k.where(below, row_node - lam, 1)
            upper = k.where(below, (k.matmul(right, uk) / row_den) / safe, 0)
            left = left - multipliers[:, None] * uk
            right = right - upper[:, None] * vk
            growth = k.maximum(_maximum_abs(left), _maximum_abs(right))
            valid = valid & resolved & k.isfinite(growth)
            valid = valid & k.all(k.isfinite(column)) & k.all(k.isfinite(upper))
            return (nodes, left, right, order, scale, valid), (uk, vk, pivot)

        (_, _, _, order, _, valid), (left, right, pivots) = scan(
            eliminate, (omega, u, v, indices, zero, usable), indices
        )
        return order, left, right, pivots, valid

    def _triangular_column(nodes, generators, pivot, active=None):
        node, row, column, value = pivot
        separation = nodes - node
        if active is not None:
            separation = k.where(active, separation, 1)
        coefficients = (k.matmul(generators, row) / separation) / value
        if active is not None:
            coefficients = k.where(active, coefficients, 0)
        return generators - coefficients[:, None] * column, coefficients

    def _forward_substitution(nodes, generators, pivots, rhs, *, scan):
        indices = k.arange(nodes, n=nodes.shape[0])

        def step(state, inputs):
            generators, rhs = state
            i, *pivot = inputs
            generators, lower = _triangular_column(nodes, generators, pivot, indices > i)
            value = k.gather(rhs, i)
            return (generators, rhs - lower[:, None] * value), value

        return scan(step, (generators, rhs), (indices, *pivots))[1]

    def _back_substitution(nodes, generators, pivots, rhs, *, scan, cond, recurse):
        n = int(nodes.shape[0])
        if n == 1:
            return rhs
        half = n // 2
        left = tuple(x[:half] for x in pivots)
        right = tuple(x[half:] for x in pivots)
        trailing_nodes = nodes[half:]
        trailing_generators = generators[half:]

        # Generate the right child's Schur generators, then solve its trailing block.
        # Each off-diagonal rectangle is swept twice, without retaining its entries.
        def right_inputs():
            def advance(generators, pivot):
                updated, _ = _triangular_column(trailing_nodes, generators, pivot)
                return updated, pivot[3]

            tail, _ = scan(advance, trailing_generators, left)
            return trailing_nodes, tail, right, rhs[half:]

        def left_inputs(solved):
            def contract(generators, pivot):
                updated, row = _triangular_column(trailing_nodes, generators, pivot)
                return updated, k.matmul(row, solved)

            _, correction = scan(contract, trailing_generators, left)
            return nodes[:half], generators[:half], left, rhs[:half] - correction

        if cond is not None and n % 2 == 0:

            def step(solved, is_left):
                result = recurse(*cond(is_left, lambda: left_inputs(solved), right_inputs))
                return result, result

            steps = k.eq(k.arange(nodes, n=2), 1)
            _, (trailing, leading) = scan(step, rhs[half:], steps)
        else:
            trailing = recurse(*right_inputs())
            leading = recurse(*left_inputs(trailing))
        return k.concatenate((leading, trailing))

    def _run_substitution(
        omega, lam, u, v, left, right, pivots, rhs, *, transposed, scan, backward
    ):
        if not all(rhs.shape):
            return rhs
        lower = (omega, u, (lam, right, left, pivots))
        upper = (-lam, v, (-omega, left, right, pivots))
        forward, reverse = (upper, lower) if transposed else (lower, upper)
        vector = len(rhs.shape) == 1
        rhs = rhs[:, None] if vector else rhs
        y = _forward_substitution(*forward, rhs, scan=scan) / pivots[:, None]
        result = backward(*reverse, y)
        return result[:, 0] if vector else result

    if name == "jax":
        from jax import jit
        from jax.lax import cond, scan
    elif name == "numpy":
        scan = _numpy_scan
        cond = None

        def jit(function):
            return function
    else:
        from .torch_loops import scan

        cond = None

        def jit(function):
            return function

    @jit
    def schur_pair(alpha, beta):
        return _schur_pair(alpha, beta, recurse=schur_pair, scan=scan, cond=cond)

    @jit
    def backward(nodes, generators, pivots, rhs):
        return _back_substitution(
            nodes, generators, pivots, rhs, scan=scan, cond=cond, recurse=backward
        )

    def schur(column):
        return _run_schur(column, recurse=schur_pair)

    def elimination(omega, lam, u, v):
        return _run_gko(omega, lam, u, v, scan=scan)

    def substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed):
        return _run_substitution(
            omega,
            lam,
            u,
            v,
            left,
            right,
            pivots,
            rhs,
            transposed=transposed,
            scan=scan,
            backward=backward,
        )

    # The local kernels dispatch only the loop control. All array algebra uses kernels.
    backend.kernels["_gko_elimination"] = jit(elimination)
    backend.kernels["_gko_substitution"] = substitution
    backend.kernels["_generalized_schur"] = jit(schur)
