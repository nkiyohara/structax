"""Numerical recurrences for sparse direct kernels."""

from functools import partial

import numpy as np


def _find_slot(rows, ptr, col, row, *, fori, depth, xp):
    def search(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        before = rows[mid] < row
        return xp.where(before, mid + 1, lo), xp.where(before, hi, mid)

    # The filled envelope guarantees that the requested row occurs in the column.
    # Pass the last valid slot as the upper bound, so converged searches stay in range.
    return fori(0, depth, search, (ptr[col], ptr[col + 1] - 1))[0]


def _pivot_scales(values, upper, rows, ptr, *, general, xp, fori, put):
    """Equilibrate rows and columns for the error calculation only."""
    ones = xp.ones_like(xp.real(values[: ptr.shape[0] - 1]))

    def balance(_, scales):
        left, right = scales

        def column(j, maxima):
            def entry(p, maxima):
                r, c = maxima
                i = rows[p]
                below = xp.abs(values[p]) / left[i] / right[j]
                above = xp.abs(upper[p]) / left[j] / right[i] if general else below
                r = put(r, i, xp.maximum(r[i], below))
                r = put(r, j, xp.maximum(r[j], above))
                if general:
                    c = put(c, i, xp.maximum(c[i], above))
                    c = put(c, j, xp.maximum(c[j], below))
                return r, c

            return fori(ptr[j], ptr[j + 1], entry, maxima)

        r, c = fori(0, len(ones), column, (xp.zeros_like(ones), xp.zeros_like(ones)))
        left = left * xp.sqrt(xp.where(r > 0, r, 1))
        right = right * xp.sqrt(xp.where(c > 0, c, 1)) if general else left
        return left, right

    return fori(0, 3, balance, (ones, ones))


def _inherited(factor, rows, ptr, local, scale, *, unit, depth, xp, fori, put):
    """Diagonal of M diag(local) Mᴴ, with M the inverse scaled unit factor.

    Apply each elimination from both sides, retaining the signed off-diagonal
    entries in the same filled envelope. Recursing on absolute multipliers
    instead can amplify errors exponentially even for well-conditioned inputs.
    """
    if not unit:
        # Scale before the loop so the compiler cannot form cross-products
        # of two large (or two tiny) numbers when normalizing the column.
        factor = factor / scale[rows]

    def column(j, front):
        start, stop = ptr[j], ptr[j + 1]
        corner = xp.maximum(xp.real(front[start]), 0) + local[j]
        front = put(front, start, corner)
        head = factor[start]
        divisor = xp.where(xp.abs(head) > 0, head, 1)

        def tail(p):
            if unit:
                return factor[p] * (scale[j] / scale[rows[p]])
            return factor[p] / divisor

        def outer(p, front):
            left = xp.conj(tail(p))
            half = xp.conj(front[p]) - left * (corner / 2)

            def inner(q, front):
                dest = _find_slot(rows, ptr, rows[p], rows[q], fori=fori, depth=depth, xp=xp)
                right = tail(q)
                change = (front[q] - right * (corner / 2)) * left + right * half
                return put(front, dest, front[dest] - change)

            return fori(p, stop, inner, front)

        return fori(start + 1, stop, outer, front)

    front = fori(0, len(local), column, xp.zeros_like(factor))
    return xp.real(front[ptr[:-1]])


def _run_elimination(
    values, rows, ptr, upper, *, kind, work, depth, dtype_of, xp, fori, put, is_zero
):
    general = kind == "lu"
    cholesky = kind == "cholesky"
    info = np.finfo(dtype_of(values.dtype))
    eps, tiny = info.eps, info.tiny
    complex_values = xp.iscomplexobj(values)
    rounding = 4 if complex_values else 2
    good = xp.asarray(True, device=getattr(values, "device", None))
    if ptr.shape[0] == 1:
        return values, upper, good

    # A flushed component costs at most one smallest normal number. Inspect
    # the stored bits since a floating comparison can already see zero.
    def underflow(original, restored=None):
        def loss(x, y):
            # With gradual underflow a stored subnormal is still read exactly.
            lost = y == 0 if restored is None else xp.abs(y) < tiny
            return xp.where(~is_zero(x) & lost, tiny / eps, 0)

        computed = original if restored is None else restored
        if complex_values:
            return loss(original.real, computed.real) + loss(original.imag, computed.imag)
        return loss(original, computed)

    lower_loss = underflow(values)
    if general:
        upper_loss = underflow(upper)

    # As in torch_sparse._PivotErrors, the first-order perturbation of a pivot
    # is (M E N)ⱼⱼ for inverse unit factors M and N. Accumulate the row and
    # column sums of |E| in units of epsilon on the equilibrated matrix. Here
    # every scalar subtraction rounds separately, unlike a level reduction.
    left, right = _pivot_scales(
        values, upper, rows, ptr, general=general, xp=xp, fori=fori, put=put
    )

    def record(errors, i, j, lost):
        r, c = errors
        r = put(r, i, r[i] + lost)
        if general:
            c = put(c, j, c[j] + lost)
        else:
            r = put(r, j, r[j] + xp.where(i == j, 0, lost))
        return r, c

    def scaled(amount, i, j):
        return amount / left[i] / right[j]

    def product_loss(x, y, product=None):
        if product is None:
            product = x * y
        lost = ~is_zero(x) & ~is_zero(y) & (xp.abs(product) < tiny)
        return xp.where(lost, tiny / eps, 0)

    def subtraction_loss(x, y, difference):
        # A flushed difference looks like exact cancellation unless we compare the operands.
        return xp.where((x != y) & (xp.abs(difference) < tiny), tiny / eps, 0)

    def update(entries, dest, i, j, a, b, errors, *, duplicate=False):
        entry = entries[dest]
        term = a * b
        result = entry - term
        # A separately rounded product may be flushed before subtraction.
        # Check each real product even if the other complex component is large.
        if complex_values:
            loss = (
                product_loss(a.real, b.real)
                + product_loss(a.imag, b.imag)
                + product_loss(a.real, b.imag)
                + product_loss(a.imag, b.real)
                + subtraction_loss(entry.real, term.real, result.real)
                + subtraction_loss(entry.imag, term.imag, result.imag)
            )
        else:
            loss = product_loss(a, b, term) + subtraction_loss(entry, term, result)
        lost = rounding * scaled(xp.abs(term), i, j) + 0.5 * scaled(xp.abs(result), i, j)
        lost = lost + scaled(loss, i, j)
        return put(entries, dest, result), record(errors, i, j, xp.where(duplicate, 0, lost))

    def column(j, state):
        lower, upper, good, errors = state
        start, stop = ptr[j], ptr[j + 1]
        pivot = lower[start] if general else xp.real(lower[start])
        scale = xp.abs(values[start])
        if not cholesky:
            scale = fori(start + 1, stop, lambda p, s: xp.maximum(s, xp.abs(values[p])), scale)
            scale = xp.maximum(scale, xp.abs(lower[start] - values[start]))
        valid = xp.isfinite(pivot) & (pivot > 0 if cholesky else xp.abs(pivot) > 8 * eps * scale)
        divisor = xp.where(valid, pivot, 1)
        diagonal_loss = scaled(lower_loss[start], j, j)
        if cholesky:
            diagonal_loss = diagonal_loss + rounding * scaled(xp.abs(pivot), j, j)
            divisor = xp.sqrt(divisor)
        errors = record(errors, j, j, diagonal_loss)
        lower = put(lower, start, divisor if cholesky else pivot)

        def divide(p, state):
            lower, errors = state
            i = rows[p]
            entry = lower[p]
            quotient = entry / divisor
            # Charge a lost multiplier at the original entry. Its effect on
            # later pivots depends on the other factor, just like roundoff.
            restored = quotient * divisor
            loss = xp.abs(entry - restored) / eps + underflow(entry, restored)
            lost = rounding * scaled(xp.abs(entry), i, j) + scaled(lower_loss[p] + loss, i, j)
            errors = record(errors, i, j, lost)
            if general:
                errors = record(errors, j, i, scaled(upper_loss[p], j, i))
            return put(lower, p, quotient), errors

        lower, errors = fori(start + 1, stop, divide, (lower, errors))

        def update_column(p, state):
            lower, upper, errors = state
            col = rows[p]
            if general:
                multiplier = upper[p]
            else:
                multiplier = xp.conj(lower[p]) if cholesky else xp.conj(lower[p]) * divisor

            def update_entry(q, state):
                lower, upper, errors = state
                row = rows[q]
                dest = _find_slot(rows, ptr, col, row, fori=fori, depth=depth, xp=xp)
                lower, errors = update(lower, dest, row, col, lower[q], multiplier, errors)
                # The duplicate diagonal in upper storage is unused until its pivot.
                if general:
                    upper, errors = update(
                        upper, dest, col, row, lower[p], upper[q], errors, duplicate=p == q
                    )
                return lower, upper, errors

            return fori(p, stop, update_entry, (lower, upper, errors))

        lower, upper, errors = fori(start + 1, stop, update_column, (lower, upper, errors))
        if general:
            upper = put(upper, start, pivot)
        return lower, upper, good & valid, errors

    # Eager mutable backends keep a read-only copy of the input for pivot scaling.
    errors = xp.zeros_like(left), xp.zeros_like(right)
    lower, upper, good, (r, c) = fori(
        0,
        ptr.shape[0] - 1,
        column,
        (xp.asarray(values, copy=True), xp.asarray(upper, copy=True), good, errors),
    )
    # Cauchy-Schwarz bounds each pivot error by the geometric mean of
    # diag(M diag(r) Mᴴ) and diag(Nᴴ diag(c) N). For Hermitian inputs they agree.
    inherit = partial(_inherited, depth=depth, xp=xp, fori=fori, put=put)
    bound = inherit(lower, rows, ptr, r, left, unit=not cholesky)
    if general:
        other = inherit(upper, rows, ptr, c, right, unit=False)
        bound = xp.sqrt(bound) * xp.sqrt(other)
    pivots = xp.abs(lower[ptr[:-1]])
    scaled_pivots = (pivots / left) ** 2 if cholesky else pivots / left / right
    good = good & xp.all(scaled_pivots > eps * bound)
    return lower, upper, good & xp.all(xp.isfinite(lower)) & xp.all(xp.isfinite(upper))


def _run_linear_substitution(
    values,
    vector,
    rows,
    cols,
    ptr,
    pivots,
    reverse_slots,
    reverse_ptr,
    *,
    lower,
    unit,
    xp,
    fori,
    put,
    linear_solve,
    dtype_of,
):
    def substitute(v, x, c, p, orientation):
        return _run_substitution(
            v,
            x,
            c,
            p,
            pivots,
            lower=orientation,
            unit=unit,
            dtype_of=dtype_of,
            xp=xp,
            fori=fori,
            put=put,
        )

    if linear_solve is None or not vector.shape[0]:
        return substitute(values, vector, cols, ptr, lower)

    def action(x):
        shape = (values.shape[0],) + (1,) * (x.ndim - 1)
        diagonal_shape = (pivots.shape[0],) + (1,) * (x.ndim - 1)
        off_diagonal = values.reshape(shape) * x[cols]
        return (pivots.reshape(diagonal_shape) * x).at[rows].add(off_diagonal)

    def solve(_, x):
        return substitute(values, x, cols, ptr, lower)

    def transpose(_, x):
        return substitute(values[reverse_slots], x, rows[reverse_slots], reverse_ptr, not lower)

    return linear_solve(action, vector, solve=solve, transpose_solve=transpose, has_aux=True)


def _run_substitution(values, vector, cols, ptr, pivots, *, lower, unit, dtype_of, xp, fori, put):
    n = vector.shape[0]
    good = xp.asarray(True, device=getattr(vector, "device", None))
    if not n:
        return vector, good
    eps = np.finfo(dtype_of(values.dtype)).eps * 8

    def row(step, state):
        solution, good = state
        i = step if lower else n - 1 - step
        pivot = pivots[i]
        scale = xp.abs(pivot)

        def accumulate(p, state):
            rhs, scale = state
            return rhs - values[p] * solution[cols[p]], xp.maximum(scale, xp.abs(values[p]))

        rhs = vector[i]
        if values.shape[0]:
            rhs, scale = fori(ptr[i], ptr[i + 1], accumulate, (rhs, scale))
        if not unit:
            valid = xp.isfinite(pivot) & (xp.abs(pivot) > eps * scale)
            rhs = rhs / xp.where(valid, pivot, 1)
            good = good & valid
        return put(solution, i, rhs), good

    return fori(0, n, row, (xp.zeros_like(vector), good))


def _run_selected(lower, upper, rows, ptr, *, kind, unit, work, depth, dtype_of, xp, fori, put):
    general, cholesky = kind == "lu", kind == "cholesky"
    n = ptr.shape[0] - 1
    entries = xp.zeros_like(lower)
    device = getattr(lower, "device", None)
    other = xp.zeros_like(upper) if general else xp.zeros((0,), dtype=lower.dtype, device=device)
    if not n:
        return entries, other
    zero = xp.zeros((), dtype=lower.dtype, device=device)
    # The squares of magnitudes in this band, and their reciprocals, are normal numbers.
    small = float(np.sqrt(np.finfo(dtype_of(lower.dtype)).tiny))

    def column(step, state):
        lo, hi = state
        j = n - step - 1
        start, stop = ptr[j], ptr[j + 1]
        left_scale = 1 if unit else lower[start]
        pivot = 1 if cholesky else upper[start] if general else upper[j]
        if unit:
            diagonal = 1 / pivot
        else:
            # 1 / (pivot |left|²) can be a number when 1 / pivot or 1 / |left|² is
            # not. Divide by the pivot last unless the square of the factor
            # diagonal leaves the normal range; then the pivot must offset it.
            scaled = 1 / left_scale
            if cholesky:
                diagonal = scaled / xp.conj(left_scale)
            else:
                size = xp.abs(left_scale)
                diagonal = xp.where(
                    (size >= small) & (size <= 1 / small),
                    (scaled / xp.conj(left_scale)) / pivot,
                    (scaled / pivot) / xp.conj(left_scale),
                )
        diagonal = xp.asarray(diagonal, dtype=lower.dtype, device=device)

        def tail(p, state):
            lo, hi, diagonal = state
            i = rows[p]

            def accumulate(q, pair):
                r = rows[q]
                slot = _find_slot(
                    rows, ptr, xp.minimum(i, r), xp.maximum(i, r), fori=fori, depth=depth, xp=xp
                )
                above = hi[slot] if general else xp.conj(lo[slot])
                z_ir = xp.where(i >= r, lo[slot], above)
                value = pair[0] - z_ir * (lower[q] / left_scale)
                if general:
                    z_ri = xp.where(i <= r, lo[slot], above)
                    return value, pair[1] - (upper[q] / pivot) * z_ri
                return value, zero

            below, above = fori(start + 1, stop, accumulate, (zero, zero))
            lo = put(lo, p, below)
            if general:
                hi = put(hi, p, above)
            else:
                above = xp.conj(below)
            correction = above * (lower[p] / left_scale)
            if not general:
                correction = xp.real(correction)
            return lo, hi, diagonal - correction

        lo, hi, diagonal = fori(start + 1, stop, tail, (lo, hi, diagonal))
        return put(lo, start, diagonal), hi

    return fori(0, n, column, (entries, other))


def _hermitian_factor(lower, upper, ptr, *, kind, unit, xp):
    """Read the unit lower factor L and pivots D of A = L D Lᴴ from stored factors."""

    def scale(j):
        return 1 if unit else lower[ptr[j]]

    def pivot(j):
        if unit:
            return upper[j]
        size = lower[ptr[j]]
        magnitude = xp.real(size * xp.conj(size))
        return magnitude if kind == "cholesky" else upper[j] * magnitude

    return scale, pivot


def _run_selected_tangent(
    lower,
    upper,
    inverse,
    below,
    above,
    rows,
    ptr,
    *,
    kind,
    unit,
    work,
    depth,
    dtype_of,
    xp,
    fori,
    put,
):
    """Linearize unpivoted elimination and the selected-inverse recurrence.

    The base point is Hermitian, A = L D Lᴴ with U = Lᴴ, but the direction E is not:
    `below[p]` holds Eᵢⱼ and `above[p]` holds Eⱼᵢ for the filled slot p = (i, j), i ≥ j.
    The first sweep differentiates the Schur updates Sᵢⱼ −= Lᵢₖ Dₖ Uₖⱼ column by column.
    The second differentiates Zᵢⱼ = −Σ Zᵢₖ Lₖⱼ, Zⱼᵢ = −Σ Uⱼₖ Zₖᵢ and
    Zⱼⱼ = 1/Dⱼ − Σ Uⱼₖ Zₖⱼ in reverse column order, and returns both triangles of dZ.
    """
    del work, dtype_of
    n = ptr.shape[0] - 1
    if not n:
        return xp.zeros_like(below), xp.zeros_like(above)
    scale, pivot = _hermitian_factor(lower, upper, ptr, kind=kind, unit=unit, xp=xp)
    zero = xp.zeros((), dtype=lower.dtype, device=getattr(lower, "device", None))

    def slot(i, r):
        return _find_slot(
            rows, ptr, xp.minimum(i, r), xp.maximum(i, r), fori=fori, depth=depth, xp=xp
        )

    def eliminate(k, state):
        start, stop = ptr[k], ptr[k + 1]
        d_pivot = state[0][start]

        def outer(p, state):
            i = rows[p]
            l_ik = lower[p] / scale(k)
            # Read column k from the carry. A read from the enclosing loop's buffer
            # keeps it alive across the updates, so XLA copies it on every column.
            s_ik, s_ki = state[0][p], state[1][p]

            def inner(q, state):
                lo, up = state
                r = rows[q]
                l_rk = lower[q] / scale(k)
                dest = slot(i, r)
                # (r, i): dSᵣᵢ −= dSᵣₖ Uₖᵢ + Lᵣₖ dSₖᵢ − Lᵣₖ Uₖᵢ dDₖ, with Uₖᵢ = conj Lᵢₖ.
                change = lo[q] * xp.conj(l_ik) + l_rk * s_ki - l_rk * xp.conj(l_ik) * d_pivot
                lo = put(lo, dest, lo[dest] - change)
                # (i, r), r > i: dSᵢᵣ −= dSᵢₖ Uₖᵣ + Lᵢₖ dSₖᵣ − Lᵢₖ Uₖᵣ dDₖ.
                mirror = s_ik * xp.conj(l_rk) + l_ik * up[q] - l_ik * xp.conj(l_rk) * d_pivot
                up = put(up, dest, up[dest] - xp.where(r > i, mirror, zero))
                return lo, up

            return fori(p, stop, inner, state)

        return fori(start + 1, stop, outer, state)

    lo, up = fori(0, n, eliminate, (xp.asarray(below, copy=True), xp.asarray(above, copy=True)))

    def select(step, state):
        z_lo, z_up = state
        j = n - step - 1
        start, stop = ptr[j], ptr[j + 1]
        d_j, d_pivot = pivot(j), lo[start]

        def factor(q):
            l_rj = lower[q] / scale(j)
            # dLᵣⱼ and dUⱼᵣ from the final Schur entries of column j.
            return l_rj, (lo[q] - l_rj * d_pivot) / d_j, (up[q] - xp.conj(l_rj) * d_pivot) / d_j

        def off_diagonal(p, state):
            z_lo, z_up = state
            i = rows[p]

            def accumulate(q, pair):
                r = rows[q]
                l_rj, dl_rj, du_jr = factor(q)
                position = slot(i, r)
                base = inverse[position]
                z_ir = xp.where(i >= r, base, xp.conj(base))
                dz_ir = xp.where(i >= r, z_lo[position], z_up[position])
                dz_ri = xp.where(r >= i, z_lo[position], z_up[position])
                return (
                    pair[0] - dz_ir * l_rj - z_ir * dl_rj,
                    pair[1] - du_jr * xp.conj(z_ir) - xp.conj(l_rj) * dz_ri,
                )

            below_value, above_value = fori(start + 1, stop, accumulate, (zero, zero))
            return put(z_lo, p, below_value), put(z_up, p, above_value)

        z_lo, z_up = fori(start + 1, stop, off_diagonal, (z_lo, z_up))

        def diagonal(q, total):
            l_rj, _, du_jr = factor(q)
            return total - du_jr * inverse[q] - xp.conj(l_rj) * z_lo[q]

        total = fori(start + 1, stop, diagonal, -(d_pivot / d_j) / d_j)
        return put(z_lo, start, total), z_up

    return fori(0, n, select, (xp.zeros_like(below), xp.zeros_like(above)))


def _run_selected_adjoint(
    lower,
    upper,
    inverse,
    seed_below,
    seed_above,
    rows,
    ptr,
    *,
    kind,
    unit,
    work,
    depth,
    dtype_of,
    xp,
    fori,
    put,
):
    """Transpose `_run_selected_tangent` under the real pairing Re⟨x̄, x⟩.

    The transposed selected-inverse sweep runs in increasing column order and the
    transposed elimination sweep in decreasing order. The recurrences are complex
    linear in E, so every coefficient enters conjugated.
    """
    del work, dtype_of
    n = ptr.shape[0] - 1
    if not n:
        return xp.zeros_like(seed_below), xp.zeros_like(seed_above)
    scale, pivot = _hermitian_factor(lower, upper, ptr, kind=kind, unit=unit, xp=xp)
    device = getattr(lower, "device", None)
    zero = xp.zeros((), dtype=lower.dtype, device=device)

    def slot(i, r):
        return _find_slot(
            rows, ptr, xp.minimum(i, r), xp.maximum(i, r), fori=fori, depth=depth, xp=xp
        )

    def select(j, state):
        z_lo, z_up, s_lo, s_up = state
        start, stop = ptr[j], ptr[j + 1]
        d_j = pivot(j)

        def diagonal(q, z_lo):
            return put(z_lo, q, z_lo[q] - (lower[q] / scale(j)) * z_lo[start])

        z_lo = fori(start + 1, stop, diagonal, z_lo)

        def column(q, state):
            z_lo, z_up, s_lo, s_up, d_bar = state
            r = rows[q]
            l_rj = lower[q] / scale(j)

            def pairs(p, state):
                # Slot p of column j is never the target (i, r), so every read below
                # comes from the latest buffer. Reading a buffer from before an update
                # makes XLA copy it whole on each iteration.
                z_lo, z_up, bar_l, bar_u = state
                i = rows[p]
                position = slot(i, r)
                base = inverse[position]
                z_ir = xp.where(i >= r, base, xp.conj(base))
                # dZᵢⱼ reads dZᵢᵣ and dLᵣⱼ; dZⱼᵢ reads dUⱼᵣ and dZᵣᵢ.
                to_ir = -xp.conj(l_rj) * z_lo[p]
                to_ri = -l_rj * z_up[p]
                lower_part = xp.where(i >= r, to_ir, zero) + xp.where(r >= i, to_ri, zero)
                z_lo = put(z_lo, position, z_lo[position] + lower_part)
                to_ir = -xp.conj(l_rj) * z_lo[p]
                upper_part = xp.where(i < r, to_ir, zero) + xp.where(r < i, to_ri, zero)
                z_up = put(z_up, position, z_up[position] + upper_part)
                bar_l = bar_l - xp.conj(z_ir) * z_lo[p]
                return z_lo, z_up, bar_l, bar_u - z_ir * z_up[p]

            u_seed = -xp.conj(inverse[q]) * z_lo[start]
            z_lo, z_up, bar_l, bar_u = fori(start + 1, stop, pairs, (z_lo, z_up, zero, u_seed))
            # dLᵣⱼ = (dSᵣⱼ − Lᵣⱼ dDⱼ) / Dⱼ and dUⱼᵣ = (dSⱼᵣ − Uⱼᵣ dDⱼ) / Dⱼ.
            s_lo = put(s_lo, q, bar_l / d_j)
            s_up = put(s_up, q, bar_u / d_j)
            d_bar = d_bar - (xp.conj(l_rj) * bar_l + l_rj * bar_u) / d_j
            return z_lo, z_up, s_lo, s_up, d_bar

        # The diagonal seed is never a target, so it is read from the latest buffer.
        state = (z_lo, z_up, s_lo, s_up, -(z_lo[start] / d_j) / d_j)
        z_lo, z_up, s_lo, s_up, d_bar = fori(start + 1, stop, column, state)
        return z_lo, z_up, put(s_lo, start, d_bar), s_up

    initial = (
        xp.asarray(seed_below, copy=True),
        xp.asarray(seed_above, copy=True),
        xp.zeros_like(seed_below),
        xp.zeros_like(seed_above),
    )
    _, _, s_lo, s_up = fori(0, n, select, initial)

    def eliminate(step, state):
        k = n - step - 1
        start, stop = ptr[k], ptr[k + 1]

        def outer(p, state):
            i = rows[p]
            l_ik = lower[p] / scale(k)

            def inner(q, state):
                # The target (i, r) lies in a later column than p, q and the pivot,
                # so it is read again from each updated buffer, never from before.
                lo, up, to_lower, to_upper, to_pivot = state
                r = rows[q]
                l_rk = lower[q] / scale(k)
                dest = slot(i, r)
                lo = put(lo, q, lo[q] - l_ik * lo[dest])
                up = put(up, q, up[q] - xp.conj(l_ik) * xp.where(r > i, up[dest], zero))
                h, u = lo[dest], xp.where(r > i, up[dest], zero)
                to_lower = to_lower - l_rk * u
                to_upper = to_upper - xp.conj(l_rk) * h
                to_pivot = to_pivot + xp.conj(l_rk) * l_ik * h + xp.conj(l_ik) * l_rk * u
                return lo, up, to_lower, to_upper, to_pivot

            lo, up, pivot_sum = state
            sums = fori(p, stop, inner, (lo, up, zero, zero, pivot_sum))
            lo, up, to_lower, to_upper, pivot_sum = sums
            # With q = p the inner loop also updates slot p, so add the sums last.
            # One write per buffer and iteration keeps XLA updating them in place.
            return put(lo, p, lo[p] + to_lower), put(up, p, up[p] + to_upper), pivot_sum

        lo, up = state
        lo, up, pivot_sum = fori(start + 1, stop, outer, (lo, up, zero))
        return put(lo, start, lo[start] + pivot_sum), up

    return fori(0, n, eliminate, (s_lo, s_up))


def _run_update(values, w, alpha, rows, ptr, touched, *, entries, dtype_of, xp, fori, put):
    device = getattr(values, "device", None)
    good = xp.isfinite(alpha)
    if not touched.shape[0]:
        return values, good
    metric = xp.eye(w.shape[1], dtype=w.dtype, device=device) * alpha
    w = xp.where(alpha == 0, xp.zeros_like(w), w)
    eps = np.finfo(dtype_of(values.dtype)).eps * 8

    def column(p, state):
        values, w, metric, good = state
        j = touched[p]
        start, stop = ptr[j], ptr[j + 1]
        pivot = xp.real(values[start])
        t = w[j] / xp.where(pivot > 0, pivot, 1)
        direction = metric @ xp.conj(t)
        change = xp.real(t @ direction)
        radicand = 1 + change
        valid = xp.isfinite(radicand) & (radicand > eps * xp.maximum(xp.abs(change), 1))
        rho = xp.sqrt(xp.where(valid, radicand, 1))
        values = put(values, start, pivot * rho)

        def entry(p, state):
            values, w = state
            i = rows[p]
            old = values[p]
            row = w[i]
            new = (old + row @ direction) / rho
            tail = row - old * t
            return put(values, p, new), put(w, i, tail)

        values, w = fori(start + 1, stop, entry, (values, w))
        metric = metric - (direction / rho)[:, None] * xp.conj(direction / rho)[None, :]
        return values, w, metric, good & valid

    values, _, _, good = fori(
        0, touched.shape[0], column, (xp.asarray(values, copy=True), w, metric, good)
    )
    return values, good & xp.all(xp.isfinite(values))


def register_sparse(backend):
    name = backend.name
    if name == "jax":
        from jax import jit, lax
        from jax import numpy as xp

        fori = lax.fori_loop
        linear_solve = lax.custom_linear_solve

        def put(a, i, x):
            return a.at[i].set(x)
    else:
        if name == "torch":
            from array_api_compat import torch as xp
        else:
            from array_api_compat import numpy as xp
        linear_solve = None

        def fori(start, stop, step, state):
            for i in range(int(start), int(stop)):
                state = step(i, state)
            return state

        def put(a, i, x):
            a[i] = x
            return a

        def jit(function, **options):
            return function

    def indices(like, *, positions):
        device = (
            None
            if name == "jax" and isinstance(like, np.ndarray)
            else getattr(like, "device", None)
        )
        return xp.asarray(np.asarray(positions, dtype=np.int32), device=device)

    # PyTorch dispatches every scalar operation separately, so it batches these
    # recurrences by level instead.
    batched = {}
    if name == "torch":
        from . import torch_sparse

        batched = {
            "_sparse_eliminate": torch_sparse.eliminate,
            "_sparse_substitute": torch_sparse.substitute,
            "_sparse_selected": torch_sparse.selected,
            "_sparse_selected_tangent": torch_sparse.selected_tangent,
            "_sparse_selected_adjoint": torch_sparse.selected_adjoint,
            "_sparse_qr_apply": _torch_qr_apply,
        }
    for kernel, routine, options in (
        (
            "_sparse_eliminate",
            partial(_run_elimination, is_zero=backend.kernels["is_zero"]),
            ("kind", "work", "depth"),
        ),
        (
            "_sparse_substitute",
            partial(_run_linear_substitution, linear_solve=linear_solve),
            ("lower", "unit"),
        ),
        ("_sparse_selected", _run_selected, ("kind", "unit", "work", "depth")),
        ("_sparse_selected_tangent", _run_selected_tangent, ("kind", "unit", "work", "depth")),
        ("_sparse_selected_adjoint", _run_selected_adjoint, ("kind", "unit", "work", "depth")),
        ("_sparse_update", _run_update, ("entries",)),
        ("_sparse_qr_factor", _run_qr_factor, ("analysis",)),
        ("_sparse_qr_apply", _run_qr_apply, ("analysis", "adjoint")),
    ):
        if kernel in batched:
            backend.kernels[kernel] = batched[kernel]
            continue
        if kernel != "_sparse_qr_apply":
            routine = partial(routine, dtype_of=backend.kernels["dtype_of"])
        backend.kernels[kernel] = jit(
            partial(routine, xp=xp, fori=fori, put=put), static_argnames=options
        )
    backend.kernels["_sparse_indices"] = indices


def _run_qr_factor(values, *, analysis, dtype_of, xp, fori, put):
    device = getattr(values, "device", None)

    def indices(v):
        return xp.asarray(v, dtype=xp.int32, device=device)

    inputs, columns, iptr = map(
        indices, (analysis.input_slots, analysis.input_cols, analysis.input_ptr)
    )
    rcols, rptr = map(indices, (analysis.cols, analysis.row_ptr))
    pivots, rotations = map(indices, (analysis.rotation_cols, analysis.rotation_ptr))
    slots, uptr = map(indices, (analysis.update_slots, analysis.update_ptr))
    m, n = analysis.size
    upper = xp.zeros((analysis.nnz,), dtype=values.dtype, device=device)
    cosine = xp.zeros((analysis.rotations,), dtype=values.dtype, device=device)
    sine = xp.zeros_like(cosine)

    def row(i, state):
        scratch = xp.zeros((n,), dtype=values.dtype, device=device)
        scratch = fori(
            iptr[i], iptr[i + 1], lambda p, w: put(w, columns[p], values[inputs[p]]), scratch
        )

        def rotate(t, state):
            upper, cosine, sine, scratch = state
            j = pivots[t]
            a, b = upper[rptr[j]], scratch[j]
            aa, bb = xp.abs(a), xp.abs(b)
            scale = xp.maximum(aa, bb)
            safe = xp.where(scale > 0, scale, 1)
            norm = xp.sqrt((aa / safe) ** 2 + (bb / safe) ** 2)
            norm = xp.where(norm > 0, norm, 1)
            phase = xp.where(aa > 0, a, 1) / xp.where(aa > 0, aa, 1)
            c = xp.where(scale > 0, (aa / safe) / norm, 1)
            s = phase * xp.conj(b / safe) / norm

            def entry(p, pair):
                upper, scratch = pair
                slot = slots[p]
                col = rcols[slot]
                x, y = upper[slot], scratch[col]
                # Compute both outputs before mutating either backend buffer.
                head, tail = c * x + s * y, -xp.conj(s) * x + c * y
                return put(upper, slot, head), put(scratch, col, tail)

            upper, scratch = fori(uptr[t], uptr[t + 1], entry, (upper, scratch))
            return upper, put(cosine, t, c), put(sine, t, s), scratch

        upper, cosine, sine, _ = fori(rotations[i], rotations[i + 1], rotate, (*state, scratch))
        return upper, cosine, sine

    # Empty schedules must not trace indexing into zero-length arrays under JAX.
    if analysis.rotations:
        upper, cosine, sine = fori(0, m, row, (upper, cosine, sine))
    good = xp.all(xp.isfinite(values)) & xp.all(xp.isfinite(upper))
    if n:
        row_sums = xp.zeros((n,), dtype=xp.abs(upper).dtype, device=device)
        row_sums = fori(
            0,
            n,
            lambda i, sums: put(
                sums,
                i,
                fori(
                    rptr[i],
                    rptr[i + 1],
                    lambda p, s: s + xp.abs(upper[p]),
                    xp.asarray(0.0, dtype=sums.dtype, device=device),
                ),
            ),
            row_sums,
        )
        tol = 8 * np.finfo(dtype_of(values.dtype)).eps
        good = good & xp.all(xp.abs(upper[rptr[:-1]]) > tol * xp.max(row_sums))
    return upper, cosine, sine, good


def _rotate_qr_rows(c, s, x, y, *, adjoint):
    if adjoint:
        return c * x + s * y, -s.conj() * x + c * y
    return c * x - s * y, s.conj() * x + c * y


def _torch_qr_apply(cosine, sine, vector, *, analysis, adjoint):
    import torch

    m, n = analysis.size
    count = n if adjoint else m
    if not analysis.rotations:
        return vector.new_zeros((count, *vector.shape[1:]))

    # Keep individual rows so an update can acquire a mapped axis from either
    # the rotations or the vector without copying the rest of the workspace.
    source = list(vector.unbind(0))
    target = [vector.new_zeros(vector.shape[1:])] * count
    head, tail = (target, source) if adjoint else (source, target)
    order = range(analysis.rotations) if adjoint else range(analysis.rotations - 1, -1, -1)
    for t in order:
        i, j = analysis.rotation_rows[t], analysis.rotation_cols[t]
        x, y = _rotate_qr_rows(cosine[t], sine[t], head[j], tail[i], adjoint=adjoint)
        head[j], tail[i] = x.to(vector.dtype), y.to(vector.dtype)
    return torch.stack(target)


def _run_qr_apply(cosine, sine, vector, *, analysis, adjoint, xp, fori, put):
    device = getattr(vector, "device", None)
    rows = xp.asarray(analysis.rotation_rows, dtype=xp.int32, device=device)
    cols = xp.asarray(analysis.rotation_cols, dtype=xp.int32, device=device)
    m, n = analysis.size
    head = (
        xp.zeros((n, *vector.shape[1:]), dtype=vector.dtype, device=device)
        if adjoint
        else xp.asarray(vector, copy=True)
    )
    tail = (
        xp.asarray(vector, copy=True)
        if adjoint
        else xp.zeros((m, *vector.shape[1:]), dtype=vector.dtype, device=device)
    )

    def rotate(step, state):
        head, tail = state
        t = step if adjoint else analysis.rotations - 1 - step
        i, j = rows[t], cols[t]
        a, b = _rotate_qr_rows(cosine[t], sine[t], head[j], tail[i], adjoint=adjoint)
        return put(head, j, a), put(tail, i, b)

    if analysis.rotations:
        head, tail = fori(0, analysis.rotations, rotate, (head, tail))
    return head if adjoint else tail
