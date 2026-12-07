"""Small range projectors for exchangeable estimators."""


def leave_one_out(r, *, xp, cond):
    """Small-coordinate range projectors with rank-deficient leave-one-out sketches."""

    def unit(x):
        return xp.where(x == 0, 1, x)

    k, count = r.shape
    if not k:
        return xp.zeros((count, 0, 0), dtype=r.dtype, device=getattr(r, "device", None))
    r = r / unit(xp.max(xp.abs(r)))
    identity = xp.eye(k, dtype=r.dtype, device=getattr(r, "device", None))
    eps = xp.finfo(xp.real(r).dtype).eps

    def deficient():
        projectors = []
        for i in range(count):
            subset = xp.concat((r[:, :i], r[:, i + 1 :]), axis=1)
            u, values, _ = xp.linalg.svd(subset, full_matrices=False)
            kept = values > max(k, count - 1) * eps * xp.max(values)
            projectors.append((u * kept) @ xp.conj(u.T))
        return xp.stack(projectors)

    if k != count:
        return deficient()
    # Nonzero diagonal entries alone do not make triangular inversion safe.
    # Check the numerical rank before forming inverse-R directions.
    values = xp.linalg.svd(r, full_matrices=False)[1]
    resolved = xp.min(values) > max(k, count) * eps * xp.max(values)

    def full_rank():
        inverse = xp.linalg.solve(xp.conj(r.T), identity)
        scales = xp.max(xp.abs(inverse), axis=0)
        normalized = inverse / unit(scales)
        normalized = normalized / unit(xp.sqrt(xp.sum(xp.abs(normalized) ** 2, axis=0)))
        return identity[None] - normalized.T[:, :, None] * xp.conj(normalized.T[:, None, :])

    return cond(resolved, full_rank, deficient)


def range_svd(action, adjoint, omega, *, rank, power_iterations, ops):
    """Thin randomized SVD using an injected array algebra and operator actions.

    Injection keeps this backend helper independent of operators and the IR.
    Reorthogonalize both sides of every power step, including deficient sketches.
    """
    q, _ = ops.qr(action(omega))
    for _ in range(power_iterations):
        right, _ = ops.qr(adjoint(q))
        q, _ = ops.qr(action(right))
    u, s, vh = ops.svd(ops.conj(adjoint(q)).T)
    return q @ u[:, :rank], s[:rank], vh[:rank]


def thin_pseudoinverse(matrix, *, ops, epsilon):
    """Rank-revealing thin SVD inverse, with zero singular directions discarded."""
    u, s, vh = ops.svd(matrix)
    threshold = max(matrix.shape) * epsilon * ops.max(s)
    kept = s > threshold
    reciprocal = ops.where(kept, 1 / ops.where(kept, s, 1), 0)
    return (ops.conj(vh).T * reciprocal) @ ops.conj(u).T


def pivot_columns(matrix, rank, *, ops):
    """Greedy column-pivoted orthogonalization without host array inspection."""
    residual = matrix
    indices = ops.arange(matrix, n=matrix.shape[1])
    available = ops.ones((matrix.shape[1],), dtype="bool", like=matrix)
    picks = []
    for _ in range(rank):
        norms = ops.sum(ops.real(ops.conj(residual) * residual), axis=0)
        pivot = ops.argsort(ops.where(available, norms, -1))[-1:]
        picks.append(pivot)
        column = ops.gather(residual.T, pivot).T
        length = ops.sqrt(ops.sum(ops.real(ops.conj(column) * column)))
        q = column / ops.where(length > 0, length, 1)
        residual = residual - q @ (ops.conj(q).T @ residual)
        # A second projection stabilizes nearly dependent columns.
        residual = residual - q @ (ops.conj(q).T @ residual)
        available = available & ops.ne(indices, pivot[0])
    return ops.concatenate(tuple(picks))
