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
