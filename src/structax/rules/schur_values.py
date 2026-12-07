"""Shared scalar Schur-block algebra and deterministic spectral ordering."""

from .. import kernels


def magnitude_order(values, which):
    """Sort by magnitude, then decreasing real and imaginary parts for ties."""
    order = kernels.argsort(-values.imag)
    order = kernels.gather(order, kernels.argsort(-kernels.gather(values.real, order)))
    magnitude = kernels.abs(kernels.gather(values, order))
    return kernels.gather(order, kernels.argsort(-magnitude if which == "largest" else magnitude))


def real_schur_blocks(core):
    """Scaled quadratic data for adjacent real Schur blocks.

    Returns the block-start mask, scale, midpoint, half difference, discriminant
    root, and upper/lower off-diagonal entries in scaled units.
    """
    entries = kernels.diagonal(core)
    below = kernels.pad(kernels.diagonal(core[1:, :-1]), after=1)
    above = kernels.pad(kernels.diagonal(core[:-1, 1:]), after=1)
    following = kernels.pad(entries[1:], after=1)
    starts = kernels.ne(below, 0)
    scale = kernels.maximum(
        kernels.maximum(kernels.abs(entries), kernels.abs(following)),
        kernels.maximum(kernels.abs(above), kernels.abs(below)),
    )
    scale = kernels.where(kernels.eq(scale, 0), 1, scale)
    a, b, c, d = entries / scale, above / scale, below / scale, following / scale
    difference = (a - d) / 2
    dtype = kernels.resolve_dtype("complex", (core,), core.dtype)
    root = kernels.sqrt(kernels.astype(difference * difference + b * c, dtype=dtype))
    return starts, scale, (a + d) / 2, difference, root, b, c


def schur_eigenvalues(core):
    """Complex eigenvalues of an upper real or complex Schur form, with multiplicity."""
    dtype = kernels.resolve_dtype("complex", (core,), core.dtype)
    entries = kernels.astype(kernels.diagonal(core), dtype=dtype)
    if core.dtype.kind == "c" or int(core.shape[0]) < 2:
        return entries
    starts, scale, midpoint, _, root, _, _ = real_schur_blocks(core)
    eigenvalue = (midpoint + root) * scale
    ends = kernels.pad(starts[:-1], before=1)
    values = kernels.where(starts, eigenvalue, entries)
    return kernels.where(ends, kernels.pad(eigenvalue[:-1], before=1).conj(), values)
