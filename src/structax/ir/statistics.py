"""Symbolic sample mean and standard error, including single-probe policy."""

from .. import kernels
from . import measure


def sample_mean(samples, *, exchangeable=False):
    """Report uncertainty for independent samples and spread for exchangeable ones."""
    count = int(samples.shape[-1])
    mean = kernels.sum(samples / count, axis=-1)
    if count == 1:
        spread = kernels.abs(mean) * float("nan")
    else:
        scale = kernels.max(kernels.abs(samples), axis=-1)
        safe = kernels.where(scale > 0, scale, 1)
        centered = samples / safe[..., None] - (mean / safe)[..., None]
        deviations = kernels.abs(centered)
        squares = kernels.sum(deviations * deviations, axis=-1)
        spread = scale * kernels.sqrt(squares / (count - 1))
    if exchangeable:
        measure("sample_spread", spread)
        error = kernels.zeros(mean.shape, dtype=kernels.real(mean).dtype) + float("nan")
    else:
        error = spread / count**0.5
    measure("standard_error", error)
    return mean
