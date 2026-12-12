"""Symbolic sample mean and standard error, including single-probe policy."""

from .. import kernels
from . import measure


def sample_mean(samples, *, resolved=None):
    """The mean of the samples along the last axis, with its standard error measured."""
    count = int(samples.shape[-1])
    mean = kernels.sum(samples / count, axis=-1)
    if count == 1:
        error = kernels.abs(mean) * float("nan")
    else:
        scale = kernels.max(kernels.abs(samples), axis=-1)
        safe = kernels.where(scale > 0, scale, 1)
        centered = samples / safe[..., None] - (mean / safe)[..., None]
        deviations = kernels.abs(centered)
        squares = kernels.sum(deviations * deviations, axis=-1)
        error = scale * kernels.sqrt(squares / count / (count - 1))
    if resolved is not None:
        error = kernels.where(resolved, error, float("nan"))
    measure("standard_error", error)
    return mean
