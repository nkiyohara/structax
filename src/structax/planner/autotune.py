"""Explicit eager measurement; never called by static planning or traced execution."""

from dataclasses import dataclass
from numbers import Integral
from statistics import median
from time import perf_counter
from typing import Any

from ..kernels.cost import Work
from ..limits import CostModel


def validate_count(name, value, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def synchronize(value):
    """Wait for array leaves, including nested tuples returned by a program."""
    if isinstance(value, (tuple, list)):
        for leaf in value:
            synchronize(leaf)
    elif isinstance(value, dict):
        for leaf in value.values():
            synchronize(leaf)
    elif hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif getattr(value, "is_cuda", False):
        import torch

        torch.cuda.synchronize(value.device)


def measure(operation, *, repeats=5, count=1):
    """One warmup followed by synchronized median wall time, excluding compilation."""
    repeats = validate_count("repeats", repeats)
    count = validate_count("count", count)
    synchronize(operation())
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(count):
            synchronize(operation())
        samples.append((perf_counter() - start) / count)
    return max(median(samples), 1e-12)


def require_concrete(arrays):
    """Measurement has no meaning while tracing a JAX computation."""
    from jax.core import Tracer

    if any(isinstance(array, Tracer) for array in arrays):
        raise ValueError("tune=True needs concrete arrays; tune outside jax.jit or jax.grad")


@dataclass(frozen=True)
class StageTelemetry:
    """Work attributed to one stage, with optional measured wall time in seconds."""

    stage: str
    work: Work = Work()
    seconds: float | None = None


@dataclass(frozen=True)
class CandidateTiming:
    """An executed feasible policy and its synchronized median duration."""

    index: int
    rules: tuple[str, ...]
    seconds: float
    estimated_seconds: float
    work: Work


@dataclass(frozen=True)
class TuningResult:
    """Immutable measurement metadata; no arrays, callbacks or global tuning cache."""

    target: CostModel
    candidates: tuple[CandidateTiming, ...]
    selected: int
    repeats: int
    plan_seconds: float
    device: str
    dtype: str


def array_device(array: Any):
    """Return the device object accepted by this array's own backend."""
    device = getattr(array, "device", None)
    return device() if callable(device) else device
