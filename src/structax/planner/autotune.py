"""Explicit eager measurement; never called by static planning or traced execution."""

from dataclasses import dataclass, replace
from numbers import Integral
from statistics import median
from time import perf_counter
from typing import Any

from ..backends import by_name, canonical_dtype
from ..ir.trace import target_time
from ..kernels.cost import Work
from ..limits import CostModel
from .extract import feasible_candidates
from .structure import strong_arrays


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

    cost_model: CostModel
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


def tune_plan(
    structure,
    arrays,
    rules,
    limits,
    verify_residuals,
    *,
    tune_candidates,
    tune_repeats,
    make_runner,
    calibrate_hardware,
):
    """Measure feasible plans, using API-supplied compilation and calibration."""
    tune_candidates = validate_count("tune_candidates", tune_candidates)
    tune_repeats = validate_count("tune_repeats", tune_repeats)
    require_concrete(arrays)
    start = perf_counter()
    # Prove there is a feasible static plan before doing any calibration work.
    base = make_runner(
        structure, rules, limits, verify_residuals, by_name(structure.backend).default_dtype
    )
    numeric = next(
        (a for a in arrays if canonical_dtype(a) != "key" and canonical_dtype(a).kind in "fc"),
        None,
    )
    device = array_device(numeric) if numeric is not None else None
    dtype = canonical_dtype(numeric) if numeric is not None else base.backend.default_dtype
    cost_model = (
        limits.cost_model
        if limits.cost_model is not None
        else calibrate_hardware(
            backend=structure.backend, device=device, dtype=dtype, size=64, repeats=tune_repeats
        )
    )
    if limits.cost_model is None:
        limits = replace(limits, cost_model=cost_model)
        base = make_runner(structure, rules, limits, verify_residuals, base.backend.default_dtype)
    inputs = strong_arrays(arrays, base.backend, structure)
    timings, best, best_time = [], None, float("inf")
    policies = feasible_candidates(base._assembled.graph)
    for index in range(tune_candidates):
        assembled = next(policies, None)
        if assembled is None:
            break
        candidate = replace(base, _assembled=assembled)
        # Reject numerical failures on the supplied values before ranking time.
        records, _ = candidate._call(*inputs)
        valid = all(bool((status == 0).all()) for _, status, _ in records)
        if not valid:
            continue
        seconds = measure(lambda: candidate._call(*inputs), repeats=tune_repeats)
        work = candidate._program.work
        timings.append(
            CandidateTiming(
                index,
                tuple(r.name for r in candidate.rules_used),
                seconds,
                float(target_time(cost_model, candidate._program.body, work)),
                work,
            )
        )
        if seconds < best_time:
            best, best_time = candidate, seconds
    if best is None:
        raise ValueError("No tuned candidate returned OK on the supplied values")
    selected = min(timings, key=lambda entry: entry.seconds).index
    tuning = TuningResult(
        cost_model,
        tuple(timings),
        selected,
        tune_repeats,
        perf_counter() - start,
        str(device) if device is not None else getattr(cost_model, "device", None) or "default",
        str(dtype),
    )
    return replace(best, tuning=tuning)
