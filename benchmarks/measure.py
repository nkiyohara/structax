"""Measuring one case at one size."""

from dataclasses import dataclass, replace
from functools import partial
from statistics import median
from time import get_clock_info, perf_counter

import jax
import numpy as np

import structax as stx

from .cases import Case


@dataclass(frozen=True)
class Timing:
    """One side of a measurement, in seconds and bytes. `plan` is zero for dense JAX.
    `compile` is the first jitted call less a steady run; `run` is the median of the
    steady runs. `memory` is the peak heap XLA reports for the compiled program and
    `allocation` its total buffer bytes, temporaries included; neither is the process's
    resident memory, and either is None where the backend does not report it."""

    plan: float
    compile: float
    run: float
    memory: int | None
    allocation: int | None


@dataclass(frozen=True)
class Row:
    """A case at one size: Structax, dense JAX when it fits, and the flops Structax's
    `cost` predicted, to compare with the measured time.

    `difference` is, for an estimator, the largest error in reported standard errors,
    and otherwise the largest over outputs of max|error| / max|reference|;
    `difference_unit` says which. `unchecked_run` is the median time of the same
    queries computed with `check=False`, run interleaved with the checked ones, and
    `check_delta` is the median paired difference, reported as unresolved when it is
    within the spread of the paired times (`check_resolution`). `torch_run` is eager PyTorch, when
    asked for. `iterations` is the step count a named iteration reported."""

    case: str
    n: int
    structax: Timing
    dense: Timing | None
    difference: float | None
    predicted_flops: float
    difference_unit: str
    unchecked_run: float | None
    check_delta: float | None
    check_resolution: float | None
    torch_run: float | None
    iterations: int | None


def _timed(function, args):
    start = perf_counter()
    value = jax.block_until_ready(function(*args))
    return perf_counter() - start, value


def _memory(jitted, arrays):
    try:
        stats = jitted.lower(*arrays).compile().memory_analysis()
    except NotImplementedError:
        stats = None
    return getattr(stats, "peak_memory_in_bytes", None), getattr(
        stats, "total_allocation_bytes", None
    )


def _jax_times(calls, repeat):
    compiled = [(jax.jit(fn), args) for fn, args in calls]
    first = [_timed(fn, args)[0] for fn, args in compiled]
    times = [[] for _ in calls]
    values = [None] * len(calls)
    for sample in range(repeat):
        order = range(len(calls))
        for i in order if sample % 2 == 0 else reversed(order):
            elapsed, values[i] = _timed(*compiled[i])
            times[i].append(elapsed)
    timings = []
    for i, (fn, args) in enumerate(compiled):
        steady = median(times[i])
        timings.append(Timing(0.0, max(0.0, first[i] - steady), steady, *_memory(fn, args)))
    return timings, values, times


def _difference(values, references, errors=None):
    ratios = []
    for i, (value, reference) in enumerate(zip(values, references, strict=True)):
        value, reference = np.asarray(value), np.asarray(reference)
        if value.shape != reference.shape or not np.all(np.isfinite(reference)):
            raise ValueError("invalid dense reference or differing output shapes")
        delta = float(np.max(np.abs(value - reference)))
        scale = float(errors[i]) if errors is not None else float(np.max(np.abs(reference)))
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("invalid reference scale or standard error")
        ratios.append(delta / scale if scale else (float("inf") if delta else 0.0))
    return max(ratios)


def _torch_time(built, repeat, reference):
    import torch

    def convert(array):
        if jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key):
            words = np.asarray(jax.random.key_data(array))
            return torch.tensor(int(words[0]) << 32 | int(words[1]), dtype=torch.int64)
        return torch.from_numpy(np.array(array))

    inputs = tuple(map(convert, built.arrays))
    output = built.structured(*inputs)
    if not all(torch.isfinite(x).all() for x in output):
        raise ValueError("the eager PyTorch answer contains a nonfinite value")
    if reference is not None:
        for value, expected in zip(output, reference, strict=True):
            np.testing.assert_allclose(
                value.detach().numpy(), np.asarray(expected), rtol=1e-8, atol=1e-10
            )
    times = []
    for _ in range(repeat):
        start = perf_counter()
        built.structured(*inputs)
        times.append(perf_counter() - start)
    return median(times)


def measure(case: Case, n: int, *, repeat: int, seed: int = 0, dense_mib=512, torch=False) -> Row:
    """Build `case` at size `n` from `seed`, then time both sides `repeat` times."""
    if min(n, repeat) < 1 or dense_mib < 0:
        raise ValueError("size and repeat must be positive and the dense memory cap nonnegative")
    with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        built = case.build(n, np.random.default_rng(seed))
        # Matrix assembly, the factor and solver workspaces can coexist. Sampling
        # additionally holds a thousand right-hand sides and their transformed draws.
        dense_entries = 6 * n * n + (3 * n * 1000 if case.name == "kronecker_sample" else n)
        if case.name == "gauss_newton":
            # X, the full Jacobian and jacfwd's tangents coexist with the Gram factors.
            dense_entries += 3 * built.arrays[1].size
        dense_bytes = 8 * dense_entries
        if dense_bytes > dense_mib * 2**20:
            built = replace(built, dense=None)
        jax.block_until_ready(built.arrays)
        start = perf_counter()
        plan = stx.plan(built.queries, limits=built.limits)
        plan_seconds = perf_counter() - start
        cost = plan.cost()
        flops = float(
            cost.factor.flops + cost.checks.flops + sum(w.flops for w in cost.queries.values())
        )
        calls = [(built.structured, built.arrays)]
        if case.name in ("circulant_solve", "toeplitz_solve", "banded_solve"):
            calls.append((partial(built.structured, check=False), built.arrays))
        timings, outputs, times = _jax_times(calls, repeat)
        structured, values = replace(timings[0], plan=plan_seconds), outputs[0]
        if not all(np.all(np.isfinite(np.asarray(v))) for v in values):
            raise ValueError(f"{case.name} at n={n} returned a nonfinite Structax value")
        reference = difference = unchecked = delta = resolution = None
        if len(calls) == 2:
            for left, right in zip(values, outputs[1], strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-13, atol=0)
            unchecked = timings[1].run
            differences = [a - b for a, b in zip(*times, strict=True)]
            delta = median(differences)
            if repeat > 1:
                resolution = max(
                    get_clock_info("perf_counter").resolution,
                    max(abs(t - delta) for t in differences),
                )
        difference_unit = {
            "estimators": "standard_errors",
            "diagonal_low_rank_sample": "different_roots",
        }.get(case.name, "relative_max")
        if built.dense is not None:
            (reference,), (expected,), _ = _jax_times([(built.dense, built.arrays)], repeat)
            if difference_unit == "different_roots":
                if not all(np.all(np.isfinite(v)) for v in expected):
                    raise ValueError(f"{case.name} at n={n} returned a nonfinite dense sample")
            else:
                errors = None
                if difference_unit == "standard_errors":
                    errors = [
                        a.diagnostics.standard_error
                        for a in plan(built.queries, return_result=True)
                    ]
                difference = _difference(values, expected, errors)
        torch_run = None
        if torch and n <= 2000:
            # JAX and PyTorch use different random generators for the same seed.
            deterministic = difference_unit == "relative_max" and case.name != "kronecker_sample"
            torch_run = _torch_time(built, repeat, values if deterministic else None)
        iterations = None
        if case.name in ("gauss_newton", "sparse_laplacian"):
            (answer,) = plan(built.queries, return_result=True)
            iterations = int(answer.diagnostics.iterations)
        return Row(
            case.name,
            n,
            structured,
            reference,
            difference,
            flops,
            difference_unit,
            unchecked,
            delta,
            resolution,
            torch_run,
            iterations,
        )
