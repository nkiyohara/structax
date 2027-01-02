"""Matched warm comparisons. See benchmarks/PROFILING.md for isolated environments."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

from . import gpu_strong_baselines as base
from . import matched_cases as cases
from .scaling import THREAD_SETTINGS, _cpu_model, _logical_cpus

CASES = ("product", "sum", "logdet", "grad", "filter", "stream", "expm", "tridiagonal")
RTOL, ATOL = 1e-9, 1e-10


def check(actual, expected):
    """Fail on missing outputs, broadcasting, downcasts and nonfinite values."""
    if jax.tree.structure(actual) != jax.tree.structure(expected):
        raise AssertionError("different output trees")
    errors = []
    for value, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        value, ref = np.asarray(value), np.asarray(ref)
        if value.dtype != np.float64 or ref.dtype != np.float64:
            raise AssertionError((value.dtype, ref.dtype))
        if not (np.isfinite(value).all() and np.isfinite(ref).all()):
            raise AssertionError("nonfinite output")
        np.testing.assert_allclose(value, ref, rtol=RTOL, atol=ATOL, strict=True)
        errors.append(float(np.max(np.abs(value - ref))))
    return max(errors)


def reference(case, args, xp):
    if case in ("grad", "filter", "stream"):
        return base.reference(case, args, xp)
    if case == "tridiagonal":
        from scipy.linalg import solve_banded

        d, e, rhs = map(np.asarray, args)
        return solve_banded((1, 1), np.stack([np.r_[0, e], d, np.r_[e, 0]]), rhs)
    if case == "logdet":
        d, u = args
        scaled = u / xp.sqrt(d[:, None])
        core = xp.diag(xp.ones_like(u[0])) + scaled.T @ scaled
        return xp.log(d).sum() + xp.linalg.slogdet(core)[1]
    if case == "expm":
        return cases.spectral_exp(*args, xp=xp)
    # Also require independent operator residual and determinant checks for both.
    return base.bind(base.CASES[case][1], xp)(*args)


def jax_profile(fn, args):
    executable = fn.lower(*args).compile()
    hlo = executable.as_text()
    calls = Counter(re.findall(r'custom_call_target="([^"]+)"', hlo))
    ops = Counter(re.findall(r"\s([a-z-]+)\(", hlo))
    return {
        "hlo": {key: ops[key] for key in ("while", "fusion", "dot", "reduce", "conditional")},
        "custom_calls": dict(calls),
        "loop_lengths": re.findall(r'"known_trip_count":\{"n":"(\d+)"', hlo),
        "temp_bytes": executable.memory_analysis().temp_size_in_bytes,
    }


def torch_profile(fn, args, torch):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        fn(*args)
    ops = sorted(trace.key_averages(), key=lambda op: -op.self_cpu_time_total)
    return {
        "events": sum(op.count for op in ops),
        "top_self_us": {op.key: [op.count, round(op.self_cpu_time_total, 1)] for op in ops[:8]},
    }


def torch_grad(fn, torch):
    def run(d, u, rhs):
        value = fn(d, u, rhs)
        return value.detach(), torch.autograd.grad(value, (d, u))

    return run


def measure(case, options, xp):
    is_jax = xp is jnp
    host = cases.inputs(case, small=options.small, torch=not is_jax)
    args = tuple(map(xp.asarray, host))
    expected = reference(case, args, xp)
    sync = jax.block_until_ready if is_jax else lambda x: x
    sync(expected)
    if not is_jax and case == "grad":
        for param in args[:2]:
            param.requires_grad_(True)
    rows = []
    for name, fn in cases.methods(case, xp, eager=options.mode == "eager").items():
        print(case, name, file=sys.stderr, flush=True)
        if is_jax:
            fn = jax.jit(fn)
        else:
            if options.mode == "inductor":
                xp.compiler.reset()
                fn = xp.compile(fn, backend="inductor", fullgraph=True)
            if case == "grad":
                fn = torch_grad(fn, xp)
        sync(fn(*args))
        samples = []
        for _ in range(options.repeat):
            start = perf_counter()
            actual = sync(fn(*args))
            samples.append((perf_counter() - start) * 1000)
        error = check(actual, expected)
        if case in ("sum", "product"):
            errors = base.accuracy(case, args, actual, xp)
            if not all(e <= RTOL for e in errors):
                raise AssertionError(errors)
        row = dict(method=name, warm_ms=median(samples), samples_ms=samples, max_abs=error)
        if options.profile:
            row["profile"] = jax_profile(fn, args) if is_jax else torch_profile(fn, args, xp)
        rows.append(row)
    for row in rows:
        row["structax_over_method"] = rows[0]["warm_ms"] / row["warm_ms"]
    return dict(case=case, shapes=[a.shape for a in args], rows=rows)


def metadata(options, xp):
    packages = ["jax", "jaxlib", "numpy", "scipy", "array-api-compat"]
    driver = None
    if xp is jnp:
        device = jax.devices()[0]
        if device.platform != options.mode.split("-")[1]:
            raise RuntimeError(f"Wrong device: {device}")
        if "tridiagonal" in options.cases:
            packages.extend(["lineax", "equinox"])
        if device.platform == "gpu":
            packages.extend(["jax-cuda12-plugin", "nvidia-cuda-runtime-cu12"])
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines()[0]
    else:
        packages.append("torch")
        if options.mode == "eager" and set(options.cases) & {"grad", "logdet"}:
            packages.extend(["gpytorch", "linear-operator"])
    return dict(
        mode=options.mode,
        commit=options.commit or base._git_commit(),
        structax=stx.__version__,
        python=platform.python_version(),
        versions={p: version(p) for p in packages},
        cpu=_cpu_model(),
        logical_cpus=_logical_cpus(),
        gpu=device.device_kind if driver else None,
        driver=driver,
        environment={k: os.getenv(k) for k in (*THREAD_SETTINGS, "CUDA_VISIBLE_DEVICES")},
        repeat=options.repeat,
        small=options.small,
        dtype="float64",
        rtol=RTOL,
        atol=ATOL,
    )


def markdown(report):
    info = report["metadata"]
    yield f"## {info['mode']} on {info['gpu'] or info['cpu']}"
    yield ""
    yield f"Commit `{info['commit']}`, Python {info['python']}, Structax {info['structax']}"
    yield ""
    yield ", ".join(f"{k} {v}" for k, v in info["versions"].items())
    if info["driver"]:
        yield f" ({info['driver']})"
    yield ""
    yield f"Median of {info['repeat']} warm calls in float64. Ratios above 1 favor the method."
    yield ""
    yield "| Case | Method | Warm ms | Structax / method | Max abs diff |"
    yield "|---|---|---:|---:|---:|"
    for group in report["results"]:
        for row in group["rows"]:
            yield (
                f"| {group['case']} | {row['method']} | {row['warm_ms']:.4f} "
                f"| {row['structax_over_method']:.3f} | {row['max_abs']:.2e} |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["jax-cpu", "jax-gpu", "eager", "inductor"])
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--commit", help="Full SHA for a checkout copied without .git")
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("repeat must be positive")
    if options.mode.startswith("jax"):
        jax.config.update("jax_enable_x64", True)
        xp = jnp
        options.cases = options.cases or CASES
    else:
        import torch as xp

        xp.set_num_threads(1)
        options.cases = options.cases or [c for c in CASES if c != "tridiagonal"]
        if "tridiagonal" in options.cases:
            parser.error("Lineax requires JAX")
    report = dict(metadata=metadata(options, xp), results=[])
    for case in options.cases:
        report["results"].append(measure(case, options, xp))
    options.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("\n".join(markdown(report)))


if __name__ == "__main__":
    main()
