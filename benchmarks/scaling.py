"""Measure how solve and log determinant scale with n, and draw the README figure.

    uv run python -m benchmarks.scaling [--json PATH] [--svg PATH] [--commit SHA]

The matrix is a diagonal plus a rank-50 term. Structax is timed up to n = 10⁶ and dense
JAX while the matrix fits in memory. Times are the warm median of jitted calls. The JSON
file also records the commit, versions, processor and thread settings of the run.
"""

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

RANK = 50
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
DENSE_SIZES = (1_000, 2_000, 4_000, 8_000, 16_000)
REPEAT = 5
THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS")


@jax.jit
def structured(d, u, y):
    k = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    return stx.compute((stx.solve(k, y), stx.logdet(k)))


@jax.jit
def dense(d, u, y):
    k = jnp.diag(d) + u @ u.T
    factor = jax.scipy.linalg.cho_factor(k, lower=True)
    return jax.scipy.linalg.cho_solve(factor, y), 2 * jnp.sum(jnp.log(jnp.diag(factor[0])))


def _seconds(function, n, repeat):
    rng = np.random.default_rng(0)
    args = (
        jnp.asarray(rng.uniform(1, 2, n)),
        jnp.asarray(rng.standard_normal((n, RANK))),
        jnp.asarray(rng.standard_normal(n)),
    )
    jax.block_until_ready(function(*args))
    times = []
    for _ in range(repeat):
        start = perf_counter()
        jax.block_until_ready(function(*args))
        times.append(perf_counter() - start)
    return median(times)


def _dense_repeat(repeat):
    return max(1, repeat // 2)


def measure(repeat=REPEAT):
    """Seconds per call, by method and n."""
    return {
        "structax": {n: _seconds(structured, n, repeat) for n in SIZES},
        "dense": {n: _seconds(dense, n, _dense_repeat(repeat)) for n in DENSE_SIZES},
    }


def _cpu_model():
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else ()
    names = (line.partition(":")[2].strip() for line in lines if line.startswith("model name"))
    return next(names, platform.processor())


def _logical_cpus():
    """The logical processors this process may use: one core can provide two."""
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity else os.cpu_count()


def _git_commit():
    root = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def record(times, commit):
    """The measured `times` with the configuration that produced them."""
    return {
        "commit": commit,
        "structax_version": stx.__version__,
        "jax_version": jax.__version__,
        "python_version": platform.python_version(),
        "cpu_model": _cpu_model(),
        "logical_cpus": _logical_cpus(),
        "environment": {name: os.environ.get(name) for name in THREAD_SETTINGS},
        "dtype": str(jnp.zeros(()).dtype),
        "rank": RANK,
        "repeat": {"structax": REPEAT, "dense": _dense_repeat(REPEAT)},
        "seconds": times,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--commit", help="commit to record when the sources have no .git")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    commit = (args.commit or _git_commit()) if args.json else None
    times = measure()
    for method, rows in times.items():
        for n, seconds in rows.items():
            print(f"{method:9s} n={n:>9,d}  {1e3 * seconds:10.3f} ms")
    if args.json:
        args.json.write_text(json.dumps(record(times, commit), indent=2) + "\n")
    if args.svg:
        from .figure import scaling_figure

        args.svg.write_text(scaling_figure(times))


if __name__ == "__main__":
    main()
