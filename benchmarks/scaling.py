"""Measure how solve and log determinant scale with n, and draw the README figure.

    uv run python -m benchmarks.scaling [--json PATH] [--svg PATH]

The matrix is a diagonal plus a rank-50 term. Structax is timed up to n = 10⁶ and dense
JAX while the matrix fits in memory. Times are the warm median of jitted calls.
"""

import argparse
import json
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


@jax.jit
def structured(d, u, y):
    k = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    x, logdet = stx.compute((stx.solve(k, y), stx.logdet(k)))
    return x.value, logdet.value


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


def measure(repeat=5):
    """Seconds per call, by method and n."""
    return {
        "structax": {n: _seconds(structured, n, repeat) for n in SIZES},
        "dense": {n: _seconds(dense, n, max(1, repeat // 2)) for n in DENSE_SIZES},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    times = measure()
    for method, rows in times.items():
        for n, seconds in rows.items():
            print(f"{method:9s} n={n:>9,d}  {1e3 * seconds:10.3f} ms")
    if args.json:
        args.json.write_text(json.dumps(times, indent=2) + "\n")
    if args.svg:
        from .figure import scaling_figure

        args.svg.write_text(scaling_figure(times))


if __name__ == "__main__":
    main()
