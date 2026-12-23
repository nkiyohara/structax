"""CPU parity controls for the CUDA benchmark algorithms."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import gpu_strong_baselines

    return gpu_strong_baselines


def test_algorithm_lines(bench):
    assert bench.loc(bench.spectral) == 6
    assert bench.loc(bench.noisy) == 3
    assert bench.loc(bench.pcg) == 26


@pytest.mark.parametrize("case", ["product", "sum", "filter", "stream"])
@pytest.mark.parametrize("backend", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_small_cases(bench, case, backend):
    xp = jnp if backend == "jax" else pytest.importorskip("torch")
    host = bench.inputs(case, small=True)
    expected = jax.tree.leaves(bench.reference(case, host))
    args = tuple(xp.asarray(x) for x in host)
    for method in bench.CASES[case]:
        actual = bench.bind(method, xp)(*args)
        for value, target in zip(jax.tree.leaves(actual), expected, strict=True):
            np.testing.assert_allclose(np.asarray(value), target, rtol=2e-5, atol=2e-6)
