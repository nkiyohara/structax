"""CPU parity controls for the CUDA benchmark algorithms."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import hadamard


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import gpu_strong_baselines

    return gpu_strong_baselines


def test_algorithm_lines(bench):
    assert bench.loc(bench.spectral) == 6
    assert bench.loc(bench.noisy) == 3
    assert bench.loc(bench.pcg) == 41


@pytest.mark.parametrize("case", ["product", "sum", "filter", "stream"])
@pytest.mark.parametrize("backend", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_small_cases(bench, case, backend):
    xp = jnp if backend == "jax" else pytest.importorskip("torch")
    host = bench.inputs(case, small=True)
    expected = jax.tree.leaves(bench.reference(case, host))
    with jax.enable_x64():
        args = tuple(xp.asarray(x) for x in host)
        for method in bench.CASES[case]:
            extra = ()
            if method is bench.pcg:
                # A complete orthogonal probe basis makes the tiny trace exact.
                extra = (xp.asarray(hadamard(len(host[-1])).astype(float)),)
            actual = bench.bind(method, xp)(*args, *extra)
            for value, target in zip(jax.tree.leaves(actual), expected, strict=True):
                np.testing.assert_allclose(np.asarray(value), target, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("case", ["product", "sum"])
def test_structured_plan(bench, case):
    with jax.enable_x64():
        plan = bench.CASES[case][0].explain(*bench.inputs(case))
    assert "separate_eigen_axes" in plan and "eigh" in plan
    assert "verify_residuals=True" in plan
    if case == "product":
        assert "woodbury" in plan
    else:
        assert "materialize_dense" not in plan
