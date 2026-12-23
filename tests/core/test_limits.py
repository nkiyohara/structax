"""Hardware calibration stays explicit and works with each array backend."""

import math

import numpy as np
import pytest

import structax as stx
from structax.limits import ExecutionCost


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_calibrate_target_returns_usable_rates(backend, dtype):
    if backend == "torch":
        pytest.importorskip("torch")
    profile = stx.api.calibrate_hardware(backend=backend, dtype=dtype, size=16, repeats=2)
    assert profile.name == f"{backend} {profile.device} {np.dtype(dtype).name}"
    assert math.isfinite(profile.flops_per_second) and profile.flops_per_second > 0
    assert math.isfinite(profile.bytes_per_second) and profile.bytes_per_second > 0
    assert math.isfinite(profile.instruction_seconds) and profile.instruction_seconds >= 0
    assert profile.price(ExecutionCost(10, 10, 1)) > 0
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones(2))
        plan = stx.plan(query, limits=stx.Limits(cost_model=profile))
        np.testing.assert_allclose(plan(query, errors="raise"), [0.5, 1 / 3])


def test_calibration_uses_active_backend_and_explicit_name():
    with stx.use_backend("numpy"):
        profile = stx.api.calibrate_hardware(size=8, repeats=1, name="local CPU")
    assert profile.name == "local CPU"
    with stx.use_backend("numpy"):
        assert stx.api.calibrate_hardware(size=8, repeats=1).name.startswith("numpy ")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"size": 7}, "size"),
        ({"size": 8.0}, "size"),
        ({"size": True}, "size"),
        ({"repeats": 0}, "repeats"),
        ({"repeats": 1.5}, "repeats"),
        ({"repeats": True}, "repeats"),
        ({"backend": "invalid"}, "backend"),
        ({"name": " "}, "name"),
    ],
)
def test_calibration_rejects_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        stx.api.calibrate_hardware(**kwargs)


@pytest.mark.usefixtures("jax_x64_disabled")
def test_calibration_rejects_integer_dtype_and_implicit_jax_narrowing():
    with pytest.raises(TypeError, match="floating or complex"):
        stx.api.calibrate_hardware(backend="numpy", dtype=np.int32, size=8)
    with pytest.raises(ValueError, match="Enable JAX x64"):
        stx.api.calibrate_hardware(backend="jax", dtype=np.float64, size=8)


@pytest.mark.torch
def test_calibration_accepts_torch_dtype():
    torch = pytest.importorskip("torch")
    profile = stx.api.calibrate_hardware(backend="torch", dtype=torch.float64, size=8, repeats=1)
    assert profile.name == "torch cpu float64"
