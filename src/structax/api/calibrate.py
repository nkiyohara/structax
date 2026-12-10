"""Explicit device calibration for planner targets."""

from typing import Any

import numpy as np

from ..backends import backend_of, by_name, canonical_dtype
from ..limits import HardwareProfile
from ..planner.autotune import (
    measure,
    validate_count,
)


def calibrate_hardware(
    *,
    backend: str | None = None,
    device: Any = None,
    dtype: Any = None,
    name: str | None = None,
    size: int = 256,
    repeats: int = 5,
) -> HardwareProfile:
    """Measure kernel classes, traffic and sequential dispatch on a selected device.

    Arrays are deterministic; each operation is warmed up and synchronized. With no
    device, respect the backend's active default device. Rates describe eager kernels
    at this size, including their launch overhead, and vary with hardware load.
    No global backend, device or planning settings are changed.
    """
    size = validate_count("size", size, minimum=8)
    repeats = validate_count("repeats", repeats)
    if backend is not None and backend not in ("jax", "numpy", "torch"):
        raise ValueError('backend must be "jax", "numpy" or "torch"')
    selected = backend_of() if backend is None else by_name(backend)
    dtype = np.dtype(selected.default_dtype if dtype is None else canonical_dtype(dtype))
    if dtype.kind not in "fc":
        raise TypeError("calibrate_hardware needs a floating or complex dtype")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("Give the hardware profile a name")
    host = np.arange(size * size, dtype=np.float64).reshape(size, size)
    host = ((host % 17 - 8) / (32 * size) + np.eye(size)).astype(dtype)
    if selected.name == "torch":
        import torch

        selected_device = torch.get_default_device() if device is None else torch.device(device)
        array = torch.as_tensor(host, dtype=getattr(torch, dtype.name), device=selected_device)
        tiny = torch.ones((1,), dtype=array.dtype, device=array.device)
        vector = torch.ones(size, dtype=array.dtype, device=array.device)
        triangle = torch.tril(array)
        copy = array.clone

        def fft():
            return torch.fft.fft(vector)

        def trsm():
            return torch.linalg.solve_triangular(triangle, array, upper=False)

        device_name = str(array.device)
    elif selected.name == "jax":
        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg as jsl

        if jax.dtypes.canonicalize_dtype(dtype) != dtype:
            raise ValueError("Enable JAX x64 or choose a dtype supported by the active JAX mode")
        if isinstance(device, str):
            platform, _, ordinal = device.partition(":")
            device = jax.devices(platform)[int(ordinal or 0)]
        array = jax.device_put(host, device=device) if device is not None else jnp.asarray(host)
        tiny = jnp.ones((1,), dtype=dtype, device=array.device)
        vector = jnp.ones(size, dtype=dtype, device=array.device)
        triangle = jnp.tril(array)
        copy = array.copy

        def fft():
            return jnp.fft.fft(vector)

        def trsm():
            return jsl.solve_triangular(triangle, array, lower=True)

        device_name = str(array.device)
    else:
        if device not in (None, "cpu"):
            raise ValueError('NumPy supports device="cpu" only')
        from scipy.linalg import solve_triangular

        array, tiny, vector = host, np.ones(1, dtype=dtype), np.ones(size, dtype=dtype)
        triangle = np.tril(array)
        copy = array.copy

        def fft():
            return np.fft.fft(vector)

        def trsm():
            return solve_triangular(triangle, array, lower=True, check_finite=False)

        device_name = "cpu"

    latency = measure(lambda: tiny + 1, repeats=repeats, count=16)
    traffic = measure(copy, repeats=repeats)

    # Subtract the separately priced dispatch floor; bound by measured time to
    # avoid infinite rates when tiny operations are dominated by measurement noise.
    def throughput(amount, operation):
        seconds = measure(operation, repeats=repeats)
        return amount / max(seconds - latency, seconds * 0.1)

    rates = (
        ("gemm", throughput(size**3, lambda: array @ array)),
        ("gemv", throughput(size**2, lambda: array @ vector)),
        ("fft", throughput(size * np.log2(size), fft)),
        ("trsm", throughput(size**3, trsm)),
        ("elementwise", throughput(size**2, lambda: array + array)),
    )
    return HardwareProfile(
        name=name if name is not None else f"{selected.name} {device_name} {dtype.name}",
        flops_per_second=dict(rates)["elementwise"],
        bytes_per_second=2 * size**2 * dtype.itemsize / traffic,
        depth_seconds=latency,
        kernel_rates=rates,
        device=device_name,
        dtype=dtype.name,
    )


__all__ = ["calibrate_hardware"]
