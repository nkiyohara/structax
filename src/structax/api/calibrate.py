"""Explicit device calibration for planner targets."""

from functools import partial
from typing import Any

import numpy as np

from ..backends import backend_of, by_name, canonical_dtype
from ..backends.base import array_namespace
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
    and vary with hardware load. The FFT probe uses all size² entries of the
    calibration matrix in a single vector to amortize fixed transform setup.
    No global backend, device or planning settings are changed.
    """
    size = validate_count("size", size, minimum=8)
    repeats = validate_count("repeats", repeats)
    selected = backend_of() if backend is None else by_name(backend)
    dtype = np.dtype(selected.default_dtype if dtype is None else canonical_dtype(dtype))
    if dtype.kind not in "fc":
        raise TypeError("calibrate_hardware needs a floating or complex dtype")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("Give the hardware profile a name")
    host = np.arange(size * size, dtype=np.float64).reshape(size, size)
    host = ((host % 17 - 8) / (32 * size) + np.eye(size)).astype(dtype)
    selected.require_storage_dtype(dtype)
    array = selected.put_on_device(host, device)
    table = selected.kernels
    tiny = table["ones"](array, shape=(1,), dtype=dtype)
    vector = table["ones"](array, shape=(size,), dtype=dtype)
    triangle = table["tril"](array)
    copy = partial(array_namespace(array).asarray, array, copy=True)
    fft_size = size**2
    fft = partial(table["fft"], array_namespace(array).reshape(array, (fft_size,)))
    trsm = partial(table["solve_triangular"], triangle, array, lower=True)
    device_name = str(selected.device_of(array) or "cpu")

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
        ("fft", throughput(fft_size * np.log2(fft_size), fft)),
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
