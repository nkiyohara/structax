"""Run a block with subnormal numbers flushed to zero, as a native library may leave it."""

import ctypes
import platform
from contextlib import contextmanager

import numpy as np
import pytest

# Flush-to-zero for results and denormals-are-zero for operands, in the SSE control word.
_FLUSH = 0x8040
_CONTROL = 7


@contextmanager
def flushed():
    """Set the mode for this thread through glibc and restore the previous environment."""
    if platform.machine() != "x86_64" or platform.libc_ver()[0] != "glibc":
        pytest.skip("The layout of the floating-point environment is known for x86-64 glibc")
    libm = ctypes.CDLL("libm.so.6")
    # 28 bytes for the x87 unit, then the SSE control word.
    saved = (ctypes.c_uint32 * 8)()
    assert libm.fegetenv(saved) == 0
    changed = type(saved)(*saved)
    changed[_CONTROL] |= _FLUSH
    tiny = np.array([1], np.uint64).view(np.float64)
    assert tiny[0] != 0
    assert libm.fesetenv(changed) == 0
    try:
        assert tiny[0] == 0, "The mode has no effect"
        yield
    finally:
        assert libm.fesetenv(saved) == 0
    assert tiny[0] != 0
