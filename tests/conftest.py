"""Bound worker memory while reusing compiled kernels between related tests."""

import ctypes
import gc
import os
from pathlib import Path

import jax
import pytest

from structax.api import clear_plan_caches

pytest_plugins = ("support.backends", "support.sharding")

# Linux CI workers share a small memory budget. Returning unused allocator pages
# makes resident memory reflect live executable caches, rather than past peaks.
_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
if _trim is not None:
    _trim.argtypes = [ctypes.c_size_t]
    _trim.restype = ctypes.c_int


def _resident_bytes():
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        # Platforms without procfs retain the original per-module cleanup.
        return float("inf")


_CACHE_BUDGET = 2 * 1024**3


def _release():
    gc.collect()
    if _trim is not None:
        _trim(0)
    # Clearing every module forced each worker to compile the same basic kernels
    # repeatedly. Retain them while the worker is below its 2 GiB cache budget.
    if _resident_bytes() > _CACHE_BUDGET:
        clear_plan_caches()
        jax.clear_caches()
        gc.collect()
        if _trim is not None:
            _trim(0)


@pytest.fixture(scope="module", autouse=True)
def release_plans_and_executables():
    yield
    _release()


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    yield
    if _CACHE_BUDGET < _resident_bytes() < float("inf"):
        _release()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Reuse CPU compilation artifacts within each worker, starting cold each run."""
    import tempfile

    jax.config.update("jax_enable_x64", True)
    if hasattr(config, "workerinput"):
        directory = config.workerinput["compilation_cache"]
    else:
        config._compilation_cache = tempfile.TemporaryDirectory(prefix="structax-pytest-")
        directory = config._compilation_cache.name
    jax.config.update("jax_compilation_cache_dir", directory)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    # Unbounded JAX caches write entries in place without a lock. A concurrent
    # reader of the same key can otherwise decompress a partially written file.
    root = Path(node.config._compilation_cache.name)
    node.workerinput["compilation_cache"] = str(root / node.gateway.id)


def pytest_sessionfinish(session):
    if cache := getattr(session.config, "_compilation_cache", None):
        cache.cleanup()
