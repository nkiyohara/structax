"""Backend contexts for numerical tests."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import pytest
from support.arrays import to_backend_array

import structax as stx


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Select backend cases by parameter value, independently of pytest IDs."""
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec and any(
            isinstance(value, str) and value in {"torch", "torch32", "interop.torch"}
            for value in callspec.params.values()
        ):
            item.add_marker(pytest.mark.torch)


@dataclass(frozen=True)
class BackendCase:
    name: str
    array: Callable[[Any], Any]

    def key(self, seed: int):
        return jax.random.key(seed) if self.name == "jax" else self.array(seed)


@contextmanager
def _backend_case(name):
    if name == "torch":
        pytest.importorskip("torch")
    with stx.use_backend(name):
        yield BackendCase(name, partial(to_backend_array, backend_name=name))


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    with _backend_case(request.param) as case:
        yield case


@pytest.fixture(params=("jax", "torch"))
def autodiff_backend(request):
    with jax.default_device(jax.devices("cpu")[0]), _backend_case(request.param) as case:
        yield case


@pytest.fixture
def jax_x64_disabled():
    with jax.enable_x64(False):
        yield


@pytest.fixture
def float64_backend(backend):
    """Also use double precision for implicitly constructed Torch tensors."""
    if backend.name != "torch":
        yield backend
        return
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield backend
    finally:
        torch.set_default_dtype(previous)
