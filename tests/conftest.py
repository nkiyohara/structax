import gc

import jax
import pytest

from structax.api import _compile


@pytest.fixture(scope="module", autouse=True)
def release_plans_and_executables():
    yield
    _compile.cache_clear()
    jax.clear_caches()
    gc.collect()
