"""First access from several threads while a package is being initialized."""

import subprocess
import sys

import pytest

_PAUSED_LOADER = """
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.machinery import PathFinder
from threading import Event
import structax as stx
import structax.kernels

started, resume = Event(), Event()

class PausedImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == paused:
            spec = PathFinder.find_spec(fullname, path)
            self.loader, spec.loader = spec.loader, self
            return spec

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        started.set()
        assert resume.wait(60)
        self.loader.exec_module(module)

sys.meta_path.insert(0, PausedImport())
"""

_PAUSED_IMPORT = (
    _PAUSED_LOADER
    + """
with ThreadPoolExecutor(2) as pool:
    operator = pool.submit(getattr, stx, "Operator")
    assert started.wait(60)
    other = pool.submit(lambda: stx.methods.CG if name == "CG" else getattr(stx, name))
    # Let the second import run until it waits for the first.
    time.sleep(1)
    resume.set()
    assert operator.result() is sys.modules["structax.operators"].Operator
    assert other.result() is vars(stx.methods if name == "CG" else stx)[name]
"""
)


@pytest.mark.parametrize("paused", ["operators", "operators.differential"])
@pytest.mark.parametrize("name", ["CG", "solve"])
def test_import_during_operator_initialization_does_not_deadlock(paused, name):
    source = f"paused, name = 'structax.{paused}', {name!r}\n" + _PAUSED_IMPORT
    subprocess.run([sys.executable, "-c", source], check=True, timeout=180)


@pytest.mark.parametrize(
    "paused, names",
    [
        ("rules", ("rules", "expm", "linalg", "tensor_ops")),
        ("algebra", ("tensor_ops", "structures")),
        ("families.toeplitz", ("structures", "api")),
        ("families.tensor_train", ("structures", "tensor_ops")),
        pytest.param("rules", ("rules", "serialization"), id="serialization"),
    ],
)
@pytest.mark.parametrize("direct", [False, True], ids=["root", "direct"])
def test_concurrent_catalog_imports(paused, names, direct):
    source = f"paused = 'structax.{paused}'\nnames = {names!r}\ndirect = {direct!r}\n"
    source += _PAUSED_LOADER
    source += """
def resolve(name):
    if not direct:
        return getattr(stx, name)
    if name == "rules":
        from structax.rules import Library
        return Library
    if name == "expm":
        from structax import expm
        return expm
    if name == "linalg":
        from structax.linalg import logm
        return logm
    if name == "tensor_ops":
        from structax.tensor_ops import cumsum
        return cumsum
    if name == "api":
        from structax.api import Query
        return Query
    if name == "serialization":
        from structax.serialization import Codecs
        return Codecs
    assert name == "structures"
    from structax.structures import dft
    return dft

with ThreadPoolExecutor(len(names)) as pool:
    first = pool.submit(resolve, names[0])
    assert started.wait(60)
    others = [pool.submit(resolve, name) for name in names[1:]]
    # Give the other threads a chance to request children of the paused package.
    time.sleep(1)
    resume.set()
    for name, future in zip(names, [first, *others], strict=True):
        assert future.result() is resolve(name)
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=180)
