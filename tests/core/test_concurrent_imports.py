"""First access from several threads while the operators package is being initialized."""

import subprocess
import sys

import pytest

_PAUSED_IMPORT = """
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


@pytest.mark.parametrize("paused", ["operators", "operators.differential"])
@pytest.mark.parametrize("name", ["CG", "solve"])
def test_import_during_operator_initialization_does_not_deadlock(paused, name):
    source = f"paused, name = 'structax.{paused}', {name!r}\n" + _PAUSED_IMPORT
    subprocess.run([sys.executable, "-c", source], check=True, timeout=180)
