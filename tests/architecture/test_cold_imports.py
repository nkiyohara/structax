"""Import boundaries and nominal identity across clean interpreters."""

import subprocess
import sys

import pytest


def test_foundation_is_cold():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import structax
assert not any(name.startswith("structax.") for name in sys.modules)
from structax import errors, fields, result, limits
assert not {"jax", "torch", "scipy", "structax.backends", "structax.operators"} & sys.modules.keys()
assert result.Result(2., result.Status.OK, result.Diagnostics()).unwrap() == 2.
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("first", ["operators", "structures", "structures.displacement.operators"])
def test_provider_identity_and_repeatable_registration(first):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys, importlib
import structax as s
importlib.import_module("structax.{first}")
assert "structax.api.registry" not in sys.modules
assert "structax.structures.sparse_direct" not in sys.modules
from structax import structures, operators
from structax.structures.displacement.operators import CauchyLike
from structax.backends import register_kinds
from concurrent.futures import ThreadPoolExecutor
import jax
import numpy as np
op = operators.diag(np.ones(2))
assert jax.tree.leaves(op)[0] is op.values
with ThreadPoolExecutor(4) as pool:
    list(pool.map(register_kinds, [operators.Operator] * 8))
assert s.Operator is operators.Operator
assert s.diag is operators.diag
assert structures.cauchy_like is importlib.import_module(CauchyLike.__module__).cauchy_like
assert jax.tree.leaves(op)[0] is op.values
""",
        ],
        check=True,
    )
