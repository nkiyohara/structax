"""Backend initialization must be complete before rules and plans use it."""

import ast
import importlib.util
import inspect
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import structax as sx
from structax.backends import by_name, use_backend
from structax.ir.trace import Builder
from structax.rules import default_rules

ROOT = Path(__file__).resolve().parents[1] / "src" / "structax"
ENV = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "JAX_PLATFORMS": "cpu",
}

INITIALIZE = """
import importlib
import json
import sys

import jax
import numpy as np
import torch
import structax as sx
from structax.backends import by_name, use_backend

jax.config.update("jax_enable_x64", True)
classes = {"numpy": "NumPy", "jax": "JAX", "torch": "Torch"}
tables = {}
for name in sys.argv[1:]:
    module = importlib.import_module("structax.backends." + name)
    backend = getattr(module, classes[name])()
    tables[name] = sorted(backend.kernels)
    by_name(name)

def instructions(body):
    return [
        [ins.op, [[list(map(str, v.shape)), str(v.dtype)] for v in ins.outputs],
         str(ins.work),
         [instructions(region.body) for region in ins.inputs if hasattr(region, "body")]]
        for ins in body
    ]

programs = {}
for name in classes:
    with use_backend(name):
        array = torch.as_tensor if name == "torch" else (
            importlib.import_module("jax.numpy").asarray if name == "jax" else np.asarray
        )
        diagonal = array(np.full(4, 3.0))
        u = array(np.full((4, 1), 0.1))
        rhs = array(np.arange(4, dtype=float))
        recurrence = sx.semiseparable_triangular(diagonal, u, u)
        toeplitz = sx.toeplitz(array(np.array([3., .2, .1, .05])), sx.positive_definite)
        rules = sx.rules.default_rules.without("levinson", "diagonalize_tridiagonal_toeplitz")
        queries = (sx.solve(recurrence, rhs), sx.solve(toeplitz, rhs))
        plan = sx.plan(queries, rules=rules, limits=sx.Limits(form=0), check=False)
        programs[name] = instructions(plan.program.body)
print(json.dumps({"tables": tables, "programs": programs}, sort_keys=True))
"""


def test_backend_initialization_order_in_subprocesses():
    pytest.importorskip("jax")
    pytest.importorskip("torch")
    results = []
    for order in itertools.permutations(("numpy", "jax", "torch")):
        process = subprocess.run(
            [sys.executable, "-c", INITIALIZE, *order],
            env=ENV,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert process.returncode == 0, process.stderr
        results.append(json.loads(process.stdout))
    assert all(result == results[0] for result in results)
    tables = results[0]["tables"]
    assert tables["numpy"] == tables["jax"] == tables["torch"]
    programs = results[0]["programs"]
    assert programs["numpy"] == programs["jax"] == programs["torch"]


def test_where_predicates_never_mutate_backend_tables():
    """Exercise every predicate, including predicates given nonmatching structures."""
    names = ("numpy", "jax", "torch") if importlib.util.find_spec("torch") else ("numpy", "jax")
    backends = [by_name(name) for name in names]
    with use_backend("numpy"):
        diagonal = sx.diag(np.array([2.0, 3.0, 4.0]))
        toeplitz = sx.toeplitz(np.array([3.0, 0.2, 0.1]), sx.positive_definite)
        cauchy = sx.cauchy_like(
            np.arange(3, dtype=float),
            np.arange(3, dtype=float) + 4,
            np.ones((3, 1)),
            np.ones((3, 1)),
        )
        structures = (diagonal, toeplitz, cauchy, sx.inv(cauchy), sx.inv(toeplitz))
        samples = (*structures, *(sx.solve(op, np.ones(3)) for op in structures))
        before = [dict(backend.kernels) for backend in backends]
        evaluated = set()
        for rule in default_rules.rules:
            if rule.where is None:
                continue
            parameters = inspect.signature(rule.where).parameters
            for sample in samples:
                args = {
                    name: (
                        np.ones(3)
                        if name in ("vector", "b", "rhs")
                        else 0
                        if name == "offset"
                        else ()
                        if name in ("forms", "choices")
                        else sample
                    )
                    for name, parameter in parameters.items()
                    if parameter.kind
                    not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                }
                try:
                    with Builder():
                        rule.where(**args)
                except (AttributeError, TypeError, ValueError, LookupError, sx.Unsupported):
                    # Predicates normally receive only their declared operator/query types.
                    pass
                finally:
                    evaluated.add(rule.name)
                    assert [dict(backend.kernels) for backend in backends] == before, rule.name
        assert evaluated == {rule.name for rule in default_rules.rules if rule.where is not None}


@pytest.mark.parametrize("module", ["block_banded"])
def test_shared_scans_do_not_import_semiseparable(module):
    for path in (
        ROOT / "backends" / "scans.py",
        ROOT / "kernels" / "scans.py",
        *sorted((ROOT / "structures" / module).rglob("*.py")),
    ):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert "semiseparable" not in (node.module or "").split(".")
            elif isinstance(node, ast.Import):
                assert all("semiseparable" not in alias.name.split(".") for alias in node.names)


def test_backend_instances_own_their_kernel_tables():
    from structax.backends.numpy import NumPy

    left, right = NumPy(), NumPy()
    assert left.kernels is not right.kernels
    before = dict(right.kernels)
    left.kernels["test_only"] = lambda: None
    assert right.kernels == before


def test_jax_composite_routines_use_physical_precision():
    import jax

    from structax.backends.jax import JAX

    rng = np.random.default_rng(20)
    core = rng.normal(size=(4, 4)) + 3 * np.eye(4)
    rhs = rng.normal(size=4)
    with jax.enable_x64(False):
        value, valid = JAX().kernels["_core_solve"](core, rhs)
        assert value.dtype == np.dtype("float32")
        assert valid
        np.testing.assert_allclose(value, np.linalg.solve(core, rhs), rtol=2e-6, atol=2e-6)
