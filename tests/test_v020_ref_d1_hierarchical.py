"""Hierarchical package boundaries and direct structured numerical paths."""

import ast
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import jax
import numpy as np
import pytest

import structax as sx
from structax.structures import hierarchical
from structax.structures.hierarchical import HODLR, HSS, HSSULV, HODLRFactor, hodlr, hss, rules

PACKAGE = "structax.structures.hierarchical"
ROOT = Path(hierarchical.__file__).parent


def test_internal_imports_follow_an_acyclic_dependency_order():
    order = {"operators": 0, "algorithms": 1, "rules": 2, "__init__": 3}
    edges = set()
    assert {path.stem for path in ROOT.glob("*.py")} == set(order)
    for path in ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), PACKAGE)
                targets = [source, *(f"{source}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            else:
                continue
            for target in targets:
                if target == PACKAGE:
                    dependency = "__init__"
                elif target.startswith(PACKAGE + "."):
                    dependency = target.removeprefix(PACKAGE + ".").split(".")[0]
                else:
                    continue
                if dependency in order:
                    assert order[dependency] < order[path.stem], (path.stem, dependency)
                    edges.add((path.stem, dependency))
    assert {("algorithms", "operators"), ("rules", "algorithms"), ("__init__", "rules")} <= edges


def test_no_cross_package_private_imports():
    for path in ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), PACKAGE)
                if source == PACKAGE or source.startswith(PACKAGE + "."):
                    continue
                names = [source, *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names if not alias.name.startswith(PACKAGE)]
            else:
                continue
            assert not any(part.startswith("_") for name in names for part in name.split(".")), (
                path,
                names,
            )


def test_public_exports_and_temporary_redirect():
    old = import_module("structax.hierarchical")
    operators = import_module(PACKAGE + ".operators")
    rule_module = import_module(PACKAGE + ".rules")
    exports = {"HODLR", "HSS", "HODLRFactor", "HSSULV", "hodlr", "hss", "rules"}
    assert set(hierarchical.__all__) == set(old.__all__) == exports
    for name in exports:
        value = getattr(hierarchical, name)
        assert getattr(old, name) is value
        assert name in dir(old)
        assert value is getattr(rule_module if name == "rules" else operators, name)
    assert all(
        cls.__module__ == PACKAGE + ".operators" for cls in (HODLR, HSS, HODLRFactor, HSSULV)
    )
    assert rules == rule_module.rules
    with pytest.raises(AttributeError):
        getattr(old, "missing_hierarchical_export")


@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("complex_entries", [False, True])
@pytest.mark.parametrize("columns", [None, 2])
def test_direct_package_solve_and_logdet(kind, complex_entries, columns):
    with jax.enable_x64():
        left = np.array([[4.0, 0.2], [0.2, 3.0]])
        right = np.array([[3.0, -0.1], [-0.1, 5.0]])
        u = np.array([[0.2], [-0.1]])
        v = np.array([[0.3], [0.1]])
        if complex_entries:
            u = u + 0.1j
            v = v - 0.2j
        upper = u @ v.conj().T
        dense = np.block([[left, upper], [upper.conj().T, right]])
        if kind == "hodlr":
            operator = hodlr((left, right), (((u, v),),), sx.positive_definite)
        else:
            operator = hss(
                (left, right),
                (u, v),
                None,
                ((np.ones((1, 1)),),),
                (),
                None,
                sx.positive_definite,
            )
        rhs = np.arange(1.0, 5.0) if columns is None else np.arange(1.0, 9.0).reshape(4, 2)
        if complex_entries:
            rhs = rhs + 0.3j
        queries = (sx.solve(operator, rhs), sx.logdet(operator), sx.slogdet(operator))
        planned = sx.plan(queries, limits=sx.Limits(form=0))
        assert ("hodlr_cholesky" if kind == "hodlr" else "hss_ulv") in planned.explain()
        solution, logdet, slogdet = planned(queries)
        assert all(np.all(answer.ok) for answer in (solution, logdet, slogdet))
        np.testing.assert_allclose(
            solution.value, np.linalg.solve(dense, rhs), rtol=1e-12, atol=1e-12
        )
        phase, magnitude = np.linalg.slogdet(dense)
        np.testing.assert_allclose(logdet.value, magnitude, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(slogdet.value, (phase, magnitude), rtol=1e-12, atol=1e-12)
