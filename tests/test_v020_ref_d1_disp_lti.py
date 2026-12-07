"""Package boundaries and numerical checks for displacement and LTI operators."""

import ast
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import numpy as np
import pytest

import structax as sx
from structax.backends import use_backend
from structax.structures.displacement import CauchyLike, cauchy_like, loewner
from structax.structures.lti_ssm import LTIStateSpace, lti_ssm

ROOT = Path(__file__).resolve().parents[1] / "src" / "structax" / "structures"
FAMILIES = ("displacement", "lti_ssm")


def _imports():
    for family in FAMILIES:
        package = f"structax.structures.{family}"
        for path in sorted((ROOT / family).glob("*.py")):
            module = package if path.stem == "__init__" else f"{package}.{path.stem}"
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    source = resolve_name("." * node.level + (node.module or ""), package)
                    for alias in node.names:
                        yield module, source, alias.name
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        yield module, alias.name, None


def test_structure_packages_have_acyclic_ordered_dependencies():
    modules = {
        f"structax.structures.{family}" + ("" if path.stem == "__init__" else f".{path.stem}")
        for family in FAMILIES
        for path in (ROOT / family).glob("*.py")
    }
    graph = {name: set() for name in modules}
    slots = {"operators": 0, "algorithms": 1, "rules": 2, "__init__": 3}
    for module, source, symbol in _imports():
        target = f"{source}.{symbol}" if f"{source}.{symbol}" in modules else source
        if target not in modules:
            continue
        graph[module].add(target)
        owner, dependency = module.split(".")[2], target.split(".")[2]
        if owner == dependency:
            own_slot = module.split(".")[3] if module.count(".") == 3 else "__init__"
            target_slot = target.split(".")[3] if target.count(".") == 3 else "__init__"
            assert slots[target_slot] < slots[own_slot], (module, target)
        else:
            assert (owner, dependency) == ("lti_ssm", "displacement")
    assert len(tuple(TopologicalSorter(graph).static_order())) == len(modules)
    assert any(
        module.startswith("structax.structures.lti_ssm.")
        and "structax.structures.displacement" in dependencies
        for module, dependencies in graph.items()
    )


def test_structure_packages_do_not_import_cross_package_private_names():
    violations = []
    for module, source, symbol in _imports():
        package = ".".join(module.split(".")[:3])
        if source == package or source.startswith(package + "."):
            continue
        if (symbol and symbol.startswith("_")) or any(
            part.startswith("_") for part in source.split(".")
        ):
            violations.append((module, source, symbol))
    assert not violations


@pytest.mark.parametrize("family", FAMILIES)
def test_direct_structure_imports_and_temporary_redirects(family):
    package = import_module(f"structax.structures.{family}")
    redirect = import_module(f"structax.{family}")
    assert Path(package.__file__).parent == ROOT / family
    assert package.__all__ == redirect.__all__
    for name in package.__all__:
        assert getattr(package, name) is getattr(redirect, name)
        assert name in dir(redirect)
    assert all(rule.body.__module__.endswith(f".{family}.rules") for rule in package.rules)


def _example(kind):
    if kind in ("cauchy", "loewner"):
        omega, lam = np.array([3.0, 4.0, 6.0]), np.array([-2.0, -1.0, 0.0])
        difference = omega[:, None] - lam
        if kind == "cauchy":
            matrix = np.array([[0.0, 0.5, 2.0], [3.0, 2.0, -0.2], [0.8, 0.4, 3.0]])
            matrix = matrix + 0.25j * np.eye(3)
            operator = cauchy_like(omega, lam, difference * matrix, np.eye(3))
        else:
            left = np.array([1.0 + 0.2j, 3.0, 2.0])
            right = np.array([0.3, -0.8, 0.6 - 0.1j])
            operator = loewner(omega, lam, left, right)
            matrix = (left[:, None] - right) / difference
        assert isinstance(operator, CauchyLike)
        return operator, matrix
    lam = np.array([0.2 + 0.1j, -0.3, 0.4])
    b, c, d, size = np.array([0.5, 0.2, -0.1]), np.array([0.3, -0.4j, 0.6]), 1.2, 5
    output = {"c_tilde": c * (1 - lam**size)} if kind == "lti_resolvent" else {"c": c}
    operator = lti_ssm(sx.diag(lam), b, length=size, d=d, **output)
    column = np.array([np.sum(c * lam**power * b) for power in range(size)])
    column[0] += d
    row, col = np.indices((size, size))
    matrix = np.where(row >= col, column[np.maximum(row - col, 0)], 0)
    assert isinstance(operator, LTIStateSpace)
    return operator, matrix


@pytest.mark.parametrize("kind", ["cauchy", "loewner", "lti_scan", "lti_resolvent"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_direct_builders_solve_and_logdet_against_numpy(kind, orientation):
    with use_backend("numpy"):
        operator, matrix = _example(kind)
        if orientation == "transpose":
            operator, matrix = operator.T, matrix.T
        elif orientation == "adjoint":
            operator, matrix = operator.H, matrix.conj().T
        elif orientation == "conjugate":
            operator, matrix = operator.conj(), matrix.conj()
        rhs = np.arange(1.0, 2 * len(matrix) + 1).reshape(len(matrix), 2) + 0.1j
        np.testing.assert_allclose(operator.matvec(rhs), matrix @ rhs, rtol=2e-12, atol=2e-12)
        queries = sx.solve(operator, rhs), sx.slogdet(operator), sx.logabsdet(operator)
        rules = sx.rules.default_rules
        if kind == "lti_scan":
            rules = rules.without("query_lti_toeplitz")
        plan = sx.plan(queries, limits=sx.Limits(form=0), rules=rules)
        names = {rule.name for rule in plan.rules_used}
        expected_rule = {
            "cauchy": "gko_lu",
            "loewner": "gko_lu",
            "lti_scan": "solve_lti_scan",
            "lti_resolvent": "lti_diagonal_to_toeplitz",
        }[kind]
        assert expected_rule in names
        solved, determinant, magnitude = plan(queries)
        assert np.all(solved.ok) and determinant.ok and magnitude.ok
        np.testing.assert_allclose(solved.value, np.linalg.solve(matrix, rhs), rtol=2e-12)
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-12)
        np.testing.assert_allclose(magnitude.value, np.linalg.slogdet(matrix)[1], atol=2e-12)
