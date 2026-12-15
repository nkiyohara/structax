"""The import controls must fail if any production detector is disabled."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree


def test_disabling_import_checks_breaks_their_controls(tmp_path):
    source = Path(__file__).with_name("test_layers.py")
    detectors = {
        "test_structax_imports_follow_the_layers",
        "test_no_runtime_import_cycles",
        "test_no_cross_package_private_imports",
        "test_only_the_lazy_loader_references_lean",
    }
    tree = ast.parse(source.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in detectors:
            node.body = [ast.Pass()]

    # Replace only the checks. The actual pytest parameter table and all the
    # fixture setup in the positive and negative controls are left intact.
    mutant = tmp_path / source.name
    mutant.write_text(ast.unparse(tree))
    report = tmp_path / "controls.xml"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "--junitxml",
            str(report),
            f"{mutant}::test_import_guards_reject_mutated_packages",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
            "PYTHONPATH": str(source.parents[1]),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    cases = list(ElementTree.parse(report).iter("testcase"))
    for detector in detectors:
        assert any(detector in case.attrib["name"] for case in cases), detector
    for case in cases:
        failure = case.find("failure")
        assert failure is not None, case.attrib
        assert "DID NOT RAISE" in failure.attrib["message"], failure.attrib
