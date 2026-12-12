"""Test modules describe the behavior they exercise."""

import ast
import re
from pathlib import Path


def test_no_ticket_identifiers_in_test_modules():
    root = Path(__file__).resolve().parents[1]
    ticket = re.compile(r"^(Slice|Phase|Batch|Stage|Wave|Bullet|Gap)\b")
    violations = []
    for path in sorted(root.rglob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
        if ticket.match(doc):
            violations.append(str(path.relative_to(root)))
    assert not violations, violations


def test_test_filenames_describe_their_subject():
    root = Path(__file__).resolve().parents[1]
    opaque = {
        "bullet",
        "extra",
        "misc",
        "gap",
        "gaps",
        "regressions",
        "ergonomics",
        "fast",
        "phase",
        "stage",
        "wave",
    }
    assert not [
        str(path.relative_to(root))
        for path in root.rglob("test_*.py")
        if opaque.intersection(path.stem.split("_"))
    ]


def test_python_ci_partitions_the_suite_exactly_once():
    import runpy

    root = Path(__file__).resolve().parents[2]
    targets = runpy.run_path(str(root / "scripts/run_tests.py"))["targets"]
    includes = [Path(p) for suite in ("rules", "operators") for p in targets(suite)]
    excludes = {Path(p.removeprefix("--ignore=")) for p in targets("remaining")}
    docs = Path("tests/architecture/test_docs.py")
    assert excludes == {*includes, docs}
    assert len(includes) == len(set(includes))
    assert all((root / p).is_dir() for p in includes)
    assert all(p.parent == Path("tests") for p in includes)
    assert (root / docs).is_file()
