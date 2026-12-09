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
