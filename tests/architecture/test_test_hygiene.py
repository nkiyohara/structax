"""Test modules describe the behavior they exercise."""

import ast
import re
from pathlib import Path


def test_no_ticket_identifiers_in_test_modules():
    root = Path(__file__).resolve().parents[1]
    ticket = re.compile(r"^(Slice|Phase|Batch|Stage|Wave|Bullet|Gap)\b")
    opaque_name = re.compile(r"test_(gaps|bullet|.*_extra|.*ergonomics.*)\.py")
    violations = []
    for path in sorted(root.rglob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
        if ticket.match(doc) or opaque_name.fullmatch(path.name):
            violations.append(str(path.relative_to(root)))
    assert not violations, violations
