"""Test modules describe the behavior they exercise."""

import ast
import re
from pathlib import Path

import pytest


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


def _workflow_suite_lists(text: str) -> list[list[str]]:
    matches = re.findall(r"^\s*suite:\s*\[([^\]]+)\]\s*$", text, flags=re.MULTILINE)
    return [
        [item.strip().strip("'\"") for item in match.split(",") if item.strip()]
        for match in matches
    ]


def _expand_workflow_suites(suites: list[str], shardable: set[str]) -> list[str]:
    seen_raw: set[str] = set()
    order: list[str] = []
    covered: dict[str, set[tuple[int, int]]] = {}
    for entry in suites:
        if entry in seen_raw:
            raise AssertionError(f"duplicate workflow suite {entry!r}")
        seen_raw.add(entry)
        if ":" in entry:
            name, frac = entry.split(":", 1)
            if name not in shardable:
                raise AssertionError(f"unexpected sharded suite {entry!r}")
            part_s, total_s = frac.split("/", 1)
            part, total = int(part_s), int(total_s)
            if total < 2 or not (1 <= part <= total):
                raise AssertionError(f"invalid shard {entry!r}")
            if name not in covered:
                order.append(name)
            covered.setdefault(name, set()).add((part, total))
        else:
            if entry not in covered:
                order.append(entry)
            covered.setdefault(entry, set()).add((1, 1))
    for name, parts in covered.items():
        totals = {total for _, total in parts}
        if len(totals) != 1:
            raise AssertionError(f"mixed shard totals for {name!r}: {parts!r}")
        (total,) = totals
        if parts != {(k, total) for k in range(1, total + 1)}:
            raise AssertionError(f"incomplete shards for {name!r}: {parts!r}")
    return order


def _check_workflow_suites(text: str, expected: list[str]) -> None:
    found = _workflow_suite_lists(text)
    assert found, "workflow defines no suite matrix"
    shardable = set(expected) - {"remaining"}
    for suites in found:
        normalized = _expand_workflow_suites(suites, shardable)
        assert normalized == expected, f"workflow suites {suites!r} != {expected!r}"


def test_python_ci_partitions_the_suite_exactly_once():
    import runpy

    root = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(root / "scripts/run_tests.py"))
    targets = module["targets"]
    groups = module["GROUPS"]
    expected_suites = [*groups, "remaining"]
    includes = [Path(p) for suite in groups for p in targets(suite)]
    excludes = {Path(p.removeprefix("--ignore=")) for p in targets("remaining")}
    docs = Path("tests/architecture/test_docs.py")
    assert excludes == {*includes, docs}
    assert len(includes) == len(set(includes))
    assert all((root / p).is_dir() for p in includes)
    assert all(p.parent == Path("tests") for p in includes)
    assert (root / docs).is_file()
    for workflow in ("ci.yml", "ci-full.yml"):
        text = (root / ".github/workflows" / workflow).read_text()
        _check_workflow_suites(text, expected_suites)
        for suites in _workflow_suite_lists(text):
            sharded_groups: dict[str, list[str]] = {}
            for entry in suites:
                if ":" in entry:
                    sharded_groups.setdefault(entry.split(":", 1)[0], []).append(entry)
            for name, entries in sharded_groups.items():
                expected_files = sorted(
                    str(p.relative_to(root))
                    for folder in groups[name]
                    for p in (root / "tests" / folder).rglob("test_*.py")
                )
                shard_files = [f for entry in entries for f in targets(entry)]
                assert len(shard_files) == len(set(shard_files))
                assert sorted(shard_files) == expected_files


def test_workflow_suite_check_rejects_omitted_shard():
    with pytest.raises(AssertionError, match="workflow suites"):
        _check_workflow_suites(
            "    matrix:\n      suite: [rules, operators, remaining]\n",
            ["rules", "operators", "structures", "remaining"],
        )


def test_workflow_suite_check_rejects_incomplete_subshard():
    yaml_text = (
        "    matrix:\n"
        '      suite: [rules, operators, "functions:1/3", "functions:2/3", remaining]\n'
    )
    with pytest.raises(AssertionError, match="incomplete shards"):
        _check_workflow_suites(
            yaml_text,
            ["rules", "operators", "functions", "remaining"],
        )


@pytest.mark.parametrize(
    "value,expected",
    [("torch", True), ("numpy", False), ("jax", False), ("torch_like", False)],
)
def test_backend_selection_ignores_test_names(value, expected):
    from types import SimpleNamespace

    from support.backends import pytest_collection_modifyitems

    marks = []
    item = SimpleNamespace(
        nodeid="test_ordinary" if expected else "test_torch_in_name",
        callspec=SimpleNamespace(params={"backend": value}),
        add_marker=marks.append,
    )
    pytest_collection_modifyitems([item])
    assert [mark.name for mark in marks] == (["torch"] if expected else [])


@pytest.mark.parametrize(
    "reports,expected",
    [
        ('<testcase classname="other" name="check"/>', "missing"),
        ('<testcase classname="suite" name="check"><skipped/></testcase>', "skipped"),
        ('<testcase classname="suite" name="check"><failure/></testcase>', "failure"),
        ('<testcase classname="suite" name="check"><error/></testcase>', "error"),
        ('<testcase classname="suite" name="check"/>' * 2, "passed, passed"),
        ('<testcase classname="suite" name="check"><system-out/></testcase>', None),
    ],
)
def test_required_case_needs_one_successful_execution(tmp_path, reports, expected):
    import runpy

    root = Path(__file__).resolve().parents[2]
    violations = runpy.run_path(str(root / "scripts/check_test_results.py"))["violations"]
    report = tmp_path / "results.xml"
    report.write_text(f"<testsuites><testsuite>{reports}</testsuite></testsuites>")
    issues = list(violations(report, {("suite", "check")}))
    assert issues == ([] if expected is None else [f"suite::check: {expected}"])
