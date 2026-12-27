"""Test modules describe the behavior they exercise."""

import ast
import json
import os
import random
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from support.sharding import DURATIONS, item_weights, shard_indices

ROOT = Path(__file__).resolve().parents[2]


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
    # The original group file shards remain available to local callers.
    for name, total in (("structures", 2), ("functions", 4)):
        expected_files = sorted(
            str(p.relative_to(root))
            for folder in groups[name]
            for p in (root / "tests" / folder).rglob("test_*.py")
        )
        entries = [f"{name}:{k}/{total}" for k in range(1, total + 1)]
        shard_files = [f for entry in entries for f in targets(entry)]
        assert len(shard_files) == len(set(shard_files))
        assert sorted(shard_files) == expected_files

    for workflow, minors in (("ci.yml", (11, 13)), ("ci-full.yml", (12, 14, 15))):
        text = (root / ".github/workflows" / workflow).read_text()
        jobs = dict(re.findall(r"^  ([\w-]+):\n((?:^    .*\n|^\n)*)", text, re.M))
        assert {key for key in jobs if re.fullmatch(r"py3\d+", key)} == {
            f"py3{minor}" for minor in minors
        }
        for minor in minors:
            job = jobs[f"py3{minor}"]
            assert f'UV_PYTHON: "3.{minor}"' in job
            if "strategy: *full-matrix" in job:
                assert "strategy: &full-matrix" in jobs["py312"]
                job = jobs["py312"]
            total = 12 if minor == 11 else 7
            _check_ci_shards(job, total)
            for k in range(1, total + 1):
                assert targets(f"ci:{k}/{total}") == (
                    "tests/",
                    f"--ignore={docs}",
                    "--shard",
                    f"{k}/{total}",
                )
        if workflow == "ci-full.yml":
            _check_workflow_suites(jobs["slow"], expected_suites)
            assert _workflow_suite_lists(jobs["slow"]) == [expected_suites]


def _check_ci_shards(job, total):
    _check_workflow_suites(job, ["ci"])
    assert _workflow_suite_lists(job) == [[f"ci:{k}/{total}" for k in range(1, total + 1)]]


@pytest.mark.parametrize(
    "suites,reason",
    [
        ("ci:1/3, ci:3/3", "incomplete shards"),
        ("ci:1/3, ci:2/3, ci:3/3, ci:3/3", "duplicate workflow suite"),
        ("ci:1/3, ci:2/3, ci:3/4", "mixed shard totals"),
    ],
)
def test_ci_shards_reject_invalid_matrices(suites, reason):
    with pytest.raises(AssertionError, match=reason):
        _check_ci_shards(f"    suite: [{suites}]", 3)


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
    root = Path(__file__).resolve().parents[2]
    violations = runpy.run_path(str(root / "scripts/check_test_results.py"))["violations"]
    report = tmp_path / "results.xml"
    report.write_text(f"<testsuites><testsuite>{reports}</testsuite></testsuites>")
    issues = list(violations(report, {("suite", "check")}))
    assert issues == ([] if expected is None else [f"suite::check: {expected}"])


def _check_partition(expected, parts):
    assert all(parts)
    flat = [item for part in parts for item in part]
    assert Counter(flat) == Counter(expected)
    assert len(flat) == len(set(flat))
    assert flat == expected


@pytest.mark.parametrize("total", range(2, 17))
def test_weighted_shards_keep_order_and_cover_once(total):
    rng = random.Random(total)
    size = 101
    groups = [i // 6 for i in range(size)]
    for weights in (
        [rng.random() for _ in range(size)],
        [1] * 50 + [10**6] + [1] * 50,
        [0] * size,
    ):
        parts = [shard_indices(weights, k, total, groups) for k in range(1, total + 1)]
        _check_partition(list(range(size)), parts)
        for k, part in enumerate(parts, 1):
            assert part == shard_indices(weights, k, total, groups)


def test_weight_targets_prefer_only_nearby_function_boundaries():
    weights = [1] * 40
    assert shard_indices(weights, 1, 2, [0] * 21 + [1] * 19) == range(21)
    assert shard_indices(weights, 1, 2, [0] * 22 + [1] * 18) == range(20)
    assert shard_indices([1, 1, 1, 3], 1, 2) == range(3)
    for part, total in ((0, 2), (3, 2), (1, 1), (1, 3)):
        with pytest.raises(pytest.UsageError):
            shard_indices([1, 2], part, total)


@pytest.mark.parametrize("start", [1, 3])
def test_partition_rejects_duplicated_or_dropped_boundary(start):
    with pytest.raises(AssertionError):
        _check_partition(list(range(4)), [range(2), range(start, 4)])


def test_weights_use_nearest_minor_then_file_and_global_medians():
    tables = {"3.13": {"a::x": 8}, "3.11": {"a::x": 1, "a::y": 3, "b::z": 7}}
    ids = ["a::x", "a::new", "c::new"]
    assert item_weights(ids, tables, 12) == [1, 2, 3]
    assert item_weights(ids, tables, 13) == [8, 8, 8]
    assert item_weights(ids, tables, 15) == [8, 8, 8]
    assert item_weights(ids, {"3.11": {}}, 11) == [1, 1, 1]


def _pytest(directory, *args, **env):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=directory,
        env={**os.environ, "PYTEST_ADDOPTS": "", "PYTHONPATH": str(ROOT / "tests"), **env},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )


def test_default_collection_partitions_for_both_ci_sizes(tmp_path):
    manifest = tmp_path / "collection.json"
    result = _pytest(
        ROOT,
        "tests/",
        "--ignore=tests/architecture/test_docs.py",
        "--collect-only",
        "--shard-manifest",
        str(manifest),
    )
    assert result.returncode == 0, result.stdout
    ids = json.loads(manifest.read_text())["collected"]
    weights = item_weights(ids, json.loads(DURATIONS.read_text()))
    groups = [nodeid.partition("[")[0] for nodeid in ids]
    for total in (7, 12):
        parts = [
            [ids[i] for i in shard_indices(weights, k, total, groups)] for k in range(1, total + 1)
        ]
        _check_partition(ids, parts)


@pytest.fixture
def shard_suite(tmp_path):
    (tmp_path / "test_cases.py").write_text(
        """import pytest

@pytest.mark.parametrize("n", range(12))
def test_case(n):
    if n == 4:
        pytest.skip("selected item")

def test_filtered():
    assert False

@pytest.mark.other
def test_excluded():
    assert False
"""
    )
    (tmp_path / "test_optional.py").write_text(
        'import pytest\npytest.skip("absent optional dependency", allow_module_level=True)\n'
    )
    (tmp_path / "conftest.py").write_text(
        """import os

def pytest_sessionfinish(session):
    config = session.config
    if getattr(config, "workerinput", {}).get("workerid") == "gw1":
        fault = os.getenv("SHARD_FAULT")
        if fault == "missing":
            del config.workeroutput["shard"]
        elif fault:
            config.workeroutput["shard"][fault].pop()
"""
    )
    return ("-k", "not filtered", "-m", "not other")


def test_worksteal_shards_match_independent_serial_collection(tmp_path, shard_suite, monkeypatch):
    serial = _pytest(tmp_path, "--collect-only", *shard_suite)
    assert serial.returncode == 0, serial.stdout
    ids = [line for line in serial.stdout.splitlines() if line.startswith("test_cases.py::")]
    assert len(ids) == 12
    selections = []
    for part in range(1, 4):
        manifest = tmp_path / f"manifest-3.11-{part}/manifest.json"
        manifest.parent.mkdir()
        xml = tmp_path / f"junit-3.11-{part}/results.xml"
        result = _pytest(
            tmp_path,
            "-p",
            "support.sharding",
            "-n",
            "2",
            "--dist",
            "worksteal",
            "--shard",
            f"{part}/3",
            "--shard-manifest",
            str(manifest),
            f"--junitxml={xml}",
            *shard_suite,
        )
        assert result.returncode == 0, result.stdout
        report = json.loads(manifest.read_text())
        assert report["collected"] == ids
        selections.append(report["selected"])
    _check_partition(ids, selections)

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from update_test_durations import durations, merge

    collected, suite = merge(tmp_path, "3.11", 3)
    assert collected == ids
    assert len(suite.findall("testcase/skipped")) == 1
    assert set(durations(tmp_path, "3.11", 3)) == set(ids)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "missing shard"),
        ("collected", "inconsistent shard"),
        ("selected", "xdist collection"),
    ],
)
def test_controller_rejects_bad_worker_reports(tmp_path, shard_suite, fault, reason):
    manifest = tmp_path / "manifest.json"
    result = _pytest(
        tmp_path,
        "-p",
        "support.sharding",
        "-n",
        "2",
        "--dist",
        "worksteal",
        "--shard",
        "1/2",
        "--shard-manifest",
        str(manifest),
        *shard_suite,
        SHARD_FAULT=fault,
    )
    assert result.returncode == 1, result.stdout
    assert reason in result.stdout
    assert not manifest.exists()


def test_merge_requires_each_artifact_and_preserves_duplicate_outcomes(tmp_path):
    merge = runpy.run_path(str(ROOT / "scripts/merge_junit_and_manifests.py"))["merge"]
    # Distinct nodeids can produce the same JUnit classname and name.
    ids = ["mod.py::Test::case[a::b]", "mod/Test.py::case[a::b]"]
    for k, nodeid in enumerate(ids, 1):
        path = tmp_path / f"manifest-3.11-{k}/manifest.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"collected": ids, "selected": [nodeid]}))
        xml = tmp_path / f"junit-3.11-{k}/results.xml"
        xml.parent.mkdir()
        xml.write_text('<testsuite><testcase classname="mod.Test" name="case[a::b]"/></testsuite>')

    _, suite = merge(tmp_path, "3.11", 2)
    assert [case.attrib for case in suite] == [{"classname": "mod.Test", "name": "case[a::b]"}] * 2
    for collected, selected, reason in (
        (ids[::-1], ids[1:], "inconsistent collection"),
        (ids, ids, "JUnit count"),
        (ids, ids[:1], "overlapping"),
        (ids, ["mod.Test.py::case[a::b]"], "cover collection"),
    ):
        path.write_text(json.dumps({"collected": collected, "selected": selected}))
        with pytest.raises(ValueError, match=reason):
            merge(tmp_path, "3.11", 2)
    path.write_text(json.dumps({"collected": ids, "selected": ids[1:]}))
    original = xml.read_text()
    for wrong in (original.replace("a::b", "b::a"), original.replace("mod.Test", "other.Test")):
        xml.write_text(wrong)
        with pytest.raises(ValueError, match="3.11-2: JUnit cases"):
            merge(tmp_path, "3.11", 2)
    xml.unlink()
    with pytest.raises(FileNotFoundError, match="results.xml"):
        merge(tmp_path, "3.11", 2)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        merge(tmp_path, "3.11", 2)


def _torch_mark(node):
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(map(_torch_mark, node.elts))
    return ast.unparse(node.func if isinstance(node, ast.Call) else node) == "pytest.mark.torch"


def _torch_cases(values, *, every=False):
    """Include string cases marked by support.backends.pytest_collection_modifyitems."""
    if not isinstance(values, (ast.List, ast.Tuple)):
        return False

    def marked(case):
        if isinstance(case, ast.Call) and ast.unparse(case.func) == "pytest.param":
            if any(k.arg == "marks" and _torch_mark(k.value) for k in case.keywords):
                return True
            args = case.args
        else:
            args = case.elts if isinstance(case, ast.Tuple) else [case]
        return any(
            isinstance(arg, ast.Constant) and arg.value in {"torch", "torch32", "interop.torch"}
            for arg in args
        )

    return (all if every else any)(map(marked, values.elts))


def _torch_fixtures(tree):
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "pytest.fixture"
        if any(k.arg == "params" and _torch_cases(k.value) for k in decorator.keywords)
    }


def _imports_torch(node):
    if not isinstance(node, ast.Call) or ast.unparse(node.func).split(".")[-1] != "importorskip":
        return False
    module = (
        node.args[0]
        if node.args
        else next((kw.value for kw in node.keywords if kw.arg == "modname"), None)
    )
    return isinstance(module, ast.Constant) and module.value == "torch"


def _scope_imports_torch(node):
    """Stop at definitions so a local import cannot mark sibling tests as dependent."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    return _imports_torch(node) or any(map(_scope_imports_torch, ast.iter_child_nodes(node)))


def _unmarked_torch_tests(tree, fixtures=(), prefix="", required=False):
    if any(map(_torch_mark, getattr(tree, "decorator_list", ()))):
        return
    fixtures = set(fixtures) | _torch_fixtures(tree)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(ast.unparse(t) == "pytestmark" for t in targets) and _torch_mark(node.value):
                return
    required = required or any(map(_scope_imports_torch, tree.body))
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from _unmarked_torch_tests(node, fixtures, prefix + node.name + ".", required)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test"):
            continue
        if not required:
            if not any(map(_imports_torch, ast.walk(node))):
                continue
            if any(arg.arg in fixtures for arg in (*node.args.args, *node.args.kwonlyargs)):
                continue
        if not any(
            _torch_mark(d)
            or (
                isinstance(d, ast.Call)
                and ast.unparse(d.func) == "pytest.mark.parametrize"
                and len(d.args) >= 2
                and _torch_cases(d.args[1], every=required)
            )
            for d in node.decorator_list
        ):
            yield prefix + node.name


def test_torch_imports_are_selected_by_the_torch_job():
    root = ROOT / "tests"
    fixtures = _torch_fixtures(ast.parse((root / "support/backends.py").read_text()))
    missing = []
    for path in sorted(root.rglob("*.py")):
        source = path.read_text()
        if "importorskip" in source:
            for name in _unmarked_torch_tests(ast.parse(source), fixtures):
                missing.append(f"{path.relative_to(root)}::{name}")
    assert not missing, missing


@pytest.mark.parametrize(
    "marker",
    [
        "@pytest.mark.torch\n",
        "pytestmark = [pytest.mark.torch]\n",
        "@pytest.mark.torch\nclass TestBackend:\n    ",
        "class TestBackend:\n    pytestmark = pytest.mark.torch\n    ",
        "@pytest.mark.parametrize('n', [pytest.param(1, marks=pytest.mark.torch)])\n",
        "@pytest.mark.parametrize('backend', ['jax', 'torch'])\n",
        "@pytest.fixture(params=['jax', 'torch'])\ndef backend(request): return request.param\n",
    ],
)
def test_torch_guard_requires_a_marker_in_the_correct_scope(marker):
    test = "def test_action(backend, n): pytest.importorskip('torch')"
    source = marker + test
    assert not list(_unmarked_torch_tests(ast.parse(source)))
    assert list(_unmarked_torch_tests(ast.parse(marker.replace("torch", "jax") + test)))
    assert not list(_unmarked_torch_tests(ast.parse(test.replace("torch", "jax"))))


@pytest.mark.parametrize("argument", ["'torch'", "modname='torch'"])
def test_module_torch_dependency_applies_to_every_test(argument):
    dependency = f"torch = pytest.importorskip({argument})\n"
    cases = (
        "@pytest.mark.torch\ndef test_one(): pass\nclass TestBackend:\n    def test_two(self): pass"
    )
    source = dependency + cases
    assert list(_unmarked_torch_tests(ast.parse(source))) == ["TestBackend.test_two"]
    for healthy in (
        "pytestmark = pytest.mark.torch\n" + source,
        source.replace("class TestBackend", "@pytest.mark.torch\nclass TestBackend"),
        dependency.replace("torch'", "jax'") + cases,
    ):
        assert not list(_unmarked_torch_tests(ast.parse(healthy)))


def test_keyword_torch_import_is_local_to_its_test():
    source = "def test_one(): pytest.importorskip(modname='torch')\ndef test_two(): pass"
    assert list(_unmarked_torch_tests(ast.parse(source))) == ["test_one"]
    assert not list(_unmarked_torch_tests(ast.parse("@pytest.mark.torch\n" + source)))


def test_module_torch_import_requires_all_parameter_cases_selected():
    source = (
        "torch = pytest.importorskip('torch')\n"
        "@pytest.mark.parametrize('n', [pytest.param(1, marks=pytest.mark.torch), 2])\n"
        "def test_backend(n): pass"
    )
    assert list(_unmarked_torch_tests(ast.parse(source))) == ["test_backend"]
    marked = source.replace(", 2]", ", pytest.param(2, marks=pytest.mark.torch)]")
    assert not list(_unmarked_torch_tests(ast.parse(marked)))
