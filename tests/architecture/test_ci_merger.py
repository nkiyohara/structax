"""The architecture job merges a complete partition with the base script."""

import json
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MERGER = "scripts/merge_junit_and_manifests.py"


def test_merger_requires_maintainer_review():
    protected = runpy.run_path(str(ROOT / "scripts/check_architecture.py"))["protected"]
    assert not protected(MERGER + ".bak")
    assert protected(MERGER)


def test_architecture_merges_on_base_then_checks_both_case_lists():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    jobs = dict(re.findall(r"^  ([\w-]+):\n((?:^    .*\n|^\n)*)", workflow, re.M))
    job = jobs["architecture"]
    assert "ref: ${{ needs.contracts.outputs.base }}" in job
    assert "path: candidate" in job
    commands = [
        line.strip()
        for line in job.splitlines()
        if "merge_junit_and_manifests.py" in line or "check_test_results.py rules" in line
    ]
    assert commands == [
        f'python3 -I {MERGER} reports "$version" "$total" "$xml"',
        'python3 -I scripts/check_test_results.py rules "$xml"',
        'python3 -I candidate/scripts/check_test_results.py rules "$xml"',
    ]


def test_merge_requires_unique_nodeids_and_complete_selection(tmp_path: Path):
    merge = runpy.run_path(str(ROOT / MERGER))["merge"]
    manifest = tmp_path / "manifest-3.13-1/manifest.json"
    xml = tmp_path / "junit-3.13-1/results.xml"
    manifest.parent.mkdir()
    xml.parent.mkdir()
    ids = ["mod.py::test_a", "mod.py::test_b"]
    case = '<testcase classname="mod" name="test_a"/>'
    xml.write_text(f"<testsuite>{case}</testsuite>")

    manifest.write_text(json.dumps({"collected": ids, "selected": ids[:1]}))
    with pytest.raises(ValueError, match="cover collection exactly"):
        merge(tmp_path, "3.13", 1)
    manifest.write_text(json.dumps({"collected": ids, "selected": ids[0]}))
    with pytest.raises(ValueError, match="empty shard or JUnit count"):
        merge(tmp_path, "3.13", 1)

    manifest.write_text(json.dumps({"collected": ids, "selected": ids}))
    xml.write_text(f"<testsuite>{case}{case.replace('test_a', 'test_b')}</testsuite>")
    collected, suite = merge(tmp_path, "3.13", 1)
    assert collected == ids
    assert [item.get("name") for item in suite] == ["test_a", "test_b"]

    # A repeated selection must fail even if the collection and JUnit agree with it.
    repeated = ids[:1] * 2
    manifest.write_text(json.dumps({"collected": repeated, "selected": repeated}))
    xml.write_text(f"<testsuite>{case}{case}</testsuite>")
    with pytest.raises(ValueError, match="duplicate selection"):
        merge(tmp_path, "3.13", 1)
