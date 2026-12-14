"""Evidence belongs to one query output and one verification route."""

import json
import os
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

script = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/verification_evidence.py")
)


@pytest.fixture(scope="module")
def rows(lean_library):
    # CI has already compared both files against a second independent run.
    if directory := os.environ.get("STRUCTAX_EVIDENCE"):
        return json.loads((Path(directory) / "verification.json").read_bytes())
    return json.loads(script["artifacts"](script["measure"]())["verification.json"])


def row(rows, case, root, route):
    (result,) = [r for r in rows if (r["case"], r["root"], r["route"]) == (case, root, route)]
    return result


def write(directory, rows):
    for name, contents in script["artifacts"](rows).items():
        (directory / name).write_bytes(contents.encode())


@pytest.mark.slow
def test_per_output_evidence(rows, tmp_path):
    script["validate"](rows)
    write(tmp_path, rows)
    script["check"](tmp_path, rows)
    assert len(rows) == 42
    for case in ("LU", "Cholesky", "Comparator LU", "Comparator Cholesky"):
        solve, logdet = (row(rows, case, i, "checked") for i in range(2))
        assert solve["executed_binding"] == logdet["executed_binding"]
        assert solve["runtime"]["status"] == [0, 0, 0]
        assert logdet["runtime"]["status"] == 0
        for i, r in enumerate((solve, logdet)):
            assert r["checker"] == "CheckedWoodburyPair" and r["accepted"]
            assert r["caller_assumptions"] and r["premises"]
            exported = row(rows, case, i, "lean.prove")
            assert exported["executed_binding"] is None and exported["runtime"] is None
            if exported["accepted"]:
                assert exported["declaration"] and exported["generated"]
            else:
                assert exported["reason"] and not exported["generated"]
            selected = row(rows, case, i, "lean.plan")
            if not selected["accepted"]:
                assert selected["reason"].startswith("Unsupported")
    assert row(rows, "pivoted", 0, "checked")["runtime"]["status"] == [0, 2, 0]
    for i in (0, 1):
        selector = row(rows, "diagonal", i, "lean.plan")
        assert selector["attempts"][-1] == "accepted"
        assert selector["runtime"]["bounds"]
        assert row(rows, "diagonal", i, "checked")["runtime"]["bounds"]
        assert row(rows, "diagonal", i, "lean.prove")["accepted"]


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "reuse",
        "swap",
        "aggregate",
        "binding",
        "column",
        "bound",
        "assumption",
        "markdown",
    ],
)
@pytest.mark.slow
def test_refuse_altered_evidence(rows, tmp_path, mutation):
    changed = deepcopy(rows)
    dedicated = row(changed, "LU", 0, "checked")
    generic = row(changed, "LU", 0, "lean.prove")
    if mutation == "missing":
        changed.remove(generic)
    elif mutation == "duplicate":
        changed.append(generic)
    elif mutation == "reuse":
        generic.update(dedicated, route="lean.prove", checker="lean.prove")
    elif mutation == "swap":
        a = row(changed, "diagonal", 0, "checked")
        b = row(changed, "diagonal", 0, "lean.plan")
        a["route"], b["route"] = b["route"], a["route"]
    elif mutation == "aggregate":
        generic["certified_roots"] = 2
    elif mutation == "binding":
        dedicated["executed_binding"] = row(changed, "Cholesky", 0, "checked")["executed_binding"]
    elif mutation == "column":
        row(changed, "pivoted", 0, "checked")["runtime"]["status"][1] = 0
    elif mutation == "bound":
        row(changed, "diagonal", 1, "checked")["runtime"]["bounds"][0]["error"] = "0"
    elif mutation == "assumption":
        dedicated["caller_assumptions"] = []
    if mutation in {"missing", "duplicate", "reuse", "swap"}:
        with pytest.raises(ValueError):
            script["validate"](changed)
    # Even coordinated edits of both representations must fail.
    write(tmp_path, changed)
    if mutation == "markdown":
        (tmp_path / "verification.md").write_text("All certified")
    with pytest.raises(ValueError, match="differs from fresh"):
        script["check"](tmp_path, rows)


@pytest.mark.slow
def test_require_measured_baseline(rows):
    def refuse(case, root, route, message, **changes):
        changed = deepcopy(rows)
        row(changed, case, root, route).update(changes)
        with pytest.raises(ValueError, match=message):
            script["validate"](changed)

    refuse("LU", 1, "checked", "Lost ca243bb", accepted=False, generated=False, reason="gap")
    refuse("diagonal", 0, "lean.plan", "Inconsistent proof", generated=False)
    refuse("diagonal", 1, "checked", "Missing bound", runtime={"status": 0})
    refuse("Cholesky", 0, "checked", "Unexpected runtime failure", runtime={"status": [0, 2, 0]})
    refuse("update", 0, "checked", "Unexpected standalone", runtime={"status": [0, 3, 0]})
    refuse("actions", 0, "lean.prove", "Wrong execution route", executed_binding="copied")
    # A timeout or checker error must never be counted as unsupported.
    changed = deepcopy(rows)
    row(changed, "LU", 1, "lean.plan").update(
        accepted=False, generated=False, checker="lean.plan", reason="timeout"
    )
    with pytest.raises(ValueError, match="Unexpected selection failure"):
        script["validate"](changed)
