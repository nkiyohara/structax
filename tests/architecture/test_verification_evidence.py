"""Evidence belongs to one query output and one verification route."""

import json
import os
import runpy
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

import structax as stx
from structax.interop import lean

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
    assert len(rows) == 72
    check_active_solve_evidence(rows)
    for case, work, citation in (
        ("pencil action", (0, 0), "Action"),
        ("pencil solve", (2, 4), "Solve"),
        ("equal pencil solve", (1, 3), "Solve"),
    ):
        pencil = row(rows, case, 0, "checked")
        assert pencil["checker"] == f"CheckedKronecker{citation}" and pencil["accepted"]
        assert pencil["runtime"]["status"] == [0, 0]
        assert pencil["citation"] == [f"Structax.IR.KroneckerPencil.{citation}.sound"]
        size = pencil["certificate"]
        assert (size["factorizations"], size["substitutions"]) == work
        # A product assumes nothing of a kernel. Both leave the array casts trusted.
        assert bool(pencil["gaps"]["numerical_witnesses"]) == (citation == "Solve")
        assert any("index casts" in item for item in pencil["gaps"]["trusted_lowering"])
        # This route asks for a bound, which no exact contract supplies.
        refused = row(rows, case, 0, "lean.plan")
        assert not refused["accepted"] and "no error bound" in refused["gaps"]["open"]
    for route in ("checked", "lean.plan"):
        contraction, solve = (row(rows, "mixed", i, route) for i in range(2))
        assert contraction["executed_binding"] == solve["executed_binding"]
        for r in (contraction, solve):
            assert r["accepted"] and r["runtime"]["status"] == [0, 0]
            assert len(r["runtime"]["bounds"]) == 2
            # Agreement and the error of returned numbers stay separate claims.
            assert r["gaps"]["exact_arithmetic"] == ["Structax.IR.MixedTensorPlan.Plan.sound"]
        assert contraction["premises"] == contraction["gaps"]["error_transfer"] == []
        assert solve["gaps"]["error_transfer"] == ["Structax.IR.MixedTensorPlan.Query.transfer"]
        assert len(solve["premises"]) == 3
        assert solve["gaps"]["numerical_witnesses"] == solve["premises"]
    contraction, solve = (row(rows, "mixed", i, "checked") for i in range(2))
    assert contraction["checker"] == solve["checker"] == "CheckedMixedPlan"
    first, second = contraction["certificate"], solve["certificate"]
    for size in (first, second):
        assert (size["factorizations"], size["substitutions"]) == (1, 1)
        # The value, its finite test and one region for each block.
        assert size["shared_uses"] == 4
        # The 120 entries of the Kronecker product are never stored.
        assert size["largest_array"] < 120 and size["rational_entries"] > 0
    assert first["shared_instructions"] == second["shared_instructions"] > 0
    assert first["output_instructions"] < second["output_instructions"]
    exported = [row(rows, "mixed", i, "lean.prove") for i in range(2)]
    assert all(r["executed_binding"] is None and r["reason"] for r in exported)
    block = row(rows, "block", 0, "checked")
    assert block["checker"] == "CheckedBlockSolve" and block["accepted"]
    assert block["runtime"]["status"] == [0, 0, 0]
    assert block["citation"] == ["Structax.IR.Block.Lower.sound"]
    assert block["certificate"]["factorizations"] == 2
    assert block["certificate"]["substitutions"] == 5
    assert block["gaps"]["numerical_witnesses"] == block["premises"]
    assert any("lowering" in item for item in block["gaps"]["trusted_lowering"])
    # Neither generic route covers the block solve yet. Each publishes its own gap.
    selected = row(rows, "block", 0, "lean.plan")
    assert not selected["accepted"] and not selected["generated"]
    assert selected["gaps"]["open"] == (
        "Unsupported (whole request): Output 0 has no checked diagonal solve contract. "
        "Expected a plain NumPy diagonal solve"
    )
    exported = row(rows, "block", 0, "lean.prove")
    assert not exported["accepted"] and exported["declaration"] is None
    assert exported["gaps"]["open"] == (
        "no exact matrix semantics for Inverse. no exact semantics for multi-output kernel lu"
    )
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
        with pytest.raises(ValueError, match="certified_roots"):
            script["validate"](changed)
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
    block = row(rows, "block", 0, "checked")
    hidden = dict(block["gaps"], numerical_witnesses=[])
    refuse("block", 0, "checked", "Inconsistent gaps", gaps=hidden)
    shared = deepcopy(block["certificate"])
    shared["substitutions"] = 10
    refuse("block", 0, "checked", "share two factorizations", certificate=shared)
    for changes, message in (
        ({"factorizations": 1}, "Wrong factorizations of the pencil"),
        ({"largest_array": 36}, "Formed the Kronecker pencil"),
    ):
        formed = dict(row(rows, "pencil solve", 0, "checked")["certificate"], **changes)
        refuse("pencil solve", 0, "checked", message, certificate=formed)
    size = row(rows, "mixed", 1, "checked")["certificate"]
    for changes, message in (
        ({"factorizations": 2}, "Wrong factorizations of the mixed plan"),
        ({"shared_uses": 3}, "Wrong uses of the shared contraction"),
        ({"rational_entries": 0}, "Wrong uses of the shared contraction"),
        ({"largest_array": 120}, "Formed the Kronecker product"),
    ):
        refuse("mixed", 1, "checked", message, certificate=dict(size, **changes))
    # Evidence for the contraction never stands for the solve of it.
    contraction = row(rows, "mixed", 0, "checked")
    solve = row(rows, "mixed", 1, "checked")
    refuse("mixed", 1, "checked", "Wrong citation", citation=contraction["citation"])
    refuse("mixed", 1, "checked", "Wrong fields for SolveErrors", runtime=contraction["runtime"])
    refuse("mixed", 0, "checked", "Wrong fields for Enclosure", runtime=solve["runtime"])
    refuse("mixed", 1, "lean.plan", "Missing bound", runtime={"status": [0, 0]})
    diagnostic = deepcopy(contraction["runtime"])
    diagnostic["bounds"][0]["tcb_tier"] = "Diagnostic"
    refuse("mixed", 0, "checked", "diagnostic number", runtime=diagnostic)
    crossed = deepcopy(solve["runtime"])
    forward = crossed["bounds"][0]["forward"]
    forward["lower"], forward["upper"] = "1", "1/2"
    refuse("mixed", 1, "checked", "ordered, nonnegative", runtime=crossed)
    # A timeout or checker error must never be counted as unsupported.
    changed = deepcopy(rows)
    row(changed, "LU", 1, "lean.plan").update(
        accepted=False, generated=False, checker="lean.plan", reason="timeout"
    )
    with pytest.raises(ValueError, match="Unexpected selection failure"):
        script["validate"](changed)


def test_export_requires_one_declaration_per_root(monkeypatch):
    with stx.use_backend("numpy"):
        plan = stx.plan(next(script["cases"]()).query)
    proof = lean.prove(plan)
    first, second = proof.certificates
    before, marker, _ = proof.source.partition(f"theorem {second.declaration} :")
    assert marker
    # Leave a valid Lean file with only the first theorem and claim it twice.
    reused = replace(second, declaration=first.declaration)
    bad = replace(proof, source=before + "end\nend\n", certificates=(first, reused))
    monkeypatch.setattr(lean, "prove", lambda plan: bad)
    with pytest.raises(ValueError, match="Invalid root declaration"):
        list(script["export"](plan, 2))
    for certificates in (
        (first, second, first),
        (replace(first, declaration=second.declaration), reused),
    ):
        with pytest.raises(ValueError, match="Invalid root declaration"):
            script["compile_export"](replace(proof, certificates=certificates))


@pytest.mark.slow
def test_export_requires_theorem(lean_library):
    with stx.use_backend("numpy"):
        proof = lean.prove(stx.plan(next(script["cases"]()).query))
    # A proposition with the right name can compile without proving anything.
    source = "import Structax\ndef plan_certificate_0 : Prop := True\n"
    bad = replace(proof, source=source, certificates=proof.certificates[:1])
    with pytest.raises(ValueError, match="expected theorem plan_certificate_0"):
        script["compile_export"](bad)


def test_reversed_query_order(monkeypatch):
    with stx.use_backend("numpy"):
        cases = list(script["cases"]())
    diagonal = cases[0]
    cases[0] = replace(diagonal, query=diagonal.query[::-1])
    monkeypatch.setitem(script["measure"].__globals__, "cases", lambda: iter(cases))
    with pytest.raises(ValueError, match="Wrong query order or type for diagonal"):
        script["measure"]()
    with pytest.raises(ValueError, match="Wrong query order or type for diagonal"):
        script["validate"]([])
    # The two dense actions have the same outer query type.
    actions = cases[1]
    with pytest.raises(ValueError, match="Wrong query order or type for actions"):
        _ = replace(actions, query=actions.query[::-1]).outputs
    with pytest.raises(ValueError, match="Unexpected evidence query"):
        _ = replace(diagonal, query=stx.diagonal(diagonal.query[0].operator)).outputs


@pytest.mark.slow
def test_validate_root_metadata(rows):
    def refuse(message, route, **changes):
        changed = deepcopy(rows)
        row(changed, "diagonal", 1, route).update(changes)
        with pytest.raises(ValueError, match=message):
            script["validate"](changed)

    solve = row(rows, "diagonal", 0, "lean.prove")
    refuse("Wrong root declaration", "lean.prove", declaration=solve["declaration"])
    refuse("Wrong bound obligation", "lean.prove", bound_export=solve["bound_export"])
    refuse("Wrong request", "lean.prove", request=solve["request"][::-1])
    checked = row(rows, "diagonal", 0, "checked")
    refuse("Wrong citation", "checked", citation=checked["citation"])
    refuse("Wrong fields for ProductBound", "checked", runtime=checked["runtime"])
    runtime = row(rows, "diagonal", 1, "checked")["runtime"]
    refuse("runtime fields", "checked", runtime=dict(runtime, score=4))
    refuse("evidence fields", "checked", attempts=["accepted"])
    refuse("evidence fields", "lean.plan", certified_roots=2)


@pytest.mark.slow
def test_diagonal_evidence_is_scoped_to_its_root(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        case = next(script["cases"]())
        selected = lean.plan(case.query, lean_root=script["LEAN"])
        run = selected.run(case.query)
        with monkeypatch.context() as patch:
            # Keep the solve citation in the file, but only under Output1.
            swapped = selected.source.replace("bounds_of_solve", "bounds_of_product").replace(
                "namespace Output1", "namespace Output1\n-- bounds_of_solve checked"
            )
            patch.setattr(lean.VerifiedPlan, "source", swapped)
            with pytest.raises(ValueError, match="Missing citation"):
                list(script["execute"](selected, case))
        wrong = replace(run, bounds=run.bounds[::-1])
        monkeypatch.setattr(lean.VerifiedPlan, "run", lambda self, query: wrong)
        with pytest.raises(ValueError, match="Wrong bound type"):
            list(script["execute"](selected, case))


@pytest.mark.slow
def test_guarantee_axes(rows):
    offline = row(rows, "diagonal", 0, "lean.prove")
    assert offline["exact_accepted"] and offline["bound_available"]
    assert not offline["execution_bound"] and not offline["bound_established"]
    assert offline["requested_guarantee"] is None
    for route in ("checked", "lean.plan"):
        solve = row(rows, "diagonal", 0, route)
        assert solve["requested_guarantee"] == "bound"
        assert solve["bound_established"] and solve["execution_bound"]
        assert solve["tcb_tier"] == "IndependentlyChecked"
        assert solve["bound_direction"] == "upper"
    swapped = deepcopy(rows)
    row(swapped, "diagonal", 0, "checked")["runtime"]["bounds"].reverse()
    with pytest.raises(ValueError, match="Wrong bound column"):
        script["validate"](swapped)
    for heuristic in ("solve_tolerance(n, dtype)", "c * n * eps"):
        changed = deepcopy(rows)
        bound = row(changed, "diagonal", 0, "checked")["runtime"]["bounds"][0]
        bound["forward_squared"] = heuristic
        with pytest.raises(ValueError, match="Fraction"):
            script["validate"](changed)
    action = row(rows, "actions", 0, "checked")
    assert action["requested_guarantee"] == "exact"
    assert action["exact_accepted"] and not action["bound_available"]
    for field, value in {
        "requested_guarantee": "exact",
        "bound_established": False,
        "bound_available": False,
        "execution_bound": False,
        "exact_accepted": False,
        "assumptions": ["unchecked"],
        "tcb_tier": "KernelReplayed",
        "fp_profile": "IEEE proof",
        "bound_direction": "lower",
        "exactness": "solve_tolerance",
        "probability": 0.99,
    }.items():
        changed = deepcopy(rows)
        row(changed, "diagonal", 0, "checked")[field] = value
        with pytest.raises(ValueError, match=field):
            script["validate"](changed)


def test_guarantee_reporting(monkeypatch):
    from structax.interop.lean import _checked

    # Exercise all renderers without compiling the benchmark a second time.
    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    with stx.use_backend("numpy"):
        diagonal, actions, update, pair, *_ = script["cases"]()
        plan = stx.plan(diagonal.query)
        selected = lean.plan(diagonal.query, outputs=[1], lean_root=script["LEAN"])
        single = lean.check(stx.plan(diagonal.query[0]), lean_root=script["LEAN"])
        checked = lean.check(plan, lean_root=script["LEAN"])
        for obj, roots, guarantee in [
            (selected, [1], lean.Guarantee.BOUND),
            (single, [0], lean.Guarantee.BOUND),
            (checked, [0, 1], lean.Guarantee.BOUND),
            *(
                (
                    lean.check(
                        stx.plan(c.query, limits=c.limits),
                        lean_root=script["LEAN"],
                        require="exact",
                    ),
                    list(range(len(c.outputs))),
                    lean.Guarantee.EXACT,
                )
                for c in (actions, update, pair)
            ),
        ]:
            assert obj.guarantees == (guarantee,) * len(roots)
            for report in (repr(obj), obj.explain()):
                assert "Output | Guarantee | Assumptions | Trust" in report
                for root in roots:
                    assert f"{root} | {guarantee} | " in report
                disclaimer = (
                    "Not covered: floating-point rounding inside the computation; derivatives"
                )
                assert disclaimer in report
        monkeypatch.setattr(type(checked), "guarantees", (lean.Guarantee.EXACT,) * 2)
        with pytest.raises(ValueError, match="Guarantee mismatch"):
            list(script["execute"](checked, diagonal))


def check_active_solve_evidence(rows):
    from structax.interop.lean import _dispatch

    checked = {r["checker"] for r in rows if r["route"] == "checked"}
    assert checked == {
        "CheckedPlan" if cls.__name__ == "_CheckedProgram" else cls.__name__
        for cls in _dispatch._CHECKERS
    }
    for case, checker, transfer in (
        ("Gram", "CheckedGramSolve", "WoodburyCertificate.of_query"),
        ("dense definite", "CheckedDefiniteSolve", "ShiftedCholesky.dense_certifies"),
        ("banded definite", "CheckedDefiniteSolve", "ShiftedCholesky.certifies"),
    ):
        checked = row(rows, case, 0, "checked")
        assert checked["checker"] == checker
        size = checked["certificate"]
        assert (size["factorizations"], size["substitutions"]) == (1, 1)
        assert size["rational_entries"] == (16 if case == "Gram" else 12)
        for route in ("checked", "lean.plan"):
            solve = row(rows, case, 0, route)
            assert solve["requested_guarantee"] == "bound"
            assert solve["accepted"] and solve["bound_established"]
            assert solve["exact_accepted"] == (case == "Gram")
            agreement = ["Structax.IR.Woodbury.sound"] if case == "Gram" else []
            assert solve["gaps"]["exact_arithmetic"] == agreement
            assert solve["gaps"]["error_transfer"] == ["Structax.ErrorBounds." + transfer]
            assert solve["bound_direction"] == "both"
            assert solve["runtime"]["status"] == [0, 0]
            assert [b["column"] for b in solve["runtime"]["bounds"]] == [0, 1]
    assert row(rows, "large definite", 0, "checked")["checker"] == "LargeDefiniteSolve"
    for route in ("checked", "lean.plan"):
        refused = row(rows, "large definite", 0, route)
        assert "beyond the exact checks" in refused["reason"]
        assert refused["tcb_tier"] == "Diagnostic"
        assert not refused["accepted"] and not refused["bound_available"]
        assert refused["runtime"] is None and refused["executed_binding"] is None


def test_active_checker_measurement_without_lean(monkeypatch, tmp_path):
    from structax.interop.lean import _checked

    # Stand in for Lean only. Exercise real dispatch, selection, execution and serialization.
    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    monkeypatch.setattr(
        lean.Proof,
        "check",
        lambda self, root: {c.root: c.declaration for c in self.coverage.end_to_end},
    )
    for args in ([], ["--check"]):
        monkeypatch.setattr(sys, "argv", [script["__file__"], str(tmp_path), *args])
        runpy.run_path(script["__file__"], run_name="__main__")
    rows = json.loads((tmp_path / "verification.json").read_text())
    script["validate"](rows)
    check_active_solve_evidence(rows)
    banded = row(rows, "banded definite", 0, "checked")["certificate"]
    for case, field, value, reason in (
        ("Gram", "checker", "CheckedWoodburySolve", "Wrong checker"),
        ("banded definite", "certificate", dict(banded, factorizations=0), "one factor"),
        ("banded definite", "certificate", dict(banded, rational_entries=1), "every solution"),
        ("dense definite", "exact_accepted", True, "Inconsistent exact_accepted"),
        (
            "banded definite",
            "citation",
            row(rows, "dense definite", 0, "checked")["citation"],
            "Wrong citation",
        ),
        (
            "large definite",
            "reason",
            "Unsupported (whole request): unrelated",
            "diagnostic refusal",
        ),
        ("large definite", "accepted", True, "diagnostic refusal"),
    ):
        changed = deepcopy(rows)
        row(changed, case, 0, "checked")[field] = value
        with pytest.raises(ValueError, match=reason):
            script["validate"](changed)


@pytest.mark.slow
def test_execution_evidence_per_output(rows, tmp_path):
    script["validate"](rows)
    write(tmp_path, rows)
    script["check"](tmp_path, rows)
    for route in ("checked", "lean.plan"):
        assert sum(r["route"] == route for r in rows) == 24
    check_active_solve_evidence(rows)
    for case, work, citation in (
        ("pencil action", (0, 0), "Action"),
        ("pencil solve", (2, 4), "Solve"),
        ("equal pencil solve", (1, 3), "Solve"),
    ):
        pencil = row(rows, case, 0, "checked")
        assert pencil["checker"] == f"CheckedKronecker{citation}" and pencil["accepted"]
        assert pencil["runtime"]["status"] == [0, 0]
        assert pencil["citation"] == [f"Structax.IR.KroneckerPencil.{citation}.sound"]
        size = pencil["certificate"]
        assert (size["factorizations"], size["substitutions"]) == work
        # A product assumes nothing of a kernel. Both leave the array casts trusted.
        assert bool(pencil["gaps"]["numerical_witnesses"]) == (citation == "Solve")
        assert any("index casts" in item for item in pencil["gaps"]["trusted_lowering"])
        # This route asks for a bound, which no exact contract supplies.
        refused = row(rows, case, 0, "lean.plan")
        assert not refused["accepted"] and "no error bound" in refused["gaps"]["open"]
    for route in ("checked", "lean.plan"):
        contraction, solve = (row(rows, "mixed", i, route) for i in range(2))
        assert contraction["executed_binding"] == solve["executed_binding"]
        for r in (contraction, solve):
            assert r["accepted"] and r["runtime"]["status"] == [0, 0]
            assert len(r["runtime"]["bounds"]) == 2
            # Agreement and the error of returned numbers stay separate claims.
            assert r["gaps"]["exact_arithmetic"] == ["Structax.IR.MixedTensorPlan.Plan.sound"]
        assert contraction["premises"] == contraction["gaps"]["error_transfer"] == []
        assert solve["gaps"]["error_transfer"] == ["Structax.IR.MixedTensorPlan.Query.transfer"]
        assert len(solve["premises"]) == 3
        assert solve["gaps"]["numerical_witnesses"] == solve["premises"]
    contraction, solve = (row(rows, "mixed", i, "checked") for i in range(2))
    assert contraction["checker"] == solve["checker"] == "CheckedMixedPlan"
    first, second = contraction["certificate"], solve["certificate"]
    for size in (first, second):
        assert (size["factorizations"], size["substitutions"]) == (1, 1)
        # The value, its finite test and one region for each block.
        assert size["shared_uses"] == 4
        # The 120 entries of the Kronecker product are never stored.
        assert size["largest_array"] < 120 and size["rational_entries"] > 0
    assert first["shared_instructions"] == second["shared_instructions"] > 0
    assert first["output_instructions"] < second["output_instructions"]
    block = row(rows, "block", 0, "checked")
    assert block["checker"] == "CheckedBlockSolve" and block["accepted"]
    assert block["runtime"]["status"] == [0, 0, 0]
    assert block["citation"] == ["Structax.IR.Block.Lower.sound"]
    assert block["certificate"]["factorizations"] == 2
    assert block["certificate"]["substitutions"] == 5
    assert block["gaps"]["numerical_witnesses"] == block["premises"]
    assert any("lowering" in item for item in block["gaps"]["trusted_lowering"])
    # The selector reports why it cannot cover this block solve.
    selected = row(rows, "block", 0, "lean.plan")
    assert not selected["accepted"] and not selected["generated"]
    assert selected["gaps"]["open"] == (
        "Unsupported (whole request): Output 0 has no checked diagonal solve contract. "
        "Expected a plain NumPy diagonal solve"
    )
    for case in ("LU", "Cholesky", "Comparator LU", "Comparator Cholesky"):
        solve, logdet = (row(rows, case, i, "checked") for i in range(2))
        assert solve["executed_binding"] == logdet["executed_binding"]
        assert solve["runtime"]["status"] == [0, 0, 0]
        assert logdet["runtime"]["status"] == 0
        for i, r in enumerate((solve, logdet)):
            assert r["checker"] == "CheckedWoodburyPair" and r["accepted"]
            assert r["caller_assumptions"] and r["premises"]
            selected = row(rows, case, i, "lean.plan")
            if not selected["accepted"]:
                assert selected["reason"].startswith("Unsupported")
    assert row(rows, "pivoted", 0, "checked")["runtime"]["status"] == [0, 2, 0]
    for i in (0, 1):
        selector = row(rows, "diagonal", i, "lean.plan")
        assert selector["attempts"][-1] == "accepted"
        assert selector["runtime"]["bounds"]
        assert row(rows, "diagonal", i, "checked")["runtime"]["bounds"]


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
def test_refuse_altered_execution_evidence(rows, tmp_path, mutation):
    changed = deepcopy(rows)
    dedicated = row(changed, "LU", 0, "checked")
    selected = row(changed, "LU", 0, "lean.plan")
    if mutation == "missing":
        changed.remove(selected)
    elif mutation == "duplicate":
        changed.append(selected)
    elif mutation == "reuse":
        selected.update(dedicated, route="lean.plan", checker="VerifiedPlan")
    elif mutation == "swap":
        a = row(changed, "diagonal", 0, "checked")
        b = row(changed, "diagonal", 0, "lean.plan")
        a["route"], b["route"] = b["route"], a["route"]
    elif mutation == "aggregate":
        selected["certified_roots"] = 2
        with pytest.raises(ValueError, match="certified_roots"):
            script["validate"](changed)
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
def test_require_measured_execution_baseline(rows):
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
    refuse("actions", 0, "lean.plan", "Wrong execution route", executed_binding="copied")
    block = row(rows, "block", 0, "checked")
    hidden = dict(block["gaps"], numerical_witnesses=[])
    refuse("block", 0, "checked", "Inconsistent gaps", gaps=hidden)
    shared = deepcopy(block["certificate"])
    shared["substitutions"] = 10
    refuse("block", 0, "checked", "share two factorizations", certificate=shared)
    for changes, message in (
        ({"factorizations": 1}, "Wrong factorizations of the pencil"),
        ({"largest_array": 36}, "Formed the Kronecker pencil"),
    ):
        formed = dict(row(rows, "pencil solve", 0, "checked")["certificate"], **changes)
        refuse("pencil solve", 0, "checked", message, certificate=formed)
    size = row(rows, "mixed", 1, "checked")["certificate"]
    for changes, message in (
        ({"factorizations": 2}, "Wrong factorizations of the mixed plan"),
        ({"shared_uses": 3}, "Wrong uses of the shared contraction"),
        ({"rational_entries": 0}, "Wrong uses of the shared contraction"),
        ({"largest_array": 120}, "Formed the Kronecker product"),
    ):
        refuse("mixed", 1, "checked", message, certificate=dict(size, **changes))
    # Evidence for the contraction never stands for the solve of it.
    contraction = row(rows, "mixed", 0, "checked")
    solve = row(rows, "mixed", 1, "checked")
    refuse("mixed", 1, "checked", "Wrong citation", citation=contraction["citation"])
    refuse("mixed", 1, "checked", "Wrong fields for SolveErrors", runtime=contraction["runtime"])
    refuse("mixed", 0, "checked", "Wrong fields for Enclosure", runtime=solve["runtime"])
    refuse("mixed", 1, "lean.plan", "Missing bound", runtime={"status": [0, 0]})
    diagnostic = deepcopy(contraction["runtime"])
    diagnostic["bounds"][0]["tcb_tier"] = "Diagnostic"
    refuse("mixed", 0, "checked", "diagnostic number", runtime=diagnostic)
    crossed = deepcopy(solve["runtime"])
    forward = crossed["bounds"][0]["forward"]
    forward["lower"], forward["upper"] = "1", "1/2"
    refuse("mixed", 1, "checked", "ordered, nonnegative", runtime=crossed)
    # A timeout or checker error must never be counted as unsupported.
    changed = deepcopy(rows)
    row(changed, "LU", 1, "lean.plan").update(
        accepted=False, generated=False, checker="lean.plan", reason="timeout"
    )
    with pytest.raises(ValueError, match="Unexpected selection failure"):
        script["validate"](changed)


@pytest.mark.slow
def test_validate_execution_root_metadata(rows):
    def refuse(message, route, **changes):
        changed = deepcopy(rows)
        row(changed, "diagonal", 1, route).update(changes)
        with pytest.raises(ValueError, match=message):
            script["validate"](changed)

    product = row(rows, "diagonal", 1, "checked")
    refuse("Wrong request", "checked", request=product["request"][::-1])
    checked = row(rows, "diagonal", 0, "checked")
    refuse("Wrong citation", "checked", citation=checked["citation"])
    refuse("Wrong fields for ProductBound", "checked", runtime=checked["runtime"])
    runtime = row(rows, "diagonal", 1, "checked")["runtime"]
    refuse("runtime fields", "checked", runtime=dict(runtime, score=4))
    refuse("evidence fields", "checked", attempts=["accepted"])
    refuse("evidence fields", "lean.plan", certified_roots=2)


@pytest.mark.slow
def test_execution_guarantee_axes(rows):
    for route in ("checked", "lean.plan"):
        solve = row(rows, "diagonal", 0, route)
        assert solve["requested_guarantee"] == "bound"
        assert solve["bound_established"] and solve["execution_bound"]
        assert solve["tcb_tier"] == "IndependentlyChecked"
        assert solve["bound_direction"] == "upper"
    swapped = deepcopy(rows)
    row(swapped, "diagonal", 0, "checked")["runtime"]["bounds"].reverse()
    with pytest.raises(ValueError, match="Wrong bound column"):
        script["validate"](swapped)
    for heuristic in ("solve_tolerance(n, dtype)", "c * n * eps"):
        changed = deepcopy(rows)
        bound = row(changed, "diagonal", 0, "checked")["runtime"]["bounds"][0]
        bound["forward_squared"] = heuristic
        with pytest.raises(ValueError, match="Fraction"):
            script["validate"](changed)
    action = row(rows, "actions", 0, "checked")
    assert action["requested_guarantee"] == "exact"
    assert action["exact_accepted"] and not action["bound_available"]
    for field, value in {
        "requested_guarantee": "exact",
        "bound_established": False,
        "bound_available": False,
        "execution_bound": False,
        "exact_accepted": False,
        "assumptions": ["unchecked"],
        "tcb_tier": "KernelReplayed",
        "fp_profile": "IEEE proof",
        "bound_direction": "lower",
        "exactness": "solve_tolerance",
        "probability": 0.99,
    }.items():
        changed = deepcopy(rows)
        row(changed, "diagonal", 0, "checked")[field] = value
        with pytest.raises(ValueError, match=field):
            script["validate"](changed)
