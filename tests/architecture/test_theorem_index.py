"""Distribution evidence and independent discovery in a custom Lean checkout."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.interop import lean
from structax.interop.lean._index import _read_index

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "src/structax/interop/lean/theorem_index.json"


def test_packaged_inventory_matches_sources_and_revision():
    script = runpy.run_path(str(ROOT / "scripts/theorem_index.py"))
    document = json.loads(INDEX.read_bytes())
    assert lean.theorems() == lean.theorems(lean_root=ROOT / "lean")
    assert {**document, **script["provenance"](ROOT / "lean")} == document


def test_source_index_reads_namespace_name_on_the_next_line(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        "namespace\n  Structax\ntheorem visible : True := trivial\nend Structax\n",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.visible"}


def test_source_index_reads_end_name_on_the_next_line(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        """namespace Structax
namespace Inner
theorem inside : True := trivial
end
  Inner
theorem afterInner : True := trivial
end Structax
""",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.Inner.inside", "Structax.afterInner"}


def test_source_index_preserves_declarations_after_anonymous_end(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        """namespace Structax
section
end
theorem visible : True := trivial
section
end
private
theorem hidden : True := trivial
section
end
@[simp] theorem attributed : True := trivial
end Structax
""",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.visible", "Structax.attributed"}


def test_source_index_reads_explicit_public_theorems_in_a_module(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        """module
namespace Structax
public theorem plain : True := trivial
@[simp] public theorem visible : True := trivial
private theorem hidden : True := trivial
end Structax
""",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.plain", "Structax.visible"}


def test_source_index_recognizes_only_public_theorems_with_attributes(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        """namespace Structax
@[simp] theorem visible : True := trivial
  @[simp, grind] @[aesop safe] protected theorem multiple : True := trivial
@[simp] noncomputable theorem computed : True := trivial
lemma helper : True := trivial
@[simp] lemma simplified : True := trivial
private theorem hidden : True := trivial
private @[simp] theorem hiddenBefore : True := trivial
@[simp] private theorem hiddenAfter : True := trivial
-- @[simp] theorem lineComment : True := trivial
@[simp -- ] theorem insideAttributeComment : True := trivial
] lemma anotherHelper : True := trivial
/- /- nested -/
@[simp] theorem blockComment : True := trivial
-/
end Structax
""",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {
        "Structax.visible",
        "Structax.multiple",
        "Structax.computed",
    }


@pytest.mark.parametrize(
    "prefix",
    [
        "@[simp]\n",
        "@[\n  simp, -- ]\n  grind\n] ",
        "@[simp] /- outer /- nested -/ comment -/ ",
        "@[simp] -- private\nprotected\n",
        r'@[deprecated "use \"]\" instead" (since := "2026-01-01")] ',
    ],
)
def test_source_index_reads_complete_attribute_headers(tmp_path, prefix):
    (tmp_path / "Structax.lean").write_text(
        f"section\nend\n{prefix}theorem Structax.visible : True := trivial\n", encoding="utf-8"
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.visible"}


def test_source_index_keeps_private_across_lines_only_for_its_declaration(tmp_path):
    (tmp_path / "Structax.lean").write_text(
        """namespace Structax
private
theorem hidden : True := trivial
private
@[simp]
theorem hiddenWithAttribute : True := trivial
@[simp] private -- still private
/- /- nested -/ -/ protected
noncomputable
theorem hiddenWithModifiers : True := trivial
private
lemma helper : True := trivial
def text := "a string
@[simp] theorem fake : True := trivial
"
theorem visible : True := trivial
end Structax
""",
        encoding="utf-8",
    )
    assert lean.theorems(lean_root=tmp_path) == {"Structax.visible"}


def test_proof_lookup_respects_the_selected_library(tmp_path):
    with stx.use_backend("numpy"):
        operator = stx.diag(np.array([2.0, 4.0]), stx.positive_definite)
        plan = stx.plan(stx.solve(operator, np.ones(2)))
        installed = lean.prove(plan)
        assert installed.full_plan and not installed.missing
        assert lean.prove(plan, lean_root=ROOT / "lean").source == installed.source

        (tmp_path / "Structax.lean").write_text("theorem Structax.Other : True := trivial\n")
        custom = lean.prove(plan, lean_root=tmp_path)
        assert custom.missing == ("solve_diagonal",)
        assert not custom.full_plan
        assert lean.prove(plan).source == installed.source


def test_index_requires_a_public_theorem_in_the_right_module(tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/theorem_index.py"))
    inventory = script["inventory"]
    (tmp_path / "Structax.lean").write_text(
        "theorem Structax.a : True := trivial\nlemma Structax.b : True := trivial\n"
    )
    (tmp_path / "lakefile.toml").touch()
    (tmp_path / "lean-toolchain").write_text("leanprover/lean4:v4.36.0")
    (tmp_path / "lake-manifest.json").write_text(
        json.dumps({"packages": [{"name": "mathlib", "rev": "a" * 40}]})
    )
    names = {"Structax.a": "Structax", "Structax.b": "Structax"}
    assert inventory(tmp_path, names)["theorems"] == ["Structax.a"]
    for wrong in ({}, {"Structax.a": "Elsewhere"}):
        with pytest.raises(ValueError, match="Structax.a"):
            inventory(tmp_path, wrong)


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "unknown"},
        {"version": True},
        {"version": 2},
        {"theorems": []},
        {"theorems": ["Structax.x", "Structax.x"]},
        {"theorems": ["Mathlib.a"]},
    ],
)
def test_invalid_index_does_not_fall_back_to_sources(change):
    document = json.loads(INDEX.read_bytes())
    assert _read_index(INDEX.read_bytes()) == lean.theorems()
    with pytest.raises(ValueError):
        _read_index(json.dumps({**document, **change}).encode())


def test_distribution_requires_the_catalog_version_and_index():
    check = runpy.run_path(str(ROOT / "scripts/check_distribution.py"))["check_package"]
    files = ["structures.py", "interop/lean/theorem_index.json"]
    data = INDEX.read_bytes()
    metadata = b"Name: structax\nVersion: 0.4.0\n"
    check(files, data, metadata, "0.4.0")
    with pytest.raises(ValueError, match="metadata"):
        check(files, data, metadata, "0.3.3")
    with pytest.raises(ValueError, match="index"):
        check(files, b"{}", metadata, "0.4.0")
    for invalid in (
        [],
        [*files, "structures/legacy.py"],
        [*files, "_next_operators.py"],
        [*files, "implicit/_staging.py"],
        [*files, "legacy_ledger.toml"],
    ):
        with pytest.raises(ValueError):
            check(invalid, data, metadata, "0.4.0")
