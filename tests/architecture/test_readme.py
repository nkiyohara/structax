"""The README runs as written and stays in step with the library and the site."""

import re
import tomllib

import numpy as np
import pytest
from support.doc_blocks import ROOT, blocks, run

import structax as stx
from structax import checks
from structax.interop import lean

README_PATH = ROOT / "README.md"

README = README_PATH.read_text(encoding="utf-8")

PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

REPOSITORY = "https://github.com/nkiyohara/structax/"

SITE = "https://nkiyohara.github.io/structax/"

DOCS = ROOT / "docs"


@pytest.mark.parametrize(("path", "segments"), list(blocks(README_PATH)))
def test_readme_block(path, segments, monkeypatch):
    run(path, segments, monkeypatch)


def test_every_public_name_is_in_the_reference():
    reference = "".join(p.read_text(encoding="utf-8") for p in (DOCS / "reference").glob("*.md"))
    members = " ".join(re.findall(r"members: \[([^\]]*)\]", reference))
    listed = {*re.findall(r"\w+", members), *re.findall(r"^::: [\w.]*?(\w+)$", reference, re.M)}
    assert [name for name in stx.__all__ if name not in listed] == []
    catalogs = (stx.tensor_ops, stx.linalg, stx.methods, stx.properties, stx.structures, stx.api)
    for catalog in catalogs:
        assert set(catalog.__all__) <= listed
    # These rule types moved from the root alongside the numerical catalogs.
    assert {"Rules", "Rule", "Provider"} <= listed


LEAN_PROOFS_PATH = DOCS / "concepts" / "lean-proofs.md"


def test_the_rule_and_theorem_counts_are_current():
    theorems = lean.theorems(lean_root=ROOT / "lean")
    rules = list(stx.api.default_rules)
    local = sum(rule.proof in theorems for rule in rules)
    mathlib = sum(bool(rule.proof) and not rule.proof.startswith("Structax.") for rule in rules)
    cited = local + mathlib
    lean_page = LEAN_PROOFS_PATH.read_text(encoding="utf-8")
    prose = " ".join(lean_page.split())
    assert f"Of the {len(rules)} default rules, {cited} cite a Lean 4 theorem." in prose
    assert (
        f"Of these, {local} cite one of the {len(theorems)} theorems in `lean/`, "
        f"and {mathlib} cite Mathlib directly."
    ) in prose
    assert f"The other {len(rules) - cited} rules propose numerical preconditioners" in prose
    assert "The counts measure references only" in prose
    assert "small rules" not in README and "img.shields.io/badge/Lean" not in README
    assert cited == sum(bool(rule.proof) for rule in rules) and "915/921" not in README
    assert len(re.findall(r"\d+ default rules", prose)) == 1
    assert len(re.findall(r"cite one of the \d+ theorems", prose)) == 1
    assert "small rules" not in lean_page and "915/921" not in lean_page
    assert f"]({SITE}latest/concepts/lean-proofs/)" in README
    assert not re.search(r"\b\d+\s+default rules\b", README)
    assert not re.search(r"cite one of the \d+ theorems", README)


def test_lean_counts_must_be_in_opening_paragraph(tmp_path, monkeypatch):
    text = LEAN_PROOFS_PATH.read_text(encoding="utf-8")
    # Keep this historical node ID while checking accuracy anywhere on the page.
    relocated = "# Review notes\n\nScope of the proof inventory.\n\n" + text
    moved = tmp_path / "lean-proofs.md"
    moved.write_text(relocated, encoding="utf-8")
    monkeypatch.setitem(globals(), "LEAN_PROOFS_PATH", moved)
    test_the_rule_and_theorem_counts_are_current()
    stale = re.sub(r"\d+ default rules", "0 default rules", moved.read_text())
    moved.write_text(stale, encoding="utf-8")
    with pytest.raises(AssertionError):
        test_the_rule_and_theorem_counts_are_current()


def test_the_solve_check_is_stated_as_implemented():
    """`contracts.md` states the default residual check and its cutoff as `checks` computes it."""
    contracts_page = (DOCS / "concepts" / "contracts.md").read_text(encoding="utf-8")
    prose = " ".join(contracts_page.split())
    assert "With the default `verify_residuals=True`, a direct square solve applies K" in prose
    assert (
        r"\eta = \frac{\lVert b - Kx \rVert_2}{M \lVert x \rVert_2 + \lVert b \rVert_2}, "
        r"\qquad 0 \leq M \leq \lVert K \rVert_2 ."
    ) in prose
    assert (
        r"\eta \leq \tau(n, \mathrm{dtype}) = \frac{8 n \epsilon}{1 + 8 n \sqrt{\epsilon}},"
    ) in prose
    assert "With `verify_residuals=False` the residual checks are skipped" in prose
    assert "is necessary for `OK` but not sufficient. A column is `OK` only when" in prose
    assert "The column is `OK` when" not in prose
    example = "`stx.diag(jnp.array([-1.0, 2.0]), stx.positive_definite)`"
    assert f"For example, {example} gives a solve with zero backward error" in prose
    assert f"]({SITE}latest/concepts/contracts/)" in README
    assert f"]({SITE}latest/guide/results-and-failures/#what-a-solve-checks)" in README
    K = stx.diag(np.array([-1.0, 2.0]), stx.positive_definite)
    result = stx.results(stx.inv(K) @ np.ones(2))
    assert result.status_name == "VIOLATED" and float(result.diagnostics.backward_error) == 0.0
    for dtype in (np.float32, np.float64):
        eps = float(np.finfo(dtype).eps)
        cutoffs = [checks.solve_tolerance(n, dtype) for n in range(4097)]
        assert cutoffs[0] == 0.0
        assert cutoffs == sorted(cutoffs)
        for n in (1, 10, 1000, 4096):
            stated = float(dtype(8 * n * eps / (1 + 8 * n * np.sqrt(eps))))
            assert cutoffs[n] == pytest.approx(stated, rel=4 * eps)


def test_the_badges_match_the_project():
    for workflow in re.findall(rf"{re.escape(REPOSITORY)}actions/workflows/([\w-]+\.yml)", README):
        assert (ROOT / ".github" / "workflows" / workflow).exists(), workflow
    python = PROJECT["requires-python"].removeprefix(">=")
    assert f"img.shields.io/badge/python-{python}%2B-257de0" in README
    license = PROJECT["license"].replace("-", "--")
    assert f"img.shields.io/badge/license-{license}-257de0" in README
    assert f"img.shields.io/pypi/v/{PROJECT['name']}" in README


def _first_block(path):
    (_, segments), *_ = (b.values for b in blocks(path))
    return segments[0][0].strip()


def test_the_readme_and_the_home_page_open_with_the_same_example():
    assert _first_block(README_PATH) == _first_block(DOCS / "index.md")


def test_every_link_to_the_site_has_a_page():
    targets = re.findall(rf"(?:\(|src=\"|srcset=\"){re.escape(SITE)}([^)\"#]*)", README)
    assert targets
    for target in targets:
        if not target:
            continue
        if target == "llms.txt":  # The one file published at the root of the site.
            assert (DOCS / target).is_file()
            continue
        assert target.startswith(("latest/", "dev/")), (
            f"versioned site subpaths must target latest/ or dev/: {target}"
        )
        relative = target.split("/", 1)[1]
        path = DOCS / relative
        if path.suffix:
            assert path.exists(), target
        elif page := relative.rstrip("/"):
            assert (DOCS / f"{page}.md").exists() or (DOCS / page / "index.md").exists(), target


def test_the_readme_links_the_root_llms_txt():
    assert f"]({SITE}llms.txt)" in README


@pytest.mark.parametrize(
    "target",
    ["llms.md", "llms-full.txt", "llms.txt/", "guide/llms.txt", "0.6/llms.txt", "latest/llm.txt"],
)
def test_no_other_file_is_linked_at_the_site_root(target, monkeypatch):
    linked = f"[llms.txt]({SITE}{{}})"
    monkeypatch.setitem(globals(), "README", linked.format("llms.txt"))
    test_every_link_to_the_site_has_a_page()
    monkeypatch.setitem(globals(), "README", linked.format(target))
    with pytest.raises(AssertionError):
        test_every_link_to_the_site_has_a_page()
