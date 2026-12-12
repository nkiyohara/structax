"""The README runs as written and stays in step with the library and the site."""

import re
import tomllib

import pytest
from support.doc_blocks import ROOT, blocks, run

import structax as stx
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


def test_the_rule_and_theorem_counts_are_current():
    theorems = lean.theorems(ROOT / "lean")
    rules = list(stx.default_rules)
    local = sum(rule.proof in theorems for rule in rules)
    mathlib = sum(bool(rule.proof) and not rule.proof.startswith("Structax.") for rule in rules)
    cited = local + mathlib
    assert f"assembled from {len(rules)} small rules" in README
    assert (
        f"{cited} rules cite a Lean 4 theorem. Of these, {local} cite one of\n"
        f"  the {len(theorems)} theorems in `lean/`, and {mathlib} cite Mathlib directly."
    ) in README
    assert f"Lean%204%20library-{len(theorems)}%20theorems" in README
    assert "The counts measure references only." in README
    assert cited == len(rules) - 6 and "915/921" not in README
    lean_page = (DOCS / "concepts" / "lean-proofs.md").read_text(encoding="utf-8")
    assert " ".join(lean_page.split()).count(
        f"{local} cite one of the {len(theorems)} theorems in the Structax library under "
        f"`lean/`, and {mathlib} cite a lemma of Mathlib directly"
    )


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
        assert target.startswith(("latest/", "dev/")), (
            f"versioned site subpaths must target latest/ or dev/: {target}"
        )
        relative = target.split("/", 1)[1]
        path = DOCS / relative
        if path.suffix:
            assert path.exists(), target
        elif page := relative.rstrip("/"):
            assert (DOCS / f"{page}.md").exists() or (DOCS / page / "index.md").exists(), target
