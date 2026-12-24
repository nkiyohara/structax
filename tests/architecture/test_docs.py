"""The documentation site: its pages run as written, and its generated pages are current.

Regenerate the rules page with `PYTHONPATH=tests uv run python tests/architecture/test_docs.py`.
Regenerate the figures with
`uv run python -m benchmarks.figure`, and the notebooks, their pages and their figures
with `uv run python scripts/render_notebooks.py`.
"""

import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from support.doc_blocks import ROOT, TAB_LABELS, blocks, run, tab_labels

DOCS = ROOT / "docs"

PAGES = sorted(p for p in DOCS.rglob("*.md") if p.relative_to(DOCS).parts[0] != "reference")

EXAMPLES = DOCS / "examples"

RULES_PAGE = DOCS / "concepts" / "rules-and-theorems.md"

LINK = re.compile(r"\]\((?!https?:|mailto:)([^)\s#]*)(?:#([^)\s]*))?\)")


def _page_blocks():
    for path in PAGES:
        for block in blocks(path):
            if path.parent == EXAMPLES:
                block = pytest.param(*block.values, id=block.id, marks=pytest.mark.slow)
            yield block


@pytest.mark.parametrize(("path", "segments"), list(_page_blocks()))
def test_page_block(path, segments, monkeypatch):
    run(path, segments, monkeypatch)


def test_every_page_is_in_the_nav():
    config = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    pages = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}
    listed = set(re.findall(r'"([\w/.-]+\.md)"', config))
    assert pages == listed


def test_every_tab_label_is_canonical_and_in_order():
    for path in PAGES:
        for labels in tab_labels(path):
            assert set(labels) <= set(TAB_LABELS), (path.name, labels)
            assert labels == sorted(labels, key=TAB_LABELS.index), (path.name, labels)


def test_every_example_has_code_and_is_in_the_index():
    index = (EXAMPLES / "index.md").read_text(encoding="utf-8")
    for path in sorted(EXAMPLES.glob("*.md")):
        if path.name != "index.md":
            assert list(blocks(path)), path.name
            assert f"]({path.name})" in index, path.name


def _slug(heading):
    text = re.sub(r"`|\*|\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", text).strip().lower())


def _anchors(path):
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    return {_slug(h) for h in re.findall(r"^#{1,6} (.+)$", text, re.M)}


def test_every_link_between_pages_resolves():
    broken = []
    for path in DOCS.rglob("*.md"):
        for target, anchor in LINK.findall(path.read_text(encoding="utf-8")):
            page = (path.parent / target).resolve() if target else path
            if not page.exists():
                broken.append((path.name, target))
            elif anchor and page.suffix == ".md" and page.parent.name != "reference":
                if anchor not in _anchors(page):
                    broken.append((path.name, f"{target}#{anchor}"))
    assert broken == []


def test_the_figures_are_current(monkeypatch):
    # The figures are drawn by the benchmarks, which live in the checkout.
    monkeypatch.syspath_prepend(str(ROOT))
    from benchmarks.figure import goal_graph, themed

    figures = DOCS / "figures"
    assert (figures / "goal-graph.svg").read_text(encoding="utf-8") == goal_graph()
    for name in ("goal-graph", "plan", "scaling"):
        source = (figures / f"{name}.svg").read_text(encoding="utf-8")
        for scheme in ("light", "dark"):
            variant = (figures / f"{name}-{scheme}.svg").read_text(encoding="utf-8")
            assert variant == themed(source, scheme), f"{name}-{scheme}.svg"


def test_the_rules_page_is_current():
    assert RULES_PAGE.read_text(encoding="utf-8") == rules_page()


def _first_sentence(text):
    text = " ".join(text.split())
    match = re.match(r"(.+?\.)(?:\s|$)", text)
    return (match[1] if match else text).replace("|", "\\|")


def rules_page():
    """The rules page, from the default rules and the Lean library."""
    import structax as stx
    from structax.interop import lean

    rules = list(stx.api.default_rules)
    theorems = lean.theorems(lean_root=ROOT / "lean")
    local = sum(rule.proof in theorems for rule in rules)
    mathlib = sum(bool(rule.proof) and not rule.proof.startswith("Structax.") for rule in rules)
    by_module = defaultdict(list)
    for rule in rules:
        by_module[rule.body.__module__].append(rule)
    kinds = Counter(rule.kind for rule in rules)
    lean_modules = Counter(name.split(".")[1] for name in theorems)

    lines = [
        "# Rules and theorems",
        "",
        f"Structax has {len(rules)} default rules. The {kinds['preconditioner']} automatic",
        "preconditioner proposals are numerical heuristics. The remaining rules cite",
        f"Lean 4 theorems. Of these, {local} cite one of the",
        f"{len(theorems)} theorems in the Structax library under `lean/`, and {mathlib} cite",
        "Mathlib directly. These are reference counts. A lemma may assume the",
        "property the implementation needs. The library has no `sorry` and",
        "no new axioms. See",
        "[Lean proofs](lean-proofs.md).",
        "",
        "This page is generated from `structax.api.default_rules` and the Lean library.",
        "",
        "| Kind | Rules | Meaning |",
        "|---|---|---|",
    ]
    meaning = {
        "equivalence": "Equates two storage-preserving operator representations",
        "preconditioner": "Proposes an approximation whose inverse must have an exact plan",
        "rewrite": "Offers an equal expression to choose from",
        "factorization": "Computes an equal operator of a named form",
        "reduction": "Answers a query from smaller queries",
        "fact": "Infers a property",
        "pullback": "Gives the cotangent of a query",
        "tangent": "Gives the tangent of a query",
    }
    assert kinds.keys() == meaning.keys()
    for kind in meaning:
        lines.append(f"| `{kind}` | {kinds[kind]} | {meaning[kind]} |")
    lines += ["", "## Lean modules", "", "| Module | Theorems |", "|---|---|"]
    for module, count in sorted(lean_modules.items()):
        lines.append(f"| `Structax.{module}` | {count} |")
    for module in sorted(by_module):
        lines += ["", f"## `{module}`", "", "| Rule | Kind | Statement | Lean theorem |"]
        lines.append("|---|---|---|---|")
        for rule in sorted(by_module[module], key=lambda r: (r.kind, r.name)):
            proof = f"`{rule.proof}`" if rule.proof else ""
            if rule.proof and rule.proof.startswith("Structax.") and rule.proof not in theorems:
                proof += " (not yet proved)"
            statement = _first_sentence(rule.statement or "")
            # Adjacent bracketed factors otherwise parse as a Markdown reference.
            statement = statement.replace("] [", r"] \[")
            lines.append(f"| `{rule.name}` | {rule.kind} | {statement} | {proof} |")
    return "\n".join(lines) + "\n"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def test_notebooks_are_current():
    # Checks without executing: the page tests run the code and compare its output.
    notebooks = _script("render_notebooks")
    assert notebooks.sources(), "no notebooks found"
    assert notebooks.check() == []
    generated = {
        p.stem
        for p in EXAMPLES.glob("*.md")
        if p.read_text(encoding="utf-8").startswith("<!-- generated-from: notebooks/")
    }
    assert generated == {notebooks.parse(p).page for p in notebooks.sources()}


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "version_docs.py"


spec = importlib.util.spec_from_file_location("version_docs", SCRIPT)


version_docs = importlib.util.module_from_spec(spec)


spec.loader.exec_module(version_docs)


def build(tmp_path, text):
    site = tmp_path / "build"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(text)
    return site


def test_docs_main_only_updates_dev(tmp_path):
    output = tmp_path / "published"
    manifest = version_docs.assemble(build(tmp_path, "development"), output, ref="refs/heads/main")
    assert (output / "dev/index.html").read_text() == "development"
    assert not (output / "latest").exists()
    assert manifest["versions"][0]["version"] == "dev"
    assert "url=dev/" in (output / "index.html").read_text()
    with pytest.raises(ValueError, match="only"):
        version_docs.assemble(build(tmp_path, "invalid"), output, ref="main", version="0.2")


def test_docs_releases_backfill_preserve_and_freeze(tmp_path):
    output = tmp_path / "published"
    for ref, text in (
        ("v0.2.0", "release two"),
        ("main", "development"),
        ("v0.1.0", "release one"),
    ):
        version_docs.assemble(build(tmp_path, text), output, ref=ref)
    assert (output / "0.1/index.html").read_text() == "release one"
    assert (output / "0.2/index.html").read_text() == "release two"
    assert (output / "latest/index.html").read_text() == "release two"
    assert (output / "dev/index.html").read_text() == "development"
    assert "url=latest/" in (output / "index.html").read_text()
    manifest = json.loads((output / "versions.json").read_text())
    assert manifest["latest"] == "0.2"
    assert {v["version"] for v in manifest["versions"]} == {"0.1", "0.2", "dev"}
    version_docs.assemble(build(tmp_path, "patch"), output, ref="v0.2.1", version="0.2")
    assert (output / "latest/index.html").read_text() == "patch"
    with pytest.raises(ValueError, match="newer"):
        version_docs.assemble(build(tmp_path, "old"), output, ref="v0.2.0")


@pytest.mark.parametrize(
    "ref,version",
    [
        ("topic", None),
        ("refs/heads/v0.2.0", None),
        ("refs/tags/main", None),
        ("v0.2.0-rc1", None),
        ("v0.2.0", "../outside"),
        ("main", "latest"),
    ],
)
def test_docs_reject_invalid_destinations(ref, version):
    with pytest.raises(ValueError):
        version_docs.destination(ref, version)


def test_switcher_resolves_nested_pages_and_falls_back(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the browser version selector")
    script = Path(__file__).resolve().parents[2] / "docs/javascripts/versions.js"
    harness = tmp_path / "switcher.cjs"
    harness.write_text(r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
async function check(exists) {
  let change, selected, destination;
  const requested = [];
  const context = {
    URL, Option: function(title, value) { this.value = value; },
    document$: {subscribe: callback => callback()},
    document: {
      currentScript: {src: "https://example.org/project/0.2/javascripts/versions.js"},
      readyState: "complete", getElementById: () => selected || null,
      querySelector: () => ({append: x => {assert.equal(selected, undefined); selected = x;}}),
      createElement: () => ({add: () => {}, setAttribute: () => {},
                             addEventListener: (_, cb) => {change = cb;}}),
    },
    window: {location: {pathname: "/project/0.2/guide/nested/", hash: "#section",
                         assign: x => {destination = x;}}},
    fetch: async (url, options) => {
      requested.push(url.href);
      return options ? {ok: exists} : {ok: true, json: async () => ({latest: "0.2",
        versions: [{version: "0.1", title: "0.1"}, {version: "0.2", title: "0.2"}]})};
    },
  };
  vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), context);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requested[0], "https://example.org/project/versions.json");
  selected.value = "0.1";
  await change();
  assert.equal(destination, exists
    ? "https://example.org/project/0.1/guide/nested/#section"
    : "https://example.org/project/0.1/");
}
check(true).then(() => check(false)).catch(error => {console.error(error); process.exit(1);});
""")
    subprocess.run([node, str(harness), str(script)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    RULES_PAGE.write_text(rules_page(), encoding="utf-8")
